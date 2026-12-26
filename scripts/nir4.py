"""Command line of the complex (PLAN_NIR4.md, Задача 5; research/NIR4.md §4).

  python scripts/nir4.py run <settings.json> [--until STAGE]   the stages of the run of the settings, up to STAGE
  python scripts/nir4.py resume <run> [--until STAGE]           continue a run with the settings it holds
  python scripts/nir4.py status <run>                           state, progress and seconds of every stage
  python scripts/nir4.py report <run>                           report.json and report.md of a run (stage report)
  python scripts/nir4.py verify <run>                           the outputs and inputs of the complete stages, their
                                                                order and the labels against the opened key
  python scripts/nir4.py open-key <run>                         open the review key once every label is written
  python scripts/nir4.py passport <run>                         the shares of valid tests by layer from the labels of the
                                                                packet of two samples (setting `validity`), and the
                                                                error rate on the valid tests (nir4/valid_rate.py)
  python scripts/nir4.py model <settings.json>                  download a model of the user (custom_model) and bring a
                                                                corpus of the user (corpus_file) to the rows of the project
  python scripts/nir4.py checks [--only NAME ...]               the six checks of NIR-1–3 and the test of the snapshot
  python scripts/nir4.py doctor [--download-udpipe]             the environment: Python, line endings, the model of
                                                                UDPipe, the packages, the disk, the card (nir4/doctor.py)
  run and resume also take --job ID (the job of the queue, nir4/jobs.py, that started the run) and every command
  --root DIR (the root the paths of a run are relative to: this project by default; the queue and tests give another)

<run> is the directory of a run (by default outputs/nir4/runs/<name>) or its settings file. Stages: generate, test,
search, minimize, packet, read, report. A complete stage is not repeated, a stopped one continues from its
checkpoint, a stage whose settings, inputs or code changed refuses. The defaults of the settings are those of
research/NIR3.md §30.7 (R1, P-strict, S1, budget 16, depth 4); every deviation is an explicit field. Right before a
model is loaded on the GPU (never for answers from the cache) nvidia-smi is checked: at least --min-free-vram MiB of
video memory free (3072 by default); the load of the card is recorded, it does not stop the run. The free disk space
(min_free_disk_gb, 20 GB by default) is checked before every stage. run, resume and report hold the lock of the run
directory (<run>/run.lock): a second process on the same run is refused (second review, Задача 16). Only counts are
printed, never the texts of the corpora.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir4 import checks, llm, pipeline, registry, report, review, settings, valid_rate  # noqa: E402
from scripts.audit_sberquad import digest  # noqa: E402

STATUS = {"complete": "завершён", "partial": "не завершён", "skipped": "пропущен", "absent": "не начат"}


def resolve(target, root, require_settings=False):
    """The run of a settings file or of a run directory (its settings.json)."""
    path = Path(target)
    if not path.is_absolute():
        path = Path.cwd() / path if (Path.cwd() / path).exists() else root / path
    if not path.exists():
        raise pipeline.PipelineError(f"{target}: нет такого каталога прогона или файла настроек")
    if path.is_dir():
        if require_settings:
            raise pipeline.PipelineError(f"{target}: нужен файл настроек, а не каталог")
        path = path / "settings.json"
        if not path.exists():
            raise pipeline.PipelineError(f"{target}: в каталоге нет settings.json — это не каталог прогона")
    return pipeline.Run(settings.load(path), root)


def line(name, manifest):
    if not manifest:
        return f"{name}: {STATUS['absent']}"
    progress = manifest["progress"]
    done = f"{progress['done']}/{progress['total']}" if progress and progress.get("total") is not None else "—"
    return f"{name}: {STATUS.get(manifest['status'], manifest['status'])} ({done}, {manifest['seconds']:.1f} с)"


def shown(run, path, absolute):
    """A path of the run as printed: relative to the root, or full when the root was given (--root): the current
    directory is then not the root (THIRD_REVIEW.md, finding 2)."""
    return str(path.resolve()) if absolute else run.relative(path)


def execute(run, until, absolute=False):
    if until not in pipeline.IMPLEMENTED:
        raise pipeline.PipelineError(f"этап {until!r} неизвестен; есть: {', '.join(pipeline.IMPLEMENTED)}")
    pipeline.require_udpipe(run, until)  # before the first stage that parses with it (THIRD_REVIEW.md, finding 2)
    with run.locked():  # one process in a run directory (second review, finding 10)
        run.open()
        for name in pipeline.IMPLEMENTED[:pipeline.IMPLEMENTED.index(until) + 1]:
            print(line(name, pipeline.stages_of(run.settings)[name](run)), flush=True)
    if (run.dir / "report.md").exists() and until == "report":
        print(f"отчёт: {shown(run, run.dir / 'report.md', absolute)}")


def inside(run, path):
    try:
        (run.root / path).resolve().relative_to(run.dir.resolve())
        return True
    except ValueError:
        return False


def verify(run):
    """Problems of a run: settings, the outputs of the complete stages, the rendering of report.md; and (second review,
    finding 10; PLAN_SECOND_REVIEW.md, Задача 16) the inputs of a complete stage that lie in the run directory (the
    outputs of the stages before it, the labels) against the files now, a complete stage after one that is not complete
    (skipped counts as done), the labels against the hash written when the key was opened."""
    problems = []
    stored = run.dir / "settings.json"
    if not stored.exists():
        return [f"нет {run.relative(stored)}"]
    sha = settings.settings_sha256(json.loads(stored.read_text(encoding="utf8")))
    unfinished = None
    for name in pipeline.IMPLEMENTED:
        manifest = run.stage(name).manifest
        status = manifest["status"] if manifest else "absent"
        if status in ("partial", "absent"):
            unfinished = unfinished or name
        elif status == "complete" and unfinished:
            problems.append(f"{name}: этап завершён, а предыдущий этап {unfinished} — нет")
        if not manifest:
            continue
        if manifest["settings_sha256"] != sha:
            problems.append(f"{name}: хеш настроек не совпадает с settings.json")
        for path, value in manifest["outputs"].items() if manifest["status"] == "complete" else ():
            file = run.root / path
            if not file.exists():
                problems.append(f"{name}: нет файла {path}")
            elif digest(file.read_bytes()) != value:
                problems.append(f"{name}: изменён файл {path}")
        for path, value in manifest["inputs"].items() if manifest["status"] == "complete" else ():
            file = run.root / path
            if not inside(run, path):
                continue
            if not file.exists():
                problems.append(f"{name}: нет входа {path}")
            elif digest(file.read_bytes()) != value:
                problems.append(f"{name}: вход {path} изменился после этапа")
    problems += review.labels_problems(run.stage("packet").dir)
    render_file = report.render_file
    if run.settings.get("task") == registry.NER_TASK:  # NER (PLAN_NER.md, Задача 14)
        from nir4 import ner_stages
        render_file = ner_stages.render_file
    if (run.dir / "report.json").exists() and (run.dir / "report.md").exists() and \
            render_file(run) != (run.dir / "report.md").read_text(encoding="utf8"):
        problems.append("report: report.md не совпадает с отрисовкой report.json")
    return problems


def passport(run):
    """The lines of the passport of the generator and of the error rate on the valid tests, counted from the labels now; the
    same as in report.md (research/validity.md §19)."""
    if "validity" not in run.settings:
        raise pipeline.PipelineError("паспорт генератора считается по пакету из двух выборок: в настройках прогона нет поля "
                                     "`validity` (docs/user_guide.md, раздел 5)")
    if not run.stage("read").complete:
        raise pipeline.PipelineError("паспорт генератора требует завершённых этапов packet и read")
    changed = review.labels_problems(run.stage("packet").dir)
    if changed:
        raise pipeline.PipelineError(changed[0])
    validity = valid_rate.of_run(run)
    if report.validity_state(validity):
        raise pipeline.PipelineError(report.validity_state(validity))
    single = json.loads((run.stage("read").dir / "reading.json").read_text(encoding="utf8"))["single_step"]
    return [f"прогон {run.relative(run.dir)}: модель {run.settings['model']}, корпус {run.settings['corpus']}",
            *report.validity_section(validity, single)]


def main(argv=None, root=ROOT):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest="command", required=True)
    for name, help_text in (("run", "все этапы прогона по файлу настроек"), ("resume", "продолжить прогон"),
                            ("status", "состояние этапов"), ("report", "отчёт прогона"),
                            ("verify", "сверка выходов этапов с хешами"), ("open-key", "открыть ключ разбора"),
                            ("passport", "паспорт генератора: доли пригодных тестов по слоям из файла меток"),
                            ("model", "загрузить свою модель и подготовить свой корпус (вне протокола)")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("target", help="файл настроек" if name in ("run", "model") else
                             "каталог прогона или файл настроек")
        if name in ("run", "resume"):
            command.add_argument("--until", default="report", choices=pipeline.IMPLEMENTED,
                                 help="последний этап (по умолчанию report)")
            command.add_argument("--min-free-vram", type=int, default=pipeline.MIN_FREE_VRAM_MIB, metavar="МИБ",
                                 help="свободная видеопамять, без которой модель не загружается (по умолчанию "
                                      f"{pipeline.MIN_FREE_VRAM_MIB}); на записи не влияет")
            command.add_argument("--job", metavar="ID", help="задача очереди (nir4/jobs.py), которая запустила прогон")
        command.add_argument("--root", metavar="КАТАЛОГ", help="корень проекта для путей прогона (по умолчанию — "
                                                               "этот проект; очередь и тесты дают другой)")
    command = commands.add_parser("checks", help="восемь проверок: шесть НИР-1–3, тест снимка и сверка протокола "
                                                  "семестра 4 (задачи 19, 23)")
    command.add_argument("--only", nargs="+", metavar="ПРОВЕРКА", choices=list(checks.CHECKS),
                         help="только эти проверки: " + ", ".join(checks.CHECKS))
    command.add_argument("--job", metavar="ID", help="задача очереди (nir4/jobs.py), которая их запустила")
    command.add_argument("--root", metavar="КАТАЛОГ", help="корень, в outputs/nir4/logs/checks/ которого пишется "
                                                           "результат (проверяется всегда этот проект)")
    command = commands.add_parser("doctor", help="проверка окружения: Python, концы строк, модель UDPipe, пакеты, диск, "
                                                  "карта; ничего не меняет (доработка комплекса, Задача 5)")
    command.add_argument("--download-udpipe", action="store_true",
                         help="сначала скачать модель UDPipe в .cache/udpipe/ (SHA-256 проверяется)")
    args = cli.parse_args(argv)
    if args.command == "doctor":
        from nir4 import doctor
        if args.download_udpipe:
            try:
                path = doctor.download_udpipe()
            except (OSError, ValueError) as error:  # urllib.error.URLError is an OSError
                print(f"модель UDPipe не скачана: {error}", file=sys.stderr)
                return 1
            print(f"модель UDPipe: {doctor.relative(path)}")
        lines, ready = doctor.render(doctor.diagnose())
        print("\n".join(lines))
        return 0 if ready else 1
    if args.command == "checks":
        if args.job:
            print(f"задача {args.job}: проверки целостности", flush=True)
        document = checks.run(args.only, Path(args.root).resolve() if args.root else Path(root), args.job,
                              say=lambda text: print(text, flush=True))
        failed = [c["name"] for c in document["checks"] if c["status"] != "intact"]
        print(f"не прошли: {', '.join(failed)}" if failed else "все проверки: intact", flush=True)
        return 1 if failed else 0
    try:
        # an absolute root: the stages work in it (chdir), so a relative root would move the prediction cache
        root = Path(args.root).resolve() if args.root else Path(root)
        run = resolve(args.target, root, require_settings=args.command in ("run", "model"))
        if args.command in ("run", "resume"):
            run.min_free_vram_mib = args.min_free_vram
            if args.job:
                print(f"задача {args.job}: прогон {run.relative(run.dir)}", flush=True)
            execute(run, args.until, absolute=bool(args.root))
        elif args.command == "model" and run.settings.get("task") == registry.NER_TASK:
            print("модели NER — модели эксперимента: веса трансформеров приносит python scripts/ner_eval.py models "
                  "--download, Natasha работает с весами из пакета, stub_ner весов не имеет")
        elif args.command == "model":
            note = registry.out_of_protocol(run.settings)
            if registry.origin(run.settings["model"]) == "custom":
                facts = registry.prepare_model(run.settings["custom_model"])
                if facts.get("kind") == "generative":  # PLAN_NIR4_FINISH.md, Задача 2
                    print(f"модель {facts['name']}: файлов {len(facts['files'])}, генеративная, квантование "
                          f"{facts['quantization'] or 'нет (bf16)'}")
                else:
                    print(f"модель {facts['name']}: файлов {len(facts['files'])}, из кэша "
                          f"{len(facts['copied_from_cache'])}")
            if registry.is_custom_corpus(run.settings["corpus"]):
                facts = registry.corpus_entry(run.settings["corpus"])
                print(f"корпус {facts['name']}: {facts['questions']} вопросов, {facts['contexts']} контекстов "
                      f"({facts['format']}, без ответа пропущено {facts['dropped_without_answer']})")
            print(note or "модель и корпус из реестра: загружать нечего")
        elif args.command == "status":
            print(f"прогон {run.relative(run.dir)}: модель {run.settings['model']}, корпус {run.settings['corpus']}")
            if registry.out_of_protocol(run.settings):
                print(registry.out_of_protocol(run.settings))
            for name in pipeline.IMPLEMENTED:
                print(line(name, run.stage(name).manifest))
        elif args.command == "report":
            with run.locked():
                pipeline.stages_of(run.settings)["report"](run)
            print(f"отчёт: {shown(run, run.dir / 'report.md', bool(args.root))}")
        elif args.command == "passport":
            print("\n".join(passport(run)))
        elif args.command == "verify":
            problems = verify(run)
            print("\n".join(problems) if problems else "intact")
            return 1 if problems else 0
        else:
            marker = review.open_key(run.stage("packet").dir)
            print(f"ключ открыт: меток {marker['labels']}; пересчитайте чтение: python scripts/nir4.py resume "
                  f"{run.relative(run.dir)}")
    except (pipeline.PipelineError, settings.SettingsError, registry.RegistryError, review.ReviewError,
            llm.LLMError) as error:  # LLMError: THIRD_REVIEW.md, finding 5 — one line and code 1, not a traceback
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    sys.stderr.reconfigure(encoding="utf8")
    sys.exit(main())
