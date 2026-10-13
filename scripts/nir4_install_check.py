"""Clean installation of the complex (PLAN_NIR4.md, Задача 20; research/NIR4.md §24).

  python scripts/nir4_install_check.py check [--workdir DIR] [--keep] [--tests all|nir4|none] [--result FILE]
  python scripts/nir4_install_check.py reference

check:
1. a new virtual environment in a temporary directory, made by the interpreter .venv was made with (the `executable`
   of .venv/pyvenv.cfg, Python 3.12.1), with the pip it brings;
2. `python -X utf8 -m pip install -r requirements-lock.txt -r requirements-qa.txt -r requirements-web.txt` — one
   resolution of the three files of pins (torch from the extra index of requirements-qa.txt); UTF-8 mode, because the
   files hold comments in UTF-8 and pip 23.2.1 reads them in the code page of the locale otherwise; `pip check`;
   `pip freeze` against the pins;
3. the test suite with the new interpreter, in the project, the GPU hidden (CUDA_VISIBLE_DEVICES=-1 — an empty value
   does not hide it on Windows: the tests that need it are skipped; the jobs of the queue and the generator run with the
   new interpreter too);
4. the demonstration run of the pipeline with the stub (nir4/data/demo_settings.json, every stage, a temporary root),
   its stage records compared with the stored reference nir4/data/demo_reference.json: the status and the outputs of
   every stage (a code of a stage other than that of the reference is recorded, not a problem; PLAN_NIR4_FINISH.md,
   Задача 3а);
5. the result — outputs/nir4/clean_install.json (with the SHA-256 of the three files of pins), or the file of --result:
   the check of Задача 25 writes outputs/nir4/handover/clean_install.json, because the file of Задача 20 is a frozen
   basis of the protocol of semester 4 (research/nir4_protocol.md §10); the environment and the temporary root are
   removed unless --keep.

reference: the demonstration run in the working environment, written to nir4/data/demo_reference.json — for every
stage up to read the hashes of its code and of its outputs. Since PLAN_NIR4_FINISH.md, Задача 3а (rule 12) the
reference is compared by the outputs of the stages: a changed code of a stage is a fact the comparison reports
(code_changed, stale_stages), and the reference is not made again; nir4/data/demo_reference.json does not change.

The check is a new Python environment with the caches kept (новое окружение Python при сохранённых кэшах; REVIEW.md,
finding 13): the weights of the models, the pinned SberQuAD download, the caches of parses and the UDPipe model stay in
the project (.cache/), and the result records which of them were present (`caches`). A clone of the repository has no
.cache/: the tests that need it are skipped there (PLAN_REVIEW_FIXES.md, Задача 17). The installation needs the
network (PyPI and the index of PyTorch), or the cache of pip.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir4 import pipeline, reading, review, settings  # noqa: E402
from scripts.audit_sberquad import digest  # noqa: E402

PINS = ("requirements-lock.txt", "requirements-qa.txt", "requirements-web.txt")
RESULT = Path("outputs/nir4/clean_install.json")
HANDOVER = Path("outputs/nir4/handover/clean_install.json")  # the check of Задача 25 (--result)
REFERENCE = Path("nir4/data/demo_reference.json")
DEMO = Path("nir4/data/demo_settings.json")
STAGES = ("generate", "test", "search", "minimize", "packet", "read")  # report holds its time: not compared
STAGE_CODE = {  # the code of each stage, as the stage itself hashes it (nir4/pipeline.py, review.py, reading.py)
    "generate": lambda s: pipeline.code_hashes(pipeline.GENERATE_CODE),
    "test": lambda s: pipeline.stage_code(pipeline.TEST_CODE, s),
    "search": lambda s: pipeline.stage_code(pipeline.SEARCH_CODE, s),
    "minimize": lambda s: pipeline.stage_code(pipeline.MINIMIZE_CODE, s),
    "packet": lambda s: pipeline.stage_code(review.REVIEW_CODE, s),
    "read": lambda s: pipeline.stage_code(reading.READ_CODE, s),
}
TAIL = 3000
CHECK = "новое окружение Python при сохранённых кэшах"  # what the check is (REVIEW.md, finding 13)
# the caches the check keeps (REVIEW.md, finding 13; PLAN_REVIEW_FIXES.md, Задача 17): name -> (directory, the file
# whose presence makes it present, or None — the directory with at least one entry)
CACHES = {
    "udpipe": (".cache/udpipe", ".cache/udpipe/russian-syntagrus-ud-2.5-191206.udpipe"),  # nir1/second_parser.py
    "sberquad_audit": (".cache/sberquad-audit",  # the pinned download, scripts/audit_sberquad.py, nir2/data.py
                       ".cache/sberquad-audit/train-deb870ee29b280657470f2c3851e9b23899fdbc3.parquet"),
    "parses": (".cache/parses", None),  # the parse cache, nir3/moves.py, nir4/pipeline.py
    "weights_nir2": (".cache/nir2_models", None),  # the weights of the models of NIR-2 and NIR-3, nir2/models.py
    "weights_nir4": (".cache/nir4_models", None),  # the new model of semester 4, nir4/registry.py
    "weights_trained": (".cache/qa_model", None),  # the control model and its copies, nir2/extension.py
}
RUNNING = "NIR4_INSTALL_CHECK"  # set for the tests of a check: the test of the stored result skips (it is being made)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def name_of(package):
    return re.sub(r"[-_.]+", "-", package).lower()


def pins(project=ROOT):
    """{package: (version, file)} of the three files; ValueError when two files pin one package differently."""
    found = {}
    for file in PINS:
        for line in (Path(project) / file).read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if not line or line.startswith("-") or "==" not in line:
                continue
            package, version = (part.strip() for part in line.split("==", 1))
            key = name_of(package)
            if key in found and found[key][0] != version:
                raise ValueError(f"{package}: {found[key][0]} в {found[key][1]} и {version} в {file}")
            found.setdefault(key, (version, file))
    return found


def compare_freeze(text, pinned):
    """The installed packages (pip freeze) against the pins: matched, mismatched, missing, not pinned."""
    installed = {}
    for line in text.splitlines():
        if "==" in line and not line.startswith("#"):
            package, version = line.strip().split("==", 1)
            installed[name_of(package)] = version
    mismatched = {p: {"pinned": v, "installed": installed[p]} for p, (v, _) in pinned.items()
                  if p in installed and installed[p] != v}
    return {"pinned": len(pinned), "installed": len(installed),
            "matched": sum(1 for p, (v, _) in pinned.items() if installed.get(p) == v),
            "mismatched": mismatched, "missing": sorted(p for p in pinned if p not in installed),
            "not_pinned": sorted(p for p in installed if p not in pinned)}


def unittest_counts(output):
    """{ran, seconds, failures, errors, skipped, ok} from the summary of unittest."""
    ran = re.findall(r"^Ran (\d+) tests? in ([\d.]+)s", output, re.M)
    status = re.findall(r"^(OK|FAILED)(?: \((.*)\))?\s*$", output, re.M)
    if not ran or not status:
        return {"ran": None, "seconds": None, "failures": None, "errors": None, "skipped": None, "ok": False}
    extra = dict(re.findall(r"(\w+)=(\d+)", status[-1][1] or ""))
    return {"ran": int(ran[-1][0]), "seconds": float(ran[-1][1]), "failures": int(extra.get("failures", 0)),
            "errors": int(extra.get("errors", 0)), "skipped": int(extra.get("skipped", 0)),
            "ok": status[-1][0] == "OK"}


def skipped_tests(output):
    """[«module.Class.test: reason»] of the skipped tests in the verbose output of unittest."""
    return sorted(f"{name}: {reason}" for name, reason in
                  re.findall(r"^\w+ \(([\w.]+)\)(?:\n.*?)? \.\.\. skipped '(.*)'$", output, re.M))


def base_interpreter(project=ROOT):
    """The interpreter .venv was made with (its pyvenv.cfg), else the running one."""
    config = Path(project) / ".venv" / "pyvenv.cfg"
    if config.exists():
        facts = dict(line.split(" = ", 1) for line in config.read_text(encoding="utf-8").splitlines() if " = " in line)
        if facts.get("executable") and Path(facts["executable"]).exists():
            return Path(facts["executable"])
        if facts.get("home") and (Path(facts["home"]) / "python.exe").exists():
            return Path(facts["home"]) / "python.exe"
    return Path(sys.executable)


def venv_python(directory):
    return Path(directory) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def stage_records(run_dir):
    """{stage: {"code", "outputs", "status"}} of the demonstration run."""
    found = {}
    for name in STAGES:
        path = Path(run_dir) / name / "stage.json"
        if path.exists():
            manifest = json.loads(path.read_text(encoding="utf-8"))
            found[name] = {"status": manifest["status"], "code": manifest["code"], "outputs": manifest["outputs"],
                           "counts": manifest["counts"]}
    return found


def compare_demo(observed, reference):
    """Every stage of the reference complete, with the same outputs (PLAN_NIR4_FINISH.md, Задача 3а: the code of a
    stage is not compared — code_changed tells it)."""
    problems = []
    for name in STAGES:
        mine, theirs = observed.get(name), reference["stages"].get(name)
        if theirs is None:
            problems.append(f"{name}: нет в эталоне")
        elif mine is None or mine["status"] != "complete":
            problems.append(f"{name}: этап не завершён")
        else:
            differ = sorted(k for k in set(mine["outputs"]) | set(theirs["outputs"])
                            if mine["outputs"].get(k) != theirs["outputs"].get(k))
            if differ:
                problems.append(f"{name}: отличаются {', '.join(differ)}")
    return problems


def code_changed(observed, reference):
    """The stages whose code in the run differs from the code of the reference: a fact, not a problem."""
    return [name for name in STAGES if name in observed and name in reference["stages"]
            and observed[name]["code"] != reference["stages"][name]["code"]]


def current_code(settings_value):
    return {name: STAGE_CODE[name](settings_value) for name in STAGES}


def stale_stages(reference):
    """The stages whose code changed since the reference was made (a fact since Задача 3а, not a problem)."""
    code = current_code(reference["settings"])
    return [name for name in STAGES if reference["stages"][name]["code"] != code[name]]


def cache_state(project=ROOT):
    """{name: {"path", "present", "entries"}} of the caches the check keeps: present — the file of the cache exists
    (or the directory has an entry); entries — the entries at the top of its directory (0 when it is missing)."""
    found = {}
    for name, (directory, file) in CACHES.items():
        folder = Path(project) / directory
        entries = sum(1 for _ in folder.iterdir()) if folder.is_dir() else 0
        found[name] = {"path": directory, "present": (Path(project) / file).is_file() if file else entries > 0,
                       "entries": entries}
    return found


def run_logged(command, log, env=None, cwd=ROOT):
    started = time.perf_counter()
    with open(log, "w", encoding="utf-8") as stream:
        done = subprocess.run([str(c) for c in command], cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL, shell=False)
    output = Path(log).read_text(encoding="utf-8", errors="replace")
    return done.returncode, output, round(time.perf_counter() - started, 1)


def environment(extra=None):
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME")}
    env.update({"PYTHONIOENCODING": "utf-8", "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_INPUT": "1"})
    env.update(extra or {})
    return env


def demo_run(python, root, log):
    """The demonstration run with the given interpreter in a root; (code, output, seconds, stage records)."""
    code, output, seconds = run_logged([python, ROOT / "scripts/nir4.py", "run", ROOT / DEMO, "--root", root], log,
                                       environment())
    normalized = settings.load(ROOT / DEMO)
    return code, output, seconds, stage_records(Path(root) / normalized["output"])


def make_reference():
    with tempfile.TemporaryDirectory(prefix="nir4-reference-") as temp:
        code, output, seconds, records = demo_run(sys.executable, temp, Path(temp) / "demo.log")
        if code:
            raise SystemExit(f"демонстрационный прогон не прошёл:\n{output[-TAIL:]}")
    normalized = settings.load(ROOT / DEMO)
    document = {"schema": "nir4_demo_reference", "made_utc": now(), "python": sys.version.split()[0],
                "settings_file": DEMO.as_posix(), "settings": normalized,
                "settings_sha256": settings.settings_sha256(normalized), "stages": records, "seconds": seconds}
    pipeline.write_atomic(ROOT / REFERENCE, pipeline.dump(document))
    print(f"эталон: {REFERENCE.as_posix()} ({len(records)} этапов, {seconds} с)")
    return 0


def check(workdir=None, keep=False, tests="all", result_path=RESULT):
    reference = json.loads((ROOT / REFERENCE).read_text(encoding="utf-8"))
    stale = stale_stages(reference)
    if stale:  # PLAN_NIR4_FINISH.md, Задача 3а: the outputs are compared, the changed code is recorded
        print(f"код этапов {', '.join(stale)} изменился после эталона: сравниваются выходы этапов", flush=True)
    base = base_interpreter()
    temp = Path(tempfile.mkdtemp(prefix="nir4-clean-", dir=workdir))
    venv, logs = temp / "venv", temp / "logs"
    logs.mkdir()
    result = {"schema": "nir4_clean_install", "checked_at_utc": now(), "commit": git_commit(),
              "platform": sys.platform, "workdir": "временный каталог (удалён)" if not keep else str(temp),
              "pins": {f: digest((ROOT / f).read_bytes()) for f in PINS}, "check": CHECK, "caches": cache_state(),
              "reference_code_changed": stale, "steps": {}}
    kept = [name for name, state in result["caches"].items() if state["present"]]
    print(f"проверка: {CHECK}; кэши .cache/: {', '.join(kept) or 'нет'}", flush=True)
    try:
        version = subprocess.run([str(base), "--version"], capture_output=True, text=True).stdout.strip()
        code, output, seconds = run_logged([base, "-m", "venv", venv], logs / "venv.log")
        python = venv_python(venv)
        pip = subprocess.run([str(python), "-m", "pip", "--version"], capture_output=True, text=True).stdout.strip()
        result["steps"]["venv"] = {"base": str(base), "python": version, "pip": pip.split(" from ")[0], "ok": code == 0,
                                   "seconds": seconds}
        print(f"окружение: {version}, {pip.split(' from ')[0]} ({seconds} с)", flush=True)
        # -X utf8: the files of pins hold comments in UTF-8, pip 23.2.1 would read them in the code page of the locale
        install = [python, "-X", "utf8", "-m", "pip", "install", *[a for f in PINS for a in ("-r", ROOT / f)]]
        code, output, seconds = run_logged(install, logs / "install.log", environment())
        result["steps"]["install"] = {"command": "python -X utf8 -m pip install " + " ".join(f"-r {f}" for f in PINS),
                                      "ok": code == 0,
                                      "seconds": seconds, "tail": output[-TAIL:] if code else output[-600:]}
        print(f"установка: {'ok' if code == 0 else 'ошибка'} ({seconds} с)", flush=True)
        if code:
            return finish(result, temp, keep, result_path)
        code, output, seconds = run_logged([python, "-m", "pip", "check"], logs / "check.log", environment())
        result["steps"]["pip_check"] = {"ok": code == 0, "output": output.strip()[-TAIL:]}
        code, output, _ = run_logged([python, "-m", "pip", "freeze"], logs / "freeze.log", environment())
        freeze = compare_freeze(output, pins())
        freeze["ok"] = not freeze["mismatched"] and not freeze["missing"]
        result["steps"]["freeze"] = freeze
        print(f"pip check: {'ok' if result['steps']['pip_check']['ok'] else 'ошибка'}; закреплённых "
              f"{freeze['matched']} из {freeze['pinned']}, лишних {len(freeze['not_pinned'])}", flush=True)
        if tests != "none":
            pattern = "test_nir4_*.py" if tests == "nir4" else "test*.py"
            code, output, seconds = run_logged([python, "-m", "unittest", "discover", "-v", "-s", "tests", "-p", pattern],
                                               logs / "tests.log", environment({"CUDA_VISIBLE_DEVICES": "-1",
                                                                                RUNNING: "1"}))
            counts = unittest_counts(output)
            result["steps"]["tests"] = {"pattern": pattern, "gpu": "скрыт (CUDA_VISIBLE_DEVICES=-1)",
                                        **counts, "skipped_tests": skipped_tests(output), "exit_code": code,
                                        "wall_seconds": seconds,
                                        "tail": output[-TAIL:] if not counts["ok"] else None}
            print(f"тесты: ran {counts['ran']}, {'OK' if counts['ok'] else 'FAILED'} (пропущено {counts['skipped']}, "
                  f"{seconds} с)", flush=True)
        code, output, seconds, records = demo_run(python, temp / "demo", logs / "demo.log")
        problems = compare_demo(records, reference) if code == 0 else [f"прогон завершился с кодом {code}"]
        result["steps"]["demo"] = {"settings": DEMO.as_posix(), "reference": REFERENCE.as_posix(),
                                   "reference_made_utc": reference["made_utc"], "stages": list(records),
                                   "equal": not problems, "problems": problems,
                                   "code_changed": code_changed(records, reference), "seconds": seconds,
                                   "tail": output[-TAIL:] if problems else None}
        print(f"демонстрационный прогон: {'совпал с эталоном' if not problems else '; '.join(problems)} "
              f"({seconds} с)", flush=True)
        return finish(result, temp, keep, result_path)
    except BaseException:
        if not keep:
            shutil.rmtree(temp, ignore_errors=True)
        raise


def finish(result, temp, keep, result_path=RESULT):
    steps = result["steps"]
    result["ok"] = all(step.get("ok", step.get("equal", True)) for step in steps.values()) and \
        all(name in steps for name in ("venv", "install", "pip_check", "freeze", "demo"))
    pipeline.write_atomic(ROOT / result_path, pipeline.dump(result))
    if not keep:
        shutil.rmtree(temp, ignore_errors=True)
    print(f"итог: {'ok' if result['ok'] else 'есть ошибки'} -> {Path(result_path).as_posix()}")
    return 0 if result["ok"] else 1


def git_commit():
    try:
        done = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest="command", required=True)
    run = commands.add_parser("check", help="чистая установка во временном каталоге и сверка")
    run.add_argument("--workdir", help="где создать временный каталог (по умолчанию — системный)")
    run.add_argument("--keep", action="store_true", help="не удалять окружение и журналы")
    run.add_argument("--tests", choices=("all", "nir4", "none"), default="all", help="какие тесты запускать")
    run.add_argument("--result", default=RESULT.as_posix(),
                     help="файл результата относительно проекта (по умолчанию — outputs/nir4/clean_install.json)")
    commands.add_parser("reference", help="эталон демонстрационного прогона в рабочем окружении")
    args = cli.parse_args(argv)
    if args.command == "reference":
        return make_reference()
    return check(args.workdir, args.keep, args.tests, Path(args.result))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
