"""The stages of a run with "task": "ner" (PLAN_NER.md, Задача 14; research/NER.md §13).

NER in the complex has single-step tests only: the code of the experiment (nir_ner/) runs inside the stages of the
pipeline (nir4/pipeline.py dispatches to STAGES here for task ner; the stages of QA do not change).
generate — the windows of the NER corpus of the registry (file checked against its pin) in the sample (the hash of the
  context against `sample.fraction`, then the first `sample.limit` windows) -> input.jsonl; the single-step tests of
  every window by nir_ner/suites.py::window_tests (the moves of nir3/moves.py, the configuration S2; both checkers
  scripts/check_qa_export.py and scripts/check_word_integrity.py W1–W5 on every move — a failure of a move ALLOW or
  DEFER stops the stage, as the checkers stop the stage generate of QA; the transfer invariant of the mentions). The
  windows are done one at a time, each appended to windows.partial.jsonl (the checkpoint: a continuation skips them);
  at the end suite.jsonl (the tests in the order of the windows) and suite.json (counts by layer, as nir_ner/suites.py).
test — the NER model on the windows and the tests through nir_ner/runner.py (its prediction cache under
  `prediction_cache`, default outputs/nir4/cache/ner/<model>/<identity>; chunks = checkpoints, a stopped run continues)
  and the oracle of research/NER.md §4 -> records.jsonl (ids, types, positions, events; no text) and metrics.json: the
  counts of nir_ner/oracle.py::tally by layer, type and transition and the shares of violated tests and mentions with
  bootstrap intervals over the documents (nir_ner/reading.py::h3, `bootstrap` of the settings). A transformer on the GPU
  is loaded after the check of the card (the free memory of --min-free-vram); Natasha and the stub run on the CPU.
search, minimize, packet — skipped: no chains and no review of NER in the complex (PLAN_NER.md §0).
read — descriptive, no verdict: the paired form of research/ner_protocol.md §3.1 (pairs «for» and «against», the exact
  sign test as a number) and the former form Δ for PER on the layers ALLOW ∪ DEFER, ALLOW, B -> read/reading.json.
report — report.json and report.md of the run (the section NER: layers, types, transitions, intervals); the corpus
  demo_ner is marked as a demonstration, not a measurement, the stub_ner as an artificial rule.
"""
from __future__ import annotations

from collections import Counter
import json

from nir4 import pipeline, registry
from nir_ner import definitions as d

COMMON = ("nir4/__init__.py", "nir4/pipeline.py", "nir4/registry.py", "nir4/settings.py", "nir4/ner_stages.py",
          "nir_ner/__init__.py", "nir_ner/definitions.py", "nir2/ner.py", "scripts/audit_sberquad.py")
GENERATE_CODE = (*COMMON, "nir_ner/suites.py", "nir_ner/data.py", "nir2/suite.py", "nir3/moves.py", "nir3/parse_cache.py",
                 "nir1/*.py", "nir1/ext/*.py", "scripts/check_qa_export.py", "scripts/check_word_integrity.py")
TEST_CODE = (*COMMON, "nir_ner/runner.py", "nir_ner/oracle.py", "nir_ner/models.py", "nir_ner/suites.py",
             "nir_ner/reading.py", "nir2/runner.py", "nir2/metrics.py", "nir2/models.py", "nir3/adapter.py",
             "scripts/main_experiment.py")
READ_CODE = (*COMMON, "nir_ner/reading.py", "nir_ner/runner.py", "nir2/metrics.py", "scripts/main_experiment.py")
REPORT_CODE = (*COMMON, "nir1/generator.py", "nir3/moves.py", "nir3/search.py")  # settings.deviations: DEFAULTS
SKIP_REASON = "NER в комплексе — только одношаговые тесты: цепочек и разбора NER нет (PLAN_NER.md §0)"
DEMO_NOTE = "демонстрация, а не измерение: окна выбраны там, где Natasha теряет перенесённое в начало предложения имя"
STUB_NOTE = "подставная модель stub_ner — искусственное правило без весов, не измерение"
STAGE_NAMES = ("generate", "test", "search", "minimize", "packet", "read")


def sample_windows(s):
    """[(index in the corpus, window)] of the sample, in file order (the rule of nir4/pipeline.py::sample_items)."""
    rows = registry.ner_rows(s["corpus"])
    chosen = [(i, r) for i, r in enumerate(rows) if pipeline.in_sample(r["context"], s["sample"])]
    if s["sample"]["limit"] is not None:
        chosen = chosen[:s["sample"]["limit"]]
    if not chosen:
        raise pipeline.PipelineError("в выборке нет ни одного окна: увеличьте sample.fraction")
    return chosen


def read_lines(path):
    """The records of a JSONL file; a last line cut by a stop is dropped."""
    result = []
    for line in path.read_text(encoding="utf8").splitlines() if path.exists() else []:
        try:
            result.append(json.loads(line))
        except ValueError:
            break
    return result


def suite_summary(windows, tests, counts):
    """The counts of the tests by layer, as nir_ner/suites.py::build."""
    by_layer = {}
    for layer in ("ALLOW", "DEFER", "B"):
        members = [t for t in tests if layer in t["layers"]]
        by_layer[layer] = {"tests": len(members), "windows": len({t["window"] for t in members}),
                           "documents": len({t["document"] for t in members}),
                           "by_family": dict(sorted(Counter(t["primary"]["family"] for t in members).items())),
                           "invariant": dict(sorted(Counter(t["invariant"] for t in members).items()))}
    return {"windows": len(windows), "counts": dict(sorted(counts.items())), "layers": by_layer}


@pipeline.flushed
def generate(run, max_windows=None):
    from nir3 import moves
    from nir_ner import data, suites
    s = run.settings
    stage = run.stage("generate")
    entry = registry.NER_CORPORA[s["corpus"]]
    registry.ner_rows(s["corpus"])  # the file against its pin
    if stage.begin({entry["file"]: entry["sha256"]}, pipeline.code_hashes(GENERATE_CODE)):
        return stage.manifest
    chosen = sample_windows(s)
    input_path = stage.dir / "input.jsonl"
    if not input_path.exists():
        pipeline.write_atomic(input_path, "".join(json.dumps(w, ensure_ascii=False) + "\n" for _, w in chosen))
    windows = read_lines(input_path)
    partial = stage.dir / "windows.partial.jsonl"
    done = read_lines(partial)
    with partial.open("w", encoding="utf8", newline="\n") as stream:  # rewritten without a cut last line
        stream.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in done)
    parse = moves.parser(disk=True)
    new = 0
    with partial.open("a", encoding="utf8", newline="\n") as stream:
        for position in range(len(done), len(windows)):
            if max_windows is not None and new >= max_windows:  # a soft stop (tests of the continuation)
                raise pipeline.PipelineError("этап generate остановлен до конца окон; повторите запуск, он продолжит "
                                             "с контрольной точки")
            window = windows[position]
            try:
                tests, counts = suites.window_tests(window, parse)
            except (suites.CheckerFailure, suites.TransferFailure) as error:
                raise pipeline.PipelineError(f"этап generate: {error}") from None
            for item in tests:
                if data.parser_split(parse.parse(item["context"])) != [tuple(x) for x in item["sentences"]]:
                    counts["tests_parser_split_differs"] += 1
                    item["parser_split_differs"] = True
            stream.write(json.dumps({"window": window["id"], "tests": tests, "counts": dict(counts)},
                                    ensure_ascii=False) + "\n")
            stream.flush()
            new += 1
            stage.progress(position + 1, len(windows), {"windows_done": position + 1})
    done = read_lines(partial)
    tests = [t for r in done for t in r["tests"]]
    counts = Counter()
    for r in done:
        counts.update(r["counts"])
    pipeline.write_atomic(stage.dir / "suite.jsonl", suites.jsonl(tests))
    summary = suite_summary(windows, tests, counts)
    pipeline.write_atomic(stage.dir / "suite.json", pipeline.dump(summary))
    stage.progress(len(windows), len(windows), {"windows_done": len(windows)})
    return stage.finish([input_path, stage.dir / "suite.jsonl", stage.dir / "suite.json"],
                        {"windows": len(windows), "tests": len(tests),
                         "layers": {k: v["tests"] for k, v in summary["layers"].items()},
                         "checker_failures": 0, "moves_reject_checker_failed": counts["moves_REJECT_checker_failed"]})


def model_inputs(s):
    """The record of the NER model (its version and the SHA-256 of its weights), none for the stub."""
    if s["model"] == registry.NER_STUB:
        return {}
    from nir_ner import models
    path = models.record_path(s["model"])
    return {path.relative_to(registry.ROOT).as_posix(): pipeline.digest(path.read_bytes())}


def bootstrap(s, windows):
    from nir_ner import reading
    return reading.Bootstrap(sorted({w["document"] for w in windows}), s["bootstrap"]["seed"],
                             s["bootstrap"]["resamples"])


@pipeline.flushed
def test(run):
    from nir_ner import oracle, reading, runner, suites
    s = run.settings
    generated = run.stage("generate")
    if not generated.complete:
        raise pipeline.PipelineError("этап test требует завершённого этапа generate")
    stage = run.stage("test")
    inputs = {**generated.manifest["outputs"], **model_inputs(s)}
    if stage.begin(inputs, pipeline.code_hashes(TEST_CODE)):
        return stage.manifest
    windows = read_lines(generated.dir / "input.jsonl")
    tests = suites.load(generated.dir / "suite.jsonl")
    loaded = []

    def model_of():
        if not loaded:
            if s["device"] == "cuda":
                state = pipeline.gpu_state()
                if state is None:
                    raise pipeline.PipelineError('nvidia-smi недоступен: GPU не найден; для CPU укажите "device": "cpu"')
                if state["memory_free_mib"] < run.min_free_vram_mib:
                    raise pipeline.PipelineError(f"карта занята: свободно {state['memory_free_mib']} МиБ видеопамяти, "
                                                 f"нужно не меньше {run.min_free_vram_mib}; освободите карту и "
                                                 "повторите запуск")
                stage.manifest["gpu_before"] = state
                stage.write()
            loaded.append(registry.ner_model(s["model"], s["device"]))
        return loaded[0]
    total = len(windows) + len(tests)
    stage.progress(0, total, {"part": "predictions"})
    records, stats = runner.run(s["model"], registry.ner_identity(s["model"]), windows, tests, model_of,
                                cache_dir=run.cache)
    pipeline.write_atomic(stage.dir / "records.jsonl", runner.jsonl(records))
    boot = bootstrap(s, windows)
    document = {"schema": "nir4_ner_metrics", "model": s["model"], "corpus": s["corpus"],
                "definitions": "research/NER.md §4", "bootstrap": {"unit": "document", **s["bootstrap"],
                                                                   "interval": "percentile 95%",
                                                                   "low_data_below": d.LOW_DATA},
                "tally": oracle.tally(records), "rates": {mode: reading.h3(records, boot, mode) for mode in d.MATCHES}}
    pipeline.write_atomic(stage.dir / "metrics.json", pipeline.dump(document))
    stage.progress(total, total, {"part": "metrics"})
    layers = document["tally"]
    counts = {"windows": len(windows), "tests": len(tests), "model_calls": stats["calls"], "cache_hits": stats["hits"],
              "layers": {k: v["tests"] for k, v in layers.items()},
              "violated_tests": {k: v["soft"]["tests_violated"] for k, v in layers.items()}}
    return stage.finish([stage.dir / "records.jsonl", stage.dir / "metrics.json"], counts,
                        {"device": s["device"], "model": s["model"],
                         "windows_longer_than_the_model": getattr(loaded[0], "long_texts", 0) if loaded else None})


def skipped(name):
    def stage_function(run):
        return run.stage(name).skip(SKIP_REASON)
    stage_function.__name__ = f"{name}_skipped"
    return stage_function


def read(run):
    from nir_ner import reading, runner
    s = run.settings
    stage = run.stage("read")
    tested = run.stage("test")
    if not tested.complete:
        raise pipeline.PipelineError("этап read требует завершённого этапа test")
    inputs = dict(tested.manifest["outputs"])
    if stage.begin(inputs, pipeline.code_hashes(READ_CODE), derived=True):
        return stage.manifest
    records = runner.load_records(tested.dir / "records.jsonl")
    windows = read_lines(run.stage("generate").dir / "input.jsonl")
    boot = bootstrap(s, windows)
    paired = {}
    for layer in reading.LAYERS:
        for mode in d.MATCHES:
            entry = reading.paired(records, layer, mode)
            entry.pop("reading")  # descriptive in the complex: no verdict
            paired[f"{layer}/{mode}"] = entry
    document = {"schema": "nir4_ner_reading", "model": s["model"], "corpus": s["corpus"], "verdicts": None,
                "definitions": "research/NER.md §4; the forms of research/ner_protocol.md §3.1, §3.3 (descriptive)",
                "paired_per": paired,
                "former_form": {layer: reading.former_form(records, boot, layer) for layer in reading.LAYERS},
                "reverse_initial_to_internal": reading.reverse_share(records)}
    pipeline.write_atomic(stage.dir / "reading.json", pipeline.dump(document))
    main = paired[f"{reading.MAIN_LAYER}/soft"]
    return stage.finish([stage.dir / "reading.json"], {"pairs_for": main["for"], "pairs_against": main["against"]})


def notes(s):
    found = []
    if s["corpus"] == "demo_ner":
        found.append(DEMO_NOTE)
    if s["model"] == registry.NER_STUB:
        found.append(STUB_NOTE)
    return found


def report_document(run):
    s = run.settings
    from nir4 import settings as settings_module
    metrics = json.loads((run.stage("test").dir / "metrics.json").read_text(encoding="utf8"))
    reading_ = json.loads((run.stage("read").dir / "reading.json").read_text(encoding="utf8"))
    stages = {name: {"status": run.stage(name).manifest["status"], "counts": run.stage(name).manifest["counts"]}
              for name in STAGE_NAMES}
    rates = metrics["rates"]
    return {"schema": "nir4_ner_report", "task": registry.NER_TASK, "run": s["name"], "model": s["model"],
            "corpus": s["corpus"], "settings_sha256": run.sha256, "deviations": settings_module.deviations(s),
            "notes": notes(s), "verdicts": None, "stages": stages,
            "layers": {layer: {"tests": layer_tests(metrics["tally"], layer),
                               **{mode: {"violated_tests": rates[mode][layer]["tests"],
                                         "violated_mentions": rates[mode][layer]["mentions"],
                                         "by_type": rates[mode][layer]["mentions_by_type"]} for mode in d.MATCHES}}
                       for layer in rates["soft"]},
            "transitions": {layer: metrics["tally"][layer]["entities"] for layer in metrics["tally"]},
            "paired_per": {k: {f: v[f] for f in ("for", "against", "discordant", "p")}
                           for k, v in reading_["paired_per"].items()},
            "former_form": reading_["former_form"]}


def layer_tests(tally, layer):
    if layer == "ALLOW+DEFER":
        return tally["ALLOW"]["tests"] + tally["DEFER"]["tests"]
    return tally[layer]["tests"]


def share(entry):
    if not entry or entry.get("of") in (None, 0):
        return "—"
    low = " (мало данных)" if entry.get("low_data") else ""
    interval = f" [{entry['ci95'][0]:.3f}; {entry['ci95'][1]:.3f}]" if entry.get("ci95") else ""
    return f"{entry['count']} / {entry['of']} = {entry['value']:.3f}{interval}{low}"


def render(document):
    """report.md of an NER run (Russian, descriptive)."""
    lines = [f"# Отчёт прогона {document['run']} — NER", "",
             f"Модель `{document['model']}`, корпус `{document['corpus']}`; только одношаговые тесты, без вердиктов "
             "(определения — research/NER.md §4).", ""]
    for note in document["notes"]:
        lines += [f"**Важно:** {note}.", ""]
    lines += ["## Слои", "", "| Слой | Тестов | Нарушенных тестов (мягкое) | Нарушений упоминаний (мягкое) | "
              "Нарушенных тестов (строгое) |", "|---|---:|---|---|---|"]
    for layer, entry in document["layers"].items():
        lines.append(f"| {layer} | {entry['tests'] if entry['tests'] is not None else '—'} | "
                     f"{share(entry['soft']['violated_tests'])} | {share(entry['soft']['violated_mentions'])} | "
                     f"{share(entry['strict']['violated_tests'])} |")
    lines += ["", "## Типы сущностей (мягкое совпадение, доля нарушенных упоминаний)", "",
              "| Слой | PER | ORG | LOC |", "|---|---|---|---|"]
    for layer, entry in document["layers"].items():
        by_type = entry["soft"]["by_type"]
        lines.append(f"| {layer} | " + " | ".join(share(by_type.get(t)) for t in d.TYPES) + " |")
    lines += ["", "## Переходы позиций (мягкое совпадение: найдено на окне / нарушено / обратных)", "",
              "| Слой | Тип | Переход | Упоминаний | Найдено | Нарушено | Обратных |", "|---|---|---|---:|---:|---:|---:|"]
    for layer, types in document["transitions"].items():
        for kind, transitions in types.items():
            for transition, cell in transitions.items():
                soft = cell["soft"]
                lines.append(f"| {layer} | {kind} | {transition} | {cell['mentions']} | {soft['found_source']} | "
                             f"{soft['violations']} | {soft['reverse']} |")
    lines += ["", "## Персона в начале предложения (описательно)", "",
              "| Слой и совпадение | «за» | «против» | p (знаковый тест) |", "|---|---:|---:|---|"]
    for key, entry in document["paired_per"].items():
        lines.append(f"| {key} | {entry['for']} | {entry['against']} | {entry['p']} |")
    lines += ["", "«За» — имя найдено внутри предложения и пропущено в начале; «против» — наоборот "
              "(research/ner_protocol.md §3.1). Вердиктов в комплексе нет.", ""]
    return "\n".join(lines)


def render_file(run):
    """report.md rendered again from report.json (the rendering is deterministic)."""
    return render(json.loads((run.dir / "report.json").read_text(encoding="utf8")))


def report(run):
    stage = run.stage("report")
    inputs = {}
    for name in STAGE_NAMES:
        manifest = run.stage(name).manifest
        if not manifest or manifest["status"] not in ("complete", "skipped"):
            raise pipeline.PipelineError(f"этап report требует завершённого этапа {name}")
        inputs.update(manifest["outputs"])
    if stage.begin(inputs, pipeline.code_hashes(REPORT_CODE), derived=True):
        return stage.manifest
    text = pipeline.dump(report_document(run))
    pipeline.write_atomic(run.dir / "report.json", text)
    pipeline.write_atomic(run.dir / "report.md", render(json.loads(text)))
    return stage.finish([run.dir / "report.json", run.dir / "report.md"],
                        {"notes": len(json.loads(text)["notes"])})


STAGES = {"generate": generate, "test": test, "search": skipped("search"), "minimize": skipped("minimize"),
          "packet": skipped("packet"), "read": read, "report": report}
