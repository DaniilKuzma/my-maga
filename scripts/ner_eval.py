"""NER — the second task (PLAN_NER.md; definitions, course and results research/NER.md).

Subcommands by the tasks of the plan; a subcommand not done yet stops with the task that brings it.
data        — Задача 2: windows of up to 4 sentences of FactRuEval-2016 (.cache/ner/factRuEval-2016 at the commit of the
              pilot): dev (devset), eval (testset without the 300 sentences of the pilot) -> outputs/ner/data/.
models      — Задача 3: candidates by the rule of research/NER.md §3, the chosen models with pinned versions and SHA-256
              of their files in .cache/ner_models/, their records -> outputs/ner/models/; the check on dev.
suites      — задачи 4 и 6: single-step tests of a window (moves of nir3/moves.py, the configuration S2), both checkers,
              the layers ALLOW, DEFER, B.
runs        — задачи 4 и 6: the models on the sources and the tests, the prediction cache outputs/ner/cache/.
analysis    — Задача 7: Н1 and Н3 by research/ner_protocol.md.
packet      — Задача 8: the review packet with hidden fields.
review      — Задача 8: the labels of the assistant (independent: false) -> Н2.
chains      — задачи 9 и 11: R1, profile P-base, strategies S0–S2 through the search of NIR-3.
minimize    — задачи 9 и 11: minimization of the violating chains (nir3/minimize.py).
conclusions — Задача 12: the verdicts of research/ner_protocol.md -> research/NER.md §12.
demo        — Задача 13: the demonstration corpus of NER in the complex -> nir4/data/demo_ner.jsonl.
complex     — Задача 14: the stages of the complex against the experiment on ner_dev from the cache.
reference   — Задача 15: the reference of the demonstration of NER (the real Natasha on demo_ner, every stage, by
              scripts/nir4.py run in a temporary root) -> nir4/data/demo_ner_reference.json.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.audit_sberquad import digest, write_atomic

OUTPUT = ROOT / "outputs/ner"
DATA = OUTPUT / "data"
PILOT_INPUT = ROOT / "outputs/nir2/ner/input.jsonl"

# subcommand -> (the task of PLAN_NER.md that brings it, its help)
COMMANDS = {
    "data": ("Задача 2", "windows dev and eval of FactRuEval-2016 -> outputs/ner/data/"),
    "models": ("Задача 3", "candidates, chosen models, their records and the check on dev -> outputs/ner/models/"),
    "suites": ("задачи 4 и 6", "single-step tests of the windows, both checkers, layers ALLOW / DEFER / B"),
    "runs": ("задачи 4 и 6", "the models on the sources and the tests (prediction cache outputs/ner/cache/)"),
    "analysis": ("Задача 7", "Н1 and Н3 by the protocol research/ner_protocol.md"),
    "packet": ("Задача 8", "the review packet with hidden fields"),
    "review": ("Задача 8", "the labels of the assistant -> Н2"),
    "chains": ("задачи 9 и 11", "chains: R1, P-base, strategies S0–S2"),
    "minimize": ("задачи 9 и 11", "minimization of the violating chains"),
    "conclusions": ("Задача 12", "the verdicts of the protocol"),
    "demo": ("Задача 13", "the demonstration corpus of NER in the complex -> nir4/data/demo_ner.jsonl"),
    "complex": ("Задача 14", "the complex against the experiment on ner_dev from the cache -> "
                             "outputs/ner/complex_equivalence.json"),
    "reference": ("Задача 15", "the reference of the demonstration of NER in the complex -> "
                               "nir4/data/demo_ner_reference.json"),
}
DEMO_SETTINGS = Path("nir4/data/demo_ner_settings.json")
DEMO_REFERENCE = Path("nir4/data/demo_ner_reference.json")
DEMO_TAIL = 4000  # characters of the log shown when the demonstration fails
EQUIVALENCE_SETTINGS = {"schema": "nir4_settings", "name": "ner_dev_equivalence", "task": "ner", "model": "natasha",
                        "corpus": "ner_dev", "device": "cpu", "prediction_cache": "outputs/ner/cache"}


def build_data(parse=None):
    """Задача 2: windows dev and eval -> outputs/ner/data/ (dev.jsonl, eval.jsonl, manifest.json). `parse` — the
    parser of the generator (nir3/moves.py::parser) for the comparison of the sentence splits."""
    from nir_ner import data
    from scripts import nir2_ner
    commit = nir2_ner.corpus_commit()
    pilot = data.pilot_ids(PILOT_INPUT)
    if parse is None:
        from nir3 import moves
        parse = moves.parser()
    parts, counts, docs_of = {}, {}, {}
    for name, folder in data.PARTS.items():
        docs, incomplete = data.documents(nir2_ner.CORPUS, folder)
        base = frozenset(pilot) if name == "eval" else frozenset()
        first, raw = data.windows(docs, base)
        if raw["mentions_across_sentences"] or any(d["token_mismatches"] for d in docs):
            raise SystemExit(f"{name}: tokens or mentions disagree with the text")
        differ = [r["id"] for r in first if data.disagreeing(r, parse.parse(r["context"]))]
        rows, raw, split, history = data.agreeing_windows(docs, base, parse)
        parts[name], docs_of[name] = rows, docs
        counts[name] = data.counts_of(rows, docs, incomplete, raw)
        counts[name]["sentences_excluded_pilot"] = sum(data.sentence_id(d["name"], i) in base
                                                       for d in docs for i in range(len(d["sentences"])))
        counts[name]["sentences_excluded_split"] = len(split)
        variants = {"none": data.counts_of(first, docs, [], raw),
                    "exclude_windows": data.counts_of(data.without(first, differ), docs, [], raw),
                    "exclude_sentences": counts[name]}
        counts[name]["parser_split"] = {
            "rule": "a sentence of FactRuEval that is not a sentence of the parse of its window is excluded and ends "
                    "the window; the windows are cut and checked again until none disagrees (decision 15.10.2026)",
            "windows_differ_before": len(differ), "share_before": round(len(differ) / len(first), 4),
            "window_ids_before": differ, "passes": history, "sentences_excluded": split,
            "variants": {v: {k: c[k] for k in data.EXCLUSION_FIELDS} for v, c in variants.items()}}
    pilot_documents = {i.split("#")[0] for i in pilot}
    counts["eval"]["windows_from_pilot_documents"] = sum(r["document"] in pilot_documents for r in parts["eval"])
    counts["eval"]["documents_with_pilot_sentences"] = len(pilot_documents & {d["name"] for d in docs_of["eval"]})
    DATA.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in parts.items():
        path = DATA / f"{name}.jsonl"
        write_atomic(path, data.jsonl(rows))
        files[name] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path.read_bytes()), "rows": len(rows)}
    manifest = {
        "schema": "ner_data", "corpus": "FactRuEval-2016", "repository": nir2_ner.REPOSITORY, "commit": commit,
        "license": nir2_ner.LICENSE, "definitions": "research/NER.md §2, §4", "code_sha256": {
            p: digest((ROOT / p).read_bytes()) for p in ("nir_ner/data.py", "nir_ner/definitions.py", "nir2/ner.py")},
        "rule": {"window": "up to 4 consecutive sentences of one paragraph of one document; no overlap; cut in the "
                           "order of the sentences; a paragraph break and an excluded sentence end a window; kept with "
                           "at least one gold mention PER / ORG / LOC; a sentence of FactRuEval that the parser of the generator "
                           "does not split the same way is excluded and ends the window (clarifications of 15.10.2026)",
                 "parts": {"dev": "devset", "eval": "testset without the sentences of the pilot"},
                 "pilot": {"input": PILOT_INPUT.relative_to(ROOT).as_posix(), "sha256": digest(PILOT_INPUT.read_bytes()),
                           "sentences": len(pilot), "by_part": dict(sorted(Counter(i.split("/")[0] for i in pilot).items())),
                           "excluded_from": "eval"}},
        "files": files, "counts": counts,
        "overlap_dev_eval": data.overlap(docs_of["dev"], docs_of["eval"], parts["dev"], parts["eval"]),
        "corpus_files_sha256": {d["name"]: d["files_sha256"] for name in parts for d in docs_of[name]}}
    write_atomic(DATA / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    return manifest


def gpu_state():
    """Name, total and used memory of the GPU by nvidia-smi (None without it): the occupancy is recorded (rule 6)."""
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not out:
        return None
    name, total, used = [x.strip() for x in out.splitlines()[0].split(",")]
    return {"name": name, "memory_total_mib": int(total), "memory_used_mib": int(used)}


def write_records():
    """outputs/ner/models/<name>.json for the chosen models (Задача 3): source, version, license, training data by the
    card, type map, labels of the model, device, settings of the adapter, SHA-256 of the files."""
    from importlib.metadata import version
    from nir_ner import models
    candidates = {c["id"]: c for c in json.loads((models.RECORDS / "candidates.json").read_text(encoding="utf8"))[
        "candidates"]}
    for name, spec in models.MODELS.items():
        document = {"schema": "ner_model", "name": name, **{k: v for k, v in spec.items() if k != "files"},
                    "files_sha256": models.files_sha256(name)}
        if spec["kind"] == "transformer":
            config = json.loads((models.model_dir(name) / "config.json").read_text(encoding="utf8"))
            document.update(settings=models.SETTINGS, labels=sorted(set(config["id2label"].values())),
                            architecture=config["architectures"],
                            max_position_embeddings=config["max_position_embeddings"],
                            search={k: candidates[spec["hf_id"]][k] for k in ("rank", "downloads", "sha")})
        else:
            document["versions"] = {p: version(p) for p in ("natasha", "slovnet", "navec")}
        write_atomic(models.record_path(name), json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return list(models.MODELS)


def quality(rows, predicted, mode):
    """Precision, recall and F1 of the predictions against the gold of the windows by type and overall (§4.3)."""
    from nir_ner import definitions
    cells = {kind: Counter() for kind in (*definitions.TYPES, "all")}
    for row in rows:
        gold, preds = definitions.gold(row["entities"]), predicted[row["id"]]
        for kind in (*definitions.TYPES, "all"):
            g = [m for m in gold if kind in ("all", m[0])]
            p = [x for x in preds if kind in ("all", x[0])]
            cells[kind]["gold"] += len(g)
            cells[kind]["predicted"] += len(p)
            cells[kind]["gold_found"] += sum(definitions.found(g, p, mode))
            cells[kind]["predicted_matched"] += sum(definitions.found(p, g, mode))
    result = {}
    for kind, c in cells.items():
        precision = c["predicted_matched"] / c["predicted"] if c["predicted"] else None
        recall = c["gold_found"] / c["gold"] if c["gold"] else None
        f1 = None if precision is None or recall is None else             (2 * precision * recall / (precision + recall) if precision + recall else 0.0)
        result[kind] = {**dict(c), **{k: None if v is None else round(v, 4)
                                      for k, v in (("precision", precision), ("recall", recall), ("f1", f1))}}
    return result


def recall_by_position(rows, predicted, mode):
    """Recall of the gold mentions by type and position on the sources (descriptive, the observation of the pilot)."""
    from nir_ner import definitions
    cells = {}
    for row in rows:
        gold = definitions.gold(row["entities"])
        for (kind, start, end), hit in zip(gold, definitions.found(gold, predicted[row["id"]], mode)):
            where = definitions.position(row["context"], row["sentences"], start, end)
            cell = cells.setdefault(kind, {}).setdefault(where, [0, 0])
            cell[0], cell[1] = cell[0] + hit, cell[1] + 1
    return {kind: {pos: {"found": f, "of": n, "recall": round(f / n, 4)} for pos, (f, n) in sorted(c.items())}
            for kind, c in sorted(cells.items())}


def peak():
    """Peak memory allocated by torch on the GPU since the last reset, MiB (None without CUDA); reset after reading."""
    import torch
    if not torch.cuda.is_available():
        return None
    value = round(torch.cuda.max_memory_allocated() / 2 ** 20)
    torch.cuda.reset_peak_memory_stats()
    return value


def release():
    """Free the memory of a deleted model on the GPU."""
    import gc
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


REPEAT = 100  # windows of dev for the repeatability check (the first ones in the order of dev.jsonl)


def check_dev(names=None, device=None):
    """Задача 3, item 5: the models on the sources of dev (no generator) -> outputs/ner/models/dev_check.json. The
    repeatability check loads the model again and compares the canonical predictions of the first REPEAT windows."""
    import time
    from nir_ner import definitions, models
    from scripts.audit_sberquad import canonical
    rows = [json.loads(line) for line in (DATA / "dev.jsonl").read_text(encoding="utf8").splitlines()]
    result = {"schema": "ner_dev_check", "definitions": "research/NER.md §4", "input": {
        "path": "outputs/ner/data/dev.jsonl", "sha256": digest((DATA / "dev.jsonl").read_bytes()), "windows": len(rows)},
        "code_sha256": {p: digest((ROOT / p).read_bytes()) for p in ("nir_ner/models.py", "nir_ner/definitions.py")},
        "repeat_windows": REPEAT, "models": {}}
    for name in names or list(models.MODELS):
        state = gpu_state() if models.MODELS[name]["kind"] == "transformer" else None
        release()
        peak()  # the peak of this model only
        began = time.time()
        model = models.load(name, device)
        predicted = {r["id"]: model.predict(r["context"]) for r in rows}
        seconds = time.time() - began
        long_texts = model.long_texts
        del model  # one copy of the model on the GPU at a time
        release()
        again = models.load(name, device)
        first = canonical([[r["id"], predicted[r["id"]]] for r in rows[:REPEAT]])
        second = canonical([[r["id"], again.predict(r["context"])] for r in rows[:REPEAT]])
        result["models"][name] = {
            "device": device or models.MODELS[name]["device"], "gpu_before_loading": state,
            "gpu_peak_allocated_mib": peak(), "seconds": round(seconds, 1),
            "predictions": sum(len(p) for p in predicted.values()),
            "predictions_sha256": digest(canonical([[r["id"], predicted[r["id"]]] for r in rows])),
            "windows_longer_than_the_model": long_texts,
            "repeat": {"first_sha256": digest(first), "second_sha256": digest(second), "equal": first == second},
            "quality": {mode: quality(rows, predicted, mode) for mode in definitions.MATCHES},
            "recall_by_position": {mode: recall_by_position(rows, predicted, mode) for mode in definitions.MATCHES}}
        del again
        release()
        print(name, result["models"][name]["quality"]["soft"]["all"], result["models"][name]["repeat"]["equal"],
              flush=True)
    path = models.RECORDS / "dev_check.json"
    if path.exists() and names:
        result["models"] = {**json.loads(path.read_text(encoding="utf8"))["models"], **result["models"]}
    write_atomic(path, json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    return result


PROTOCOL = "research/ner_protocol.md"


def require_protocol(part):
    """The evaluation part is counted only after the protocol is committed (PLAN_NER.md, rule 3)."""
    if part != "eval":
        return
    import subprocess
    tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", PROTOCOL], capture_output=True)
    changed = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", PROTOCOL], capture_output=True,
                             text=True).stdout.strip()
    if tracked.returncode or changed:
        raise SystemExit(f"eval: {PROTOCOL} must be committed before any run on the evaluation part (rule 3)")


def part_rows(part):
    return [json.loads(line) for line in (DATA / f"{part}.jsonl").read_text(encoding="utf8").splitlines()]


def build_suites(part, parse=None):
    """задачи 4 и 6: single-step tests of the windows of a part -> outputs/ner/<part>/suites/ (suite.jsonl outside git,
    suite.json with its SHA-256 and the counts)."""
    from nir_ner import suites
    require_protocol(part)
    if parse is None:
        from nir3 import moves
        parse = moves.parser()
    rows = part_rows(part)
    tests, summary = suites.build(rows, parse)
    directory = OUTPUT / part / "suites"
    directory.mkdir(parents=True, exist_ok=True)
    write_atomic(directory / "suite.jsonl", suites.jsonl(tests))
    document = {"schema": "ner_suite", "part": part, "definitions": "research/NER.md §4.5",
                "generator": "nir3/moves.py, configuration S2 (profile P-base), every sentence of a window",
                "input": {"path": f"outputs/ner/data/{part}.jsonl", "sha256": digest((DATA / f"{part}.jsonl").read_bytes())},
                "code_sha256": {p: digest((ROOT / p).read_bytes()) for p in (
                    "nir_ner/suites.py", "nir_ner/data.py", "nir3/moves.py", "scripts/check_qa_export.py",
                    "scripts/check_word_integrity.py")},
                "suite": {"path": f"outputs/ner/{part}/suites/suite.jsonl",
                          "sha256": digest((directory / "suite.jsonl").read_bytes()), "tests": len(tests)},
                **summary}
    write_atomic(directory / "suite.json", json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return document


def run_models(part, names=None, device=None, cache_dir=None):
    """задачи 4 и 6: the models on the windows and the tests of a part -> outputs/ner/<part>/runs/<model>/ (records.jsonl
    outside git, run.json), then outputs/ner/<part>/counts.json from every complete run."""
    from nir_ner import models, oracle, runner, suites
    require_protocol(part)
    windows = part_rows(part)
    suite_dir = OUTPUT / part / "suites"
    recorded = json.loads((suite_dir / "suite.json").read_text(encoding="utf8"))
    if digest((suite_dir / "suite.jsonl").read_bytes()) != recorded["suite"]["sha256"]:
        raise SystemExit(f"{part}: suite.jsonl differs from suite.json")
    tests = suites.load(suite_dir / "suite.jsonl")
    inputs = {"windows": {"path": f"outputs/ner/data/{part}.jsonl",
                          "sha256": digest((DATA / f"{part}.jsonl").read_bytes())},
              "suite": recorded["suite"]}
    for name in names or list(models.MODELS):
        loaded = []
        state = gpu_state() if models.MODELS[name]["kind"] == "transformer" else None

        def model_of(name=name):
            if not loaded:
                loaded.append(models.load(name, device))
            return loaded[0]
        records, stats = runner.run(name, models.identity(name), windows, tests, model_of,
                                    **({"cache_dir": cache_dir} if cache_dir else {}))
        directory = OUTPUT / part / "runs" / name
        directory.mkdir(parents=True, exist_ok=True)
        write_atomic(directory / "records.jsonl", runner.jsonl(records))
        document = runner.manifest(name, models.identity(name), part, inputs, directory / "records.jsonl", stats,
                                   device or models.MODELS[name]["device"], state)
        if loaded:
            document["windows_longer_than_the_model"] = loaded[0].long_texts
        previous = directory / "run.json"
        if not loaded and previous.exists():  # a repetition from the cache keeps the record of the run that asked
            former = json.loads(previous.read_text(encoding="utf8"))
            if former["records"]["sha256"] != document["records"]["sha256"] or former["inputs"] != inputs:
                raise SystemExit(f"{name}: the repetition from the cache differs from the recorded run")
            print(name, "repeated from the cache: the same records", flush=True)
            continue
        write_atomic(directory / "run.json", json.dumps(document, ensure_ascii=False, indent=1) + "\n")
        print(name, stats, flush=True)
        del loaded[:]
        release()
    return write_counts(part)


def write_counts(part):
    """outputs/ner/<part>/counts.json: oracle.tally of every complete run of the part (and, on dev, the forecast for
    eval)."""
    from nir_ner import oracle, runner
    counts = {"schema": "ner_counts", "part": part, "definitions": "research/NER.md §4", "models": {}}
    for run_json in sorted((OUTPUT / part / "runs").glob("*/run.json")):
        document = json.loads(run_json.read_text(encoding="utf8"))
        path = ROOT / document["records"]["path"]
        if document["status"] != "complete" or digest(path.read_bytes()) != document["records"]["sha256"]:
            raise SystemExit(f"{run_json}: incomplete or changed")
        counts["models"][document["model"]] = {"records_sha256": document["records"]["sha256"],
                                               "layers": oracle.tally(runner.load_records(path))}
    if part == "dev":
        counts["forecast_eval"] = forecast(counts)
    write_atomic(OUTPUT / part / "counts.json", json.dumps(counts, ensure_ascii=False, indent=1) + "\n")
    write_runs_summary(part, counts)
    return counts


def write_runs_summary(part, counts):
    """outputs/ner/<part>/runs.json (Задача 6, item 4): per model the tests by layer, the mentions found on the window
    and the violations (soft and strict), time, device, occupancy of the GPU, windows longer than the model."""
    suite = json.loads((OUTPUT / part / "suites/suite.json").read_text(encoding="utf8"))
    summary = {"schema": "ner_runs", "part": part, "suite": suite["suite"],
               "suite_layers": {layer: v["tests"] for layer, v in suite["layers"].items()}, "models": {}}
    for name, entry in counts["models"].items():
        run = json.loads((OUTPUT / part / "runs" / name / "run.json").read_text(encoding="utf8"))
        summary["models"][name] = {
            **{k: run.get(k) for k in ("device", "gpu_before_loading", "seconds", "calls", "hits", "texts",
                                       "windows_longer_than_the_model")},
            "records_sha256": run["records"]["sha256"],
            "layers": {layer: {"tests": v["tests"], **{mode: {k: v[mode][k] for k in (
                "tests_with_found_source", "tests_violated", "found_source", "violations", "reverse")}
                for mode in ("soft", "strict")}} for layer, v in entry["layers"].items()}}
    write_atomic(OUTPUT / part / "runs.json", json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    return summary


def forecast(counts):
    """The events of Н1 on eval forecast from dev: the counts of PER in ALLOW (soft match) scaled by the ratio of the
    windows of eval and dev; «low data» when the scaled group internal->initial has fewer than LOW_DATA mentions found
    on the window or both groups together fewer than 5 violations (the rule planned for the protocol)."""
    from nir_ner import definitions
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf8"))
    ratio = manifest["files"]["eval"]["rows"] / manifest["files"]["dev"]["rows"]
    result = {"scale": round(ratio, 4), "rule": forecast.__doc__.split("; ", 1)[1].replace("\n    ", " "), "models": {}}
    for name, entry in counts["models"].items():
        groups = entry["layers"]["ALLOW"]["entities"].get("PER", {})
        cell = {}
        for transition in ("internal->initial", "internal"):
            soft = groups.get(transition, {}).get("soft", {"found_source": 0, "violations": 0})
            cell[transition] = {"dev_found_source": soft["found_source"], "dev_violations": soft["violations"],
                                "eval_found_source": round(soft["found_source"] * ratio, 1),
                                "eval_violations": round(soft["violations"] * ratio, 1)}
        cell["low_data"] = (cell["internal->initial"]["eval_found_source"] < definitions.LOW_DATA or
                            cell["internal->initial"]["eval_violations"] + cell["internal"]["eval_violations"] < 5)
        result["models"][name] = cell
    return result


def part_records(part):
    """{model: records} of the complete runs of a part, their files checked against run.json."""
    from nir_ner import models, runner
    result = {}
    for name in models.MODELS:
        run = json.loads((OUTPUT / part / "runs" / name / "run.json").read_text(encoding="utf8"))
        path = ROOT / run["records"]["path"]
        if run["status"] != "complete" or digest(path.read_bytes()) != run["records"]["sha256"]:
            raise SystemExit(f"{part}/{name}: the run is incomplete or its records changed")
        result[name] = runner.load_records(path)
    return result


def source_predictions(name, rows):
    """{window id: predictions} of a model on the windows, from the prediction cache only (no model call)."""
    from nir_ner import models, runner
    cache = runner.Cache(name, models.identity(name))

    def missing():
        raise SystemExit(f"{name}: a window is not in the prediction cache (python scripts/ner_eval.py runs)")
    predicted = cache.predict([r["context"] for r in rows], missing)
    return {r["id"]: predicted[r["context"]] for r in rows}


def analysis(part="eval", write=True):
    """Задача 7: Н1 (verdict), the sensitivity checks and the descriptive parts of Н1, Н3 by research/ner_protocol.md
    -> outputs/ner/<part>/reading.json; from the records and the cache only."""
    from nir_ner import data, definitions, reading
    require_protocol(part)
    records = part_records(part)
    rows = part_rows(part)
    boot = reading.Bootstrap(sorted({r["document"] for r in rows}))
    pilot_documents = {i.split("#")[0] for i in data.pilot_ids(PILOT_INPUT)}
    document = {"schema": "ner_reading", "part": part, "protocol": PROTOCOL,
                "protocol_sha256": digest((ROOT / PROTOCOL).read_bytes()),
                "code_sha256": {p: digest((ROOT / p).read_bytes()) for p in ("nir_ner/reading.py", "nir_ner/oracle.py",
                                                                                "nir_ner/definitions.py")},
                "records_sha256": {n: digest("".join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(
                    ",", ":")) + "\n" for r in rs).encode("utf-8")) for n, rs in records.items()},
                "bootstrap": {"unit": "document", "documents": len(boot.corpus.contexts), "resamples": definitions.RESAMPLES,
                              "seed": definitions.SEED},
                "h1": {"main": {}, "verdict": None, "sensitivity": {}}, "h1_descriptive": {}, "h3": {}}
    for name, recs in records.items():
        document["h1"]["main"][name] = reading.paired(recs)
        free = [r for r in recs if r["document"] not in pilot_documents]
        document["h1"]["sensitivity"][name] = {
            **{f"{layer}/{mode}": reading.paired(recs, layer, mode)
               for layer in reading.LAYERS for mode in definitions.MATCHES if (layer, mode) != (reading.MAIN_LAYER, "soft")},
            "documents_without_pilot": {**reading.paired(free), "records": len(free),
                                        "documents": len({r["document"] for r in free})}}
        predicted = source_predictions(name, rows)
        document["h1_descriptive"][name] = {
            "former_form": {layer: reading.former_form(recs, boot, layer) for layer in reading.LAYERS},
            "paired_other_types": {k: reading.paired(recs, kind=k) for k in ("LOC", "ORG")},
            "reverse_initial_to_internal": reading.reverse_share(recs),
            "recall_by_position_on_sources": {mode: recall_by_position(rows, predicted, mode)
                                              for mode in definitions.MATCHES}}
        document["h3"][name] = {mode: reading.h3(recs, boot, mode) for mode in definitions.MATCHES}
    readings = {n: v["reading"] for n, v in document["h1"]["main"].items()}
    document["h1"]["readings"] = readings
    document["h1"]["verdict"] = reading.verdict(readings)
    document["h1"]["sensitivity_verdicts"] = {
        key: reading.verdict({n: document["h1"]["sensitivity"][n][key]["reading"] for n in records})
        for key in next(iter(document["h1"]["sensitivity"].values()))}
    if write:
        write_atomic(OUTPUT / part / "reading.json", reading_text(document))
    return document


def reading_text(document):
    return json.dumps(document, ensure_ascii=False, indent=1) + "\n"


def require_chain_protocol(part):
    """The chains of the evaluation part are searched only after the section «Цепочки» of the protocol is committed
    (PLAN_NER.md, rule 3; Задача 10)."""
    require_protocol(part)
    if part == "eval" and "Раздел дописывается в Задаче 10" in (ROOT / PROTOCOL).read_text(encoding="utf8"):
        raise SystemExit("eval: the section «Цепочки» of the protocol is not written yet (Задача 10)")


def run_chains(part, names=None, device=None):
    """задачи 9 и 11: R1, P-base, S0–S2 with the budgets of nir_ner/chains.py on the windows of a part, the
    minimization of every violation -> outputs/ner/<part>/chains/ (searches.jsonl, minimizations.jsonl and
    spaces.jsonl outside git; counts.json with their SHA-256)."""
    import time
    from nir3 import moves
    from nir_ner import chains, models, runner
    from nir_ner.chain_oracle import ChainOracle
    from scripts.audit_sberquad import canonical
    require_chain_protocol(part)
    names = names or list(models.MODELS)
    windows = part_rows(part)
    parse = moves.parser()
    gpu = gpu_state()
    caches = {n: runner.Cache(n, models.identity(n)) for n in names}
    loaded = {}

    def loader(name):
        def model_of():
            if name not in loaded:
                loaded[name] = models.load(name, device)
            return loaded[name]
        return model_of
    began = time.time()
    searches, minimizations, spaces = [], [], []
    try:
        for index, window in enumerate(windows):
            oracles = {n: ChainOracle(n, models.identity(n), window, loader(n), caches[n]) for n in names}
            s, m, c = chains.run_window(window, index, f"ner_{part}", parse, oracles)
            searches += s
            minimizations += m
            spaces.append(c)
    finally:
        for cache in caches.values():
            cache.flush()
    directory = OUTPUT / part / "chains"
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in (("searches", searches), ("minimizations", minimizations), ("spaces", spaces)):
        write_atomic(directory / f"{name}.jsonl", "".join(canonical(r) + "\n" for r in rows))
        files[name] = {"path": f"outputs/ner/{part}/chains/{name}.jsonl", "rows": len(rows),
                       "sha256": digest((directory / f"{name}.jsonl").read_bytes())}
    counts = {"schema": "ner_chains", "part": part, "definitions": "research/NER.md §10",
              "settings": {"mode": chains.MODE, "profile": chains.PROFILE, "strategies": list(chains.STRATEGIES),
                           "budgets": list(chains.BUDGETS), "depth": f"min({chains.DEPTH}, sentences of the window)",
                           "cap": chains.CAP, "seed": chains.SEED, "k_int": 4},
              "code_sha256": {p: digest((ROOT / p).read_bytes()) for p in (
                  "nir_ner/chains.py", "nir_ner/chain_oracle.py", "nir3/search.py", "nir3/chain.py", "nir3/minimize.py",
                  "nir3/oracle.py", "nir3/moves.py")},
              "files": files, "model_calls": {n: caches[n].calls for n in names}, "gpu_before": gpu,
              **chains.summarize(searches, minimizations, spaces)}
    previous = directory / "counts.json"
    if not any(counts["model_calls"].values()) and previous.exists():  # a repetition from the cache
        former = json.loads(previous.read_text(encoding="utf8"))
        if former["files"] != files:
            raise SystemExit("the repetition from the cache differs from the recorded search")
        print("repeated from the cache: the same records", flush=True)
        return former
    write_atomic(directory / "counts.json", json.dumps(counts, ensure_ascii=False, indent=1) + "\n")
    print("seconds", round(time.time() - began, 1), counts["model_calls"], flush=True)
    return counts


def chain_minimizations(part):
    """The summary of the minimization from the stored records of a part (Задача 9: the classes of the minimal
    chains); the records are checked against counts.json."""
    from nir_ner import chains
    directory = OUTPUT / part / "chains"
    counts = json.loads((directory / "counts.json").read_text(encoding="utf8"))
    for name, entry in counts["files"].items():
        if digest((directory / f"{name}.jsonl").read_bytes()) != entry["sha256"]:
            raise SystemExit(f"{name}.jsonl differs from counts.json")
    load = lambda n: [json.loads(line) for line in (directory / f"{n}.jsonl").read_text(encoding="utf8").splitlines()]
    return chains.summarize(load("searches"), load("minimizations"), load("spaces"))["minimizations"]


def chain_records(part):
    from nir_ner import chain_reading  # noqa: F401  (the reading of research/ner_protocol.md §7)
    directory = OUTPUT / part / "chains"
    counts = json.loads((directory / "counts.json").read_text(encoding="utf8"))
    for name, entry in counts["files"].items():
        if digest((directory / f"{name}.jsonl").read_bytes()) != entry["sha256"]:
            raise SystemExit(f"{name}.jsonl differs from counts.json")
    load = lambda n: [json.loads(line) for line in (directory / f"{n}.jsonl").read_text(encoding="utf8").splitlines()]
    return load("searches"), load("minimizations"), counts


def build_chain_packet(part="eval"):
    """Задача 11: the packet of every distinct minimal state of length >= 2 (protocol §7.4) -> chains/review/ (packet,
    key, packet.json); items by SHA-256(state id), model, strategy and class only in the key. Written once."""
    from nir3 import moves
    from nir_ner import chain_reading, chains
    from scripts.audit_sberquad import canonical
    require_chain_protocol(part)
    directory = OUTPUT / part / "chains" / "review"
    if (directory / "reviews.json").exists():
        raise SystemExit("the packet of the chains has labels already: it is not built again")
    searches, minimizations, _ = chain_records(part)
    long_states = chain_reading.nc2(minimizations)["distinct_long_minimal_states"]
    items, key = chains.long_chain_packet(part_rows(part), long_states, f"ner_{part}", moves.parser())
    directory.mkdir(parents=True, exist_ok=True)
    write_atomic(directory / "packet.jsonl", "".join(canonical(i) + "\n" for i in items))
    write_atomic(directory / "key.json", json.dumps(key, ensure_ascii=False, indent=1) + "\n")
    summary = {"schema": "ner_chain_review_packet", "protocol": f"{PROTOCOL} §7.4", "items": len(items),
               "hidden": ["model", "strategy", "budget", "class", "depth", "families"],
               "packet_sha256": digest((directory / "packet.jsonl").read_bytes()),
               "key_sha256": digest((directory / "key.json").read_bytes())}
    write_atomic(directory / "packet.json", json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    return summary


def read_chains(part="eval", write=True):
    """Задача 11: НЦ1 (verdict), the descriptive parts and НЦ2 with the labels of the minimal states of length >= 2
    -> chains/reading.json."""
    from nir_ner import chain_reading, models, review
    require_chain_protocol(part)
    searches, minimizations, counts = chain_records(part)
    document = {"schema": "ner_chain_reading", "part": part, "protocol": f"{PROTOCOL} §7",
                "code_sha256": {p: digest((ROOT / p).read_bytes()) for p in ("nir_ner/chain_reading.py",
                                                                                "nir_ner/reading.py")},
                "files": counts["files"], **chain_reading.read(searches, minimizations, list(models.MODELS))}
    directory = OUTPUT / part / "chains" / "review"
    if (directory / "packet.json").exists():
        packet = json.loads((directory / "packet.json").read_text(encoding="utf8"))
        items = [json.loads(line)["item"] for line in (directory / "packet.jsonl").read_text(encoding="utf8").splitlines()]
        reviews = json.loads((directory / "reviews.json").read_text(encoding="utf8"))
        labels = review.read_reviews(reviews, packet["packet_sha256"], items)
        key = json.loads((directory / "key.json").read_text(encoding="utf8"))
        document["nc2"]["labels"] = {item: {**key["items"][item], "label": labels[item],
                                            "note": reviews["reviews"][item]["note"]} for item in items}
        document["nc2"]["labels_count"] = dict(sorted(Counter(labels.values()).items()))
        document["nc2"]["reviews_sha256"] = digest((directory / "reviews.json").read_bytes())
    if write:
        write_atomic(OUTPUT / part / "chains" / "reading.json", json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return document


def complex_equivalence():
    """Задача 14, item 3: the stages of the complex (task ner) with Natasha on ner_dev, the prediction cache of the
    experiment, no model call; the tests, the records and the counts against those of Задача 4 ->
    outputs/ner/complex_equivalence.json (hashes and counts). A difference stops the step (stop and ask)."""
    from nir4 import pipeline, settings
    normalized = settings.normalize(dict(EQUIVALENCE_SETTINGS))
    done = pipeline.run_stages(normalized)
    run = pipeline.Run(normalized)
    suite = json.loads((OUTPUT / "dev/suites/suite.json").read_text(encoding="utf8"))
    record = json.loads((OUTPUT / "dev/runs/natasha/run.json").read_text(encoding="utf8"))
    counts = json.loads((OUTPUT / "dev/counts.json").read_text(encoding="utf8"))["models"]["natasha"]["layers"]
    tally = json.loads((run.stage("test").dir / "metrics.json").read_text(encoding="utf8"))["tally"]
    checks = {
        "tests": {"complex": digest((run.stage("generate").dir / "suite.jsonl").read_bytes()),
                  "experiment": suite["suite"]["sha256"]},
        "records": {"complex": digest((run.stage("test").dir / "records.jsonl").read_bytes()),
                    "experiment": record["records"]["sha256"]},
        "counts_equal": tally == counts,
        "model_calls": done["test"]["counts"]["model_calls"]}
    problems = [k for k in ("tests", "records") if checks[k]["complex"] != checks[k]["experiment"]]
    problems += [] if checks["counts_equal"] else ["counts"]
    problems += ["model called"] if checks["model_calls"] else []
    document = {"schema": "ner_complex_equivalence", "task": "PLAN_NER.md, Задача 14, п. 3",
                "settings": EQUIVALENCE_SETTINGS, "settings_sha256": settings.settings_sha256(normalized),
                "run": run.relative(run.dir), "stages": {k: v["status"] for k, v in done.items()},
                "generate": done["generate"]["counts"], "test": done["test"]["counts"], "checks": checks,
                "problems": problems}
    write_atomic(OUTPUT / "complex_equivalence.json", json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    if problems:
        raise SystemExit(f"the complex differs from the experiment: {problems} — stop and ask")
    return document


def demo_stage_records(run_dir):
    """{stage: {"status", "code", "outputs", "counts"}} of a run of the demonstration of NER: every stage of the
    pipeline, the skipped ones included (no time is kept: report.json and report.md of NER hold none)."""
    from nir4 import pipeline
    found = {}
    for name in pipeline.IMPLEMENTED:
        path = Path(run_dir) / name / "stage.json"
        if path.exists():
            manifest = json.loads(path.read_text(encoding="utf8"))
            found[name] = {"status": manifest["status"], "code": manifest.get("code", {}),
                           "outputs": manifest.get("outputs", {}), "counts": manifest.get("counts", {})}
    return found


def compare_demo_reference(observed, reference):
    """Every stage of the reference with its status and the same outputs, as nir4_install_check.compare_demo does for
    QA (the code of a stage is not compared: demo_code_changed tells it)."""
    problems = []
    for name, theirs in reference["stages"].items():
        mine = observed.get(name)
        if mine is None or mine["status"] != theirs["status"]:
            problems.append(f"{name}: состояние {mine and mine['status']} вместо {theirs['status']}")
            continue
        differ = sorted(k for k in set(mine["outputs"]) | set(theirs["outputs"])
                        if mine["outputs"].get(k) != theirs["outputs"].get(k))
        if differ:
            problems.append(f"{name}: отличаются {', '.join(differ)}")
    return problems


def demo_code_changed(observed, reference):
    """The stages whose code in the run differs from that of the reference: a fact, not a problem."""
    return [name for name, theirs in reference["stages"].items()
            if name in observed and observed[name]["code"] != theirs["code"]]


def demo_run(python, root, log):
    """The demonstration of NER by the command line in a root: (exit code, log, stage records)."""
    import subprocess
    import os
    from nir4 import settings
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "CUDA_VISIBLE_DEVICES": "-1"}
    with open(log, "w", encoding="utf8") as stream:
        done = subprocess.run([str(python), str(ROOT / "scripts/nir4.py"), "run", str(ROOT / DEMO_SETTINGS), "--root",
                               str(root)], cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL)
    output = Path(log).read_text(encoding="utf8", errors="replace")
    normalized = settings.load(ROOT / DEMO_SETTINGS)
    return done.returncode, output, demo_stage_records(Path(root) / normalized["output"])


def make_demo_reference():
    """Задача 15, item 3: the demonstration of NER (Natasha on CPU, demo_ner, every stage) in a temporary root ->
    nir4/data/demo_ner_reference.json (the settings, their hash, the records of the stages)."""
    import tempfile
    from nir4 import ner_stages, pipeline, settings
    with tempfile.TemporaryDirectory(prefix="ner-reference-") as temp:
        code, output, records = demo_run(sys.executable, temp, Path(temp) / "demo.log")
        if code:
            raise SystemExit(f"демонстрация NER не прошла:\n{output[-DEMO_TAIL:]}")
    normalized = settings.load(ROOT / DEMO_SETTINGS)
    document = {"schema": "nir4_demo_ner_reference", "settings_file": DEMO_SETTINGS.as_posix(),
                "settings": normalized, "settings_sha256": settings.settings_sha256(normalized),
                "note": ner_stages.DEMO_NOTE, "python": sys.version.split()[0], "stages": records}
    pipeline.write_atomic(ROOT / DEMO_REFERENCE, pipeline.dump(document))
    return {"reference": DEMO_REFERENCE.as_posix(), "stages": {k: v["status"] for k, v in records.items()},
            "test": records["test"]["counts"]}


def build_demo():
    """Задача 13: the windows of dev chosen by nir_ner/demo.py (Natasha loses a person moved to the start of a
    sentence) -> nir4/data/demo_ner.jsonl, in the order of dev.jsonl."""
    from nir_ner import demo, runner
    records = runner.load_records(OUTPUT / "dev/runs/natasha/records.jsonl")
    chosen = set(demo.select(records))
    lines = [line for line in (DATA / "dev.jsonl").read_text(encoding="utf8").splitlines()
             if json.loads(line)["id"] in chosen]
    write_atomic(ROOT / demo.FILE, "".join(line + "\n" for line in lines))
    return {"file": demo.FILE, "windows": [json.loads(line)["id"] for line in lines],
            "qualifying": len(demo.qualifying(records)), "sha256": digest((ROOT / demo.FILE).read_bytes())}


REVIEW = OUTPUT / "eval" / "review"


def build_review_packet():
    """Задача 8: the packet of research/ner_protocol.md §4 -> outputs/ner/eval/review/ (packet.jsonl, key.json — read
    only after every label —, packet.json with the strata, the inclusion probabilities and the hashes). Written once."""
    from nir_ner import review, suites
    require_protocol("eval")
    if (REVIEW / "reviews.json").exists():
        raise SystemExit("the packet has labels already: it is not built again")
    tests = suites.load(OUTPUT / "eval/suites/suite.jsonl")
    items, key = review.build_packet(part_rows("eval"), tests, part_records("eval"))
    REVIEW.mkdir(parents=True, exist_ok=True)
    write_atomic(REVIEW / "packet.jsonl", review.jsonl(items))
    write_atomic(REVIEW / "key.json", json.dumps(key, ensure_ascii=False, indent=1) + "\n")
    summary = {"schema": "ner_review_packet", "protocol": PROTOCOL, "items": len(items), "strata": key["strata"],
               "order": "items by SHA-256(test id), mixed across the strata (decision of the user 15.10.2026)",
               "hidden": ["model", "layer", "status", "family", "event", "side of a pair", "predictions"],
               "packet_sha256": digest((REVIEW / "packet.jsonl").read_bytes()),
               "key_sha256": digest((REVIEW / "key.json").read_bytes()),
               "code_sha256": digest((ROOT / "nir_ner/review.py").read_bytes())}
    write_atomic(REVIEW / "packet.json", json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    return summary


def ingest_review(write=True):
    """Задача 8: the labels (reviews.json) and the key -> Н2 and the refinement of Н1 (review/summary.json)."""
    from nir_ner import reading, review, suites
    require_protocol("eval")
    packet = json.loads((REVIEW / "packet.json").read_text(encoding="utf8"))
    for name, field in (("packet.jsonl", "packet_sha256"), ("key.json", "key_sha256")):
        if digest((REVIEW / name).read_bytes()) != packet[field]:
            raise SystemExit(f"{name} differs from packet.json")
    items = [json.loads(line)["item"] for line in (REVIEW / "packet.jsonl").read_text(encoding="utf8").splitlines()]
    reviews = json.loads((REVIEW / "reviews.json").read_text(encoding="utf8"))
    labels = review.read_reviews(reviews, packet["packet_sha256"], items)
    key = json.loads((REVIEW / "key.json").read_text(encoding="utf8"))
    rows = part_rows("eval")
    boot = reading.Bootstrap(sorted({r["document"] for r in rows}))
    result = review.ingest(key, labels, part_records("eval"), suites.load(OUTPUT / "eval/suites/suite.jsonl"), boot)
    summary = {"schema": "ner_review_summary", "protocol": PROTOCOL, "reviewer": "assistant", "independent": False,
               "packet_sha256": packet["packet_sha256"], "reviews_sha256": digest((REVIEW / "reviews.json").read_bytes()),
               "code_sha256": digest((ROOT / "nir_ner/review.py").read_bytes()), **result}
    if write:
        write_atomic(REVIEW / "summary.json", json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    return summary


def parser():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest="command", required=True)
    for name, (task, text) in COMMANDS.items():
        sub = commands.add_parser(name, help=f"{text} ({task})", description=f"{text} (PLAN_NER.md, {task}).")
        if name == "models":
            sub.add_argument("--download", action="store_true",
                             help="download the transformers at their commits into .cache/ner_models/ and write the "
                                  "records of the models; without it — the check on dev")
            sub.add_argument("--model", action="append", help="only these models (the check on dev)")
            sub.add_argument("--device", help="cuda or cpu instead of the device of the record")
        if name in ("chains", "minimize"):
            sub.add_argument("--part", choices=("dev", "eval"), default="dev",
                             help="dev (Задача 9) or eval (Задача 11, after the section «Цепочки» of the protocol)")
        if name == "minimize":
            sub.add_argument("--packet", action="store_true", help="the packet of the minimal states of length >= 2")
            sub.add_argument("--read", action="store_true", help="НЦ1, НЦ2 and the labels -> chains/reading.json")
        if name == "chains":
            sub.add_argument("--model", action="append", help="only these models")
            sub.add_argument("--device", help="cuda or cpu instead of the device of the record")
        if name == "analysis":
            sub.add_argument("--part", choices=("dev", "eval"), default="eval", help="eval (Задача 7) or dev")
        if name in ("suites", "runs"):
            sub.add_argument("--part", choices=("dev", "eval"), default="dev",
                             help="dev (Задача 4) or eval (Задача 6, only after the protocol is committed)")
        if name == "runs":
            sub.add_argument("--model", action="append", help="only these models")
            sub.add_argument("--device", help="cuda or cpu instead of the device of the record")
    return cli


def main(argv=None):
    arguments = parser().parse_args(argv)
    if arguments.command == "data":
        manifest = build_data()
        summary = {k: {f: v[f] for f in ("windows", "windows_by_sentences", "sentences_excluded_pilot",
                                          "sentences_excluded_split", "initial_by_type")} for k, v in manifest["counts"].items()}
        for k, entry in summary.items():
            split = manifest["counts"][k]["parser_split"]
            entry["passes"] = split["passes"]
            entry["variants"] = {v: (c["windows"], c["initial_by_type"].get("PER", 0)) for v, c in split["variants"].items()}
        print(json.dumps({"counts": summary, "overlap": manifest["overlap_dev_eval"]}, ensure_ascii=False, indent=1))
        return
    if arguments.command == "models":
        from nir_ner import models
        if arguments.download:
            for name in models.TRANSFORMERS:
                models.download(name)
            print(write_records())
            return
        check_dev(arguments.model, arguments.device)
        return
    if arguments.command == "suites":
        document = build_suites(arguments.part)
        print(json.dumps({k: document[k] for k in ("suite", "counts")}, ensure_ascii=False, indent=1))
        print({layer: v["tests"] for layer, v in document["layers"].items()})
        return
    if arguments.command == "chains":
        counts = run_chains(arguments.part, arguments.model, arguments.device)
        print(json.dumps({"spaces": counts["spaces"], "searches": {k: {f: v[f] for f in (
            "searched", "windows_with_violation", "windows_with_violation_only_at_depth_2_or_more", "queries")}
            for k, v in counts["searches"].items()}}, ensure_ascii=False, indent=1))
        return
    if arguments.command == "minimize":
        if arguments.packet:
            print(json.dumps(build_chain_packet(arguments.part), ensure_ascii=False, indent=1))
        elif arguments.read:
            document = read_chains(arguments.part)
            print(json.dumps({"nc1": {k: document["nc1"][k] for k in ("readings", "verdict")},
                              "only_deep": {m: v["only_depth_2_or_more"] for m, v in document["only_deep"].items()},
                              "nc2_labels": document["nc2"].get("labels_count")}, ensure_ascii=False, indent=1))
        else:
            print(json.dumps(chain_minimizations(arguments.part), ensure_ascii=False, indent=1))
        return
    if arguments.command == "complex":
        document = complex_equivalence()
        print(json.dumps({k: document[k] for k in ("checks", "problems")}, ensure_ascii=False, indent=1))
        return
    if arguments.command == "reference":
        print(json.dumps(make_demo_reference(), ensure_ascii=False, indent=1))
        return
    if arguments.command == "demo":
        print(json.dumps(build_demo(), ensure_ascii=False, indent=1))
        return
    if arguments.command == "packet":
        summary = build_review_packet()
        print(json.dumps({k: summary[k] for k in ("items", "strata")}, ensure_ascii=False, indent=1))
        return
    if arguments.command == "review":
        summary = ingest_review()
        print(json.dumps({k: summary[k] for k in ("labels", "h2", "differences")}, ensure_ascii=False, indent=1))
        return
    if arguments.command == "analysis":
        document = analysis(arguments.part)
        print(json.dumps({"readings": document["h1"]["readings"], "verdict": document["h1"]["verdict"],
                          "sensitivity_verdicts": document["h1"]["sensitivity_verdicts"]}, ensure_ascii=False, indent=1))
        return
    if arguments.command == "runs":
        counts = run_models(arguments.part, arguments.model, arguments.device)
        print(json.dumps(counts.get("forecast_eval"), ensure_ascii=False, indent=1))
        return
    task, _ = COMMANDS[arguments.command]
    raise SystemExit(f"{arguments.command}: not done yet — PLAN_NER.md, {task}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
