"""Extension of NIR-2 (PLAN_NIR2.md, block 6; research/nir2_extension_protocol.md).

data        — Задача 20: corpus E (data/sberquad_train_free.jsonl), its split E_A / E_B, the data of the control
              model (data/ctrl_train.jsonl, data/ctrl_sanity.jsonl), the TyDi QA matches of E for mbert_tydiqa
              -> outputs/nir2/extension/data_manifest.json. Written once; only counts are printed.
verify-data — hashes, the split rule and the zero overlaps of the written data: "intact" when there are no problems.
suites      — Задача 22 (protocol §6): the generator in configuration S2 on E (generate_qa.py with the parse cache;
              a stopped run is continued with --resume) -> outputs/nir2/extension/gen/; the whole ALLOW export
              through the standalone checker; the suite (nir2_suite.py) -> outputs/nir2/extension/suites/
              sberquad_train_free/S2/; the E_A subset of its tests and of the E sources (unchanged records, corpus
              field of E) -> outputs/nir2/extension/suites/sberquad_train_free_a/. Counters by layer, family and
              position -> outputs/nir2/extension/suites/counts.json and one "suites" entry in the addenda of
              research/nir2_extension_manifest.json.
runs        — Задача 22 (protocol §5-6) on the GPU (nir2_run.py; a stopped run is continued with --resume):
              the four admitted models on the sources and the suite of E; the control model on the sources and
              S2 suites of sberquad_val_eval and xquad_ru (suites of the main experiment) and of E_A; rubert_sberquad
              on sberquad_val_eval and xquad_ru, descriptive only (protocol_addendum "rubert_sberquad_descriptive")
              -> outputs/nir2/extension/runs/<corpus>/<model>/<sources|S2>/; each run -> one "run" entry in the
              addenda; denominators per layer, source quality and the GPU time against the budget
              -> outputs/nir2/extension/runs.json, "gpu_budget" and "runs" entries in the addenda.
analysis    — Задача 23 (protocol §8): В1, В4, В6 on E with the small-events rule, В2′, the descriptive numbers of the
              control model and of rubert_sberquad, pooled eval + E (descriptive) (nir2/extension_reading.py)
              -> outputs/nir2/extension/reading.json, outputs/nir2/hard_tests_extension.json; "analysis" entries.
packet      — Задача 23 (protocol §9): the review packet (cap of protocol НИР-2 §7 over the protocol groups, prior labels
              of NIR-1 and of the main review by test key, the ALLOW groups of rubert_sberquad only within 600 new
              tests) -> outputs/nir2/extension/review/; a "review_packet" entry before any label.
review      — Задача 23 after the labels (reviews.json): false-alarm shares per group -> review/summary.json; В3 and В5
              on E pooled over the four models, the control and descriptive models per corpus and layer
              -> outputs/nir2/extension/false_alarms.json; "review" entries.
conclusions — Задача 23: the verdicts mapped mechanically -> outputs/nir2/extension/conclusions.json.
handoff     — Задача 24: the sound hard tests of the main experiment and of the extension in one list (a hard test
              whose review label is model_error; labels of the main review first, then of the extension review)
              -> outputs/nir2/hard_tests_sound.json; the window coverage of the adapter on E and E_A (counts only,
              scripts/nir2_train.py::coverage) -> outputs/nir2/extension/window_coverage_E.json; "handoff" entries.
Only counts are printed and written: the texts of E are not looked at before the review (Задача 23).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir2 import extension, models, runner
from scripts import nir2_eval as main_eval
from scripts import nir2_protocol as protocol
from scripts.audit_sberquad import digest, write_atomic

E, E_A = extension.CORPUS, extension.CORPUS_A
OUTPUT = extension.OUTPUT
GENERATED = OUTPUT / f"gen/{E}/S2/run.jsonl"
SUITE = OUTPUT / f"suites/{E}/S2"
SUBSET = OUTPUT / f"suites/{E_A}"
COUNTS = OUTPUT / "suites/counts.json"
RUNS = OUTPUT / "runs.json"
FOUR = extension.SETTINGS["admission"][E]
CONTROL = extension.TRAINING["name"]
DESCRIPTIVE = "rubert_sberquad"
ADDENDUM = "rubert_sberquad_descriptive"
MAIN_CORPORA = ("sberquad_val_eval", "xquad_ru")


def rel(path):
    return Path(path).relative_to(ROOT).as_posix()


def intact():
    """Both freezes must be intact before a step of the extension."""
    problems = protocol.verify() + protocol.verify(protocol.EXT_MANIFEST)
    if problems:
        raise SystemExit("the freeze is not intact:\n" + "\n".join(problems))
    return json.loads(protocol.EXT_MANIFEST.read_text(encoding="utf8"))


# ---- suites ------------------------------------------------------------------------------------------------

def generate(log):
    if main_eval.generator_complete(GENERATED):
        return
    resume = ["--resume"] if GENERATED.with_suffix(".manifest.json").exists() else []
    _, seconds = main_eval.call(["scripts/generate_qa.py", extension.FILES["E"], "--output", rel(GENERATED),
                                 *main_eval.GENERATOR, *resume])
    log.setdefault("generator", []).append(seconds)
    if not main_eval.generator_complete(GENERATED):
        raise SystemExit("the generator stopped before the end; repeat the command to continue")


def subset(suite_path):
    """E_A: the tests of E whose source context is in part A and the E sources of part A (records unchanged)."""
    with suite_path.open(encoding="utf8") as stream:
        tests = [line for line in stream if extension.part_of(json.loads(line)["source"]["context"]) == "A"]
    with (ROOT / extension.FILES["E"]).open(encoding="utf8") as stream:
        sources = [line for line in stream if line.strip() and extension.part_of(json.loads(line)["context"]) == "A"]
    SUBSET.mkdir(parents=True, exist_ok=True)
    write_atomic(SUBSET / "suite.jsonl", "".join(tests))
    write_atomic(SUBSET / "sources.jsonl", "".join(sources))


def layer_counts(lines):
    result = {}
    for test in map(json.loads, lines):
        for layer in test["layers"]:
            entry = result.setdefault(layer, {"tests": 0, "contexts": set()})
            entry["tests"] += 1
            entry["contexts"].add(test["context_cluster"])
    return {layer: {"tests": v["tests"], "contexts": len(v["contexts"])} for layer, v in sorted(result.items())}


def suites():
    intact()
    steps = OUTPUT / "suites/steps.json"
    log = json.loads(steps.read_text(encoding="utf8")) if steps.exists() else {}
    generate(log)
    stdout, _ = main_eval.call(["scripts/check_qa_export.py", rel(GENERATED.with_suffix(".allowed.jsonl"))])
    checker = json.loads(stdout)
    if not (SUITE / "suite.json").exists():
        _, seconds = main_eval.call(["scripts/nir2_suite.py", "--run", rel(GENERATED), "--corpus", E,
                                     "--output", rel(SUITE)])
        log["suite"] = seconds
    write_atomic(steps, json.dumps(log, ensure_ascii=False, indent=1) + "\n")
    summary = json.loads((SUITE / "suite.json").read_text(encoding="utf8"))
    generator = json.loads(GENERATED.with_suffix(".summary.json").read_text(encoding="utf8"))
    if checker["records"] != summary["joined_export_log"]:
        raise SystemExit(f"checker records {checker['records']} != joined {summary['joined_export_log']}")
    limit = protocol.PROTOCOL_SETTINGS["layer_B_sample_threshold"]
    b = summary["layers"]["B"]["tests"]
    if b > limit:
        raise SystemExit(f"layer B has {b} tests > {limit}; the sample of protocol §3 is not implemented")
    suite_path = SUITE / "suite.jsonl"
    if digest(suite_path.read_bytes()) != summary["suite_sha256"]:
        raise SystemExit("the suite differs from its summary")
    subset(suite_path)
    with (SUBSET / "suite.jsonl").open(encoding="utf8") as stream:
        subset_layers = layer_counts(stream)
    document = {
        "schema": "nir2_extension_suites", "protocol": "research/nir2_extension_protocol.md §6 (Задача 22)",
        "input": {"path": extension.FILES["E"], "sha256": digest((ROOT / extension.FILES["E"]).read_bytes())},
        "generator": {"records": summary["records"], "candidates": summary["candidates"],
                      "complete": generator["complete"], "run_sha256": summary["generator_run_sha256"],
                      "manifest_sha256": summary["generator_manifest_sha256"], "log_sha256": summary["log"]["sha256"],
                      "export_sha256": summary["export"]["sha256"]},
        "checker": checker, "joined_export_log": summary["joined_export_log"], "tests": summary["tests"],
        "derivations": summary["derivations"], "tests_with_merged_derivations": summary["tests_with_merged_derivations"],
        "candidates_without_mapped_answers": summary["candidates_without_mapped_answers"],
        "build_errors": len(summary["build_errors"]), "suite_sha256": summary["suite_sha256"],
        "layer_B": {"tests": b, "threshold": limit, "sampled": False},
        "layers": {layer: {k: v for k, v in data.items() if k != "by_family_any_derivation_overlapping"}
                   for layer, data in summary["layers"].items()},
        "E_A": {"rule": "tests and E sources whose source context is in part A (nir2/extension.py::part_of); records "
                        "unchanged, corpus field of E",
                "suite_sha256": digest((SUBSET / "suite.jsonl").read_bytes()),
                "sources_sha256": digest((SUBSET / "sources.jsonl").read_bytes()),
                "sources": sum(1 for _ in (SUBSET / "sources.jsonl").open(encoding="utf8")), "layers": subset_layers},
        "steps_seconds": log}
    write_atomic(COUNTS, json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    protocol.add_addenda(protocol.EXT_MANIFEST, [{
        "kind": "suites", "key": f"{E}/S2", "counts": rel(COUNTS), "counts_sha256": digest(COUNTS.read_bytes()),
        "suite_sha256": summary["suite_sha256"], "checker_records": checker["records"],
        "layers": {layer: v["tests"] for layer, v in summary["layers"].items()},
        "E_A_suite_sha256": document["E_A"]["suite_sha256"], "E_A_sources_sha256": document["E_A"]["sources_sha256"]}],
        "Задача 22")
    return document


# ---- runs --------------------------------------------------------------------------------------------------

def main_suite(corpus):
    """The S2 suite of the main experiment, checked against its registered hash."""
    path = main_eval.suite_dir(corpus, "S2") / "suite.jsonl"
    counts = json.loads((main_eval.OUTPUT / "suites/counts.json").read_text(encoding="utf8"))
    if digest(path.read_bytes()) != counts["corpora"][corpus]["S2"]["suite_sha256"]:
        raise SystemExit(f"{path} differs from the suite registered in Задача 11")
    return path


def plan(manifest):
    """[(label, run corpus, model, name, kind, input, descriptive)] of protocol §5-6 and of the addendum."""
    if not COUNTS.exists():
        raise SystemExit("build the suites first (scripts/nir2_extension.py suites)")
    counts = json.loads(COUNTS.read_text(encoding="utf8"))
    for path, value in ((SUITE / "suite.jsonl", counts["suite_sha256"]),
                        (SUBSET / "suite.jsonl", counts["E_A"]["suite_sha256"]),
                        (SUBSET / "sources.jsonl", counts["E_A"]["sources_sha256"])):
        if digest(path.read_bytes()) != value:
            raise SystemExit(f"{path} differs from outputs/nir2/extension/suites/counts.json")
    steps = []
    for corpus in MAIN_CORPORA:
        steps += [(corpus, corpus, CONTROL, "sources", "sources", ROOT / main_eval.INPUTS[corpus], False),
                  (corpus, corpus, CONTROL, "S2", "suite", main_suite(corpus), False)]
    steps += [(E_A, E, CONTROL, "sources", "sources", SUBSET / "sources.jsonl", False),
              (E_A, E, CONTROL, "S2", "suite", SUBSET / "suite.jsonl", False)]
    if any(e.get("kind") == "protocol_addendum" and e.get("key") == ADDENDUM for e in manifest["addenda"]):
        for corpus in MAIN_CORPORA:
            steps += [(corpus, corpus, DESCRIPTIVE, "sources", "sources", ROOT / main_eval.INPUTS[corpus], True),
                      (corpus, corpus, DESCRIPTIVE, "S2", "suite", main_suite(corpus), True)]
    for model in FOUR:
        steps += [(E, E, model, "sources", "sources", ROOT / extension.FILES["E"], False),
                  (E, E, model, "S2", "suite", SUITE / "suite.jsonl", False)]
    return steps


def control_inputs_only_A(path, kind):
    """The control model never runs on E_B: every context of its E input is in part A."""
    with Path(path).open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            context = row["context"] if kind == "sources" else row["source"]["context"]
            if extension.part_of(context) != "A":
                raise SystemExit(f"{path}: a context outside E_A in the input of the control model")


def run_one(label, corpus, model, name, kind, source, descriptive):
    directory = OUTPUT / f"runs/{label}/{model}/{name}"
    if model == CONTROL and corpus == E:
        control_inputs_only_A(source, kind)
    if model == DESCRIPTIVE and corpus == E:
        raise SystemExit("rubert_sberquad is not run on E (it saw SberQuAD train)")
    status = main_eval.run_status(directory)
    if status != "complete":
        main_eval.call(["scripts/nir2_run.py", "--model", model, "--corpus", corpus, "--kind", kind,
                        "--input", rel(source), "--output", rel(directory), *(["--resume"] if status else []),
                        *(["--allow-unadmitted"] if descriptive else [])])
        if main_eval.run_status(directory) != "complete":
            raise SystemExit(f"{model} on {label} {name} stopped before the end; repeat the command to continue")
    entry = {"kind": "run", "key": f"{label}/{model}/{name}", **main_eval.run_entry(directory, name),
             "descriptive": descriptive}
    protocol.add_addenda(protocol.EXT_MANIFEST, [entry], "Задача 22")
    return directory, entry


def tydiqa_excluded():
    document = json.loads(extension.DATA_MANIFEST.read_text(encoding="utf8"))
    return set(document["tydiqa_on_E"]["excluded_contexts_sha256"])


def kept_rows(directory, label, model):
    """Prediction rows of a run; mbert_tydiqa on E without the contexts matched to TyDi QA (protocol §5)."""
    rows = [json.loads(line) for line in (directory / "predictions.jsonl").read_text(encoding="utf8").splitlines()]
    if model == "mbert_tydiqa" and label == E:
        excluded = tydiqa_excluded()
        kept = [r for r in rows if r["context_cluster"] not in excluded]
        return kept, len(rows) - len(kept)
    return rows, 0


def summary_of(directory, label, model, kind):
    rows, dropped = kept_rows(directory, label, model)
    if kind == "sources":
        n = len(rows)
        return {"questions": n, "dropped_tydiqa_contexts": dropped,
                "em": round(sum(r["source_em"] for r in rows) / n, 4), "f1": round(sum(r["source_f1"] for r in rows) / n, 4),
                "correct_share": round(sum(r["source_correct"] for r in rows) / n, 4),
                "empty_share": round(sum(bool(r["source_prediction"]["empty"]) for r in rows) / n, 4)}
    layers = {}
    for row in rows:
        for layer in row["layers"]:
            entry = layers.setdefault(layer, {"tests": 0, "source_correct": 0})
            entry["tests"] += 1
            entry["source_correct"] += bool(row["source_correct"])
    return {"dropped_tydiqa_contexts": dropped, "layers": {k: layers[k] for k in ("ALLOW", "DEFER", "B") if k in layers}}


def gpu_budget(manifest):
    """GPU seconds of the extension (training, threshold, §9.1 check and registered runs) against the budget."""
    training = sum(sum(e["gpu_seconds"].values()) for e in manifest["addenda"] if e.get("kind") == "trained_model")
    runs = [e for e in manifest["addenda"] if e.get("kind") == "run"]
    seconds = round(training + sum(e["seconds"] for e in runs), 2)
    limit = extension.SETTINGS["gpu_budget_hours"]
    return {"training_seconds": round(training, 2), "runs": len(runs),
            "runs_seconds": round(sum(e["seconds"] for e in runs), 2), "seconds": seconds,
            "hours": round(seconds / 3600, 3), "limit_hours": limit, "exceeded": seconds > limit * 3600,
            "exceeded_twice": seconds > 2 * limit * 3600}


def runs():
    manifest = intact()
    document = {"schema": "nir2_extension_runs", "protocol": "research/nir2_extension_protocol.md §5-6 (Задача 22)",
                "note": "denominators and source quality only; the analysis is Задача 23", "runs": {}}
    for label, corpus, model, name, kind, source, descriptive in plan(manifest):
        directory, entry = run_one(label, corpus, model, name, kind, source, descriptive)
        document["runs"][entry["key"]] = {
            "corpus": label, "run_corpus": corpus, "model": model, "input": rel(source), "path": entry["path"],
            "predictions_sha256": entry["predictions_sha256"], "seconds": entry["seconds"],
            "model_calls": entry["model_calls"], "gpu": entry["gpu"], "descriptive": descriptive,
            **summary_of(directory, label, model, kind)}
        write_atomic(RUNS, json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    manifest = json.loads(protocol.EXT_MANIFEST.read_text(encoding="utf8"))
    document["gpu_budget"] = gpu_budget(manifest)
    write_atomic(RUNS, json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    protocol.add_addenda(protocol.EXT_MANIFEST, [
        {"kind": "gpu_budget", "key": "Задача 22", **document["gpu_budget"]},
        {"kind": "runs", "key": rel(RUNS), "sha256": digest(RUNS.read_bytes())}], "Задача 22")
    return document


# ---- analysis and review (Задача 23) ----------------------------------------------------------------------------

READING = OUTPUT / "reading.json"
HARD = ROOT / "outputs/nir2/hard_tests_extension.json"
REVIEW = OUTPUT / "review"
FALSE_ALARMS = OUTPUT / "false_alarms.json"
CONCLUSIONS = OUTPUT / "conclusions.json"


def register(paths, kind):
    protocol.add_addenda(protocol.EXT_MANIFEST, [{"kind": kind, "key": rel(p), "sha256": digest(p.read_bytes())}
                                                 for p in paths], "Задача 23")


def analysis():
    from nir2 import extension_reading, metrics
    intact()
    document = extension_reading.analyse()
    write_atomic(READING, metrics.dumps(extension_reading.strip_lists(document)))
    write_atomic(HARD, metrics.dumps(extension_reading.hard_tests_document(document)))
    register((READING, HARD), "analysis")
    return document


def packet():
    from nir2 import extension_reading
    intact()
    if not (REVIEW / "key.json").exists():
        extension_reading.build_packet(REVIEW)
    key = json.loads((REVIEW / "key.json").read_text(encoding="utf8"))
    entry = {"kind": "review_packet", "key": rel(REVIEW), "seed": key["seed"], "cap": key["cap"],
             "cap_rule": key["cap_rule"], "new_tests_by_cap": key["new_tests_by_cap"],
             "descriptive_groups": key["descriptive_groups"], "packet_sha256": key["packet_sha256"],
             "key_sha256": digest((REVIEW / "key.json").read_bytes()), "counts": key["counts"],
             "pooling": "В3 and В5 on E pool the reviewed (test, model) pairs of the four models per layer, each "
                        "weighted by 1 / inclusion probability of its group; the control and descriptive models are "
                        "read per corpus and layer, descriptively; recorded before any label",
             "groups": {name: {k: g[k] for k in ("violations", "selected", "inclusion_probability", "source_correct",
                                                  "descriptive")} for name, g in sorted(key["groups"].items())}}
    protocol.add_addenda(protocol.EXT_MANIFEST, [entry], "Задача 23")
    return {k: key[k] for k in ("cap", "counts", "descriptive_groups")}


def review():
    from collections import Counter
    from nir2 import extension_reading, metrics, triage
    intact()
    summary = triage.write_summary(REVIEW)
    key, reviews, labels = triage.read_reviews(REVIEW)
    allow = set()
    for model in FOUR:
        rows, _ = extension_reading.records(E, model)
        allow |= {r["test_id"] for r in rows if "ALLOW" in r["layers"]}
    document = extension_reading.false_alarm_reading(key, labels, allow)
    document["review"] = {"cap": key["cap"], "counts": key["counts"], "reviewer": reviews.get("reviewer"),
                          "independent": reviews.get("independent"), "procedure": reviews.get("procedure"),
                          "labels_by_origin": dict(sorted(Counter(v["origin"] for v in labels.values()).items()))}
    document["per_group"] = {c: {name: {k: g.get(k) for k in ("reviewed", "violations", "labels", "false_alarm",
                                                                "false_alarm_bounds", "per_100_tests")}
                                 for name, g in sorted(data["groups"].items())}
                             for c, data in summary["corpora"].items()}
    write_atomic(FALSE_ALARMS, metrics.dumps(document))
    register((REVIEW / "reviews.json", REVIEW / "summary.json", FALSE_ALARMS), "review")
    return document


def conclusions():
    from nir2 import extension_reading, metrics, triage
    intact()
    read = json.loads(READING.read_text(encoding="utf8"))
    fa = json.loads(FALSE_ALARMS.read_text(encoding="utf8"))
    hard = json.loads(HARD.read_text(encoding="utf8"))
    _, _, labels = triage.read_reviews(REVIEW)
    document = extension_reading.conclude(read, fa, hard, labels)
    write_atomic(CONCLUSIONS, metrics.dumps(document))
    register((CONCLUSIONS,), "conclusions")
    return document


SOUND = ROOT / "outputs/nir2/hard_tests_sound.json"
COVERAGE_E = OUTPUT / "window_coverage_E.json"
SUITES = {"sberquad_val_eval": "outputs/nir2/eval/suites/sberquad_val_eval/S2/suite.jsonl",
          "xquad_ru": "outputs/nir2/eval/suites/xquad_ru/S2/suite.jsonl", E: rel(SUITE / "suite.jsonl")}


def sound_hard_tests():
    """One list of the hard tests (research/NIR2.md §6.7) whose review label is model_error, per corpus; a test hard
    in S2 is also hard in B and is listed once with both layers."""
    from collections import Counter
    from nir2 import triage
    reviews = []
    for directory in (main_eval.REVIEW, REVIEW):
        key, _, labels = triage.read_reviews(directory)
        reviews.append((rel(directory), key, labels))
    sources = (("main", ROOT / "outputs/nir2/hard_tests.json", reviews),
               ("extension", HARD, reviews[1:]))
    document = {"schema": "nir2_hard_tests_sound",
                "definition": "a hard test (research/NIR2.md §6.7: a violation for at least two models among those "
                              "with a correct source) whose review label is model_error (the test is sound); labels "
                              "of the main review first, then of the extension review; all labels independent: false",
                "suites": SUITES, "corpora": {}}
    for experiment, path, available in sources:
        for corpus, layers in json.loads(path.read_text(encoding="utf8"))["corpora"].items():
            tests, reviewed = {}, set()
            for layer in ("S2", "B"):
                for hard in layers[layer]["list"]:
                    found = next(((origin, key, labels[hard["test_id"]]) for origin, key, labels in available
                                  if hard["test_id"] in labels), None)
                    if found is None:
                        continue
                    reviewed.add(hard["test_id"])
                    origin, key, label = found
                    if label["label"] != "model_error":
                        continue
                    entry = tests.setdefault(hard["test_id"], {
                        "test_id": hard["test_id"], "test_key": key["tests"][hard["test_id"]]["test_key"],
                        "family": hard["family"], "position": hard["position"], "status": hard["status"],
                        "violated_models": hard["violated_models"], "layers": [], "label_from": origin,
                        "label_origin": label["origin"]})
                    entry["layers"].append(layer)
            listed = sorted(tests.values(), key=lambda e: e["test_id"])
            document["corpora"][corpus] = {
                "experiment": experiment,
                "hard_tests": len({h["test_id"] for layer in ("S2", "B") for h in layers[layer]["list"]}),
                "reviewed": len(reviewed), "sound": len(listed),
                "sound_in_S2": sum("S2" in e["layers"] for e in listed),
                "by_family": dict(sorted(Counter(e["family"] for e in listed).items())),
                "by_position": dict(sorted(Counter(e["position"] for e in listed).items())),
                "by_label_source": dict(sorted(Counter(e["label_from"] for e in listed).items())),
                "list": listed}
    document["total"] = sum(c["sound"] for c in document["corpora"].values())
    return document


def handoff():
    from nir2 import metrics
    from scripts import nir2_train
    intact()
    write_atomic(SOUND, metrics.dumps(sound_hard_tests()))
    if not COVERAGE_E.exists():
        nir2_train.coverage({E: extension.FILES["E"], E_A: rel(SUBSET / "sources.jsonl")}, COVERAGE_E,
                            [*FOUR, CONTROL])
    register_paths = (SOUND, COVERAGE_E)
    protocol.add_addenda(protocol.EXT_MANIFEST, [{"kind": "handoff", "key": rel(p), "sha256": digest(p.read_bytes())}
                                                 for p in register_paths], "Задача 24")
    return json.loads(SOUND.read_text(encoding="utf8")), json.loads(COVERAGE_E.read_text(encoding="utf8"))


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["data", "verify-data", "suites", "runs", "analysis", "packet", "review",
                                         "conclusions", "handoff"])
    command = cli.parse_args().command
    if command == "handoff":
        sound, coverage = handoff()
        print(json.dumps({"sound": {c: {k: d[k] for k in ("hard_tests", "reviewed", "sound", "sound_in_S2")}
                                    for c, d in sound["corpora"].items()}, "total": sound["total"],
                          "coverage_E": {k: {x: v[x] for x in ("questions_with_cut_context",
                                                                "answers_beyond_the_windows")}
                                         for k, v in coverage["counts"].items()}}, ensure_ascii=False))
        return
    if command == "analysis":
        document = analysis()
        e = document["sberquad_train_free"]
        print(json.dumps({"S2": {m: {k: v["S2"][k] for k in ("tests", "source_correct", "violations")}
                                 for m, v in e["layers"].items()},
                          "critical": {f: e["B1"][f]["critical"] for f in ("family", "position")},
                          "hard": {l: e["B6"][l]["count"] for l in ("S2", "B")},
                          "B2_prime": {c: d["violation_rate"]["verdict"]
                                       for c, d in document["B2_prime"]["corpora"].items()}}, ensure_ascii=False))
        return
    if command == "packet":
        print(json.dumps(packet(), ensure_ascii=False))
        return
    if command == "review":
        document = review()
        print(json.dumps({k: v["reading"] for k, v in document.items() if k == "sberquad_train_free"},
                         ensure_ascii=False))
        return
    if command == "conclusions":
        document = conclusions()
        print(json.dumps({q: d["verdict"] for q, d in document["questions"].items()}, ensure_ascii=False))
        return
    if command == "data":
        document = extension.build()
        print(json.dumps({"corpus_E": {k: document["corpus_E"][k] for k in ("contexts", "questions",
                                                                             "excluded_by_reference")},
                          "split": document["split"]["contexts"], "control_data": document["control_data"],
                          "tydiqa_on_E": document["tydiqa_on_E"]["matches"], "checks": document["checks"]},
                         ensure_ascii=False, indent=1))
        return
    if command == "suites":
        document = suites()
        print(json.dumps({"tests": document["tests"], "layers": {k: v["tests"] for k, v in document["layers"].items()},
                          "checker": document["checker"], "E_A": document["E_A"]["layers"],
                          "steps_seconds": document["steps_seconds"]}, ensure_ascii=False))
        return
    if command == "runs":
        document = runs()
        print(json.dumps(document["gpu_budget"], ensure_ascii=False))
        return
    problems = extension.verify()
    print("intact" if not problems else "\n".join(problems))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
