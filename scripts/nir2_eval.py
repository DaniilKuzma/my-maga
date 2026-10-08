"""Main experiment of NIR-2 on the eval corpora (research/nir2_protocol.md; PLAN_NIR2.md, задачи 11–13).

suites — Задача 11 (protocol §3): on each eval corpus the generator S2 (generate_qa.py, NIR-2 configuration) and
         S3 (generate_ext.py --attachment-guards tree) -> outputs/nir2/eval/gen/<corpus>/<S2|S3>/run.jsonl
         (a stopped run is continued with --resume); the whole ALLOW export through the standalone checker
         scripts/check_qa_export.py; the suites (nir2_suite.py) -> outputs/nir2/eval/suites/<corpus>/<S2|S3>/.
         Counters by layer, family, position and reason code, the S2 and S3 overlap, hashes and build errors
         -> outputs/nir2/eval/suites/counts.json and one "suites" entry in the addenda of research/nir2_manifest.json.
sources — Задача 12 (protocol §6): every model admitted to a corpus on its source questions on the GPU
         (nir2_run.py --kind sources) -> outputs/nir2/eval/runs/<corpus>/<model>/sources/ (a stopped run is
         continued with --resume); each run -> one "run" entry in the addenda. EM, F1 and the share of correct
         sources (research/NIR2.md §6.2-6.4) per model with bootstrap intervals over the source contexts of the
         corpus (the settings of nir2/metrics.py), the share of empty answers, what the model may have seen in
         training (its model.json) -> outputs/nir2/eval/sources.json and one "sources" entry in the addenda.
runs    — Задача 13 (protocol §6): every admitted model on the suites S2 and S3 of its corpus on the GPU
         (nir2_run.py --kind suite; the layers D and B come from the S2 run) -> outputs/nir2/eval/runs/<corpus>/
         <model>/<S2|S3>/; each run -> one "run" entry in the addenda as soon as it is complete. Tests and tests
         with a correct source per layer (the denominators, no violation counts) and the GPU time of all
         registered runs against the budget of the protocol -> outputs/nir2/eval/runs.json and a "gpu_budget"
         entry in the addenda.
analysis — Задача 14 (protocol §8): the summary of all suite runs (nir2_summary.py) -> outputs/nir2/eval/
         summary.json; the reading rules for В1, В2, В4, В6 (nir2/reading.py) -> outputs/nir2/eval/reading.json;
         the hard tests of layers S2 and B -> outputs/nir2/hard_tests.json; the hashes -> "analysis" entries in the
         addenda.
packet  — Задача 15 (protocol §7): the cap per (corpus, suite, layer, model) group is the largest c <= 100 with at
         most 600 tests without a NIR-1 label to review (it depends on the violations only); the review packet of
         all suite runs (nir2/triage.py) -> outputs/nir2/eval/review/; the cap, the inclusion probabilities and the
         pooling rule -> a "review_packet" entry in the addenda, before any label.
review  — Задача 15 after the labels (reviews.json): the false-alarm shares per group (triage ingest) ->
         outputs/nir2/eval/review/summary.json; В3, В5 and the addendum to В3 pooled over the models
         (nir2/reading.py) -> outputs/nir2/eval/false_alarms.json; the hashes -> "review" entries in the addenda.
conclusions — Задача 16: the verdicts of protocol §8 mapped mechanically to "подтверждено / не подтверждено /
         данных недостаточно" per question В1–В6 with their numbers (reading.json, false_alarms.json,
         hard_tests.json); the review labels of the hard tests and of the S2 violations per family ->
         outputs/nir2/eval/conclusions.json and a "conclusions" entry in the addenda.
Only counts are printed and written: the texts of the eval part are not looked at before Задача 15.
Steps with finished outputs are not repeated; suites are built once into a new directory.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir1.ext import attachment
from nir2 import metrics, models, runner
from scripts import nir2_protocol as protocol
from scripts.audit_sberquad import digest, write_atomic

OUTPUT = ROOT / "outputs/nir2/eval"
INPUTS = {"sberquad_val_eval": "data/sberquad_val_eval.jsonl", "xquad_ru": "data/xquad_ru.jsonl"}
FIVE = "time_group_move,argument_group_move,source_group_move,place_group_move,adverbial_clause_swap"
GENERATOR = ["--candidates", "all", "--positions", "clause", "--families", FIVE, "--parse-cache", ".cache/parses"]
SUITES = {"S2": ("scripts/generate_qa.py", []),
          "S3": ("scripts/generate_ext.py", ["--attachment-guards", "tree"])}
PYTHON = sys.executable


def call(command):
    """Run a command-line step from the project root; only the tail of stderr is shown on failure."""
    started = time.perf_counter()
    result = subprocess.run([PYTHON, *command], capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    if result.returncode:
        raise SystemExit(f"{command[0]} failed (exit {result.returncode}):\n{result.stderr[-2000:]}")
    return result.stdout, round(time.perf_counter() - started, 2)


def generated(corpus, name):
    return OUTPUT / f"gen/{corpus}/{name}/run.jsonl"


def suite_dir(corpus, name):
    return OUTPUT / f"suites/{corpus}/{name}"


def generator_complete(run):
    summary = run.with_suffix(".summary.json")
    return summary.exists() and json.loads(summary.read_text(encoding="utf8"))["complete"]


def generate(corpus, name, log):
    run = generated(corpus, name)
    if generator_complete(run):
        return
    script, extra = SUITES[name]
    resume = ["--resume"] if run.with_suffix(".manifest.json").exists() else []
    _, seconds = call([script, INPUTS[corpus], "--output", str(run.relative_to(ROOT)), *GENERATOR, *extra, *resume])
    log.setdefault(f"generator {corpus} {name}", []).append(seconds)
    if not generator_complete(run):
        raise SystemExit(f"generator {corpus} {name} stopped before the end; repeat the command to continue")


def check_export(corpus, name):
    """The standalone checker on the whole ALLOW export: 0 failures are required, else the step stops."""
    stdout, _ = call(["scripts/check_qa_export.py", str(generated(corpus, name).with_suffix(".allowed.jsonl"))])
    return json.loads(stdout)


def build_suite(corpus, name, log):
    directory = suite_dir(corpus, name)
    if (directory / "suite.json").exists():
        return
    _, seconds = call(["scripts/nir2_suite.py", "--run", str(generated(corpus, name).relative_to(ROOT)),
                       "--corpus", corpus, "--output", str(directory.relative_to(ROOT))])
    log[f"suite {corpus} {name}"] = seconds


def layer_ids(directory, layer):
    with (directory / "suite.jsonl").open(encoding="utf8") as stream:
        return {t["test_id"]: t for t in map(json.loads, stream) if layer in t["layers"]}


def counts(corpus, checker):
    """Counters of both suites of a corpus (no texts)."""
    result = {"input": {"path": INPUTS[corpus], "sha256": digest((ROOT / INPUTS[corpus]).read_bytes())}}
    for name in SUITES:
        summary = json.loads((suite_dir(corpus, name) / "suite.json").read_text(encoding="utf8"))
        generator = json.loads(generated(corpus, name).with_suffix(".summary.json").read_text(encoding="utf8"))
        if summary["suite"] != name:
            raise SystemExit(f"{corpus}: the suite built from the {name} run is {summary['suite']}")
        if checker[name]["records"] != summary["joined_export_log"]:
            raise SystemExit(f"{corpus} {name}: checker records {checker[name]['records']} != joined "
                             f"{summary['joined_export_log']}")
        result[name] = {
            "generator": {"records": summary["records"], "candidates": summary["candidates"],
                          "complete": generator["complete"], "run_sha256": summary["generator_run_sha256"],
                          "manifest_sha256": summary["generator_manifest_sha256"],
                          "log_sha256": summary["log"]["sha256"], "export_sha256": summary["export"]["sha256"]},
            "checker": {**checker[name], "failures": 0},
            "joined_export_log": summary["joined_export_log"], "tests": summary["tests"],
            "derivations": summary["derivations"],
            "tests_with_merged_derivations": summary["tests_with_merged_derivations"],
            "candidates_without_mapped_answers": summary["candidates_without_mapped_answers"],
            "build_errors": len(summary["build_errors"]),
            "build_errors_by_check": dict(sorted(Counter(m for e in summary["build_errors"]
                                                         for m in e["errors"]).items())),
            "suite_sha256": summary["suite_sha256"],
            "layers": {layer: {k: v for k, v in data.items() if k != "by_family_any_derivation_overlapping"}
                       for layer, data in summary["layers"].items()}}
    b = result["S2"]["layers"]["B"]["tests"]
    limit = protocol.PROTOCOL_SETTINGS["layer_B_sample_threshold"]
    result["layer_B"] = {"tests": b, "threshold": limit, "sampled": b > limit}
    if b > limit:
        raise SystemExit(f"{corpus}: layer B has {b} tests > {limit}; the sample of protocol §3 is not implemented")
    s2, s3 = layer_ids(suite_dir(corpus, "S2"), "ALLOW"), layer_ids(suite_dir(corpus, "S3"), "ALLOW")
    s3_all = {}
    with (suite_dir(corpus, "S3") / "suite.jsonl").open(encoding="utf8") as stream:
        for test in map(json.loads, stream):
            s3_all[test["test_id"]] = test
    removed = [s3_all.get(t) for t in set(s2) - set(s3)]
    result["S2_S3"] = {
        "S2_allow": len(s2), "S3_allow": len(s3), "both": len(set(s2) & set(s3)),
        "S2_not_S3": len(set(s2) - set(s3)), "S3_not_S2": len(set(s3) - set(s2)),
        "S2_not_S3_absent_from_S3_suite": sum(t is None for t in removed),
        "S2_not_S3_by_status_in_S3": dict(Counter(t["status"] for t in removed if t)),
        "S2_not_S3_by_guard": dict(sorted(Counter(c for t in removed if t for c in t["reason_codes"]
                                                  if c in attachment.GUARDS).items())),
        "S2_not_S3_by_family": dict(sorted(Counter(s2[t]["primary"]["family"] for t in set(s2) - set(s3)).items())),
        "S2_not_S3_by_position": dict(sorted(Counter(s2[t]["primary"]["position"]
                                                     for t in set(s2) - set(s3)).items()))}
    return result


def register(document_counts):
    """One "suites" entry in the addenda of the NIR-2 manifest; an existing entry must be identical."""
    manifest = json.loads(protocol.MANIFEST.read_text(encoding="utf8"))
    body = {"corpora": {c: {k: document_counts["corpora"][c][k] for k in ("input", "layer_B", "S2_S3")} |
                        {n: {k: document_counts["corpora"][c][n][k]
                             for k in ("generator", "checker", "joined_export_log", "tests", "build_errors",
                                       "suite_sha256")} |
                         {"layers": {layer: {k: v[k] for k in ("tests", "contexts", "source_questions",
                                                                "by_family", "by_position")}
                                     for layer, v in document_counts["corpora"][c][n]["layers"].items()}}
                         for n in SUITES}
                        for c in INPUTS},
            "counts": {"path": "outputs/nir2/eval/suites/counts.json",
                       "sha256": digest((OUTPUT / "suites/counts.json").read_bytes())}}
    existing = [e for e in manifest["addenda"] if e.get("kind") == "suites"]
    if existing:
        if {k: existing[0][k] for k in body} != body:
            raise SystemExit("the addenda already hold a different \"suites\" entry")
        return existing[0]
    entry = {"kind": "suites", "task": "Задача 11", "recorded_at_utc": datetime.now(timezone.utc).isoformat(), **body}
    manifest["addenda"].append(entry)
    write_atomic(protocol.MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    return entry


def frozen_intact():
    problems = protocol.verify()
    if problems:
        raise SystemExit("the NIR-2 freeze is not intact:\n" + "\n".join(problems))
    return json.loads(protocol.MANIFEST.read_text(encoding="utf8"))["frozen_sha256"]


def suites():
    frozen_intact()
    steps = OUTPUT / "suites/steps.json"
    log = json.loads(steps.read_text(encoding="utf8")) if steps.exists() else {}
    document = {"schema": "nir2_eval_suites", "protocol": "research/nir2_protocol.md §3",
                "frozen_sha256": json.loads(protocol.MANIFEST.read_text(encoding="utf8"))["frozen_sha256"],
                "corpora": {}}
    for corpus in INPUTS:
        checker = {}
        for name in SUITES:
            generate(corpus, name, log)
            checker[name] = check_export(corpus, name)
            build_suite(corpus, name, log)
            write_atomic(steps, json.dumps(log, ensure_ascii=False, indent=1) + "\n")
        document["corpora"][corpus] = counts(corpus, checker)
    document["steps_seconds"] = log
    write_atomic(OUTPUT / "suites/counts.json", json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    register(document)
    return document


# ---- model runs (Задача 12, 13) ------------------------------------------------------------------------------

def admitted_models(corpus):
    return [m for m in models.MODELS if runner.admitted(m, corpus)]


def run_dir(corpus, model, name):
    return OUTPUT / f"runs/{corpus}/{model}/{name}"


def run_status(directory):
    manifest = directory / "run.json"
    return json.loads(manifest.read_text(encoding="utf8"))["status"] if manifest.exists() else None


def run_model(corpus, model, kind, name, source):
    """One model on one input through nir2_run.py (GPU); a stopped run is continued with --resume."""
    directory = run_dir(corpus, model, name)
    status = run_status(directory)
    if status != "complete":
        call(["scripts/nir2_run.py", "--model", model, "--corpus", corpus, "--kind", kind, "--input", str(source),
              "--output", str(directory.relative_to(ROOT)), *(["--resume"] if status else [])])
        if run_status(directory) != "complete":
            raise SystemExit(f"{model} on {corpus} {name} stopped before the end; repeat the command to continue")
    return directory


def run_entry(directory, name):
    """The addenda record of a complete run (protocol §6): model, corpus, input, predictions hash, device, time."""
    manifest = json.loads((directory / "run.json").read_text(encoding="utf8"))
    fingerprint, invocations = manifest["fingerprint"], manifest["invocations"]
    return {"model": fingerprint["model"]["model"], "revision": fingerprint["model"]["revision"],
            "corpus": fingerprint["corpus"], "input_kind": fingerprint["input_kind"], "name": name,
            "input": manifest["input_path"], "input_sha256": fingerprint["input_sha256"],
            "path": directory.relative_to(ROOT).as_posix(), "fingerprint_sha256": manifest["fingerprint_sha256"],
            "items": manifest["items"], "pairs": manifest["pairs"],
            "predictions_sha256": manifest["predictions_sha256"], "answer_devices": manifest["answer_devices"],
            "gpu": sorted({(i["device"] or {}).get("gpu") or "none" for i in invocations}),
            "invocations": len(invocations), "model_calls": sum(i["model_calls"] for i in invocations),
            "seconds": round(sum(i["seconds"] for i in invocations), 2)}


def add_addenda(entries, task):
    """Append entries (each with "kind" and "key") unless an entry with that kind and key exists; an existing entry
    with other content stops the step: a result is registered once."""
    manifest = json.loads(protocol.MANIFEST.read_text(encoding="utf8"))
    index = {(e.get("kind"), e.get("key")): e for e in manifest["addenda"]}
    added = []
    for entry in entries:
        old = index.get((entry["kind"], entry["key"]))
        if old is not None:
            if {k: old.get(k) for k in entry} != entry:
                raise SystemExit(f"the addenda already hold a different {entry['kind']} entry {entry['key']}")
            continue
        added.append({**entry, "task": task, "recorded_at_utc": datetime.now(timezone.utc).isoformat()})
    if added:
        manifest["addenda"].extend(added)
        write_atomic(protocol.MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    return added


def share(corpus, records, field, base="tests"):
    """Ratio of two fields over the records with its bootstrap interval over the contexts of the corpus."""
    import numpy as np
    numerator, denominator = corpus.vector(records, field), corpus.vector(records, base)
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = (corpus.weights @ numerator) / (corpus.weights @ denominator)
    return {"value": round(float(numerator.sum() / denominator.sum()), metrics.DIGITS),
            "ci95": metrics.interval(draws)}


def source_metrics(corpus_name, directories, seed=metrics.SEED, count=metrics.RESAMPLES):
    """EM, F1, share of correct sources and of empty answers per admitted model on one corpus."""
    contexts, questions = set(), 0
    with (ROOT / INPUTS[corpus_name]).open(encoding="utf8") as stream:
        for line in stream:
            if line.strip():
                contexts.add(digest(json.loads(line)["context"]))
                questions += 1
    corpus = metrics.Corpus(contexts, seed, count)
    result = {"questions_in_corpus": questions, "contexts_in_corpus": len(contexts), "models": {}}
    for model, directory in directories.items():
        rows = [json.loads(l) for l in (directory / "predictions.jsonl").read_text(encoding="utf8").splitlines()]
        if len(rows) != questions:
            raise SystemExit(f"{model} on {corpus_name}: {len(rows)} predictions for {questions} questions")
        kept, dropped = metrics.admitted(rows, model, corpus_name)
        for row in kept:
            row["empty"] = float(row["source_prediction"]["empty"] or row["source_prediction"]["start"] < 0)
        record = json.loads(models.record_path(model).read_text(encoding="utf8"))
        result["models"][model] = {
            "questions": len(kept), "contexts": len({r["context_cluster"] for r in kept}),
            "dropped_excluded_contexts": dropped, "correct": sum(r["source_correct"] for r in kept),
            "em": share(corpus, kept, "source_em"), "f1": share(corpus, kept, "source_f1"),
            "correct_share": share(corpus, kept, "source_correct"), "empty_share": share(corpus, kept, "empty"),
            "abstains": record["abstains"], "finetuning_data": record["finetuning_data"],
            "may_have_seen": record["may_have_seen"], "excluded_contexts": record["excluded_contexts"],
            "predictions_sha256": digest((directory / "predictions.jsonl").read_bytes())}
    return result


def sources():
    frozen = frozen_intact()
    directories, entries = {}, []
    for corpus, path in INPUTS.items():
        directories[corpus] = {}
        for model in admitted_models(corpus):
            directory = run_model(corpus, model, "sources", "sources", path)
            directories[corpus][model] = directory
            entries.append({"kind": "run", "key": f"{corpus}/{model}/sources", **run_entry(directory, "sources")})
    add_addenda(entries, "Задача 12")
    document = {"schema": "nir2_eval_sources", "protocol": "research/nir2_protocol.md §6 (Задача 12)",
                "definitions": "research/NIR2.md §6.2-6.4: norm, EM and F1 over the source answers, correct = EM "
                               "or F1 >= 0.8; empty = empty answer or abstention",
                "bootstrap": {"unit": "source context", "resamples": metrics.RESAMPLES, "seed": metrics.SEED,
                              "interval": "percentile 95%"},
                "frozen_sha256": frozen, "corpora": {c: source_metrics(c, d) for c, d in directories.items()}}
    path = OUTPUT / "sources.json"
    write_atomic(path, json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    add_addenda([{"kind": "sources", "key": "outputs/nir2/eval/sources.json", "sha256": digest(path.read_bytes())}],
                "Задача 12")
    return document


def denominators(directory):
    """Tests and tests with a correct source per layer of one suite run (no violation counts)."""
    result = {}
    with (directory / "predictions.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            for layer in row["layers"]:
                counts = result.setdefault(layer, {"tests": 0, "source_correct": 0})
                counts["tests"] += 1
                counts["source_correct"] += bool(row["source_correct"])
    return {layer: result[layer] for layer in ("ALLOW", "DEFER", "B") if layer in result}


def gpu_budget():
    """GPU seconds of every registered run against the budget of the protocol (§6)."""
    manifest = json.loads(protocol.MANIFEST.read_text(encoding="utf8"))
    runs = [e for e in manifest["addenda"] if e.get("kind") == "run"]
    seconds = round(sum(e["seconds"] for e in runs), 2)
    limit = protocol.PROTOCOL_SETTINGS["gpu_budget_hours"]
    return {"runs": len(runs), "seconds": seconds, "hours": round(seconds / 3600, 3), "limit_hours": limit,
            "exceeded": seconds > limit * 3600, "exceeded_twice": seconds > 2 * limit * 3600}


def suite_runs():
    frozen = frozen_intact()
    counts = json.loads((OUTPUT / "suites/counts.json").read_text(encoding="utf8"))
    document = {"schema": "nir2_eval_runs", "protocol": "research/nir2_protocol.md §6 (Задача 13)",
                "frozen_sha256": frozen, "note": "denominators only; the analysis is Задача 14", "corpora": {}}
    for corpus in INPUTS:
        paths = {name: suite_dir(corpus, name) / "suite.jsonl" for name in SUITES}
        for name, path in paths.items():
            if digest(path.read_bytes()) != counts["corpora"][corpus][name]["suite_sha256"]:
                raise SystemExit(f"{path} differs from the suite registered in Задача 11")
        document["corpora"][corpus] = {}
        for model in admitted_models(corpus):
            document["corpora"][corpus][model] = {}
            for name, path in paths.items():
                directory = run_model(corpus, model, "suite", name, path.relative_to(ROOT))
                entry = run_entry(directory, name)
                add_addenda([{"kind": "run", "key": f"{corpus}/{model}/{name}", **entry}], "Задача 13")
                document["corpora"][corpus][model][name] = {
                    "path": entry["path"], "predictions_sha256": entry["predictions_sha256"],
                    "seconds": entry["seconds"], "model_calls": entry["model_calls"],
                    "layers": denominators(directory)}
    document["gpu_budget"] = gpu_budget()
    path = OUTPUT / "runs.json"
    write_atomic(path, json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    add_addenda([{"kind": "gpu_budget", "key": "Задача 13", **document["gpu_budget"]},
                 {"kind": "runs", "key": "outputs/nir2/eval/runs.json", "sha256": digest(path.read_bytes())}],
                "Задача 13")
    return document


def named_runs():
    """[(suite, run directory)] of every admitted model on both suites of both corpora; all must be complete."""
    result = []
    for corpus in INPUTS:
        for model in admitted_models(corpus):
            for name in SUITES:
                directory = run_dir(corpus, model, name)
                if run_status(directory) != "complete":
                    raise SystemExit(f"{directory} is not complete; run `nir2_eval.py runs` first")
                result.append((name, directory))
    return result


def analysis():
    from nir2 import reading
    frozen_intact()
    runs = named_runs()
    summary = OUTPUT / "summary.json"
    if not summary.exists():
        call(["scripts/nir2_summary.py", *sum((["--run", str(d.relative_to(ROOT))] for _, d in runs), []),
              "--output", str(summary.relative_to(ROOT))])
    document = reading.read(runs)
    paths = {"reading": OUTPUT / "reading.json", "hard_tests": ROOT / "outputs/nir2/hard_tests.json"}
    write_atomic(paths["reading"], metrics.dumps(reading.strip_lists(document)))
    write_atomic(paths["hard_tests"], metrics.dumps(reading.hard_tests_document(document)))
    add_addenda([{"kind": "analysis", "key": p.relative_to(ROOT).as_posix(), "sha256": digest(p.read_bytes())}
                 for p in (summary, *paths.values())], "Задача 14")
    return document


# ---- review (Задача 15) ----------------------------------------------------------------------------------------

REVIEW = OUTPUT / "review"
POOLING = ("В3 and В5 pool the reviewed (test, model) pairs of all admitted models of a corpus per layer; each pair "
           "is weighted by 1 / inclusion probability of its group (= 1 where every violation of the group is "
           "reviewed); bootstrap over the contexts; recorded before any label")


def ranked_violations(groups, seed):
    """{group: [test_id in the hash order of nir2/triage.build_packet]}."""
    from nir2 import triage
    return {key: [r["test_id"] for r in sorted(group["violations"], key=lambda r: (
        triage.order("violations", f"{r['test_id']}\n{r['model']}", seed), r["test_id"], r["model"]))]
        for key, group in groups.items()}


def review_cap(run_dirs, seed=None):
    """Protocol §7: the largest cap c <= 100 with at most 600 tests without a NIR-1 label to review; {c: tests}."""
    from nir2 import triage
    seed = seed or triage.SEED
    groups, _ = triage.violations(run_dirs)
    tests, prior = triage.suite_tests(run_dirs), triage.prior_labels()
    ranked = ranked_violations(groups, seed)
    top = protocol.PROTOCOL_SETTINGS["review_cap_per_group"]
    limit = protocol.PROTOCOL_SETTINGS["review_new_items_limit"]
    new = {}
    for cap in range(top, 0, -1):
        chosen = {t for ids in ranked.values() for t in ids[:cap]}
        new[cap] = sum(tests[t]["test_key"] not in prior for t in chosen)
        if new[cap] <= limit:
            return cap, new
    raise SystemExit("no cap keeps the tests to review within the limit")


def review_packet():
    from nir2 import triage
    frozen_intact()
    runs = [d.relative_to(ROOT) for _, d in named_runs()]
    if not (REVIEW / "key.json").exists():
        cap, new = review_cap(runs)
        counts = triage.build_packet(runs, REVIEW, cap=cap)
        if counts["to_review"] != new[cap]:
            raise SystemExit(f"the packet has {counts['to_review']} tests to review, the cap rule {new[cap]}")
    else:
        cap, new = None, None
    key = json.loads((REVIEW / "key.json").read_text(encoding="utf8"))
    entry = {"kind": "review_packet", "key": "outputs/nir2/eval/review", "seed": key["seed"], "cap": key["cap"],
             "cap_rule": "research/nir2_protocol.md §7: the largest c <= 100 with at most 600 tests to review",
             "packet_sha256": key["packet_sha256"], "key_sha256": digest((REVIEW / "key.json").read_bytes()),
             "counts": key["counts"], "pooling": POOLING,
             "groups": {name: {k: g[k] for k in ("violations", "selected", "inclusion_probability", "source_correct")}
                        for name, g in sorted(key["groups"].items())}}
    if new is not None:
        entry["tests_to_review_by_cap"] = {str(c): n for c, n in sorted(new.items(), reverse=True)}
    manifest = json.loads(protocol.MANIFEST.read_text(encoding="utf8"))
    if not any(e.get("kind") == "review_packet" for e in manifest["addenda"]):
        add_addenda([entry], "Задача 15")
    return key["cap"], key["counts"]


def review_reading():
    from nir2 import reading, triage
    frozen_intact()
    summary = triage.write_summary(REVIEW)
    key, reviews, labels = triage.read_reviews(REVIEW)
    counts = json.loads((OUTPUT / "suites/counts.json").read_text(encoding="utf8"))
    allow_sets, guard_codes, coverage = {}, {}, {}
    for corpus in INPUTS:
        allow_sets[corpus] = {n: set(layer_ids(suite_dir(corpus, n), "ALLOW")) for n in SUITES}
        removed = allow_sets[corpus]["S2"] - allow_sets[corpus]["S3"]
        with (suite_dir(corpus, "S3") / "suite.jsonl").open(encoding="utf8") as stream:
            guard_codes[corpus] = {t["test_id"]: [c for c in t["reason_codes"] if c in attachment.GUARDS]
                                   for t in map(json.loads, stream) if t["test_id"] in removed}
        overlap = counts["corpora"][corpus]["S2_S3"]
        coverage[corpus] = round(overlap["both"] / overlap["S2_allow"], metrics.DIGITS)
    document = reading.false_alarm_reading(key, labels, allow_sets, guard_codes, coverage)
    document["review"] = {"cap": key["cap"], "counts": key["counts"], "reviewer": reviews.get("reviewer"),
                          "independent": reviews.get("independent"), "procedure": reviews.get("procedure"),
                          "labels_by_origin": dict(sorted(Counter(v["origin"] for v in labels.values()).items()))}
    for corpus, data in document["corpora"].items():
        groups = summary["corpora"][corpus]["groups"]
        data["per_model"] = {name: {k: groups[name].get(k) for k in ("reviewed", "violations", "labels", "false_alarm",
                                                                      "false_alarm_bounds", "per_100_tests")}
                             for name in sorted(groups)}
        s2 = [g for name, g in groups.items() if "/S2/ALLOW/" in f"/{name}/"]
        data["model_error_types_S2"] = {
            kind: {t: sum(g[field][t] for g in s2) for t in reading.VIOLATION_TYPES}
            for kind, field in (("automatic", "model_error_types_automatic"),
                                ("reviewed", "model_error_types_reviewed"))}
    path = OUTPUT / "false_alarms.json"
    write_atomic(path, metrics.dumps(document))
    add_addenda([{"kind": "review", "key": p.relative_to(ROOT).as_posix(), "sha256": digest(p.read_bytes())}
                 for p in (REVIEW / "reviews.json", REVIEW / "summary.json", path)], "Задача 15")
    return document


# ---- conclusions (Задача 16) -----------------------------------------------------------------------------------

MAIN, TRANSFER = "sberquad_val_eval", "xquad_ru"
CONFIRMED, NOT_CONFIRMED, INSUFFICIENT = "подтверждено", "не подтверждено", "данных недостаточно"
REFUTED = "опровергнуто"  # protocol §8: an interval below 0 (REVIEW.md, finding 10; PLAN_REVIEW_FIXES.md, Задача 18)


def one_sided(verdict):
    """A claim "the difference is above 0" (protocol §8, general rule): shown -> confirmed; interval below 0 ->
    refuted; containing 0 -> not confirmed; low data -> insufficient."""
    if verdict in ("insufficient_data", "no_data"):
        return INSUFFICIENT
    return {"above_0": CONFIRMED, "below_0": REFUTED}.get(verdict, NOT_CONFIRMED)


def two_sided(verdict):
    """A claim "the values differ" (В2): an interval on either side of 0 confirms it."""
    if verdict in ("insufficient_data", "no_data"):
        return INSUFFICIENT
    return CONFIRMED if verdict in ("above_0", "below_0") else NOT_CONFIRMED


def defer_rule(verdict):
    """В5 as worded in protocol §8: above 0 -> confirmed, below 0 -> refuted, otherwise insufficient data."""
    return {"above_0": CONFIRMED, "below_0": REFUTED}.get(verdict, INSUFFICIENT)


def summary_of(verdicts):
    """One word for per-model verdicts (В4): confirmed when the majority of models of protocol §8 (В1) confirms;
    otherwise insufficient when most models lack data, else not confirmed."""
    from nir2 import reading
    counts = Counter(verdicts)
    if counts[CONFIRMED] >= reading.MAJORITY:
        return CONFIRMED
    return INSUFFICIENT if counts[INSUFFICIENT] * 2 >= len(verdicts) else NOT_CONFIRMED


def value(entry):
    return None if entry is None else {k: entry[k] for k in ("value", "ci95", "low_data") if k in entry}


def conclusions():
    from nir2 import triage
    frozen_intact()
    read = json.loads((OUTPUT / "reading.json").read_text(encoding="utf8"))["corpora"]
    fa = json.loads((OUTPUT / "false_alarms.json").read_text(encoding="utf8"))["corpora"]
    hard = json.loads((ROOT / "outputs/nir2/hard_tests.json").read_text(encoding="utf8"))["corpora"]
    key, _, labels = triage.read_reviews(REVIEW)
    questions = {}

    b1 = {"layer": "S2"}
    for corpus, data in read.items():
        b1[corpus] = {"role": data["role"],
                      "models": {m: {k: value(g[k]) for k in ("violation_rate", "consistency_rate",
                                                              "both_correct_share", "improved_rate")}
                                 for m, g in data["B1"]["models"].items()},
                      "critical": {f: data["B1"][f]["critical"] for f in ("family", "position")},
                      "low_data": {f: sorted({v for vs in data["B1"][f]["low_data"].values() for v in vs})
                                   for f in ("family", "position")}}
    critical = read[MAIN]["B1"]["family"]["critical"] + read[MAIN]["B1"]["position"]["critical"]
    b1["verdict"] = CONFIRMED if critical else NOT_CONFIRMED
    b1["verdict_of"] = "a family or position more critical by the majority rule on the main corpus"
    questions["B1"] = b1

    main = read[TRANSFER]["B2"]["main"]
    questions["B2"] = {"comparison": main["comparison"], "corpus": TRANSFER,
                       "violation_rate": value(main["violation_rate"]["difference"]),
                       "consistency_rate": value(main["consistency_rate"]["difference"]),
                       "verdict": two_sided(main["violation_rate"]["verdict"]),
                       "verdict_of": "the violation rates of the two origins differ (XQuAD only)",
                       "descriptive_sberquad": {k: value(v["violation_rate"])
                                                for k, v in read[MAIN]["B2"]["model_differences"].items()}}

    b3 = {}
    for corpus, data in fa.items():
        b3[corpus] = {"role": data["role"],
                      "false_alarm": {layer: value(data["layers"][layer].get("false_alarm"))
                                      for layer in ("S2", "S3", "D", "B", "B∖S2", "S2∖S3")},
                      "false_alarm_upper": {layer: value(data["layers"][layer].get("false_alarm_upper"))
                                            for layer in ("S2", "S3", "D", "B")},
                      "model_error": {layer: value(data["layers"][layer].get("model_error"))
                                      for layer in ("S2", "S3", "D", "B")},
                      "B - S2": value(data["differences"]["B - S2"]["false_alarm"]),
                      "S2 - S3": value(data["differences"]["S2 - S3"]["false_alarm"]),
                      "allow_vs_B": one_sided(data["reading"]["B3_allow_vs_B"]["verdict"]),
                      "guards": one_sided(data["reading"]["B3_guards"]["verdict"]),
                      "S3_recommended": data["reading"]["S3_recommended"]["recommended"]}
    b3["verdict"] = {"allow_vs_B": b3[MAIN]["allow_vs_B"], "guards": b3[MAIN]["guards"]}
    b3["verdict_of"] = {"allow_vs_B": "ALLOW lowers the false-alarm share against B (main corpus)",
                        "guards": "the attachment guards lower it (main corpus only)"}
    questions["B3"] = b3

    from nir2 import reading
    b4 = {}
    for corpus, data in read.items():
        models_b4 = data["B4"]["models"]
        b4[corpus] = {
            "models": {m: {"violations": t["violations"], "most_frequent": t["most_frequent"]["type"],
                           "difference": value(t["most_frequent"]["difference"]),
                           "verdict": one_sided(t["most_frequent"]["verdict"]),
                           "counts": {k: s["count"] for k, s in t["shares"].items()}}
                       for m, t in models_b4.items()},
            "pooled_counts": {k: sum(t["shares"][k]["count"] for t in models_b4.values())
                              for k in reading.VIOLATION_TYPES}}
    b4["verdict"] = summary_of([v["verdict"] for v in b4[MAIN]["models"].values()])
    b4["verdict_of"] = "a most frequent automatic type per model (summary over the models of the main corpus)"
    questions["B4"] = b4

    questions["B5"] = {c: {"D - S2": value(fa[c]["differences"]["D - S2"]["false_alarm"]),
                           "false_alarm": {layer: value(fa[c]["layers"][layer].get("false_alarm"))
                                           for layer in ("S2", "D")},
                           "verdict": defer_rule(fa[c]["reading"]["B5_defer_vs_allow"]["verdict"])}
                       for c in fa}
    questions["B5"]["verdict"] = questions["B5"][MAIN]["verdict"]
    questions["B5"]["verdict_of"] = "DEFER carries a higher false-alarm share than ALLOW (main corpus)"

    b6 = {}
    for corpus, data in read.items():
        b6[corpus] = {}
        for layer in ("S2", "B"):
            listed = hard[corpus][layer]["list"]
            reviewed = [labels[h["test_id"]]["label"] for h in listed if h["test_id"] in labels]
            b6[corpus][layer] = {k: data["B6"][layer][k] for k in ("tests", "count", "share", "by_family",
                                                                    "by_position", "by_models_violated")}
            b6[corpus][layer]["reviewed"] = {"tests": len(reviewed), "labels": dict(sorted(Counter(reviewed).items()))}
    b6["verdict"] = CONFIRMED if any(b6[MAIN][layer]["count"] for layer in ("S2", "B")) else NOT_CONFIRMED
    b6["verdict_of"] = "tests violated by at least two models exist (main corpus)"
    questions["B6"] = b6

    families = {}
    for corpus in INPUTS:
        with (suite_dir(corpus, "S2") / "suite.jsonl").open(encoding="utf8") as stream:
            family = {t["test_id"]: t["primary"]["family"] for t in map(json.loads, stream)}
        counts = {}
        for group in key["groups"].values():
            if (group["corpus"], group["suite"], group["layer"]) == (corpus, "S2", "ALLOW"):
                for item in group["items"]:
                    counts.setdefault(family[item["test_id"]], Counter())[labels[item["test_id"]]["label"]] += 1
        families[corpus] = {f: dict(sorted(c.items())) for f, c in sorted(counts.items())}
    document = {"schema": "nir2_conclusions", "protocol": "research/nir2_protocol.md §8",
                "mapping": {"one_sided": "above_0 -> подтверждено; below_0 -> опровергнуто; not shown -> не "
                                         "подтверждено; low data -> данных недостаточно",
                            "two_sided (В2)": "above_0 or below_0 -> подтверждено; not shown -> не подтверждено",
                            "В5": "above_0 -> подтверждено; below_0 -> опровергнуто; otherwise -> данных "
                                  "недостаточно (as worded in the protocol)",
                            "В1": "подтверждено when a pair passes the majority rule on the main corpus",
                            "В4": "per model one_sided; the question: подтверждено when at least 3 models confirm, "
                                  "данных недостаточно when at least half lack data, else не подтверждено",
                            "В6": "подтверждено when there are hard tests on the main corpus"},
                "main_corpus": MAIN, "transfer_corpus": TRANSFER, "independent_labels": False,
                "questions": questions, "S2_reviewed_violations_by_family": families}
    path = OUTPUT / "conclusions.json"
    write_atomic(path, metrics.dumps(document))
    add_addenda([{"kind": "conclusions", "key": "outputs/nir2/eval/conclusions.json",
                  "sha256": digest(path.read_bytes())}], "Задача 16")
    return document


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["suites", "sources", "runs", "analysis", "packet", "review", "conclusions"])
    command = cli.parse_args().command
    if command == "conclusions":
        document = conclusions()
        q = document["questions"]
        print(json.dumps({"B1": q["B1"]["verdict"], "B2": q["B2"]["verdict"], "B3": q["B3"]["verdict"],
                          "B4": q["B4"]["verdict"], "B5": q["B5"]["verdict"], "B6": q["B6"]["verdict"]},
                         ensure_ascii=False, indent=1))
        return
    if command == "packet":
        cap, counts = review_packet()
        print(json.dumps({"cap": cap, **counts}, ensure_ascii=False))
        return
    if command == "review":
        document = review_reading()
        print(json.dumps({c: {"reading": {k: v.get("reading") for k, v in d["reading"].items()},
                              "false_alarm": {layer: (v.get("false_alarm") or {}).get("value")
                                              for layer, v in d["layers"].items()}}
                          for c, d in document["corpora"].items()}, ensure_ascii=False, indent=1))
        return
    if command == "analysis":
        document = analysis()
        print(json.dumps({c: {"B1_family": d["B1"]["family"]["critical"], "B1_position": d["B1"]["position"]["critical"],
                              "B2": d["B2"].get("main", {}).get("reading"),
                              "B4": {m: v["most_frequent"]["reading"] for m, v in d["B4"]["models"].items()},
                              "B6": {layer: v["count"] for layer, v in d["B6"].items()}}
                          for c, d in document["corpora"].items()}, ensure_ascii=False, indent=1))
        return
    if command == "runs":
        document = suite_runs()
        print(json.dumps({"gpu_budget": document["gpu_budget"],
                          **{c: {m: {n: {"seconds": r["seconds"], "S2_layers": r["layers"]} if n == "S2" else
                                     {"seconds": r["seconds"]} for n, r in v.items()} for m, v in data.items()}
                             for c, data in document["corpora"].items()}}, ensure_ascii=False, indent=1))
        return
    if command == "sources":
        document = sources()
        print(json.dumps({c: {m: {k: v[k]["value"] for k in ("em", "f1", "correct_share", "empty_share")}
                              for m, v in data["models"].items()} for c, data in document["corpora"].items()},
                         ensure_ascii=False, indent=1))
        return
    document = suites()
    print(json.dumps({c: {"S2": {layer: v["S2"]["layers"][layer]["tests"] for layer in ("ALLOW", "DEFER", "B")},
                          "S3_allow": v["S3"]["layers"]["ALLOW"]["tests"], "S2_not_S3": v["S2_S3"]["S2_not_S3"],
                          "checker_records": {n: v[n]["checker"]["records"] for n in SUITES},
                          "build_errors": {n: v[n]["build_errors"] for n in SUITES}}
                      for c, v in document["corpora"].items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
