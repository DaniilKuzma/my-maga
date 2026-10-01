"""Regression of the NIR-3 adapter (PLAN_NIR3.md, Задача 3; research/NIR3.md §11).

runs [--device cuda] — the adapter of NIR-3 (nir3/adapter.py) on the sources and the S2 suites of NIR-2 for the
    admitted models: sberquad_val_eval and xquad_ru (four models of the main experiment and the control model),
    E (the four models) and E_A (the control model). The NIR-2 runner (nir2.runner.run) is called with the NIR-3
    reader, identity and cache (outputs/nir3/cache/), so the code, cache and results of NIR-2 stay untouched.
    The inputs must be those of the NIR-2 runs (input hash of their fingerprint).
    -> outputs/nir3/regression/runs/<corpus>/<model>/<sources|S2>/, outputs/nir3/regression/runs.json
analysis — counts only, no text is printed or written:
    * every distinct (context, question) pair: changed answer (text, start, end, empty) among all pairs, pairs in
      one window and pairs with overflow; pairs with overflow split by whether the gold answer was seen by the
      NIR-2 adapter (user decision 01.10.2026);
    * the layers ALLOW, DEFER, B of the S2 suites: tests, correct sources, violations and rates before / after
      (no relabelling);
    * the revision's estimate: violations of NIR-2 whose gold answer on the test lies beyond the part of the test
      context seen by the NIR-2 adapter;
    * the 74 sound hard tests of NIR-2 revalidated with the new answers.
    -> outputs/nir3/regression/summary.json, outputs/nir3/hard_tests_revalidated.json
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
from nir2 import models, oracle, runner
from nir3 import adapter
from scripts.audit_sberquad import canonical, digest, write_atomic

OUTPUT = ROOT / "outputs/nir3/regression"
CACHE = ROOT / "outputs/nir3/cache"
HARD_SOUND = ROOT / "outputs/nir2/hard_tests_sound.json"
HARD_REVALIDATED = ROOT / "outputs/nir3/hard_tests_revalidated.json"
TYDIQA_E = ROOT / "outputs/nir2/extension/data_manifest.json"
E = "sberquad_train_free"
MAIN_EVAL = ("mbert_squad1", "xlmr_large_squad2", "mdeberta_squad2", "mbert_tydiqa")
MAIN_XQUAD = ("mbert_squad1", "xlmr_large_squad2", "mdeberta_squad2", "xlmr_large_sberquad")
EVAL_RUNS, EXT_RUNS = "outputs/nir2/eval/runs", "outputs/nir2/extension/runs"
# corpus key -> corpus field of the records, inputs, admitted models with the directory of their NIR-2 runs
CORPORA = {
    "sberquad_val_eval": {
        "corpus": "sberquad_val_eval", "sources": "data/sberquad_val_eval.jsonl",
        "suite": "outputs/nir2/eval/suites/sberquad_val_eval/S2/suite.jsonl",
        "models": {**{m: f"{EVAL_RUNS}/sberquad_val_eval/{m}" for m in MAIN_EVAL},
                   "mdeberta_ctrl": f"{EXT_RUNS}/sberquad_val_eval/mdeberta_ctrl"}},
    "xquad_ru": {
        "corpus": "xquad_ru", "sources": "data/xquad_ru.jsonl", "suite": "outputs/nir2/eval/suites/xquad_ru/S2/suite.jsonl",
        "models": {**{m: f"{EVAL_RUNS}/xquad_ru/{m}" for m in MAIN_XQUAD},
                   "mdeberta_ctrl": f"{EXT_RUNS}/xquad_ru/mdeberta_ctrl"}},
    "E": {
        "corpus": E, "sources": "data/sberquad_train_free.jsonl",
        "suite": "outputs/nir2/extension/suites/sberquad_train_free/S2/suite.jsonl",
        "models": {m: f"{EXT_RUNS}/sberquad_train_free/{m}" for m in MAIN_EVAL}},
    "E_A": {
        "corpus": E, "sources": "outputs/nir2/extension/suites/sberquad_train_free_a/sources.jsonl",
        "suite": "outputs/nir2/extension/suites/sberquad_train_free_a/suite.jsonl",
        "models": {"mdeberta_ctrl": f"{EXT_RUNS}/sberquad_train_free_a/mdeberta_ctrl"}},
}
KINDS = ("sources", "S2")
LAYERS = ("ALLOW", "DEFER", "B")
# hard tests (research/NIR2.md §6.7) are defined over the models of the experiment of each corpus
HARD_MODELS = {"sberquad_val_eval": MAIN_EVAL, "xquad_ru": MAIN_XQUAD, E: MAIN_EVAL}
HARD_KEYS = {"sberquad_val_eval": "sberquad_val_eval", "xquad_ru": "xquad_ru", E: "E"}


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def input_of(key, kind):
    spec = CORPORA[key]
    return spec["sources"] if kind == "sources" else spec["suite"]


def run_dir(key, model, kind):
    return OUTPUT / "runs" / key / model / kind


def old_dir(key, model, kind):
    return ROOT / CORPORA[key]["models"][model] / kind


def identity(name):
    """The model part of the cache key and fingerprint: as in NIR-2, with the settings of the NIR-3 adapter and the
    hash of its code."""
    return {**runner.model_identity(name), "settings_sha256": adapter.settings_sha256(),
            "adapter": "nir3/adapter.py", "adapter_sha256": digest((ROOT / "nir3/adapter.py").read_bytes())}


def planned():
    return [(key, model, kind) for key, spec in CORPORA.items() for model in spec["models"] for kind in KINDS]


# ---- runs --------------------------------------------------------------------------------------------------

def check_inputs():
    """Every input is the input of the NIR-2 run it is compared with."""
    problems = []
    for key, model, kind in planned():
        old = json.loads((old_dir(key, model, kind) / "run.json").read_text(encoding="utf8"))
        if old["status"] != "complete":
            problems.append(f"{key}/{model}/{kind}: NIR-2 run not complete")
        if digest((ROOT / input_of(key, kind)).read_bytes()) != old["fingerprint"]["input_sha256"]:
            problems.append(f"{key}/{model}/{kind}: input differs from the NIR-2 run")
        if old["fingerprint"]["corpus"] != CORPORA[key]["corpus"]:
            problems.append(f"{key}/{model}/{kind}: corpus differs from the NIR-2 run")
    if problems:
        raise SystemExit("\n".join(problems))


def runs(device="cuda"):
    check_inputs()
    path = OUTPUT / "runs.json"
    document = json.loads(path.read_text(encoding="utf8")) if path.exists() else {
        "schema": "nir3_regression_runs", "adapter_settings_sha256": adapter.settings_sha256(), "runs": {}}
    info = models.device_info(device)
    for key, model, kind in planned():
        label, output = f"{key}/{model}/{kind}", run_dir(key, model, kind)
        manifest_path = output / "run.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf8"))["status"] == "complete":
            continue
        manifest = runner.run(ROOT / input_of(key, kind), "suite" if kind == "S2" else "sources", output,
                              identity(model), lambda m=model: adapter.Reader(m, device), CORPORA[key]["corpus"],
                              resume=manifest_path.exists(), cache_dir=CACHE, device_info=info)
        if manifest["status"] != "complete":
            raise SystemExit(f"{label}: run stopped ({manifest['invocations'][-1].get('stopped_by')})")
        document["runs"][label] = {
            "corpus": CORPORA[key]["corpus"], "model": model, "kind": kind, "input": input_of(key, kind),
            "input_sha256": manifest["fingerprint"]["input_sha256"], "path": relative(output),
            "predictions_sha256": manifest["predictions_sha256"],
            "seconds": round(sum(i["seconds"] for i in manifest["invocations"]), 2),
            "model_calls": sum(i["model_calls"] for i in manifest["invocations"]),
            "devices": sorted({str((i["device"] or {}).get("device")) for i in manifest["invocations"]}),
            "peak_vram_mb": max((i["peak_vram_mb"] or 0) for i in manifest["invocations"])}
        document["gpu_seconds"] = round(sum(r["seconds"] for r in document["runs"].values()), 1)
        write_atomic(path, json.dumps(document, ensure_ascii=False, indent=1) + "\n")
        print(label, document["runs"][label]["seconds"], "s", flush=True)
    return document


# ---- analysis ----------------------------------------------------------------------------------------------

def iter_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def read_jsonl(path):
    return list(iter_jsonl(path))


def span(prediction):
    return prediction["text"], prediction["start"], prediction["end"], prediction["empty"]


def excluded_contexts(key, model):
    """Context hashes left out of the metrics of a model, as in NIR-2 (research/NIR2.md §9, extension protocol §5)."""
    excluded = set(models.spec_of(model)["excluded_contexts"].get(CORPORA[key]["corpus"], []))
    if model == "mbert_tydiqa" and CORPORA[key]["corpus"] == E:
        excluded |= set(json.loads(TYDIQA_E.read_text(encoding="utf8"))["tydiqa_on_E"]["excluded_contexts_sha256"])
    return excluded


def pairs_of(key):
    """Distinct (context, question) pairs of the sources and the suite of a corpus key with their gold answers:
    {pair_key: (context, question, [(text, start)])}, and for each record the pair keys it needs."""
    pairs, sources, tests = {}, [], []

    def add(context, question, golds):
        pair = digest(canonical([digest(context), digest(question)]))
        pairs.setdefault(pair, (context, question, golds))
        return pair

    for row in iter_jsonl(ROOT / CORPORA[key]["sources"]):
        sources.append(add(row["context"], row["question"],
                           list(zip(row["answers"]["text"], row["answers"]["answer_start"]))))
    for test in iter_jsonl(ROOT / CORPORA[key]["suite"]):
        source = test["source"]
        tests.append((add(source["context"], test["question"],
                          list(zip(source["answers"]["text"], source["answers"]["answer_start"]))),
                      add(test["new_context"], test["question"], [(a["text"], a["start"]) for a in test["mapped_answers"]])))
    return pairs, sources, tests


def geometry(tokenizer, pairs, batch=256):
    """{pair_key: (windows of the NIR-3 adapter, last context character seen by the NIR-2 adapter, context cut)}."""
    s = models.SETTINGS
    result, items = {}, list(pairs.items())
    for begin in range(0, len(items), batch):
        part = items[begin:begin + batch]
        questions, contexts = [p[1][1] for p in part], [p[1][0] for p in part]
        full = tokenizer(questions, contexts, truncation=False, return_offsets_mapping=True, verbose=False)
        old = tokenizer(questions, contexts, truncation="only_second", max_length=s["max_length"], stride=s["stride"],
                        return_overflowing_tokens=True, return_offsets_mapping=True)
        seen = {}
        for window, owner in enumerate(old["overflow_to_sample_mapping"]):
            ends = [o[1] for o, q in zip(old["offset_mapping"][window], old.sequence_ids(window)) if q == 1]
            seen[owner] = max([seen.get(owner, 0)] + ends)
        for i, (pair, (context, _, _)) in enumerate(part):
            prefix, question, middle, tokens, suffix = adapter.layout(full.sequence_ids(i))
            budget = s["max_length"] - (len(prefix) + len(question) + len(middle) + len(suffix))
            windows = len(adapter.window_spans(len(tokens), budget, s["stride"]))
            result[pair] = (windows, seen.get(i, 0), seen.get(i, 0) < len(context.rstrip()))
    return result


def gold_seen(golds, seen):
    """The gold answer was seen by the NIR-2 adapter: some gold annotation ends within the part of the context it
    saw (the measure of scripts/nir2_train.py::coverage)."""
    return any(start + len(text) <= seen for text, start in golds)


def tokenizer_of(name):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(models.model_dir(name))


def bucket():
    return {"pairs": 0, "changed": 0}


def compare_pairs(key, model, pairs, sources, tests, geometry_of):
    """Changed answers per distinct pair, from the NIR-2 and NIR-3 prediction files."""
    answers = {}
    for kind in KINDS:
        old = read_jsonl(old_dir(key, model, kind) / "predictions.jsonl")
        new = read_jsonl(run_dir(key, model, kind) / "predictions.jsonl")
        if len(old) != len(new):
            raise SystemExit(f"{key}/{model}/{kind}: different numbers of records")
        for index, (a, b) in enumerate(zip(old, new)):
            ident = "id" if kind == "sources" else "test_id"
            if a[ident] != b[ident]:
                raise SystemExit(f"{key}/{model}/{kind}: records out of order")
            if kind == "sources":
                needed = [(sources[index], "source_prediction")]
            else:
                needed = [(tests[index][0], "source_prediction"), (tests[index][1], "test_prediction")]
            for pair, field in needed:
                answers.setdefault(pair, (span(a[field]), span(b[field])))
    result = {"pairs": bucket(), "single_window": bucket(), "overflow": bucket(),
              "overflow_gold_seen_by_nir2": bucket(), "overflow_gold_seen_context_cut": bucket(),
              "overflow_gold_not_seen_by_nir2": bucket(), "max_windows": 0}
    for pair, (old, new) in answers.items():
        windows, seen, cut = geometry_of[pair]
        changed = int(old != new)
        groups = ["pairs", "single_window" if windows == 1 else "overflow"]
        if windows > 1:
            if gold_seen(pairs[pair][2], seen):
                groups.append("overflow_gold_seen_by_nir2")
                if cut:
                    groups.append("overflow_gold_seen_context_cut")
            else:
                groups.append("overflow_gold_not_seen_by_nir2")
        for group in groups:
            result[group]["pairs"] += 1
            result[group]["changed"] += changed
        result["max_windows"] = max(result["max_windows"], windows)
    return result


def layer_counts(key, model):
    """Tests, correct sources and violations of the S2 layers before (NIR-2) and after (NIR-3), as in NIR-2:
    records of excluded contexts left out."""
    excluded = excluded_contexts(key, model)
    old = read_jsonl(old_dir(key, model, "S2") / "predictions.jsonl")
    new = read_jsonl(run_dir(key, model, "S2") / "predictions.jsonl")
    counts = {layer: Counter() for layer in LAYERS}
    for a, b in zip(old, new):
        if a["context_cluster"] in excluded:
            continue
        for layer in a["layers"]:
            c = counts[layer]
            c["tests"] += 1
            c["source_correct_nir2"] += a["source_correct"]
            c["source_correct_nir3"] += b["source_correct"]
            c["violations_nir2"] += a["violation"]
            c["violations_nir3"] += b["violation"]
            c["violation_kept"] += a["violation"] and b["violation"]
            c["violation_removed"] += a["violation"] and not b["violation"]
            c["violation_added"] += b["violation"] and not a["violation"]
    result = {}
    for layer, c in counts.items():
        entry = {k: c[k] for k in ("tests", "source_correct_nir2", "source_correct_nir3", "violations_nir2",
                                   "violations_nir3", "violation_kept", "violation_removed", "violation_added")}
        for side in ("nir2", "nir3"):
            denominator = entry[f"source_correct_{side}"]
            entry[f"rate_{side}"] = round(entry[f"violations_{side}"] / denominator, 4) if denominator else None
        result[layer] = entry
    return result, len([a for a in old if a["context_cluster"] in excluded])


def beyond_window(key, model, tests, pairs, geometry_of):
    """The revision's estimate: violations of NIR-2 by layer, and those whose gold answer on the test lies beyond the
    part of the test context seen by the NIR-2 adapter (every gold annotation ends there).
    Violations in the contexts excluded for the model are counted apart (they are not in the NIR-2 metrics)."""
    excluded = excluded_contexts(key, model)
    counts = {layer: Counter() for layer in LAYERS}
    for (_, test_pair), record in zip(tests, read_jsonl(old_dir(key, model, "S2") / "predictions.jsonl")):
        if not record["violation"]:
            continue
        beyond = not gold_seen(pairs[test_pair][2], geometry_of[test_pair][1])
        prefix = "excluded_context_" if record["context_cluster"] in excluded else ""
        for layer in record["layers"]:
            counts[layer][prefix + "violations"] += 1
            counts[layer][prefix + "answer_beyond_nir2_window"] += beyond
    return {layer: {k: c[k] for k in ("violations", "answer_beyond_nir2_window", "excluded_context_violations",
                                      "excluded_context_answer_beyond_nir2_window")} for layer, c in counts.items()}


def revalidate_hard_tests():
    """The sound hard tests of NIR-2 with the new answers: kept if a violation for at least two models of the
    experiment of the corpus among those with a correct source (research/NIR2.md §6.7)."""
    document = json.loads(HARD_SOUND.read_text(encoding="utf8"))
    tests, kept = [], []
    for corpus, part in document["corpora"].items():
        key, wanted = HARD_KEYS[corpus], {t["test_id"]: t for t in part["list"]}
        verdicts = {t: {"nir2": [], "nir3": [], "source_correct_nir3": [], "overflow": [], "gold_not_seen": []}
                    for t in wanted}
        pairs = {r["test_id"]: (r["new_context"], r["question"], [(a["text"], a["start"]) for a in r["mapped_answers"]])
                 for r in iter_jsonl(ROOT / CORPORA[key]["suite"]) if r["test_id"] in wanted}
        for model in HARD_MODELS[corpus]:
            for test_id, (windows, seen, _) in geometry(tokenizer_of(model), pairs).items():
                if windows > 1:
                    verdicts[test_id]["overflow"].append(model)
                if not gold_seen(pairs[test_id][2], seen):
                    verdicts[test_id]["gold_not_seen"].append(model)
            excluded = excluded_contexts(key, model)
            old = read_jsonl(old_dir(key, model, "S2") / "predictions.jsonl")
            new = read_jsonl(run_dir(key, model, "S2") / "predictions.jsonl")
            for a, b in zip(old, new):
                if a["test_id"] in wanted and a["context_cluster"] not in excluded:
                    v = verdicts[a["test_id"]]
                    if a["violation"]:
                        v["nir2"].append(model)
                    if b["violation"]:
                        v["nir3"].append(model)
                    if b["source_correct"]:
                        v["source_correct_nir3"].append(model)
        for test_id, test in wanted.items():
            v = verdicts[test_id]
            if sorted(v["nir2"]) != sorted(test["violated_models"]):
                raise SystemExit(f"{corpus}: hard test {test_id[:12]} does not reproduce from the NIR-2 predictions")
            entry = {"test_id": test_id, "test_key": test["test_key"], "corpus": corpus, "family": test["family"],
                     "position": test["position"], "status": test["status"], "layers": test["layers"],
                     "label_from": test["label_from"], "violated_models_nir2": sorted(v["nir2"]),
                     "violated_models_nir3": sorted(v["nir3"]), "source_correct_models_nir3": sorted(v["source_correct_nir3"]),
                     "test_overflow_models": sorted(v["overflow"]),
                     "test_gold_not_seen_by_nir2_models": sorted(v["gold_not_seen"]), "kept": len(v["nir3"]) >= 2}
            tests.append(entry)
            if entry["kept"]:
                kept.append(test_id)
    by_corpus = {}
    for entry in tests:
        c = by_corpus.setdefault(entry["corpus"], Counter())
        c["sound_nir2"] += 1
        c["kept"] += entry["kept"]
        c["in_S2"] += "S2" in entry["layers"]
        c["kept_in_S2"] += entry["kept"] and "S2" in entry["layers"]
    return {"schema": "nir3_hard_tests_revalidated",
            "definition": "a sound hard test of NIR-2 (outputs/nir2/hard_tests_sound.json: a violation for at least two "
                          "models with a correct source, review label model_error, independent: false) that is still a "
                          "violation for at least two of the same models with the NIR-3 adapter (nir3/adapter.py); "
                          "models of the experiment of each corpus, mbert_tydiqa without its excluded contexts",
            "source": relative(HARD_SOUND), "source_sha256": digest(HARD_SOUND.read_bytes()),
            "models": {c: list(m) for c, m in HARD_MODELS.items()}, "total": len(tests), "kept": len(kept),
            "by_corpus": {c: dict(v) for c, v in sorted(by_corpus.items())}, "kept_test_ids": sorted(kept),
            "tests": sorted(tests, key=lambda t: (t["corpus"], t["test_id"]))}


def analysis():
    summary = {"schema": "nir3_regression_summary", "adapter_settings_sha256": adapter.settings_sha256(),
               "nir2_settings_sha256": models.settings_sha256(),
               "runs": relative(OUTPUT / "runs.json"), "runs_sha256": digest((OUTPUT / "runs.json").read_bytes()),
               "changed": "an answer differs in text, start, end or emptiness; pairs are distinct (context, question)",
               "gold_seen": "some gold annotation ends within the part of the context seen by the NIR-2 adapter",
               "corpora": {}}
    totals = {"pairs": Counter(), "beyond": {layer: Counter() for layer in LAYERS}}
    for key, spec in CORPORA.items():
        pairs, sources, tests = pairs_of(key)
        entry = {"pairs": len(pairs), "models": {}}
        for model in spec["models"]:
            geometry_of = geometry(tokenizer_of(model), pairs)
            changed = compare_pairs(key, model, pairs, sources, tests, geometry_of)
            layers, dropped = layer_counts(key, model)
            beyond = beyond_window(key, model, tests, pairs, geometry_of)
            entry["models"][model] = {"answers": changed, "layers": layers, "dropped_excluded_tests": dropped,
                                      "nir2_violations_beyond_window": beyond}
            for group, value in changed.items():
                if isinstance(value, dict):
                    totals["pairs"][f"{group}/pairs"] += value["pairs"]
                    totals["pairs"][f"{group}/changed"] += value["changed"]
            for layer, c in beyond.items():
                totals["beyond"][layer].update(c)
            print(key, model, {g: v for g, v in changed.items()}, flush=True)
        summary["corpora"][key] = entry
    summary["totals"] = {"answers": dict(totals["pairs"]),
                         "nir2_violations_beyond_window": {k: dict(v) for k, v in totals["beyond"].items()}}
    write_atomic(OUTPUT / "summary.json", json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    hard = revalidate_hard_tests()
    write_atomic(HARD_REVALIDATED, json.dumps(hard, ensure_ascii=False, indent=1) + "\n")
    print("hard tests kept", hard["kept"], "of", hard["total"], hard["by_corpus"], flush=True)
    return summary, hard


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["runs", "analysis"])
    cli.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = cli.parse_args(argv)
    if args.command == "runs":
        runs(models.pick_device(args.device))
    else:
        analysis()


if __name__ == "__main__":
    main()
