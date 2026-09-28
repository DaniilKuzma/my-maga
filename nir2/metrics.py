"""Metrics of NIR-2 (PLAN_NIR2.md, Задача 6; definitions research/NIR2.md §6.3-6.7, user decisions of 27.09.2026).

- violation_rate = violations / tests with source_correct; consistency_rate = consistent / all tests; mean EM and F1
  on the test and on the source; mean degradation (F1_test - F1_source); divergence types (§6.5, revised
  28.09.2026) of violations (types 3-6) and of all inconsistent pairs (six types, summing to the inconsistent
  count); improved_rate = improved / pairs with an incorrect source (descriptive); both_correct_share =
  both_correct / inconsistent pairs (how much harmless boundary variation inflates inconsistency).
- Intervals: bootstrap over clusters = source contexts (context_cluster), percentile 2.5-97.5; the same resampling
  matrix of a corpus serves every model, suite, layer, family and position, so differences are paired.
- A group with fewer than LOW_DATA tests with source_correct is marked "low_data": its interval is not read.
- A model enters only the corpora it is admitted to; contexts in its excluded_contexts are dropped (§9).
- hard tests (§6.7): violation for at least two models among those with source_correct on the test.
- false alarms (§6.6, §6.9 p. 2): three shares of the reviewed violations summing to 1, bounds, per 100 tests.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import json
from pathlib import Path

from nir2 import models, oracle

SEED = 20260924        # as in NIR-1; the protocol of Задача 10 fixes it
RESAMPLES = 10000
LOW_DATA = 20
DIGITS = 4
DIVERGENCES = oracle.DIVERGENCES  # §6.5, revised 28.09.2026
MEASURES = {"violation_rate": ("violation", "source_correct"), "consistency_rate": ("consistent", "tests"),
            "improved_rate": ("improved", "source_incorrect"), "both_correct_share": ("both_correct", "inconsistent"),
            "test_em": ("test_em", "tests"), "test_f1": ("test_f1", "tests"), "source_em": ("source_em", "tests"),
            "source_f1": ("source_f1", "tests"), "degradation": ("degradation", "tests")}
DENOMINATOR_COUNTS = {"violation_rate": "source_correct", "improved_rate": "source_incorrect",
                      "both_correct_share": "inconsistent"}  # low_data is judged on these counts
# Fields computed from a prediction record (§6.5 revised): improved pairs among pairs with an incorrect source;
# both_correct pairs among inconsistent pairs.
DERIVED = {"tests": lambda r: 1.0, "source_incorrect": lambda r: float(not r["source_correct"]),
           "inconsistent": lambda r: float(not r["consistent"]),
           "improved": lambda r: float(r["divergence"] == "improved"),
           "both_correct": lambda r: float(r["divergence"] == "both_correct")}


def resamples(contexts, seed=SEED, count=RESAMPLES):
    """Context multiplicities, one row per resample (the NIR-1 function, scripts/main_experiment.py)."""
    from scripts.main_experiment import resamples as nir1_resamples
    return nir1_resamples(contexts, seed=seed, count=count)


def interval(values):
    import numpy as np
    finite = values[np.isfinite(values)]
    if not len(finite):
        return None
    low, high = np.percentile(finite, [2.5, 97.5])
    return [round(float(low), DIGITS), round(float(high), DIGITS)]


class Corpus:
    """Context index and resampling matrix of one corpus."""

    def __init__(self, contexts, seed=SEED, count=RESAMPLES):
        self.contexts = sorted(contexts)
        self.position = {c: i for i, c in enumerate(self.contexts)}
        self.weights = resamples(self.contexts, seed, count)

    def vector(self, records, field):
        import numpy as np
        index = np.array([self.position[r["context_cluster"]] for r in records], dtype=np.int64)
        get = DERIVED.get(field, lambda r: float(r[field]))
        values = np.array([get(r) for r in records])
        return np.bincount(index, weights=values, minlength=len(self.contexts)) if len(records) else \
            np.zeros(len(self.contexts))


def group(corpus, records):
    """Metrics of one group of prediction records and the resampled ratios (kept for paired differences)."""
    import numpy as np
    counts = {"tests": len(records), "contexts": len({r["context_cluster"] for r in records}),
              "source_correct": sum(r["source_correct"] for r in records),
              "violations": sum(r["violation"] for r in records),
              "inconsistent": sum(not r["consistent"] for r in records),
              "source_incorrect": sum(not r["source_correct"] for r in records),
              "improved": sum(r["divergence"] == "improved" for r in records),
              "both_correct": sum(r["divergence"] == "both_correct" for r in records)}
    result, draws = dict(counts), {}
    vectors = {}
    for name, (num, den) in MEASURES.items():
        for field in (num, den):
            if field not in vectors:
                vectors[field] = corpus.vector(records, field)
        total = vectors[den].sum()
        if not total:
            result[name] = None
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            draws[name] = (corpus.weights @ vectors[num]) / (corpus.weights @ vectors[den])
        entry = {"value": round(float(vectors[num].sum() / total), DIGITS), "ci95": interval(draws[name])}
        if counts[DENOMINATOR_COUNTS.get(name, "tests")] < LOW_DATA:
            entry["low_data"] = True
        result[name] = entry
    violations = Counter(r["divergence"] for r in records if r["violation"])
    inconsistent = Counter(r["divergence"] for r in records if not r["consistent"])
    if set(violations) - set(DIVERGENCES[2:]) or set(inconsistent) - set(DIVERGENCES):
        raise ValueError("a violation or an inconsistent pair without a §6.5 type")
    result["divergence_of_violations"] = {k: violations[k] for k in DIVERGENCES[2:]}
    result["divergence_of_inconsistent"] = {k: inconsistent[k] for k in DIVERGENCES}
    return result, draws


def difference(a, b, draws_a, draws_b, name):
    """b - a of one measure on the same resampling; None when either side is missing."""
    if a.get(name) is None or b.get(name) is None or name not in draws_a or name not in draws_b:
        return None
    entry = {"value": round(b[name]["value"] - a[name]["value"], DIGITS),
             "ci95": interval(draws_b[name] - draws_a[name])}
    if a[name].get("low_data") or b[name].get("low_data"):
        entry["low_data"] = True
    return entry


def differences(groups, draws, names=("violation_rate", "consistency_rate")):
    """{'b - a': {measure: difference}} for every pair of keys of `groups` (sorted order)."""
    return {f"{b} - {a}": {n: difference(groups[a], groups[b], draws[a], draws[b], n) for n in names}
            for a, b in combinations(sorted(groups), 2)}


def admitted(records, model, corpus):
    """Records of a model on a corpus it is admitted to, without its excluded contexts; (records, dropped)."""
    spec = models.spec_of(model)
    field = {"sberquad_val_eval": "sberquad_metrics", "sberquad_val_dev": "sberquad_metrics",
             "xquad_ru": "xquad_metrics"}.get(corpus)
    if field and not spec[field]:
        return [], len(records)
    excluded = set(spec["excluded_contexts"].get(corpus, []))
    kept = [r for r in records if r["context_cluster"] not in excluded]
    return kept, len(records) - len(kept)


def hard_tests(records_by_model):
    """§6.7: tests with a violation for at least two models among those with source_correct."""
    by_test = {}
    for model, records in records_by_model.items():
        for r in records:
            entry = by_test.setdefault(r["test_id"], {"test_id": r["test_id"], "family": r["family"],
                                                      "position": r["position"], "status": r["status"],
                                                      "layers": r["layers"], "source_correct_models": [],
                                                      "violated_models": []})
            if r["source_correct"]:
                entry["source_correct_models"].append(model)
            if r["violation"]:
                entry["violated_models"].append(model)
    hard = [e for e in by_test.values() if len(e["violated_models"]) >= 2]
    for e in hard:
        e["source_correct_models"].sort()
        e["violated_models"].sort()
    return sorted(hard, key=lambda e: e["test_id"])


def false_alarms(rows, corpus, violations_total, source_correct_total, draws_out=None):
    """§6.6 with §6.9 p. 2 for one (layer, model): rows = reviewed violations {context_cluster, label}; labels
    model_error / transformation_defect / source_defect / ambiguous. Shares of model error, false alarm (defect of
    the transformation or of the source) and ambiguous sum to 1 over all reviewed violations; bounds [false;
    false + ambiguous]; per 100 tests with source_correct, scaled by the inverse inclusion probability
    (reviewed / all violations), lower estimate with the upper one in brackets."""
    import numpy as np
    labels = {"model_error": ("model_error",), "false_alarm": ("transformation_defect", "source_defect"),
              "ambiguous": ("ambiguous",)}
    if any(r["label"] not in sum(labels.values(), ()) for r in rows):
        raise ValueError("unknown review label")
    reviewed = len(rows)
    if not reviewed:
        return {"reviewed": 0, "violations": violations_total}
    base = corpus.vector(rows, "tests")
    result, draws = {"reviewed": reviewed, "violations": violations_total,
                     "labels": dict(sorted(Counter(r["label"] for r in rows).items()))}, {}
    for name, members in labels.items():
        flagged = [dict(r, hit=1.0 if r["label"] in members else 0.0) for r in rows]
        num = corpus.vector(flagged, "hit")
        with np.errstate(invalid="ignore", divide="ignore"):
            draws[name] = (corpus.weights @ num) / (corpus.weights @ base)
        result[name] = {"value": round(float(num.sum() / reviewed), DIGITS), "ci95": interval(draws[name])}
    upper = draws["false_alarm"] + draws["ambiguous"]
    if draws_out is not None:  # resampled shares for paired differences (same corpus matrix)
        draws_out.update(draws, false_alarm_upper=upper)
    result["false_alarm_bounds"] = {"lower": result["false_alarm"], "upper": {
        "value": round(result["false_alarm"]["value"] + result["ambiguous"]["value"], DIGITS), "ci95": interval(upper)}}
    scale = violations_total / reviewed
    false, amb = result["labels"].get("transformation_defect", 0) + result["labels"].get("source_defect", 0), \
        result["labels"].get("ambiguous", 0)
    if source_correct_total:
        result["per_100_tests"] = {"lower": round(100 * false * scale / source_correct_total, 2),
                                   "upper": round(100 * (false + amb) * scale / source_correct_total, 2),
                                   "inclusion_probability": round(reviewed / violations_total, DIGITS)}
    return result


# ---- summary -----------------------------------------------------------------------------------------------

def read_run(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "run.json").read_text(encoding="utf8"))
    if manifest["status"] != "complete":
        raise ValueError(f"{directory}: the run is not complete")
    if manifest["fingerprint"]["input_kind"] != "suite":
        raise ValueError(f"{directory}: a source run has no tests")
    records = [json.loads(l) for l in (directory / "predictions.jsonl").read_text(encoding="utf8").splitlines()]
    suite_file = Path(manifest["input_path"]).parent / "suite.json"
    suite = json.loads(suite_file.read_text(encoding="utf8")) if suite_file.exists() else {}
    return {"path": directory.as_posix(), "model": manifest["fingerprint"]["model"]["model"],
            "corpus": manifest["fingerprint"]["corpus"], "suite": suite.get("suite") or "other",
            "predictions_sha256": manifest["predictions_sha256"], "input_sha256": manifest["fingerprint"]["input_sha256"],
            "records": records}


def summarize(run_dirs, seed=SEED, count=RESAMPLES):
    """summary.json of complete suite runs: corpus -> suite -> layer -> model (+ families, positions), paired
    differences between models, families, layers and suites, hard tests."""
    runs = [read_run(d) for d in run_dirs]
    keys = [(r["corpus"], r["suite"], r["model"]) for r in runs]
    if len(set(keys)) != len(keys):
        raise ValueError("two runs of one model on one suite")
    summary = {"schema": "nir2_summary", "definitions": "research/NIR2.md §6.2-6.7",
               "bootstrap": {"unit": "source context", "resamples": count, "seed": seed, "interval": "percentile 95%",
                             "low_data_below_source_correct": LOW_DATA},
               "runs": [{k: r[k] for k in ("path", "model", "corpus", "suite", "predictions_sha256", "input_sha256")}
                        for r in sorted(runs, key=lambda r: r["path"])], "corpora": {}}
    for corpus_name in sorted({r["corpus"] for r in runs}):
        corpus_runs = [r for r in runs if r["corpus"] == corpus_name]
        kept = {}
        dropped = {}
        for r in corpus_runs:
            kept[(r["suite"], r["model"])], dropped[f"{r['suite']}/{r['model']}"] = admitted(r["records"], r["model"],
                                                                                              corpus_name)
        corpus = Corpus({x["context_cluster"] for records in kept.values() for x in records}, seed, count)
        out = {"contexts": len(corpus.contexts), "records_dropped_by_admission": dict(sorted(dropped.items())),
               "suites": {}}
        layer_draws = {}
        for suite_name in sorted({s for s, _ in kept}):
            suite_out = {"layers": {}, "layer_differences": {}}
            for layer in ("ALLOW", "DEFER", "B"):
                groups, draws, per_model = {}, {}, {}
                for (s, model), records in sorted(kept.items()):
                    if s != suite_name:
                        continue
                    members = [x for x in records if layer in x["layers"]]
                    if not members:
                        continue
                    groups[model], draws[model] = group(corpus, members)
                    layer_draws[(suite_name, layer, model)] = (groups[model], draws[model])
                    per_model[model] = members
                    for field in ("family", "position"):
                        values = sorted({x[field] for x in members})
                        parts = {v: group(corpus, [x for x in members if x[field] == v]) for v in values}
                        groups[model][f"by_{field}"] = {v: p[0] for v, p in parts.items()}
                        if field == "family":
                            groups[model]["family_differences"] = differences(
                                {v: p[0] for v, p in parts.items()}, {v: p[1] for v, p in parts.items()})
                if groups:
                    hard = hard_tests(per_model)
                    suite_out["layers"][layer] = {
                        "models": groups, "model_differences": differences(groups, draws),
                        "hard_tests": {"count": len(hard),
                                       "by_family": dict(sorted(Counter(h["family"] for h in hard).items())),
                                       "by_position": dict(sorted(Counter(h["position"] for h in hard).items())),
                                       "tests": hard}}
            for model in sorted({m for s, m in kept if s == suite_name}):
                present = {layer: layer_draws[(suite_name, layer, model)] for layer in ("ALLOW", "DEFER", "B")
                           if (suite_name, layer, model) in layer_draws}
                if "ALLOW" in present:
                    suite_out["layer_differences"][model] = {
                        f"{layer} - ALLOW": {n: difference(present["ALLOW"][0], present[layer][0], present["ALLOW"][1],
                                                           present[layer][1], n)
                                             for n in ("violation_rate", "consistency_rate")}
                        for layer in ("DEFER", "B") if layer in present}
            out["suites"][suite_name] = suite_out
        suites = sorted(out["suites"])
        out["suite_differences"] = {
            f"{b} - {a}": {f"{layer}/{model}": {n: difference(layer_draws[(a, layer, model)][0],
                                                              layer_draws[(b, layer, model)][0],
                                                              layer_draws[(a, layer, model)][1],
                                                              layer_draws[(b, layer, model)][1], n)
                                                for n in ("violation_rate", "consistency_rate")}
                           for layer in ("ALLOW",) for model in sorted({m for _, _, m in layer_draws})
                           if (a, layer, model) in layer_draws and (b, layer, model) in layer_draws}
            for a, b in combinations(suites, 2)}
        summary["corpora"][corpus_name] = out
    return summary


def dumps(summary):
    """Byte-reproducible JSON text of a summary."""
    return json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=1) + "\n"
