"""Reading rules of the main experiment for В1, В2, В4, В6 (PLAN_NIR2.md, Задача 14; research/nir2_protocol.md §8).

The rules were fixed before the data; this module applies them mechanically to complete suite runs.
- A paired difference is "above_0" / "below_0" only when its 95% interval lies on one side of 0 and neither side is
  low_data; an interval containing 0 is "not_shown"; a low_data side gives "insufficient_data".
- Layers (protocol §3): S2 = ALLOW of the suite S2, S3 = ALLOW of the suite S3, D = DEFER of S2, B = B of S2.
- В1 (layer S2; sberquad_val_eval is the main corpus, xquad_ru the transfer check): per model, paired differences
  of violation rates between families and between positions of the primary derivation; f is more critical than g
  when f - g is above_0 for at least MAJORITY of the admitted models of the corpus. Low-data families and positions
  are listed, not compared.
- В2 (read on xquad_ru only): xlmr_large_sberquad - xlmr_large_squad2, violation rate (main) and consistency rate
  on layer S2; the other pairs descriptive; the share of empty answers on the tests.
- В4: shares of the automatic types among the violations of each model on layer S2 with intervals; the most frequent
  type is read when the difference between its share and the share of the second type is above_0.
- В6 (layers S2 and B): hard tests (§6.7), their share among the tests of the layer, families and positions.
The corpus resampling matrix is built exactly as in metrics.summarize, so the intervals are those of summary.json.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations

from nir2 import metrics

MAJORITY = 3                                            # "не меньше 3 из 4" admitted models (protocol §8, В1)
MAIN_B2 = ("xlmr_large_sberquad", "xlmr_large_squad2")  # the main comparison of В2: first - second
B2_CORPUS = "xquad_ru"
LAYERS = {"S2": ("S2", "ALLOW"), "S3": ("S3", "ALLOW"), "D": ("S2", "DEFER"), "B": ("S2", "B")}
VIOLATION_TYPES = metrics.DIVERGENCES[2:]
DESCRIBED = ("violation_rate", "consistency_rate", "both_correct_share", "improved_rate")


def verdict(entry):
    if entry is None:
        return "no_data"
    if entry.get("low_data"):
        return "insufficient_data"
    low, high = entry["ci95"]
    return "above_0" if low > 0 else "below_0" if high < 0 else "not_shown"


def minus(a, b, name):
    """a - b of one measure; a and b are (group, draws) of metrics.group on one resampling."""
    return metrics.difference(b[0], a[0], b[1], a[1], name)


def load(named_runs, seed=metrics.SEED, count=metrics.RESAMPLES):
    """{corpus: (Corpus, {(suite, model): admitted records})}; named_runs = [(suite name, run directory)]."""
    runs = []
    for name, directory in named_runs:
        run = metrics.read_run(directory)
        if run["suite"] not in ("other", name):
            raise ValueError(f"{directory}: the run is on {run['suite']}, not {name}")
        runs.append({**run, "suite": name})
    corpora = {}
    for corpus_name in sorted({r["corpus"] for r in runs}):
        kept = {}
        for r in runs:
            if r["corpus"] == corpus_name:
                if (r["suite"], r["model"]) in kept:
                    raise ValueError("two runs of one model on one suite")
                kept[(r["suite"], r["model"])] = metrics.admitted(r["records"], r["model"], corpus_name)[0]
        contexts = {x["context_cluster"] for records in kept.values() for x in records}
        corpora[corpus_name] = (metrics.Corpus(contexts, seed, count), kept)
    return corpora


def layer_records(kept, layer):
    suite, status = LAYERS[layer]
    return {model: [x for x in records if status in x["layers"]] for (s, model), records in sorted(kept.items())
            if s == suite}


def brief(group):
    """Counts and the described measures of a metrics.group result."""
    keys = ("tests", "contexts", "source_correct", "violations", "inconsistent", "source_incorrect", "improved",
            "both_correct")
    return {**{k: group[k] for k in keys}, **{m: group[m] for m in DESCRIBED}}


def compare(corpus, per_model, field, measure="violation_rate"):
    """В1 rule for one field (family or position): per model the groups, the low-data values and the paired
    differences f - g (f < g in sorted order); per pair the number of models with the difference above or below 0."""
    models = sorted(per_model)
    groups, low = {}, {}
    for model in models:
        values = sorted({x[field] for x in per_model[model]})
        groups[model] = {v: metrics.group(corpus, [x for x in per_model[model] if x[field] == v]) for v in values}
        low[model] = sorted(v for v, (g, _) in groups[model].items() if g[measure] is None or g[measure].get("low_data"))
    values = sorted({v for model in models for v in groups[model]})
    pairs = {}
    for f, g in combinations(values, 2):
        per = {}
        for model in models:
            if f in groups[model] and g in groups[model]:
                entry = minus(groups[model][f], groups[model][g], measure)
            else:
                entry = None
            per[model] = {"difference": entry, "verdict": verdict(entry)}
        above = sorted(m for m, e in per.items() if e["verdict"] == "above_0")
        below = sorted(m for m, e in per.items() if e["verdict"] == "below_0")
        reading = f"{f} more critical than {g}" if len(above) >= MAJORITY else \
            f"{g} more critical than {f}" if len(below) >= MAJORITY else "not shown by the majority"
        pairs[f"{f} - {g}"] = {"models": per, "above_0": above, "below_0": below, "reading": reading}
    return {"groups": {m: {v: brief(p[0]) for v, p in groups[m].items()} for m in models},
            "low_data": low, "pairs": pairs,
            "critical": sorted(p["reading"] for p in pairs.values() if p["reading"] != "not shown by the majority")}


def share(corpus, records, hit):
    """Share of records with hit(record) and its interval over the contexts of the corpus."""
    import numpy as np
    flagged = [dict(r, hit=float(hit(r))) for r in records]
    numerator, denominator = corpus.vector(flagged, "hit"), corpus.vector(records, "tests")
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = (corpus.weights @ numerator) / (corpus.weights @ denominator)
    value = float(numerator.sum() / denominator.sum()) if len(records) else None
    entry = {"count": int(numerator.sum()), "of": len(records),
             "value": round(value, metrics.DIGITS) if value is not None else None, "ci95": metrics.interval(draws)}
    if len(records) < metrics.LOW_DATA:
        entry["low_data"] = True
    return entry, draws


def empty(record):
    return record["test_prediction"]["empty"] or record["test_prediction"]["start"] < 0


def types(corpus, records):
    """В4 for one model on one layer: automatic types of the violations with intervals and the most frequent type;
    the six types of the inconsistent pairs (descriptive)."""
    violations = [r for r in records if r["violation"]]
    shares, draws = {}, {}
    for kind in VIOLATION_TYPES:
        shares[kind], draws[kind] = share(corpus, violations, lambda r, k=kind: r["divergence"] == k)
    order = sorted(VIOLATION_TYPES, key=lambda k: (-shares[k]["count"], VIOLATION_TYPES.index(k)))
    top, second = order[0], order[1]
    difference = None
    if violations:
        difference = {"value": round(shares[top]["value"] - shares[second]["value"], metrics.DIGITS),
                      "ci95": metrics.interval(draws[top] - draws[second])}
        if len(violations) < metrics.LOW_DATA:
            difference["low_data"] = True
    inconsistent = [r for r in records if not r["consistent"]]
    counts = Counter(r["divergence"] for r in inconsistent)
    return {"violations": len(violations), "shares": shares,
            "most_frequent": {"type": top, "second": second, "difference": difference, "verdict": verdict(difference),
                              "reading": f"{top} is the most frequent" if verdict(difference) == "above_0" else
                              "the most frequent type is not shown"},
            "inconsistent": {"pairs": len(inconsistent),
                             "types": {k: {"count": counts[k],
                                           "share": round(counts[k] / len(inconsistent), metrics.DIGITS)
                                           if inconsistent else None} for k in metrics.DIVERGENCES}}}


def hard(per_model):
    """В6 for one layer: hard tests (§6.7), their share among the tests of the layer, families and positions."""
    tests = {x["test_id"] for records in per_model.values() for x in records}
    found = metrics.hard_tests(per_model)
    return {"tests": len(tests), "count": len(found),
            "share": round(len(found) / len(tests), metrics.DIGITS) if tests else None,
            "exists": bool(found),
            "by_family": dict(sorted(Counter(h["family"] for h in found).items())),
            "by_position": dict(sorted(Counter(h["position"] for h in found).items())),
            "by_models_violated": dict(sorted(Counter(len(h["violated_models"]) for h in found).items())),
            "list": found}


def read(named_runs, seed=metrics.SEED, count=metrics.RESAMPLES):
    """reading.json of the main experiment: В1, В2, В4, В6 per corpus by the rules of protocol §8."""
    result = {"schema": "nir2_reading", "protocol": "research/nir2_protocol.md §8",
              "rule": "a difference is read only when its 95% interval lies on one side of 0 and no side is low_data",
              "majority": MAJORITY, "corpora": {}}
    for corpus_name, (corpus, kept) in load(named_runs, seed, count).items():
        s2 = layer_records(kept, "S2")
        groups = {m: metrics.group(corpus, records) for m, records in s2.items()}
        out = {"role": "main" if corpus_name == "sberquad_val_eval" else "transfer check",
               "models": sorted(s2)}
        out["B1"] = {"layer": "S2", "models": {m: brief(g[0]) for m, g in groups.items()},
                     "family": compare(corpus, s2, "family"), "position": compare(corpus, s2, "position")}
        model_pairs = {f"{a} - {b}": {n: minus(groups[a], groups[b], n) for n in ("violation_rate", "consistency_rate")}
                       for a, b in combinations(sorted(groups), 2)}
        empty_answers = {m: share(corpus, records, empty)[0] for m, records in s2.items()}
        b2 = {"read": corpus_name == B2_CORPUS, "layer": "S2", "model_differences": model_pairs,
              "empty_test_answers": empty_answers}
        first, second = MAIN_B2
        if first in groups and second in groups:
            main = {n: minus(groups[first], groups[second], n) for n in ("violation_rate", "consistency_rate")}
            b2["main"] = {"comparison": f"{first} - {second}",
                          **{n: {"difference": e, "verdict": verdict(e)} for n, e in main.items()}}
            v = verdict(main["violation_rate"])
            b2["main"]["reading"] = {"above_0": f"difference shown: the violation rate is higher for {first}",
                                     "below_0": f"difference shown: the violation rate is lower for {first}",
                                     "not_shown": "difference not shown",
                                     "insufficient_data": "insufficient data"}[v]
        out["B2"] = b2
        out["B4"] = {"layer": "S2", "models": {m: types(corpus, records) for m, records in s2.items()}}
        out["B6"] = {layer: hard(layer_records(kept, layer)) for layer in ("S2", "B")}
        result["corpora"][corpus_name] = out
    return result


def hard_tests_document(reading):
    """outputs/nir2/hard_tests.json: the hard tests of layers S2 and B per corpus (a basis for NIR-3)."""
    return {"schema": "nir2_hard_tests", "definition": "research/NIR2.md §6.7: a violation for at least two models "
                                                       "among the models with a correct source on the test",
            "corpora": {c: {layer: {"tests": d["B6"][layer]["tests"], "count": d["B6"][layer]["count"],
                                    "list": d["B6"][layer]["list"]} for layer in ("S2", "B")}
                        for c, d in reading["corpora"].items()}}


def strip_lists(reading):
    """reading.json without the hard test lists (they live in hard_tests.json)."""
    import copy
    document = copy.deepcopy(reading)
    for data in document["corpora"].values():
        for layer in data["B6"].values():
            layer.pop("list")
    return document
