"""The error rate on the valid tests in the program (PLAN_VALIDITY.md, Задача 8; the definitions — research/validity.md §19).

A run with the setting `validity` has a packet of two samples: violating tests and tests without a violation of every layer
(nir4/review.py). Once every item has a label and the key is opened, `of_run` turns the labels into the error rate on the
valid tests θ of all layers and of ALLOW, in the three readings of the labels, and into the passport of the generator — the
shares of valid tests by layer. The estimator is validity/estimate.py; nothing of it is repeated here: `rates` only turns the
samples and the labels into its input and names its output. `rates` knows nothing of a run, so the check against Задача 5
(tests/test_nir4_valid_rate.py) gives it the stored answers and labels of that experiment.
"""
from __future__ import annotations

from collections import Counter
import json

import numpy as np

import validity
from nir4 import pipeline, registry, review
from validity import estimate as e

CODE = ("nir4/valid_rate.py", "validity/__init__.py", "validity/estimate.py")
READINGS = ("main", "second", "check")  # §19.2: the order of the words unusual — the norm (main) or a defect; «ambiguous» valid
SHARES = {"violations": "a", "others": "c", "all": "b"}  # the passport (§19.4): the shares of validity/estimate.py::layer_shares
DIGITS = 6


def valid(label, reading):
    """Whether a label {label, word_order} says that the test is valid in a reading (§19.2)."""
    if label["label"] == "sound":
        return reading != "second" or label[review.WORD_ORDER] == "usual"
    return reading == "check" and label["label"] == "ambiguous"


def rates(pairs, weights, labels, resamples=validity.RESAMPLES, seed=validity.SEEDS["bootstrap"]):
    """pairs — {(model, test): (context, layer, violation)} of one model with a correct source; weights — {test: 1 / the
    probability of its inclusion} of the labelled tests; labels — {test: {label, word_order}}. Returns {"sets": {S: {pairs,
    violations, labelled and valid tests of the two samples, "theta": {reading: entry}}}, "layers": {layer: the same counts,
    "valid_share": {what: {reading: entry}}}}; an entry is {"value", "ci95"}, or {"value": None, "refused": reasons} —
    «мало данных» in place of the number (§3, §9.1, §19.4)."""
    samples = [{p: weights[p[1]] for p, (_, _, violation) in pairs.items() if p[1] in weights and bool(violation) == broken}
               for broken in (True, False)]
    out = {"sets": {s: {"theta": {}} for s in e.SETS}, "layers": {g: {"valid_share": {k: {} for k in SHARES}} for g in validity.LAYERS}}
    for reading in READINGS:
        counts = e.count(pairs, *samples, {t: valid(label, reading) for t, label in labels.items()})
        result = e.estimate(counts, "percentile", resamples=resamples, seed=seed)
        for s in e.SETS:
            out["sets"][s]["theta"][reading] = entry(result["point"][f"theta_{s}"], result["interval"][f"theta_{s}"],
                                                     result["refused"][s])
        total = sum(b.sum(0) for b in counts.blocks)
        rng = np.random.default_rng(seed)
        point, draws = (e.layer_shares(t) for t in (total, sum(e.resample(b, resamples, rng) for b in counts.blocks)))
        for i, g in enumerate(validity.LAYERS):
            for what, share in SHARES.items():
                value = float(point[share][i])
                few = few_labels(counts.labels[0, :, i], what, value)
                bounds = None if few else e.interval(value, draws[share][:, i], "percentile", True)
                out["layers"][g]["valid_share"][what][reading] = entry(value, bounds, few)
        if reading == "main":
            for s, layers in e.SETS.items():
                out["sets"][s].update(tally(total, counts.labels, list(layers)))
            for i, g in enumerate(validity.LAYERS):
                out["layers"][g].update(tally(total, counts.labels, [i]))
    return out


def tally(total, labels, layers):
    """The pairs and the violations of some layers, the labelled and the valid tests among them in the two samples."""
    violations, others = (int(total[e.MASS, sample, layers].sum()) for sample in (e.BROKEN, e.OTHER))
    of = lambda what: {name: int(labels[what, sample, layers].sum()) for name, sample in  # noqa: E731
                       zip(review.SAMPLES, (e.BROKEN, e.OTHER))}
    return {"pairs": violations + others, "violations": violations, "labelled": of(0), "valid": of(1)}


def few_labels(labelled, what, value):
    """The reasons for «мало данных» of a share of the passport (§19.4)."""
    broken, other = (int(n) for n in labelled)
    if what == "violations":
        few = [f"labelled violations: {broken} < {validity.LOW_DATA}"] if broken < validity.LOW_DATA else []
    else:
        few = [f"labelled tests without a violation: {other} < {validity.LOW_DATA}"] if other < validity.LOW_DATA else []
    return few or ([] if np.isfinite(value) else ["the share is not defined"])


def entry(value, bounds, refused):
    if refused or bounds is None or value is None:
        return {"value": None, "refused": list(refused) or ["the value is not defined"]}
    return {"value": float(value), "ci95": [float(x) for x in bounds]}


def rounded(value):
    if isinstance(value, float):
        return round(value, DIGITS)
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    return [rounded(v) for v in value] if isinstance(value, list) else value


def annotators(labels):
    """[{"reviewer", "labels", "independent"}] of the labels: who made them is always printed next to the numbers (§19.5)."""
    counts = Counter((label["reviewer"], label["independent"]) for label in labels.values())
    return [{"reviewer": name, "labels": n, "independent": independent} for (name, independent), n in sorted(counts.items())]


def of_run(run):
    """The document `validity` of the reading of a run with the packet of two samples: the state of its labels and, once the
    key is opened, the numbers of `rates`."""
    s, directory = run.settings, run.stage("packet").dir
    labels, missing = review.read_labels(directory)
    state = {"definitions": "research/validity.md §19", "labelled": len(labels), "missing": len(missing),
             "annotators": annotators(labels), "example": any(x["reviewer"] == review.EXAMPLE for x in labels.values())}
    if missing:
        return {"status": "labels_incomplete", **state}
    if not (directory / "key_opened.json").exists():
        return {"status": "key_not_opened", **state}
    if not labels:  # no test with a correct source: an empty packet
        return {"status": "no_tests", **state}
    key = json.loads((directory / "key.json").read_text(encoding="utf8"))
    chosen = [item for item in key["items"] if item["selected"]]
    weight = {g: v["items"] / v["selected"] for g, v in key["groups"].items() if v["selected"]}
    pairs = e.read_pairs(pipeline.records_of(run.stage("test").dir / "run/predictions.jsonl"),
                         registry.excluded_contexts(s["model"], s["corpus"]))
    numbers = rates(pairs, {i["state_id"]: weight[i["group"]] for i in chosen},
                    {i["state_id"]: labels[i["review_item"]] for i in chosen}, s["bootstrap"]["resamples"], s["bootstrap"]["seed"])
    return {"status": "complete", **state, "bootstrap": dict(s["bootstrap"]), **rounded(numbers)}
