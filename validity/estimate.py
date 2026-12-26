"""The error rate of a model on the valid tests of a generated set, with an interval (research/validity.md §2, §3, §9.1).

The decisions of the generator are the strata. Labels are spent separately on the violations and on the other pairs of each
layer; every pair of a labelled test carries the same label, so contexts are resampled with all their pairs and labels.

The counts live in arrays of the shape (..., 3, 2, 3): what (MASS — pairs, LABELLED — weight of the labelled pairs, VALID —
weight of the valid ones) × sample (BROKEN — violations, OTHER — the second sample) × layer (validity.LAYERS). The second
sample is drawn from the pairs without a violation (`clean`, §2.4) or, as in the labels of НИР-1, from all pairs (`all`).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

import validity

MASS, LABELLED, VALID = range(3)
BROKEN, OTHER = range(2)
SETS = {"ALLOW": (0,), "all": (0, 1, 2)}  # the sets of layers S of the document
SHARES = tuple(f"{q}_{s}" for q in ("naive", "theta", "numerator", "blind") for s in SETS)
GAPS = ("gap_naive", "gap_corrected", "gap_blind", "h1_minus", "h1_plus", "h1b_minus", "h1b_plus")
OTHERS = ("false_alarms_ALLOW", "false_alarms_all", "recall_ALLOW")
DESIGNS = {"layers": None, "outcome": ((0, 1, 2), (3, 4, 5)), "subset": ((0, 1, 2, 3, 4, 5),)}  # cells labelled together
MIN_VALID_BROKEN = 10  # §9.1
Z = 1.959963984540054
METHODS = ("percentile", "normal")


def _ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(a / b)


def quantities(t, second="clean", design="layers"):
    """All quantities of §2 from the totals t (..., 3, 2, 3); nan where a cell has pairs and no labels."""
    t = np.asarray(t, float)
    if second not in ("clean", "all") or (second == "all" and design != "layers"):
        raise ValueError((second, design))
    mass, labelled = t[..., MASS, :, :], t[..., LABELLED, :, :]
    if DESIGNS[design]:
        shape = mass.shape
        mass, labelled = mass.reshape(*shape[:-2], 6).copy(), labelled.reshape(*shape[:-2], 6).copy()
        for cells in DESIGNS[design]:
            for a in (mass, labelled):
                a[..., cells] = a[..., cells].sum(-1, keepdims=True)
        mass, labelled = mass.reshape(shape), labelled.reshape(shape)
    with np.errstate(invalid="ignore"):
        valid = np.where(mass > 0, _ratio(mass, labelled) * t[..., VALID, :, :], 0.0)
    broken = t[..., MASS, BROKEN, :]
    pairs = t[..., MASS, OTHER, :] + (broken if second == "clean" else 0)
    errors, good = valid[..., BROKEN, :], valid[..., OTHER, :] + (valid[..., BROKEN, :] if second == "clean" else 0)
    blind = np.where(pairs > 0, broken * _ratio(good, pairs), 0.0)
    q = {}
    for name, s in SETS.items():
        n, v, e, b, z = (x[..., list(s)].sum(-1) for x in (pairs, broken, errors, good, blind))
        q[f"naive_{name}"], q[f"theta_{name}"], q[f"numerator_{name}"] = _ratio(v, n), _ratio(e, b), _ratio(e, n)
        q[f"blind_{name}"], q[f"false_alarms_{name}"] = _ratio(z, b), 1 - _ratio(e, v)
    q["recall_ALLOW"] = _ratio(errors[..., 0], errors.sum(-1))
    for gap, name in (("gap_naive", "naive"), ("gap_corrected", "theta"), ("gap_blind", "blind")):
        q[gap] = q[f"{name}_all"] - q[f"{name}_ALLOW"]
    q["h1_minus"], q["h1_plus"] = q["gap_naive"] / 2 - q["gap_corrected"], q["gap_naive"] / 2 + q["gap_corrected"]
    q["h1b_minus"], q["h1b_plus"] = q["gap_blind"] - q["gap_corrected"], q["gap_blind"] + q["gap_corrected"]
    return q


def layer_shares(t):
    """a — valid among the violations of a layer, c — among its other pairs, b — among all of them (§2.4) from the totals t
    (..., 3, 2, 3) with a second sample drawn from the pairs without a violation; nan where a share is not defined."""
    t = np.asarray(t, float)
    a, c = (_ratio(t[..., VALID, s, :], t[..., LABELLED, s, :]) for s in (BROKEN, OTHER))
    mass = t[..., MASS, :, :]
    part = lambda s, share: np.where(mass[..., s, :] > 0, mass[..., s, :] * share, 0.0)
    return {"a": a, "c": c, "b": _ratio(part(BROKEN, a) + part(OTHER, c), mass.sum(-2))}


def resample(block, resamples, rng, chunk=10):
    """Totals of `resamples` bootstrap samples of the contexts of a block (contexts, ..., 3, 2, 3). The chunk does not change the
    numbers; a small one stays in the cache of a core, which is several times faster with many processes."""
    n = len(block)
    flat, out = np.asarray(block, float).reshape(n, -1), []
    for start in range(0, resamples, chunk):
        size = min(chunk, resamples - start)
        draw = rng.integers(0, n, (size, n)) + np.arange(size)[:, None] * n
        out.append(np.bincount(draw.ravel(), minlength=size * n).reshape(size, n).astype(float) @ flat)
    return np.concatenate(out).reshape(resamples, *np.shape(block)[1:])


def interval(point, draws, method, log):
    """95 % interval: percentiles of the resamples, or the normal one with their deviation (of the logarithm for a share)."""
    if method not in METHODS:
        raise ValueError(method)
    draws = draws[np.isfinite(draws)]
    if method == "percentile":
        return tuple(float(x) for x in np.percentile(draws, [2.5, 97.5]))
    if not log:
        s = Z * draws.std(ddof=1)
        return float(point - s), float(point + s)
    if point <= 0:
        return float("nan"), float("nan")
    s = Z * np.log(draws[draws > 0]).std(ddof=1)
    return float(point * np.exp(-s)), float(point * np.exp(s))


def refusals(t, tests, second="clean"):
    """{S: reasons not to read the interval} (§3, §9.1); t — totals, tests — labelled and valid distinct tests (2, 2, 3)."""
    out = {}
    for name, s in SETS.items():
        s, reasons = list(s), []
        broken = t[MASS, BROKEN, s].sum()
        pairs = t[MASS, OTHER, s].sum() + (broken if second == "clean" else 0)
        if pairs < validity.LOW_DATA:
            reasons.append(f"pairs with a correct source: {pairs:g} < {validity.LOW_DATA}")
        if ((t[MASS][:, s] > 0) & (t[LABELLED][:, s] == 0)).any():
            reasons.append("a layer has pairs and no labels")
        if tests[1, OTHER, s].sum() < validity.LOW_DATA:
            reasons.append(f"valid tests in the second sample: {tests[1, OTHER, s].sum():g} < {validity.LOW_DATA}")
        if tests[0, BROKEN, s].sum() < validity.LOW_DATA and (tests[2, BROKEN, s] < t[MASS, BROKEN, s]).any():
            reasons.append(f"labelled violations: {tests[0, BROKEN, s].sum():g} < {validity.LOW_DATA}, not all of them")
        if tests[1, BROKEN, s].sum() < MIN_VALID_BROKEN:
            reasons.append(f"valid violations: {tests[1, BROKEN, s].sum():g} < {MIN_VALID_BROKEN}")
        out[name] = reasons
    return out


@dataclass
class Counts:
    """Blocks of contexts resampled separately (labels of other contexts are a block of their own) and the counts of labels:
    labels[0] — distinct labelled tests, labels[1] — distinct valid tests, labels[2] — labelled pairs."""
    blocks: list
    labels: np.ndarray = field(default_factory=lambda: np.zeros((3, 2, 3)))
    second: str = "clean"


def count(pairs, broken, other, labels, second="clean", other_contexts=None, apart=True):
    """pairs — {(model, test): (context, layer, violation)} with a correct source; broken, other — {(model, test): weight} of
    the two samples; labels — {test: valid}. other_contexts — {test: (context, layer)} when the second sample was not drawn from
    the pairs (then the keys of `other` need not be pairs); its contexts are a separate block, or with apart=False the same
    contexts as those of the pairs."""
    index, seen = [{}, {}], defaultdict(set)
    rows, result = [[], []], Counts([], second=second)

    def add(block, context, what, sample, layer, value):
        rows[block].append((index[block].setdefault(context, len(index[block])), what * 6 + sample * 3 + layer, value))

    for context, layer, violation in pairs.values():
        g = validity.LAYERS.index(layer)
        if violation:
            add(0, context, MASS, BROKEN, g, 1)
        if second == "all" or not violation:
            add(0, context, MASS, OTHER, g, 1)
    for sample, chosen in ((BROKEN, broken), (OTHER, other)):
        for (model, test), weight in chosen.items():
            foreign = sample == OTHER and other_contexts is not None
            block = int(foreign and apart)
            if foreign:
                context, layer = other_contexts[test]
            else:
                context, layer, violation = pairs[model, test]
                if (sample == BROKEN) != bool(violation) and (sample == BROKEN or second == "clean"):
                    raise ValueError(f"the pair {model}, {test} is not in the frame of its sample")
            if not weight > 0:
                raise ValueError(f"weight {weight} of {model}, {test}")
            g, valid = validity.LAYERS.index(layer), bool(labels[test])
            add(block, context, LABELLED, sample, g, weight)
            if valid:
                add(block, context, VALID, sample, g, weight)
            seen[sample, g].add((test, valid))
            result.labels[2, sample, g] += 1
    for (sample, g), tests in seen.items():
        result.labels[0, sample, g], result.labels[1, sample, g] = len(tests), sum(v for _, v in tests)
    for block in (0, 1):
        if index[block]:
            a = np.zeros((len(index[block]), 18))
            i, j, value = zip(*rows[block])
            np.add.at(a, (np.array(i), np.array(j)), value)
            result.blocks.append(a.reshape(-1, 3, 2, 3))
    return result


def estimate(counts, method="percentile", gap_method=None, resamples=validity.RESAMPLES, seed=validity.SEEDS["bootstrap"]):
    """{"point": {quantity: value | None}, "interval": {quantity: (low, high) | None}, "refused": {S: reasons},
    "unseen": {layer: ...}}. An interval is None where the set of its quantity is refused."""
    total = sum(b.sum(0) for b in counts.blocks)
    point = {k: float(v) for k, v in quantities(total, counts.second).items()}
    rng = np.random.default_rng(seed)
    draws = quantities(sum(resample(b, resamples, rng) for b in counts.blocks), counts.second)
    refused = refusals(total, counts.labels, counts.second)
    for name in SETS:
        if np.mean(~np.isfinite(draws[f"theta_{name}"])) > 0.01:
            refused[name].append("the rate is undefined in more than 1 % of the resamples")
    out = {"point": {k: v if np.isfinite(v) else None for k, v in point.items()}, "interval": {}, "refused": refused}
    for k, v in point.items():
        sets = [s for s in SETS if k.endswith("_" + s)] if k in SHARES + OTHERS and k != "recall_ALLOW" else list(SETS)
        if k.startswith("naive") or k == "gap_naive":  # no labels are needed
            bad = any(r.startswith("pairs") for s in sets for r in refused[s])
        else:
            bad = any(refused[s] for s in sets)
        log = k in SHARES
        way = method if log or k in OTHERS else gap_method or method
        out["interval"][k] = None if bad or not np.isfinite(v) else interval(v, draws[k], way, log)
    n = counts.labels
    out["unseen"] = {g: {"labelled": int(n[0, BROKEN, i]), "valid_share_up_to": min(1.0, 3 / n[0, BROKEN, i])}
                     for i, g in enumerate(validity.LAYERS) if n[0, BROKEN, i] and not n[1, BROKEN, i]}
    return out


def by_model(pairs, broken, other, labels, **options):
    """The estimate of every model and of all of them together (key None)."""
    models = sorted({m for m, _ in pairs})
    keep = lambda d, m: {k: v for k, v in d.items() if m is None or k[0] == m}
    return {m: estimate(count(keep(pairs, m), keep(broken, m), keep(other, m), labels), **options) for m in (*models, None)}


def read_pairs(rows, excluded=()):
    """Pairs with a correct source from the records predictions.jsonl of the runs, without the excluded contexts."""
    return {(r["model"], r["test_id"]): (r["context_cluster"], r["status"], r["violation"])
            for r in rows if r["source_correct"] and r["context_cluster"] not in excluded}
