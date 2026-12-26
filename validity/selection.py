"""Задача 6: what a selection of tests keeps, what one rule rejects, what the layers give to the interval of θ
(research/validity.md §16). Descriptive. Commands — scripts/validity_selection.py.

A labelled test is a dict: corpus, test, context, w (its weight among the tests), pairs — pairs with a correct source, good — valid,
broken — [weights of its violations among the labelled pairs], failed — violations of all its models, and its signals."""
from __future__ import annotations

import hashlib

import numpy as np

import validity
from validity import estimate as e

QUANTITIES = ("coverage", "test_precision", "test_recall", "error_precision", "error_recall")
MIN_PER_STRATUM = 2


def bootstrap(contexts, columns, resamples=validity.RESAMPLES):
    """(totals, draws) of the columns (tests × quantities) over the contexts."""
    index = {x: n for n, x in enumerate(sorted(set(contexts)))}
    block = np.zeros((len(index), columns.shape[1]))
    np.add.at(block, [index[x] for x in contexts], columns)
    return block.sum(0), e.resample(block, resamples, np.random.default_rng(validity.SEEDS["bootstrap"]))


def _share(total, draws, a, b, enough):
    if not enough or not total[b] > 0:
        return None
    x = e._ratio(draws[:, a], draws[:, b])
    return [float(total[a] / total[b]), *map(float, np.nanpercentile(x, [2.5, 97.5]))]


def selections(rows, kept, against="ALLOW", resamples=validity.RESAMPLES):
    """{name: {quantity: [value, low, high] | None, difference from `against`}}; kept — {name: [bool of every row]}."""
    w, good = np.array([r["w"] for r in rows]), np.array([r["good"] for r in rows], float)
    v, n = np.array([sum(r["broken"]) for r in rows]), np.array([len(r["broken"]) for r in rows])
    names, masks = list(kept), [np.array(x, float) for x in kept.values()]
    base = [w, w * good, v, v * good]
    columns = np.stack([*base, *(x * m for m in masks for x in base)], axis=1)
    total, draws = bootstrap([r["context"] for r in rows], columns, resamples)
    parts = {"coverage": (0, None), "test_precision": (1, 0), "test_recall": (1, None), "error_precision": (3, 2), "error_recall": (3, None)}
    out, drawn = {}, {}
    for k, name in enumerate(names):
        at, m, out[name] = 4 * (k + 1), masks[k] > 0, {"labelled_tests": int(masks[k].sum()), "labelled_violations": int(n[masks[k] > 0].sum())}
        for q, (a, b) in parts.items():
            errors = q.startswith("error")
            size = (n if errors else np.ones(len(rows)))[(m if b is not None else np.ones(len(rows), bool)) & ((good > 0) if b is None and q != "coverage" else True)].sum()
            top, bottom = at + a, a if b is None else at + b
            out[name][q] = _share(total, draws, top, bottom, size >= validity.LOW_DATA)
            drawn[name, q] = float(e._ratio(total[top], total[bottom])), e._ratio(draws[:, top], draws[:, bottom])
    for name in names:
        out[name]["difference"] = {}
        for q in QUANTITIES:
            if name != against and out[name][q] and out[against][q]:
                (x, dx), (y, dy) = drawn[name, q], drawn[against, q]
                out[name]["difference"][q] = [x - y, *e.interval(x - y, dx - dy, "normal", False)]
    return out


def defects(rows, chosen, resamples=validity.RESAMPLES):
    """The share of not valid tests among the chosen rows: {tests, share: [value, low, high] | None}."""
    some = [r for r, yes in zip(rows, chosen) if yes]
    if len(some) < validity.LOW_DATA:
        return {"tests": len(some), "share": None}
    columns = np.array([[r["w"] * (not r["good"]), r["w"]] for r in some], float)
    return {"tests": len(some), "share": _share(*bootstrap([r["context"] for r in some], columns, resamples), 0, 1, True)}


def allocation(size, deviation, labels):
    """The best division of the labels over the strata (Neyman): n_h ~ N_h·S_h, at least 2, at most N_h."""
    size, need = np.asarray(size, float), np.asarray(size, float) * np.asarray(deviation, float)
    n = np.minimum(size, MIN_PER_STRATUM).astype(float)
    fixed = np.zeros(len(size), bool)
    for _ in range(2 * len(size)):
        left, free = labels - n[fixed].sum(), ~fixed
        if not free.any() or left <= 0 or need[free].sum() == 0:
            break
        share = left * need[free] / need[free].sum()
        bounded = np.clip(share, np.minimum(size, MIN_PER_STRATUM)[free], size[free])
        n[free] = bounded
        over = share > size[free]
        under = share < np.minimum(size, MIN_PER_STRATUM)[free]
        hit = over if over.any() else under
        if not hit.any():
            break
        fixed[np.flatnonzero(free)[hit]] = True
    return n


def widths(w, u, base, contexts, strata, labels):
    """[(variance of the labels, variance of the contexts)] of the linearised θ for every division into strata.
    u — contributions of the tests to θ, base — the denominator; strata — [array of numbers of a stratum]."""
    totals = np.bincount(contexts, weights=w * u)
    m = np.count_nonzero(np.bincount(contexts, weights=w)) or 1
    of_contexts = max(((totals ** 2).sum() - totals.sum() ** 2 / m) * m / max(m - 1, 1) - (w * (w - 1) * u * u).sum(), 0) / base ** 2
    out = []
    for s in strata:
        size = np.bincount(s, weights=w)
        mean = np.bincount(s, weights=w * u) / np.where(size > 0, size, 1)
        variance = np.bincount(s, weights=w * (u - mean[s]) ** 2) / np.where(size > 0, size, 1)
        n = allocation(size, np.sqrt(variance), labels)
        some = n > 0
        out.append(((size[some] ** 2 * variance[some] * (1 / n[some] - 1 / size[some])).sum() / base ** 2, of_contexts))
    return out


def layers(rows, signals, budgets, resamples=1000):
    """{labels: {signal: {full, labels_only: [ratio of the widths «by outcome» / «by outcome and signal», low, high]}}}.
    signals — {name: [value of every row]}, the value «outcome» of every test is always a stratum of its own."""
    w0, good = np.array([r["w"] for r in rows], float), np.array([r["good"] for r in rows], float)
    failed, pairs = np.array([r["failed"] for r in rows], float), np.array([r["pairs"] for r in rows], float)
    index = {x: n for n, x in enumerate(sorted({r["context"] for r in rows}))}
    contexts, outcome = np.array([index[r["context"]] for r in rows]), (failed > 0).astype(int)
    strata = [outcome] + [np.unique(np.stack([outcome, np.unique(np.array(x), return_inverse=True)[1]]), axis=1, return_inverse=True)[1].ravel() for x in signals.values()]
    rng, got = np.random.default_rng(validity.SEEDS["simulation"]), {n: [] for n in budgets}
    for k in range(resamples + 1):
        # a copy of a context is a context of its own: its tests get the weight once per copy
        if k == 0:
            pick, copy = np.arange(len(rows)), contexts
        else:
            times = np.bincount(rng.integers(0, len(index), len(index)), minlength=len(index))[contexts]
            pick = np.repeat(np.arange(len(rows)), times)
            order = np.concatenate([np.arange(t) for t in times]) if len(times) else pick
            copy = np.unique(contexts[pick] * (times.max() + 1) + order, return_inverse=True)[1]
        w, g, f, p = w0[pick], good[pick], failed[pick], pairs[pick]
        base = (w * g * p).sum()
        u = g * (f - (w * g * f).sum() / base * p)
        for n in budgets:
            got[n].append(widths(w, u, base, copy, [s[pick] for s in strata], n))
    out = {}
    for n, x in got.items():
        x, out[n] = np.array(x), {}
        full = np.sqrt(x.sum(-1))
        only = np.sqrt(x[..., 0])
        out[n]["half_width_by_outcome"] = float(e.Z * full[0, 0])
        for k, name in enumerate(signals, 1):
            # as many labels as tests: the labels add no variance, their ratio is not defined
            out[n][name] = {q: None if not (y[:, k] > 0).all() else [float(y[0, 0] / y[0, k]), *map(float, np.percentile(y[1:, 0] / y[1:, k], [2.5, 97.5]))]
                            for q, y in (("full", full), ("labels_only", only))}
    return out


def thirds(test):
    """Three random parts by the hash of the test — the negative control of §16.3."""
    return int(hashlib.sha256(("control\n" + test).encode()).hexdigest(), 16) % 3
