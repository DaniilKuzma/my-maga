"""The labels of Задача 4 turned into У1, У1б, the shares of the layers and the controls (research/validity.md §2, §5.2, §12.9).
Written before the key of the packet was opened. Commands — scripts/validity_tydi_result.py."""
from __future__ import annotations

from collections import Counter

import numpy as np

import validity
from validity import estimate as e

FIELDS = ("source", "grammar", "meaning", "answer")
SHUFFLES = 400


def _reading(marked=False, unsure=False, questionable=False):
    """{field: values with which a test stays valid}; every flag adds a value to those of the strict rubric."""
    more = ("UNSURE",) if unsure else ()
    return {"source": ("OK", "QUESTIONABLE") if unsure or questionable else ("OK",),
            "grammar": ("OK", "MARKED", *more) if marked else ("OK", *more), "meaning": ("SAME", *more), "answer": ("CORRECT", *more)}


READINGS = {"main": _reading(marked=True), "second": _reading(), "check": _reading(marked=True, unsure=True),  # §2.3
            "nir2": _reading(marked=True, questionable=True)}  # descriptive: the source pair as in the scheme of НИР-2 (§12.9)


def fields_of_tests(key, rows):
    """{test: {field: value}} from the labels of the units, rows — {unit id: row}."""
    return {t: {"source": rows[u["source"]]["source"], **{f: rows[u["step"]][f] for f in FIELDS[1:]}} for t, u in key["tests"].items()}


def valid(fields, reading):
    return {t: all(x[f] in READINGS[reading][f] for f in FIELDS) for t, x in fields.items()}


def counts(pairs, key, labels):
    """The two samples of the packet with equal weights: a cell is a simple random sample of its pairs."""
    broken, other = ({tuple(p): 1 for p in key["samples"][s]} for s in ("violations", "random"))
    return e.count(pairs, broken, other, labels)


def shares(total):
    """a — valid among the violations of a layer, c — among its other pairs, b — among all of them (§2.4)."""
    rate = lambda s: total[e.VALID, s] / total[e.LABELLED, s]
    a, c, mass = rate(e.BROKEN), rate(e.OTHER), total[e.MASS]
    return {"a": a.tolist(), "c": c.tolist(), "b": ((mass[e.BROKEN] * a + mass[e.OTHER] * c) / mass.sum(0)).tolist()}


def blind_alone(c, resamples=validity.RESAMPLES):
    """Whether the blind correction meets the criterion of У1 by itself (§5.3): the lower bounds of half the naive gap ∓ its gap."""
    point = e.quantities(sum(b.sum(0) for b in c.blocks))
    rng = np.random.default_rng(validity.SEEDS["bootstrap"])
    draws = e.quantities(sum(e.resample(b, resamples, rng) for b in c.blocks))
    low = [e.interval(float(point["gap_naive"] / 2 + k * point["gap_blind"]), draws["gap_naive"] / 2 + k * draws["gap_blind"], "normal", False)[0] for k in (-1, 1)]
    return {"lower_bounds": low, "passed": min(low) > 0}


def hypothesis(r):
    """The main hypothesis by the table of §5.3 from an estimate; None — refused, not read."""
    low = lambda k: None if r["interval"][k] is None else r["interval"][k][0]
    bounds = {k: low(k) for k in ("gap_naive", "h1_minus", "h1_plus", "h1b_minus", "h1b_plus")}
    if None in bounds.values():
        return {"lower_bounds": bounds, "h1": None, "h1b": None, "outcome": "refused"}
    h1, h1b = (bounds[k + "_minus"] > 0 and bounds[k + "_plus"] > 0 for k in ("h1", "h1b"))
    outcome = "not testable" if bounds["gap_naive"] <= 0 else "confirmed" if h1 and h1b else "labels of violations not shown" if h1 else "not shown"
    return {"lower_bounds": bounds, "h1": h1, "h1b": h1b, "outcome": outcome}


def shuffled(c, pairs, key, labels):
    """The negative control of §3: the labels permuted over the labelled tests; the corrected gap must stay as the naive one."""
    tests, rng = sorted(labels), np.random.default_rng(validity.SEEDS["shuffle"])
    number, values = {t: i for i, t in enumerate(tests)}, np.array([labels[t] for t in tests], float)
    test, cell = np.array([(number[t], 3 * k + validity.LAYERS.index(pairs[m, t][1])) for k, s in enumerate(("violations", "random"))
                           for m, t in key["samples"][s]]).T
    total = np.repeat(sum(b.sum(0) for b in c.blocks)[None], SHUFFLES, axis=0)
    for r in range(SHUFFLES):
        total[r, e.VALID] = np.bincount(cell, weights=rng.permutation(values)[test], minlength=6).reshape(2, 3)
    q = e.quantities(total)
    return {k: {"mean": float(q[k].mean()), "range_95": np.percentile(q[k], [2.5, 97.5]).tolist()} for k in ("gap_corrected", "gap_naive")}


def reasons(pairs, key, fields):
    """{sample: {layer: {field: {value: labelled pairs}}}} — why the tests are not valid."""
    out = {s: {g: {f: Counter() for f in FIELDS} for g in validity.LAYERS} for s in key["samples"]}
    for s, chosen in key["samples"].items():
        for m, t in chosen:
            for f in FIELDS:
                out[s][pairs[m, t][1]][f][fields[t][f]] += 1
    return out


def report(pairs, key, fields, reading="main", resamples=validity.RESAMPLES):
    """One reading: the estimate with percentile intervals of the shares and normal ones of the differences (§10.1)."""
    labels = valid(fields, reading)
    c = counts(pairs, key, labels)
    r = e.estimate(c, "percentile", "normal", resamples)
    total = sum(b.sum(0) for b in c.blocks)
    return {"pairs": total[e.MASS].sum(0).tolist(), "violations": total[e.MASS, e.BROKEN].tolist(), "shares": shares(total),
            "labels": {k: c.labels[i].astype(int).tolist() for i, k in enumerate(("tests", "valid_tests", "pairs"))},
            "hypothesis": hypothesis(r), "blind_alone": blind_alone(c, resamples), "shuffled": shuffled(c, pairs, key, labels), **r}


def agreement(first, second):
    """Over the common units {id: row}: every field, and «valid or not» of the unit in the main and the second reading."""
    from scripts.relabel import agreement_of
    ids, out = sorted(set(first) & set(second)), {}
    for kind, fields in (("q", FIELDS[:1]), ("s", FIELDS[1:])):
        some = [i for i in ids if i[0] == kind]
        good = lambda row, reading: all(row[f] in READINGS[reading][f] for f in fields)
        out[kind] = {f: agreement_of((first[i][f], second[i][f]) for i in some) for f in fields}
        out[kind].update({f"valid_{r}": agreement_of((good(first[i], r), good(second[i], r)) for i in some) for r in ("main", "second")})
    return out
