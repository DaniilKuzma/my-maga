"""The table and the comparisons of Задача 5 (research/validity.md §14.3–14.6). Written before the key of the packet was opened.
Commands — scripts/validity_models_result.py.

A test is labelled once for all models. Its weight is the size of its group (tests broken by at least one model, the others) in
the layer over the number of the labelled ones. All models of a corpus stand in one array (contexts, models, 3, 2, 3) of the
counts of validity/estimate.py, so one resample of the contexts serves the rates, the rows «together» and the differences."""
from __future__ import annotations

import math

import numpy as np

import validity
from validity import estimate as e
from validity.result import READINGS

RATES = ("naive", "false_alarms", "theta")
GAPS = ("gap_naive", "gap_corrected", "gap_blind")
SHUFFLES = 400


def fields_of_tests(key, rows):
    """{corpus: {test: {field: value}}} from the labels of the units; a test of NER has no source pair and no answer."""
    out = {}
    for corpus, groups in key["corpora"].items():
        out[corpus] = {t: {f: rows[u[k]][f] for k, fs in (("source", ("source",)), ("step", ("grammar", "meaning", "answer"))) if u[k]
                           for f in fs if f in rows[u[k]]} for g in groups.values() for t, u in g["tests"].items()}
    return out


def valid(fields, reading):
    return {t: all(v in READINGS[reading][f] for f, v in x.items()) for t, x in fields.items()}


def weights(groups):
    """{test: size of its group / labelled tests of the group}, groups — {«broken|other/layer»: {size, tests}} of the key."""
    return {t: g["size"] / len(g["tests"]) for g in groups.values() for t in g["tests"]}


def holm(p):
    order, out = np.argsort(p), np.empty(len(p))
    out[order] = np.minimum(1, np.maximum.accumulate(np.asarray(p, float)[order] * np.arange(len(p), 0, -1)))
    return out


class Corpus:
    """The pairs of a corpus {(model, test): (context, layer, violation)} with a correct source, the weights and the labels of its
    tests; together — the models of the row «together»."""

    def __init__(self, pairs, weight, labels, together, resamples=validity.RESAMPLES):
        self.models, self.together = sorted({m for m, _ in pairs}), sorted(together)
        contexts = {x: n for n, x in enumerate(sorted({x[0] for x in pairs.values()}))}
        column = {m: n for n, m in enumerate(self.models)}
        self.cells = [(contexts[x], column[m], e.OTHER if not broken else e.BROKEN, validity.LAYERS.index(g), weight.get(t, 0), labels.get(t, False), t)
                      for (m, t), (x, g, broken) in pairs.items()]
        c, m, s, g, w, good = (np.array(x) for x in list(zip(*self.cells))[:6])
        block = np.zeros((len(contexts), len(self.models), 3, 2, 3))
        for what, value in ((e.MASS, np.ones(len(c))), (e.LABELLED, w), (e.VALID, w * good)):
            np.add.at(block, (c, m, what, s, g), value)
        self.total = block.sum(0)
        self.draws = e.resample(block, resamples, np.random.default_rng(validity.SEEDS["bootstrap"]))

    def of(self, name):
        """(totals, draws, models) of a model or of the row «together» (None)."""
        index = [self.models.index(m) for m in ([name] if name else self.together)]
        return self.total[index].sum(0), self.draws[:, index].sum(1), set(index)

    def row(self, name):
        """{S: {pairs, violations, labelled, valid, the rates with their intervals, refused}} and the gaps."""
        total, draws, index = self.of(name)
        point, drawn, out = e.quantities(total), e.quantities(draws), {}
        for s, layers in e.SETS.items():
            mine = [x for x in self.cells if x[1] in index and x[3] in layers and x[4]]
            tests = lambda sample, good: len({x[6] for x in mine if x[2] == sample and (x[5] or not good)})
            pairs, violations = total[e.MASS][:, list(layers)].sum(), total[e.MASS, e.BROKEN, list(layers)].sum()
            few = [f"pairs with a correct source: {pairs:g} < {validity.LOW_DATA}"] if pairs < validity.LOW_DATA else []
            labelled = [x for x in mine if x[2] == e.BROKEN]
            unseen = few + ([f"labelled violations: {tests(e.BROKEN, False)} < {validity.LOW_DATA}, not all of them"]
                            if tests(e.BROKEN, False) < validity.LOW_DATA and len(labelled) < violations else [])
            theta = list(unseen)
            if tests(e.OTHER, True) < validity.LOW_DATA:
                theta.append(f"valid tests without a violation: {tests(e.OTHER, True)} < {validity.LOW_DATA}")
            if tests(e.BROKEN, True) < e.MIN_VALID_BROKEN:
                theta.append(f"valid violations: {tests(e.BROKEN, True)} < {e.MIN_VALID_BROKEN}")
            if np.mean(~np.isfinite(drawn[f"theta_{s}"])) > .01:
                theta.append("the rate is undefined in more than 1 % of the resamples")
            row = {"pairs": int(pairs), "violations": int(violations), "labelled_violations": len(labelled), "valid_violations": sum(bool(x[5]) for x in labelled),
                   "labelled_tests": len({x[6] for x in mine}), "refused": {"naive": few, "false_alarms": unseen, "theta": theta}}
            for q in RATES:
                p = float(point[f"{q}_{s}"])
                row[q] = None if row["refused"][q] or not np.isfinite(p) else [p, *e.interval(p, drawn[f"{q}_{s}"], "percentile", True)]
            out[s] = row
        bad = out["all"]["theta"] is None or out["ALLOW"]["theta"] is None
        out["gaps"] = {q: None if bad else [float(point[q]), *e.interval(float(point[q]), drawn[q], "normal", False)] for q in GAPS}
        a, c = (total[e.VALID, k] / np.where(total[e.LABELLED, k] > 0, total[e.LABELLED, k], np.nan) for k in (e.BROKEN, e.OTHER))
        out["valid_shares"] = {k: [None if np.isnan(x) else float(x) for x in y] for k, y in (("violations", a), ("others", c))}
        return out

    def difference(self, a, b, s, rows):
        """θ of a minus θ of b on the set s: the point, the normal interval and the two-sided p; None — little data in one of them."""
        if rows[a][s]["theta"] is None or rows[b][s]["theta"] is None:
            return None
        d, drawn = ((lambda q: q[..., 0] - q[..., 1])(e.quantities(x[..., [self.models.index(a), self.models.index(b)], :, :, :])[f"theta_{s}"]) for x in (self.total, self.draws))
        sd = float(drawn[np.isfinite(drawn)].std(ddof=1))
        return {"difference": float(d), "interval": [float(d) - e.Z * sd, float(d) + e.Z * sd], "p": math.erfc(abs(float(d)) / sd / 2 ** .5)}

    def shuffled(self):
        """The control of §3 for «together»: the labels permuted over the labelled tests of the corpus."""
        index = {self.models.index(m) for m in self.together}
        mine = [x for x in self.cells if x[1] in index and x[4]]
        good = {x[6]: x[5] for x in self.cells if x[4]}
        tests, rng = sorted(good), np.random.default_rng(validity.SEEDS["shuffle"])
        number, values = {t: n for n, t in enumerate(tests)}, np.array([good[t] for t in tests], float)
        test, cell, w = np.array([number[x[6]] for x in mine]), np.array([x[2] * 3 + x[3] for x in mine]), np.array([x[4] for x in mine])
        total = np.repeat(self.of(None)[0][None], SHUFFLES, axis=0)
        for r in range(SHUFFLES):
            total[r, e.VALID] = np.bincount(cell, weights=w * rng.permutation(values)[test], minlength=6).reshape(2, 3)
        q = e.quantities(total)
        return {k: {"mean": float(q[k].mean()), "range_95": np.percentile(q[k], [2.5, 97.5]).tolist()} for k in ("gap_corrected", "gap_naive")}


def family(asked):
    """asked — [(corpus, a, b, difference or None)]: Holm over all of them, p = 1 where the difference is not read (§14.4)."""
    adjusted = holm([x["p"] if x else 1. for *_, x in asked])
    return [{"corpus": c, "models": [a, b], **(x or {"difference": None, "interval": None, "p": 1.}), "p_holm": float(p), "shown": bool(x and p < .05)}
            for (c, a, b, x), p in zip(asked, adjusted)]


def answers(rows, groups, resamples=validity.RESAMPLES):
    """The shares that need no labels: changed answers and the net loss of right ones (§2.6, §14.5) over all pairs.
    rows — [(model, context, layer, changed, lost − gained, denominator of the loss)], groups — {name: models}."""
    contexts = {x: n for n, x in enumerate(sorted({r[1] for r in rows}))}
    models = {x: n for n, x in enumerate(sorted({r[0] for r in rows}))}
    block = np.zeros((len(contexts), len(models), 4, 3))
    for m, x, g, changed, loss, whole in rows:
        block[contexts[x], models[m], :, validity.LAYERS.index(g)] += (1, changed, loss, whole)
    total, draws, out = block.sum(0), e.resample(block, resamples, np.random.default_rng(validity.SEEDS["bootstrap"])), {}
    for name, members in groups.items():
        index, out[name] = [models[m] for m in members], {}
        for s, layers in e.SETS.items():
            t, d = (x[..., index, :, :][..., list(layers)].sum((-1, -3)) for x in (total, draws))
            row = {"pairs": int(t[0]), "changed": None, "net_loss": None}
            if t[0] >= validity.LOW_DATA:
                share, loss = float(t[1] / t[0]), float(t[2] / t[3])
                row["changed"] = [share, *e.interval(share, e._ratio(d[:, 1], d[:, 0]), "percentile", True)]
                row["net_loss"] = [loss, *e.interval(loss, e._ratio(d[:, 2], d[:, 3]), "normal", False)]
            out[name][s] = row
    return out


def by_entities(rows, weight, labels, groups, resamples=validity.RESAMPLES):
    """NER, descriptive (§2.7): lost entities / entities found on the source — of all pairs and, weighted, of the valid tests.
    rows — [(model, test, document, layer, lost, found)]."""
    contexts = {x: n for n, x in enumerate(sorted({r[2] for r in rows}))}
    models = {x: n for n, x in enumerate(sorted({r[0] for r in rows}))}
    block = np.zeros((len(contexts), len(models), 4, 3))
    for m, t, x, g, lost, found in rows:
        w = weight.get(t, 0) * labels.get(t, False)
        block[contexts[x], models[m], :, validity.LAYERS.index(g)] += (lost, found, w * lost, w * found)
    total, draws, out = block.sum(0), e.resample(block, resamples, np.random.default_rng(validity.SEEDS["bootstrap"])), {}
    for name, members in groups.items():
        index, out[name] = [models[m] for m in members], {}
        for s, layers in e.SETS.items():
            t, d = (x[..., index, :, :][..., list(layers)].sum((-1, -3)) for x in (total, draws))
            out[name][s] = {q: [float(t[k] / t[k + 1]), *e.interval(0, e._ratio(d[:, k], d[:, k + 1]), "percentile", True)] for q, k in (("naive", 0), ("theta", 2))}
    return out
