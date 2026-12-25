"""Simulations of the estimator with a known truth (research/validity.md §9): coverage (У2), power of У1 and У1б, precision Т1–Т3.

The pairs, the outcomes of the models, the shared tests and the contexts are those of a viewed corpus; only the validity of the
tests is random. A repetition draws contexts with replacement, then pairs to label in the cells (outcome × layer).
Commands — scripts/validity_estimate.py.
"""
from __future__ import annotations

from functools import lru_cache
import json
from math import exp, log
from statistics import NormalDist

import numpy as np

import validity
from validity import estimate as e

CORPORA = {"E": ("sberquad_train_free", "outputs/nir2/extension/runs/sberquad_train_free"),
           "xquad": ("xquad_ru", "outputs/nir2/eval/runs/xquad_ru")}
TARGET = np.array([39, 30, 100]) / 150 * 7053 * 5 * .75  # §9.2: the size of TyDi QA expected from the probe of 150 questions
PLAN = ((.89, .72, .07), (.81, .72, .12))                # §9.3: A (among violated tests), Q (among all pairs)
BUDGETS = {2000: (150, 150, 700), 1600: (150, 150, 500)}
PURPOSE = {"choice": 1, "check": 2, "power": 3, "precision": 4}
POPULATION = 10 ** 6  # the number of the repetition kept for the population of a scenario
QUANTITIES = ("naive_all", "naive_ALLOW", "theta_all", "theta_ALLOW", "blind_all", *e.GAPS)
JUDGED = ("theta_all", "theta_ALLOW")


def reject(q):
    """The plan with the share q of valid tests in REJECT, 7 : 12 among the violations."""
    return (.89, .72, .07 / .12 * q), (.81, .72, q)


def scenarios():
    """{name: options} of §9.3 — 27 of У2, then Г1–Г4 (descriptive)."""
    s = {"01 plan": {}, "02 REJECT 4%": {"shares": reject(.04)}, "03 REJECT 8%": {"shares": reject(.08)},
         "04 REJECT 20%": {"shares": reject(.20)}, "05 equal shares": {"shares": ((.40,) * 3, (.45,) * 3)}}
    for b in (.1, .3, .5, .7, .9):
        for odds, name in ((.25, "1/4"), (1, "1"), (4, "4")):
            s[f"{len(s) + 1:02d} broken {b}, odds {name}"] = {"broken": b, "odds": odds}
    s["21 labeller, 10% errors"] = {"labeller": ((.1, .1), (.1, .1))}
    s["22 labeller, stricter on violated"] = {"labeller": ((.05, .05), (.30, .05))}
    s["23 labeller, softer on violated"] = {"labeller": ((.05, .05), (.05, .15))}
    s["24 plan, contexts 0.5"] = {"rho": .5}
    s["25 broken 0.5, odds 1/4, contexts 0.5"] = {"broken": .5, "odds": .25, "rho": .5}
    s["26 five equal models"] = {"copies": 5}
    s["27 size of E"] = {"size": "E"}
    s["G1 XQuAD"] = {"corpus": "xquad", "size": "E"}
    s["G2 one model, 400 labels"] = {"model": "mbert_squad1", "n": (30, 30, 140)}
    s["G3 200 labels"] = {"n": (15, 15, 70)}
    s["G4 broken 0.9, odds 1/4, 400 labels"] = {"broken": .9, "odds": .25, "n": (30, 30, 140)}
    return s


@lru_cache(maxsize=4)
def load(corpus):
    """Columns of the pairs with a correct source: context, test, layer, violation, model."""
    from nir4 import registry
    name, folder = CORPORA[corpus]
    contexts, tests, rows, models = {}, {}, [], []
    for path in sorted((validity.ROOT / folder).glob("*/S2/predictions.jsonl")):
        model = path.parts[-3]
        with open(path, encoding="utf-8") as f:
            pairs = e.read_pairs(map(json.loads, f), registry.excluded_contexts(model, name))
        for (_, t), (c, g, v) in sorted(pairs.items()):
            rows.append((contexts.setdefault(c, len(contexts)), tests.setdefault(t, len(tests)), validity.LAYERS.index(g), v, len(models)))
        models.append(model)
    return np.array(rows, dtype=np.int64), len(contexts), len(tests), tuple(models)


TESTS = np.array([53, 42, 121]) / 146 * 7053  # §10.7: tests by layers with the starts of the answers restored (the probe)
QUESTIONS = 7053


@lru_cache(maxsize=1)
def load_questions():
    """`load("E")` with the question in place of the context (from the suite of E, which is not in git)."""
    rows, _, tests, models = load("E")
    contexts = {}
    number = {}
    with open(validity.ROOT / "outputs/nir2/extension/suites/sberquad_train_free/S2/suite.jsonl", encoding="utf-8") as f:
        question = {r["test_id"]: r["input_index"] for r in map(json.loads, f)}
    for path in sorted((validity.ROOT / CORPORA["E"][1]).glob("*/S2/predictions.jsonl")):
        from nir4 import registry
        with open(path, encoding="utf-8") as f:  # the numbering of the tests of `load`
            for _, t in sorted(e.read_pairs(map(json.loads, f), registry.excluded_contexts(path.parts[-3], CORPORA["E"][0]))):
                number.setdefault(t, len(number))
    unit = np.zeros(tests, int)
    for t, i in number.items():
        unit[i] = contexts.setdefault(question[t], len(contexts))
    rows = rows.copy()
    rows[:, 0] = unit[rows[:, 1]]
    return rows, len(contexts), tests, models


TYDI = {"runs": validity.ROOT / "outputs/validity/tydi/runs", "units": validity.ROOT / "outputs/validity/tydi/units.json"}


@lru_cache(maxsize=2)
def load_tydi(unit="article"):
    """The real pairs of TyDi QA (§11.5) in the form of `load`; unit — the article (§11.3) or, descriptively, the paragraph."""
    article = json.loads(TYDI["units"].read_text(encoding="utf-8"))
    contexts, tests, rows, models = {}, {}, [], []
    for path in sorted(TYDI["runs"].glob("*/predictions.jsonl")):
        with open(path, encoding="utf-8") as f:
            pairs = e.read_pairs(map(json.loads, f))
        for (_, t), (c, g, v) in sorted(pairs.items()):
            c = article[c] if unit == "article" else c
            rows.append((contexts.setdefault(c, len(contexts)), tests.setdefault(t, len(tests)), validity.LAYERS.index(g), v, len(models)))
        models.append(path.parts[-2])
    return np.array(rows, dtype=np.int64), len(contexts), len(tests), tuple(models)


def expit(x):
    return 1 / (1 + exp(-x))


def solve(f, low, high):
    """The root of an increasing function."""
    for _ in range(100):
        middle = (low + high) / 2
        low, high = (middle, high) if f(middle) < 0 else (low, middle)
    return (low + high) / 2


class Population:
    """Pairs sorted by (cell, context), cell = 3·(no violation) + layer; p — the chance to be valid of the test of a pair."""

    def __init__(self, rng, corpus="E", size="tydi", model=None, copies=1, shares=PLAN, broken=None, odds=None, rho=0, labeller=None, n=None, fifth=None):
        rows, self.contexts, tests, models = load_questions() if size == "questions" else load_tydi() if size == "real" else load(corpus)
        if model or copies > 1:
            rows = rows[rows[:, 4] == models.index(model or "mbert_squad1")]
        rows = np.tile(rows, (copies, 1))
        if size == "tydi":
            target = TARGET / (5 if model else 1)  # one model of the five
            layer = np.zeros(tests, int)
            layer[rows[:, 1]] = rows[:, 2]
            rows = rows[(rng.random(tests) < np.minimum(1, target / np.bincount(rows[:, 2], minlength=3))[layer])[rows[:, 1]]]
        elif size == "questions":  # §10.7: every question is a context, five models, the size of the probe restored
            layer = np.zeros(tests, int)
            layer[rows[:, 1]] = rows[:, 2]
            rows = rows[(rng.random(tests) < np.minimum(1, TESTS / np.bincount(layer, minlength=3))[layer])[rows[:, 1]]]
            rows = np.concatenate([rows, rows[rows[:, 4] == (rng.integers(len(models)) if fifth is None else models.index(fifth))]])  # the fifth repeats one of the four
            units, rows[:, 0] = np.unique(rows[:, 0], return_inverse=True)
            self.contexts = max(QUESTIONS, len(units))  # questions without tests are units too
        c, t, g, v = rows[:, :4].T
        cell = 3 * (v == 0) + g
        order = np.lexsort((c, cell))
        self.context, self.test, self.layer, self.cell = c[order], t[order], g[order], cell[order]
        self.tests = tests
        self.violated = np.zeros(tests, bool)
        self.violated[t[v == 1]] = True
        self.mass = np.zeros((self.contexts, 6), np.int64)
        np.add.at(self.mass, (self.context, self.cell), 1)
        self.start = np.searchsorted(self.cell * self.contexts + self.context, np.arange(6)[:, None] * self.contexts + np.arange(self.contexts)).T
        self.N = np.bincount(self.layer, minlength=3)
        self.any = np.bincount(self.layer[self.violated[self.test]], minlength=3)
        self.budget = np.array(n or BUDGETS[2000])
        self.a, self.q = map(np.array, shares if broken is None else self.shifted(broken, odds))
        self.clean = self.rest(self.a, self.q)
        self.rho, self.labeller = rho, labeller
        if not ((self.clean >= 0) & (self.clean <= 1)).all():
            raise ValueError(f"the shares {self.a}, {self.q} leave {self.clean} for the tests no model fails")

    def rest(self, a, q):
        """The share of valid ones among the pairs of the tests that no model fails."""
        return (q * self.N - a * self.any) / (self.N - self.any)

    def shifted(self, broken, odds):
        """§9.3, 6–20: the logits of Q of the plan with one shift for the share of broken pairs; the odds ratio gives A."""
        logits = [log(x / (1 - x)) for x in PLAN[1]]
        shift = solve(lambda s: sum(n * expit(x + s) for n, x in zip(self.N, logits)) - (1 - broken) * self.N.sum(), -20, 20)
        q = [expit(x + shift) for x in logits]
        a = lambda c: odds * c / (1 - c + odds * c)
        rest = [solve(lambda c: a(c) * k + c * (n - k) - x * n, 0, 1) for x, k, n in zip(q, self.any, self.N)]
        return [a(c) for c in rest], q

    def chance(self, a=None, clean=None):
        """The chance to be valid of the test of every pair."""
        a, clean = (self.a, self.clean) if a is None else (a, clean)
        return np.where(self.violated[self.test], a[self.layer], clean[self.layer])

    def draw_labels(self, rng):
        """(labels, truth) of the pairs, one realisation: a test has one value, the labeller errs once per test."""
        if self.rho:
            u = rho_uniform(rng, self.rho, self.context_of_tests(), self.contexts)
        else:
            u = rng.random(self.tests)
        truth = u[self.test] < self.chance()
        if not self.labeller:
            return truth, truth
        err = np.array(self.labeller)[self.violated[self.test].astype(int), (~truth).astype(int)]
        return truth ^ (rng.random(self.tests)[self.test] < err), truth

    def context_of_tests(self):
        out = np.zeros(self.tests, int)
        out[self.test] = self.context
        return out

    def totals(self, valid):
        """Totals (3, 2, 3) with all pairs labelled."""
        mass = self.mass.sum(0)
        return np.stack([mass, mass, np.bincount(self.cell[valid], minlength=6)]).reshape(3, 2, 3)

    def draw(self, rng, contexts):
        """A new corpus: contexts with replacement and the counts of their pairs by cells."""
        pick = rng.integers(0, self.contexts, contexts)
        return pick, self.mass[pick]

    def label(self, rng, pick, mass, cells, n):
        """n random pairs (or all) of the union of the cells -> (number of the drawn context, pair)."""
        many = mass[:, cells].T.ravel()
        end = np.cumsum(many)
        where = rng.choice(end[-1], min(n, end[-1]), replace=False, shuffle=False) if end[-1] else np.zeros(0, int)
        i = np.searchsorted(end, where, side="right")
        copy = i % len(pick)
        cell = np.array(cells)[i // len(pick)]
        return copy, self.start[pick[copy], cell] + where - (end[i] - many[i])

    def tables(self, rng, pick, mass, valid):
        """Counts (contexts, 3, 2, 3) of a corpus labelled by the design of §3; valid(pairs) -> bool."""
        out = np.zeros((len(pick), 3, 6))
        out[:, e.MASS] = mass
        for cell in range(6):
            copy, pair = self.label(rng, pick, mass, [cell], self.budget[cell % 3])
            np.add.at(out, (copy, e.LABELLED, cell), 1)
            np.add.at(out, (copy, e.VALID, cell), valid(pair))
        return out.reshape(-1, 3, 2, 3)


    def nested(self, rng, pick, mass, valid, budgets):
        """Counts (contexts, budgets, 3, 2, 3) of one corpus labelled by growing budgets (a larger one adds pairs to a smaller
        one, as the order of §3 does) and the number of distinct tests to label; None — label everything."""
        out, seen = np.zeros((len(pick), len(budgets), 3, 6)), [[] for _ in budgets]
        out[:, :, e.MASS] = mass[:, None]
        for cell in range(6):
            many = mass[:, cell]
            end = np.cumsum(many)
            where = rng.permutation(end[-1])
            copy = np.searchsorted(end, where, side="right")
            pair = self.start[pick[copy], cell] + where - (end[copy] - many[copy])
            good = valid(pair)
            for b, budget in enumerate(budgets):
                n = None if budget is None else budget[cell % 3]
                np.add.at(out, (copy[:n], b, e.LABELLED, cell), 1)
                np.add.at(out, (copy[:n], b, e.VALID, cell), good[:n])
                seen[b].append(copy[:n] * self.tests + self.test[pair[:n]])
        return out.reshape(len(pick), len(budgets), 3, 2, 3), [len(np.unique(np.concatenate(x))) for x in seen]


def rho_uniform(rng, rho, context, contexts):
    """Uniform values of the tests, correlated inside a context (a normal copula)."""
    z = rho ** .5 * rng.standard_normal(contexts)[context] + (1 - rho) ** .5 * rng.standard_normal(len(context))
    grid = np.linspace(-6, 6, 4001)
    return np.interp(z, grid, [NormalDist().cdf(x) for x in grid])


def generator(purpose, scenario, repetition):
    return np.random.default_rng(np.random.SeedSequence([validity.SEEDS["simulation"], PURPOSE[purpose], scenario, repetition]))


@lru_cache(maxsize=2)
def labelled_population(purpose, number, name):
    rng = generator(purpose, number, POPULATION)
    p = Population(rng, **scenarios()[name])
    labels, truth = p.draw_labels(rng)
    point = lambda x: {k: float(v) for k, v in e.quantities(p.totals(x)).items()}
    return p, labels, point(labels), point(truth)


def intervals(table, resamples, rng):
    """(point, {method: {quantity: (low, high)}}, refusals) of one simulated corpus; a labelled pair is counted as a test."""
    total = table.sum(0)
    point = e.quantities(total)
    draws = e.quantities(e.resample(table, resamples, rng))
    counts = np.stack([total[e.LABELLED], total[e.VALID], total[e.LABELLED]])
    refused = e.refusals(total, counts)
    return point, {m: {k: e.interval(float(point[k]), draws[k], m, k in e.SHARES) if np.isfinite(point[k]) else (np.nan, np.nan)
                       for k in QUANTITIES} for m in e.METHODS}, refused


def coverage(task):
    """Repetitions first..last of a scenario -> array (repetition, method, quantity, [low, high]) and refusals (repetition, set)."""
    purpose, number, name, first, last, resamples = task
    p, labels, _, _ = labelled_population(purpose, number, name)
    out, refused = np.empty((last - first, len(e.METHODS), len(QUANTITIES), 2)), np.zeros((last - first, 2), bool)
    for r in range(first, last):
        rng = generator(purpose, number, r)
        table = p.tables(rng, *p.draw(rng, p.contexts), labels.__getitem__)
        _, got, no = intervals(table, resamples, rng)
        out[r - first] = [[got[m][k] for k in QUANTITIES] for m in e.METHODS]
        refused[r - first] = [bool(no["ALLOW"]), bool(no["all"])]
    return number, first, out, refused


# --- power (§9.5) ------------------------------------------------------------------------------------------------------------

LABELLERS = {"plan": PLAN, "informative, REJECT 8%": ((.89, .72, .04), (.81, .72, .08)), "blind": (PLAN[1], PLAN[1]),
             "echo of the generator": ((1., 0., 0.), (1., 0., 0.)), "expected chance": None}
POSTERIOR = {"a": ((.865 * 141, 141), (.717 * 157, 157), (.051 * 135, 135)), "b": ((109, 134), (18, 25), (3, 25))}
SIZES = {"E": ("E", 1.), "60 % of E": ("E", .6), "TyDi": ("tydi", 1.)}


def power_cells():
    return [(size, budget, who) for size in SIZES for budget in BUDGETS for who in LABELLERS]


@lru_cache(maxsize=2)
def power_population(size, budget):
    return Population(generator("power", 0, POPULATION), size=SIZES[size][0], n=BUDGETS[budget])


def posterior_shares(p, rng):
    """Shares allowed by the labels at hand; combinations impossible for the pairs are drawn again."""
    for again in range(10 ** 6):
        a, q = (np.array([rng.beta(k + .5, n - k + .5) for k, n in POSTERIOR[x]]) for x in "ab")
        clean = p.rest(a, q)
        if ((clean >= 0) & (clean <= 1)).all():
            return a, q, clean, again


def power(task):
    """-> (repetition, method, [У1, У1б, the naive gap is shown, the blind correction passes У1]) and the number of redraws."""
    number, first, last, resamples = task
    size, budget, who = power_cells()[number]
    p = power_population(size, budget)
    contexts, out, redraws = int(round(SIZES[size][1] * p.contexts)), np.empty((last - first, len(e.METHODS), 4), bool), 0
    for r in range(first, last):
        rng = generator("power", number + 1, r)
        if LABELLERS[who] is None:
            a, _, clean, again = posterior_shares(p, rng)
            redraws += again
        else:
            a, q = map(np.array, LABELLERS[who])
            clean = p.rest(a, q)
        u, chance = rng.random(p.tests), p.chance(a, clean)
        table = p.tables(rng, *p.draw(rng, contexts), lambda i: u[p.test[i]] < chance[i])
        draws = e.quantities(e.resample(table, resamples, rng))
        point = e.quantities(table.sum(0))
        half, blind = draws["gap_naive"] / 2, draws["gap_blind"]
        draws["blind_minus"], draws["blind_plus"] = half - blind, half + blind
        for k in ("blind_minus", "blind_plus"):
            point[k] = point["gap_naive"] / 2 + (1 if k.endswith("plus") else -1) * point["gap_blind"]
        for i, m in enumerate(e.METHODS):
            low = lambda k: e.interval(float(point[k]), draws[k], m, False)[0] > 0
            out[r - first, i] = (low("h1_minus") and low("h1_plus"), low("h1b_minus") and low("h1b_plus"), low("gap_naive"),
                                 low("blind_minus") and low("blind_plus"))
    return number, first, out, redraws


# --- the budget of labels at the corrected size (§10.7) -----------------------------------------------------------------------

LABELS = (2000, 3000, 4000, None)
SPLIT = {2000: (150, 150, 700), 3000: (225, 225, 1050), 4000: (300, 300, 1400), None: None}


def budget(task):
    """A chunk of repetitions on its own thinning of E -> for every budget: У1, У1б (normal intervals), the width of the
    interval of theta_all (percentiles), the distinct tests; shape (repetition, budget, 4). redraw — the contexts are drawn
    with replacement in every repetition; without it the pairs stay as they are and only the validity is random."""
    who, first, last, resamples, size, redraw = task
    number = list(LABELLERS).index(who)
    p = Population(np.random.default_rng([validity.SEEDS["simulation"], 5, number, first, POPULATION]), size=size)
    out = np.empty((last - first, len(LABELS), 4))
    for r in range(first, last):
        rng = np.random.default_rng([validity.SEEDS["simulation"], 5, number, r])
        if LABELLERS[who] is None:
            a, _, clean, _ = posterior_shares(p, rng)
        else:
            a = np.array(LABELLERS[who][0])
            clean = p.rest(a, np.array(LABELLERS[who][1]))
        u, chance = rng.random(p.tests), p.chance(a, clean)
        corpus = p.draw(rng, p.contexts) if redraw else (np.arange(p.contexts), p.mass)
        table, tests = p.nested(rng, *corpus, lambda i: u[p.test[i]] < chance[i], [SPLIT[n] for n in LABELS])
        point, draws = e.quantities(table.sum(0)), e.quantities(e.resample(table, resamples, rng))
        for b in range(len(LABELS)):
            low = lambda k: e.interval(float(point[k][b]), draws[k][:, b], "normal", False)[0] > 0
            out[r - first, b] = (low("h1_minus") and low("h1_plus"), low("h1b_minus") and low("h1b_plus"),
                                 np.diff(e.interval(float(point["theta_all"][b]), draws["theta_all"][:, b], "percentile", True))[0], tests[b])
    return who, first, out


# --- precision (§9.6) --------------------------------------------------------------------------------------------------------

GRID = {"REJECT 4%": reject(.04), "REJECT 8%": reject(.08), "REJECT 12%": PLAN, "REJECT 20%": reject(.20),
        "control": ((.40,) * 3, (.45,) * 3)}
WAYS = ("subset", "outcome", "layers", "second sample from all pairs")


def allocation(p, labels=2000):
    """Labels of way 2: the split between the violations and the rest that is best for theta_all (Neyman, true shares)."""
    broken = p.mass.sum(0)[:3]
    rest = p.N - broken
    c = (p.q * p.N - p.a * broken) / rest
    theta = (p.a * broken).sum() / (p.q * p.N).sum()
    a0, c0 = (p.a * broken).sum() / broken.sum(), (c * rest).sum() / rest.sum()
    x, y = broken.sum() * (1 - theta) * (a0 * (1 - a0)) ** .5, rest.sum() * theta * (c0 * (1 - c0)) ** .5
    n = int(round(labels * x / (x + y)))
    return n, labels - n


@lru_cache(maxsize=2)
def precision_population(number, size="tydi", labels=2000, shares=None):
    return Population(generator("precision", 0, POPULATION), shares=shares or list(GRID.values())[number], size=size, n=SPLIT[labels])


def precision(task):
    """-> estimates (repetition, way) of theta_all; with resamples > 0 — the widths of the intervals of ways 1–3 instead."""
    number, first, last, resamples, *other = task  # other — the size of the corpus, the number of labels (§10.7), the shares (§12.9)
    p = precision_population(number, *other)
    labels = 2 * int(p.budget.sum())
    n2, chance = allocation(p, labels), p.chance()
    out = np.empty((last - first, len(WAYS), 2 if resamples else 1))
    for r in range(first, last):
        rng = generator("precision", number + 1, r)
        u = rng.random(p.tests)
        valid = lambda i: u[p.test[i]] < chance[i]
        pick, mass = p.draw(rng, p.contexts)
        for w, plan in enumerate(([(range(6), labels)], [(range(3), n2[0]), (range(3, 6), n2[1])],
                                  [([k], p.budget[k % 3]) for k in range(6)], None)):
            table = np.zeros((len(pick), 3, 6))
            table[:, e.MASS] = mass
            if plan is None:  # §6, П4: the second sample is drawn from all pairs of the layer
                table[:, e.MASS, 3:] += mass[:, :3]
                plan = [([k], p.budget[k]) for k in range(3)] + [([k, k + 3], p.budget[k]) for k in range(3)]
            for j, (cells, n) in enumerate(plan):
                copy, pair = p.label(rng, pick, mass, list(cells), n)
                cell = p.cell[pair] if w < 3 else np.full(len(pair), j)
                np.add.at(table, (copy, e.LABELLED, cell), 1)
                np.add.at(table, (copy, e.VALID, cell), valid(pair))
            table = table.reshape(-1, 3, 2, 3)
            how = {"second": "all" if w == 3 else "clean", "design": ("subset", "outcome", "layers", "layers")[w]}
            if not resamples:
                out[r - first, w, 0] = e.quantities(table.sum(0), **how)["theta_all"]
            else:
                point = float(e.quantities(table.sum(0), **how)["theta_all"])
                draws = e.quantities(e.resample(table, resamples, rng), **how)["theta_all"]
                out[r - first, w] = [np.diff(e.interval(point, draws, m, True))[0] for m in e.METHODS]
    return number, first, out
