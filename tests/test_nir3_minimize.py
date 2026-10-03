"""Minimization of violating chains (PLAN_NIR3.md, Задача 14; nir3/minimize.py, method.md §16.6, §16.10).

ddmin on synthetic outcomes (1-minimality on random predicates); on dev question 75 (R1, a chain of four moves) a
fake model whose violations are a known predicate of the subset of moves: a single step, an interacting pair, a
1-minimal chain of four with a violating proper pair (restart), the full chain only (fully checked, and not with
K_int = 3); Q_min against the states of the search; in R2 the re-derivation reproduces every chain, agrees with R1
when the moves stand in different sentences, and some deletions are inapplicable; the saved dev run.
"""
from collections import Counter
import importlib.util
import itertools
import json
import random
import tempfile
import unittest

from nir3 import chain, minimize, moves as mv, oracle, search
from scripts import nir3_minimize as cli
from scripts import nir3_search as searches

HAS_NATASHA = importlib.util.find_spec("natasha") is not None
CORPUS = "sberquad_val_dev"
QUESTION = 75  # R1 states of depth 1..4: 6, 14, 16, 9
EMPTY = {"text": "", "start": -1, "end": -1, "score": 0.0, "empty": True}


class Synthetic(minimize.Minimizer):
    """A minimizer whose test() is a predicate of the kept indices (no states, no model)."""

    def __init__(self, predicate):
        self.predicate, self.memo, self.calls = predicate, {}, 0

    def test(self, chain_, indices, counts):
        key = tuple(indices)
        if key not in self.memo:
            self.calls += 1
            self.memo[key] = (minimize.VIOLATION if self.predicate(frozenset(indices)) else minimize.NO, None, None)
        return self.memo[key]


class DdminTest(unittest.TestCase):
    def test_known_minimum(self):
        m = Synthetic(lambda s: {1, 5} <= s)
        self.assertEqual(m.ddmin(None, list(range(8)), Counter()), [1, 5])

    def test_one_minimal_on_random_predicates(self):
        rng = random.Random(0)
        for _ in range(300):
            n = rng.randint(1, 7)
            full = frozenset(range(n))
            violating = {full} | {frozenset(s) for k in range(1, n) for s in itertools.combinations(range(n), k)
                                  if rng.random() < 0.15}
            m = Synthetic(lambda s: s in violating)
            c = m.ddmin(None, list(range(n)), Counter())
            self.assertIn(frozenset(c), violating)
            self.assertEqual(c, sorted(c))
            for i in c if len(c) > 1 else []:
                self.assertNotIn(frozenset(c) - {i}, violating)


class TableReader:
    def __init__(self, wrong):
        self.wrong, self.pairs = set(wrong), 0

    def predict_with_signal(self, pairs, golds):
        self.pairs += len(pairs)
        result = []
        for (context, _), references in zip(pairs, golds):
            text, start = references[0]
            answer = dict(EMPTY) if context in self.wrong else {"text": text, "start": start,
                                                               "end": start + len(text), "score": 1.0, "empty": False}
            result.append((answer, {"gold": 1.0, "competitor": 0.0, "abstain": None, "margin": -1.0}))
        return result


def table_oracle(directory, wrong):
    return oracle.Oracle("table", cache_dir=directory, reader=TableReader(wrong),
                         identity={"model": "table", "revision": "0", "settings_sha256": "s", "signal": "t"})


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class MinimizeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = searches.rows_of(searches.DEV)
        cls.parse = mv.parser()
        cls.space = search.Space(cls.rows[QUESTION], CORPUS, QUESTION, "R1", "P-base", cls.parse,
                                 [search.sentence_moves("P-base")])
        # a chain of four moves whose every subset passes the checks of a state
        for state in search.ordered(cls.space.traverse(4)[3], 0):
            chain_ = minimize.Chain(cls.space, state)
            m = minimize.Minimizer(cls.space, None, [])
            subsets = {}
            for k in range(1, 5):
                for sub in itertools.combinations(range(4), k):
                    built = m.build(chain_, list(sub))
                    if built is not None and chain.admissible(chain.checks(built, cls.parse)):
                        subsets[frozenset(sub)] = built
            if len(subsets) == 15:
                cls.state, cls.chain, cls.subsets = state, chain_, subsets
                break

    def minimize_with(self, predicate, search_queried=(), k_int=minimize.K_INT):
        wrong = {s.context for sub, s in self.subsets.items() if predicate(sub)}
        with tempfile.TemporaryDirectory() as directory:
            minimizer = minimize.Minimizer(self.space, table_oracle(directory, wrong), search_queried, k_int)
            result, export = minimizer.minimize(self.state)
            return result, export, minimizer

    def test_single_step(self):
        result, export, _ = self.minimize_with(lambda s: 2 in s)
        self.assertEqual((result["minimal"]["indices"], result["class"], result["fully_checked"]),
                         ([2], "single_step", None))
        self.assertEqual(result["minimal"]["state_id"], self.subsets[frozenset({2})].state_id)
        self.assertTrue(result["recertified"])
        self.assertEqual(export["chain"]["state_id"], result["minimal"]["state_id"])
        self.assertEqual(result["minimal"]["divergence"], "empty")

    def test_interacting_pair(self):
        result, _, _ = self.minimize_with(lambda s: {0, 3} <= s)
        self.assertEqual((result["minimal"]["indices"], result["class"], result["fully_checked"]),
                         ([0, 3], "interaction", True))
        self.assertEqual(result["restarts"], 0)

    def test_restart_from_a_violating_proper_subchain(self):
        full = frozenset(range(4))
        result, _, _ = self.minimize_with(lambda s: s == full or s == frozenset({0, 2}))
        self.assertEqual((result["minimal"]["indices"], result["class"], result["restarts"]), ([0, 2], "interaction", 1))
        self.assertTrue(result["fully_checked"])

    def test_full_chain_and_k_int(self):
        full = frozenset(range(4))
        result, _, _ = self.minimize_with(lambda s: s == full)
        self.assertEqual((result["minimal"]["length"], result["class"], result["fully_checked"]), (4, "interaction", True))
        self.assertEqual(result["interaction_tested"], 14)  # 2^4 - 2
        short, _, _ = self.minimize_with(lambda s: s == full, k_int=3)
        self.assertEqual((short["fully_checked"], short["interaction_tested"]), (False, 0))

    def test_queries_against_the_search(self):
        predicate = lambda s: {0, 3} <= s
        alone, _, minimizer = self.minimize_with(predicate)
        self.assertEqual(alone["queries_min"], len(minimizer.asked))
        self.assertEqual(alone["queries_from_search"], 0)
        everything = [s.state_id for s in self.subsets.values()]
        served, _, _ = self.minimize_with(predicate, search_queried=everything)
        self.assertEqual(served["queries_min"], 0)
        self.assertEqual(served["queries_from_search"], alone["queries_min"])
        # two violations of one search share Q_min: a state is counted once
        wrong = {s.context for sub, s in self.subsets.items() if predicate(sub)}
        with tempfile.TemporaryDirectory() as directory:
            minimizer = minimize.Minimizer(self.space, table_oracle(directory, wrong), [])
            first, _ = minimizer.minimize(self.state)
            other = self.subsets[frozenset({0, 1, 3})]
            second, _ = minimizer.minimize(self.space.representative.get(other.state_id, other))
        self.assertEqual(first["queries_min"] + second["queries_min"], len(minimizer.asked))
        self.assertEqual(len(minimizer.asked), len(set(minimizer.asked)))


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class RederivationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = searches.rows_of(searches.DEV)[:60]
        parse = mv.parser()
        cls.pairs = []
        for index, row in enumerate(rows):
            spaces = {mode: search.Space(row, CORPUS, index, mode, "P-base", parse, [search.sentence_moves("P-base")])
                      for mode in chain.MODES}
            if spaces["R2"].admitted_source_moves:
                cls.pairs.append(spaces)

    def test_full_chains_are_reproduced(self):
        checked = 0
        for spaces in self.pairs:
            space = spaces["R2"]
            m = minimize.Minimizer(space, None, [])
            for layer in space.traverse(3):
                for state in layer:
                    chain_ = minimize.Chain(space, state)
                    self.assertEqual(m.build(chain_, list(range(chain_.length))).state_id, state.state_id)
                    checked += 1
        self.assertGreater(checked, 100)

    def test_r2_subchains_equal_r1_subsets_in_different_sentences(self):
        compared, inapplicable = 0, 0
        for spaces in self.pairs:
            r1, r2 = spaces["R1"], spaces["R2"]
            by_signature = {minimize.signature(r1.root, m): m for m in r1.admitted_source_moves}
            m2, m1 = minimize.Minimizer(r2, None, []), minimize.Minimizer(r1, None, [])
            for layer in r2.traverse(3)[1:]:
                for state in layer:
                    chain_ = minimize.Chain(r2, state)
                    sentences = [m["sentence_index"] for m in state.moves]
                    if len(set(sentences)) < len(sentences):
                        for i in range(chain_.length):
                            rest = [j for j in range(chain_.length) if j != i]
                            inapplicable += m2.build(chain_, rest) is None
                        continue
                    source_moves = [by_signature[s] for s in chain_.signatures]
                    for k in range(1, chain_.length):
                        for sub in itertools.combinations(range(chain_.length), k):
                            built = m2.build(chain_, list(sub))
                            r1_state = r1.root
                            for i in sub:
                                r1_state = chain.apply_r1(r1_state, source_moves[i])
                            self.assertEqual(built.state_id, r1_state.state_id)
                            compared += 1
        self.assertGreater(compared, 50)
        self.assertGreater(inapplicable, 0)  # dependent moves in one sentence: some deletions are inapplicable


SAVED = cli.OUTPUT / "dev.json"


class SavedTest(unittest.TestCase):
    @unittest.skipUnless(SAVED.exists(), "scripts/nir3_minimize.py dev not run")
    def test_dev_minimization(self):
        report = json.loads(SAVED.read_text(encoding="utf8"))
        for mode, part in report["modes"].items():
            for label, run in part["runs"].items():
                self.assertEqual(run["recertified"], run["violations"], (mode, label))
                self.assertEqual(sum(run["classes"].values()), run["violations"])
                self.assertEqual(sum(run["minimal_length"].values()), run["violations"])
                self.assertTrue(all(k.split("->")[1] <= k.split("->")[0] for k in run["violation_depth_to_minimal_length"]))
                self.assertEqual(run["tests"].get("certificate_failures", 0), 0)
                cost = run["cost"]
                self.assertEqual(cost["total_without_transfer"],
                                 cost["source_queries"] + cost["search_queries"] + cost["minimization_queries"])
                self.assertEqual(run["queries_min"], cost["minimization_queries"])
                self.assertEqual(part["repeat"][label], {"minimizations_identical": True,
                                                         "minimal_states_identical": True, "model_calls": 0})
            # a full traversal in R1 asks every state of S(3): every subset of a violating chain is served by it
            if mode == "R1":
                self.assertEqual(part["runs"]["S2-all"]["queries_min"], 0)


if __name__ == "__main__":
    unittest.main()
