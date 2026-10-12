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
from unittest import mock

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


BACK = "Пётр пришёл домой. Иван ушёл утром."  # the move A and its inverse in the first sentence, B in the second
BACK_ROW = {"id": "back", "context": BACK, "question": "Кто ушёл?", "answers": {"text": ["Иван"], "answer_start": [19]}}
BACK_MOVES = {  # name: (span of the text the move needs, its text there, the new order of the segments, group, insertion)
    "A": ((0, 18), "Пётр пришёл домой.", ((0, 5), (12, 17), (11, 12), (5, 11), (17, 35)), (12, 17), 5),
    "A-1": ((0, 18), "Пётр домой пришёл.", ((0, 5), (11, 17), (10, 11), (5, 10), (17, 35)), (5, 10), 17),
    "B": ((19, 35), "Иван ушёл утром.", ((0, 24), (29, 34), (28, 29), (24, 28), (34, 35)), (29, 34), 24),
}


def back_moves(row, parse, base):
    """A synthetic enumerator (nir3.search.Space): the moves of BACK_MOVES whose span the text has, honest maps."""
    from nir1.generator import compact_mapping
    text, found = row["context"], []
    for name, ((a, b), there, segments, (g0, g1), insertion) in BACK_MOVES.items():
        if text[a:b] != there:
            continue
        context, step = "", {}
        for x, y in segments:
            step.update({i: len(context) + i - x for i in range(x, y)})
            context += text[x:y]
        found.append({"move_id": f"{name}:{base[:8]}", "base": base, "sentence_index": 0 if a == 0 else 1,
                      "answer_sentence": a != 0, "family": "argument_group_move", "position": f"position {name}",
                      "group": {"text": text[g0:g1], "start": g0, "end": g1, "relation": "obl", "token_ids": [0]},
                      "destination_original_offset": insertion, "context": context,
                      "character_map": compact_mapping(step), "capitalization_changes": [],
                      "answers": {"text": ["Иван"], "answer_start": [step[19]]},
                      "decision": {"status": "ALLOW", "reason_codes": []}, "profile": "P-base",
                      "profile_status": "ALLOW", "profile_checks": None})
    return found


class ToSourceBeforeChecksTest(unittest.TestCase):
    """PLAN_SECOND_REVIEW.md, Задача 10 (decision of the user 12.10.2026): a state equal to its source is set aside as
    to_source before nir3.chain.checks, so the integrity of words (W4: the text changed) never meets it — in the
    successors of an R2 search and in a subchain [A, A⁻¹] of a minimized chain [A, B, A⁻¹] (NO, no certificate
    failure). Synthetic moves with honest maps; chain.checks recorded, with the real check of the integrity of words."""

    def setUp(self):
        from scripts import check_word_integrity
        self.seen, self.validated = [], []
        real = check_word_integrity.validate

        def checks(state, parse):
            self.seen.append(state.state_id)
            real(state.export())  # raises on a word rule: the test fails
            self.validated.append(state.state_id)
            return {"steps_allowed": True, "export_checker": True, "checker_error": None, "answer_tokens": True,
                    "sentences_stable": True}
        patcher = mock.patch.object(chain, "checks", side_effect=checks)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.space = search.Space(BACK_ROW, "synthetic", 0, "R2", "P-base", None, (back_moves,))
        self.root = self.space.root
        self.check_word_integrity = check_word_integrity

    def by_name(self, state, name):
        return next(m for m in self.space.moves_of(state) if m["move_id"].startswith(f"{name}:"))

    def test_a_move_back_to_the_source_is_to_source_before_the_checks(self):
        a = chain.apply(self.root, self.by_name(self.root, "A"))
        back = chain.apply(a, self.by_name(a, "A-1"))
        self.assertEqual(back.context, BACK)
        with self.assertRaisesRegex(ValueError, "W4 composite"):  # the check would refuse it
            self.check_word_integrity.validate(back.export())
        self.space.grow(1)
        layer = self.space.traverse(1)[0]
        state_a = next(s for s in layer if s.context == a.context)
        self.seen.clear()
        self.validated.clear()
        kids, counts = self.space.children(state_a)
        self.assertEqual(counts["to_source"], 1)
        self.assertNotIn(self.root.state_id, [k.state_id for k in kids])
        self.assertNotIn(self.root.state_id, self.seen)
        self.assertEqual(self.seen, self.validated)
        self.assertTrue(self.seen)  # the other child (A, B) went through the checks

    def test_a_subchain_back_to_the_source_is_no_without_a_certificate_failure(self):
        from nir4 import minimize as nir4_minimize
        self.space.grow(2)
        a = next(s for s in self.space.traverse(1)[0] if s.moves[0]["move_id"].startswith("A:"))
        ab = next(s for s in self.space.traverse(2)[1] if s.parent_state_id == a.state_id)
        aba = chain.apply(ab, self.by_name(ab, "A-1"))  # the violating chain [A, B, A⁻¹]
        self.assertEqual([m["move_id"].split(":")[0] for m in aba.moves], ["A", "B", "A-1"])
        for minimizer in (minimize.Minimizer, nir4_minimize.Minimizer):
            with self.subTest(minimizer=minimizer.__module__):
                self.seen.clear()
                counts = Counter()
                outcome, state, entry = minimizer(self.space, None, []).test(minimize.Chain(self.space, aba), [0, 2],
                                                                             counts)
                self.assertEqual((outcome, state.state_id, entry), (minimize.NO, self.root.state_id, None))
                self.assertEqual(counts["to_source"], 1)
                self.assertEqual(counts["certificate_failures"], 0)
                self.assertEqual(self.seen, [])  # chain.checks, and with it W4, is not called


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
