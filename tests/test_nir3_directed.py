"""Directed strategies S3 and S4 of NIR-3 (PLAN_NIR3.md, Задача 13; nir3/search.py, method.md §16.9).

A fake model with a known optimum on a dev question: one target state X at depth 3 is the only violation, the
margin grows along the representative path of X; a decoy sibling of the first step has a larger margin than the
first step of X and leads nowhere. S3 follows the signal into the decoy; S4 with width 2 keeps both and finds X; S4
with width 1 is S3. The rule for an undefined margin, the budget, the stop reasons and determinism.
"""
import importlib.util
import json
import tempfile
import unittest

from nir3 import chain, moves as mv, oracle, search
from scripts import nir3_search as cli

HAS_NATASHA = importlib.util.find_spec("natasha") is not None
CORPUS = "sberquad_val_dev"
EMPTY = {"text": "", "start": -1, "end": -1, "score": 0.0, "empty": True}
LOW = -5.0


class TableReader:
    """Margins and wrong answers from tables keyed by context; the default margin is LOW."""

    def __init__(self, margins, wrong=()):
        self.margins, self.wrong, self.pairs = margins, set(wrong), 0

    def predict_with_signal(self, pairs, golds):
        self.pairs += len(pairs)
        result = []
        for (context, _), references in zip(pairs, golds):
            text, start = references[0]
            margin = self.margins.get(context, LOW)
            signal = {"gold": 1.0, "competitor": None if margin is None else 1.0 + margin, "abstain": None,
                      "margin": margin}
            answer = dict(EMPTY) if context in self.wrong else {"text": text, "start": start, "end": start + len(text),
                                                               "score": 1.0, "empty": False}
            result.append((answer, signal))
        return result


def table_oracle(directory, margins, wrong=()):
    return oracle.Oracle("table", cache_dir=directory, reader=TableReader(margins, wrong),
                         identity={"model": "table", "revision": "0", "settings_sha256": "s", "signal": "t"})


def path_of(space, state):
    """The representative states from depth 1 to `state`."""
    path = [state]
    while path[-1].parent_state_id is not None:
        path.append(space.representative[path[-1].parent_state_id])
    return [s for s in reversed(path) if s.depth > 0]


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class DirectedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = cli.rows_of(cli.DEV)[:80]
        parse = mv.parser()
        cls.cases = []
        for mode in chain.MODES:
            for index, row in enumerate(rows):
                space = search.Space(row, CORPUS, index, mode, "P-base", parse, [search.sentence_moves("P-base")])
                layers = space.traverse(3)
                if len(layers[0]) >= 3 and layers[2]:
                    cls.cases.append(space)
        cls.temp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setup_target(self, space):
        """(target, path, decoy, margins): X — the first state of depth 3 in the hash order."""
        target = search.ordered(space.traverse(3)[2], 0)[0]
        path = path_of(space, target)
        first = space.traverse(1)[0]
        # the decoy: another state of depth 1 that is not a parent of the second step of the path
        decoy = next(s for s in search.ordered(first, 0) if s.state_id != path[0].state_id
                     and path[1].state_id not in {c.state_id for c in space.children(s)[0]})
        margins = {path[0].context: -2.0, path[1].context: -1.0, target.context: 0.5, decoy.context: -1.5}
        return target, path, decoy, margins

    def search_with(self, space, strategy, margins, wrong, budget=None, **params):
        with tempfile.TemporaryDirectory() as directory:
            return search.run(space, table_oracle(directory, margins, wrong), strategy, params, budget)

    def test_known_optimum(self):
        self.assertGreaterEqual(len(self.cases), 4)
        for space in self.cases:
            target, path, decoy, margins = self.setup_target(space)
            wrong = {target.context}
            without_decoy = {k: v for k, v in margins.items() if k != decoy.context}
            # S3 without the decoy follows the path to X: one batch of fresh children per step
            record, _, queried = self.search_with(space, "S3", without_decoy, wrong)
            self.assertEqual([v["state_id"] for v in record["violations"]], [target.state_id], space.input_index)
            self.assertEqual(record["first_violation"]["depth"], 3)
            expected, asked = [], set()
            for state in [space.root] + path[:2]:
                fresh = [c.state_id for c in search.ordered(space.children(state)[0], 0) if c.state_id not in asked]
                expected += fresh
                asked.update(fresh)
            self.assertEqual(queried, expected)
            self.assertEqual(record["stopped_by"], "space" if record["space"]["complete"] else "strategy")
            # with the decoy S3 goes into it and misses X; the beam of width 2 keeps both and finds X
            greedy, _, greedy_queried = self.search_with(space, "S3", margins, wrong)
            first = [s.state_id for s in space.traverse(1)[0]]
            step = [c.state_id for c in search.ordered(space.children(decoy)[0], 0) if c.state_id not in first]
            self.assertEqual(greedy_queried[:len(first) + len(step)][len(first):], step)
            self.assertNotIn(path[1].state_id, step)
            beam, _, _ = self.search_with(space, "S4", margins, wrong, beam=2)
            self.assertEqual([v["state_id"] for v in beam["violations"]], [target.state_id])
            if target.state_id not in greedy_queried:
                self.assertEqual(greedy["violations"], [])
            # S4 of width 1 is S3
            one, _, one_queried = self.search_with(space, "S4", margins, wrong, beam=1)
            self.assertEqual(one_queried, greedy_queried)
            self.assertEqual(one["violations"], greedy["violations"])
        missed = 0
        for space in self.cases:
            target, _, _, margins = self.setup_target(space)
            _, _, greedy_queried = self.search_with(space, "S3", margins, {target.context})
            missed += target.state_id not in greedy_queried
        self.assertGreater(missed, 0)  # the decoy works at least once: greedy is not optimal

    def test_undefined_margin_ranks_after_defined(self):
        space = self.cases[0]
        first = search.ordered(space.traverse(1)[0], 0)
        low = first[-1]
        margins = {s.context: None for s in first}
        margins[low.context] = -8.0  # defined but very low: still before every undefined margin
        _, _, queried = self.search_with(space, "S3", margins, ())
        step = [c.state_id for c in search.ordered(space.children(low)[0], 0)]
        self.assertEqual(queried[len(first):len(first) + len(step)],
                         [k for k in step if k not in queried[:len(first)]][:len(step)])
        # all undefined: the hash order decides
        margins = {s.context: None for s in first}
        _, _, queried = self.search_with(space, "S3", margins, ())
        step = [c.state_id for c in search.ordered(space.children(first[0])[0], 0) if c.state_id not in
                {s.state_id for s in first}]
        self.assertEqual(queried[len(first):len(first) + len(step)], step)

    def test_budget_stop_and_determinism(self):
        for space in self.cases:
            target, _, _, margins = self.setup_target(space)
            size = sum(len(layer) for layer in space.traverse(3))
            first = len(space.traverse(1)[0])
            for strategy, params in (("S3", {}), ("S4", {"beam": 2}), ("S4", {"beam": 3})):
                for budget in (1, first, first + 1, 6, None):
                    record, exports, queried = self.search_with(space, strategy, margins, {target.context}, budget, **params)
                    again = self.search_with(space, strategy, margins, {target.context}, budget, **params)
                    self.assertEqual((record, exports, queried), again)
                    self.assertLessEqual(record["queries"], size if budget is None else min(budget, size))
                    self.assertEqual(record["stopped_by"] == "space", record["space"]["complete"])
                    if budget is not None and budget < first:
                        self.assertEqual((record["stopped_by"], record["queries"]), ("budget", budget))
                    elif not record["space"]["complete"]:
                        self.assertIn(record["stopped_by"], ("budget", "strategy"))
                        if record["stopped_by"] == "strategy" and budget is not None:
                            self.assertLess(record["queries"], budget + 1)
        with self.assertRaises(ValueError):
            self.search_with(self.cases[0], "S4", {}, (), beam=0)


SAVED_DEV = cli.OUTPUT / "dev.json"


class SavedTest(unittest.TestCase):
    @unittest.skipUnless(SAVED_DEV.exists(), "scripts/nir3_search.py dev not run")
    def test_directed_runs_on_dev(self):
        report = json.loads(SAVED_DEV.read_text(encoding="utf8"))
        for mode, part in report["modes"].items():
            runs = part["runs"]
            for name in ("S3-B16", f"S4-b{cli.BEAM}-B16"):
                run = runs[name]
                self.assertLessEqual(run["max_queries"], 16, (mode, name))
                self.assertEqual(run["searched"], runs["S2-all"]["searched"])
                # every violation found within S(3) is found by the full traversal
                self.assertLessEqual(run["questions_with_violation"], runs["S2-all"]["questions_with_violation"])
                self.assertEqual(sum(run["stopped_by"].values()), report["questions"])
                self.assertEqual(part["repeat"][name],
                                 {"searches_identical": True, "states_identical": True, "model_calls": 0})


if __name__ == "__main__":
    unittest.main()
