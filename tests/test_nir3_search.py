"""Search strategies S0–S2 of NIR-3 (PLAN_NIR3.md, Задача 12; nir3/search.py, scripts/nir3_search.py).

On the first dev questions with a fake model whose violations are known: S0 equals the ALLOW layer of NIR-2 on the
sentence of the answer; budgets are respected and the stop reasons agree with the size of S(D); every strategy is
deterministic and does not depend on other strategies run on the same space; a full traversal finds every
violation of S(D); skips; the strategies take any enumeration of moves; the type of a violation equals NIR-2 at
depth 1; the saved dev runs.
"""
import importlib.util
import json
import tempfile
import unittest

from nir2 import oracle as nir2_oracle
from nir3 import chain, moves as mv, oracle, search
from scripts import nir3_search as cli
from scripts.audit_sberquad import canonical, digest

HAS_NATASHA = importlib.util.find_spec("natasha") is not None
QUESTIONS = 80
CORPUS = "sberquad_val_dev"
EMPTY = {"text": "", "start": -1, "end": -1, "score": 0.0, "empty": True}


def wrong(context):
    return int(digest(context)[-1], 16) < 4


class FakeReader:
    """Answers the first reference, except an empty answer on contexts with wrong() that are not sources (or on
    every context with wrong() when `sources` is None)."""

    def __init__(self, sources=None):
        self.sources, self.pairs = sources, 0

    def predict_with_signal(self, pairs, golds):
        self.pairs += len(pairs)
        result = []
        for (context, _), references in zip(pairs, golds):
            text, start = references[0]
            margin = round(int(digest(context)[:4], 16) / 65535 - 0.5, 4)
            signal = {"gold": 1.0, "competitor": 1.0 + margin, "abstain": None, "margin": margin}
            if wrong(context) and (self.sources is None or context not in self.sources):
                result.append((dict(EMPTY), signal))
            else:
                result.append(({"text": text, "start": start, "end": start + len(text), "score": 1.0, "empty": False},
                               signal))
        return result


def fake_oracle(directory, reader):
    return oracle.Oracle("fake", cache_dir=directory, reader=reader,
                         identity={"model": "fake", "revision": "0", "settings_sha256": "s", "signal": "t"})


def make_spaces(rows, mode, parse, enumerators=None):
    return [search.Space(row, CORPUS, index, mode, "P-base", parse, enumerators or [search.sentence_moves("P-base")])
            for index, row in enumerate(rows)]


def states_of(space, depth):
    return [s for layer in space.traverse(depth) for s in layer] if space.root is not None else []


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class SearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = cli.rows_of(cli.DEV)[:QUESTIONS]
        cls.parse = mv.parser()
        cls.spaces = {mode: make_spaces(cls.rows, mode, cls.parse) for mode in chain.MODES}
        cls.temp = tempfile.TemporaryDirectory()
        cls.sources = {row["context"] for row in cls.rows}
        cls.reader = FakeReader(cls.sources)
        cls.oracle = fake_oracle(cls.temp.name, cls.reader)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def run_all(self, spaces, strategy, budget=None, params=None, model=None):
        return [search.run(s, model or self.oracle, strategy, params, budget) for s in spaces]

    def test_s0_equals_the_allow_layer_of_nir2_on_the_answer_sentence(self):
        from nir1.generator import Generator
        generator = Generator(parser=self.parse, candidates=mv.CONFIG["candidates"], positions=mv.CONFIG["positions"],
                              families=mv.CONFIG["families"], casing=mv.CONFIG["casing"])
        with tempfile.TemporaryDirectory() as directory:
            model = cli.reference_oracle(directory)
            compared = 0
            for index, row in enumerate(self.rows[:60]):
                record = generator.generate(row)
                # the key of a NIR-2 test (nir2/suite.py::build): corpus, source hash, new context, mapped starts
                expected = {digest(canonical([CORPUS, record["source_sha256"], c["context"],
                                              [a["start"] for a in c["mapped_answers"]]]))
                            for c in record["candidates"] if c["decision"]["status"] == "ALLOW"}
                for mode in chain.MODES:
                    space = self.spaces[mode][index]
                    _, _, queried = search.run(space, model, "S0")
                    kids = {c.state_id: c for c in space.children(space.root)[0]} if space.root else {}
                    answer = {k for k in queried if kids[k].moves[0]["answer_sentence"]}
                    self.assertEqual(answer, expected, (index, mode))
                    compared += len(expected)
            self.assertGreater(compared, 5)

    def test_budget_and_stop_reasons(self):
        for mode in chain.MODES:
            for space in self.spaces[mode]:
                size = len(states_of(space, 3))
                for strategy, budget in (("S0", None), ("S0", 1), ("S1", 2), ("S1", None), ("S2", 1), ("S2", 3),
                                         ("S2", None)):
                    record, _, queried = search.run(space, self.oracle, strategy, budget=budget)
                    if not record["searched"]:
                        self.assertEqual((record["queries"], record["stopped_by"]), (0, "skipped"))
                        continue
                    limit = len(space.traverse(1)[0]) if strategy == "S0" else size
                    self.assertLessEqual(record["queries"], budget if budget is not None else limit)
                    self.assertEqual(record["queried_sha256"], digest(canonical(queried)))
                    self.assertEqual(record["stopped_by"] == "space", record["space"]["complete"])
                    if record["space"]["complete"]:
                        self.assertEqual(record["queries"], limit)
                    elif strategy != "S1":
                        self.assertEqual((record["stopped_by"], record["queries"]), ("budget", budget))
                    self.assertEqual(sum(record["queries_by_depth"].values()), record["queries"])

    def test_determinism_and_independence_of_other_strategies(self):
        configs = (("S0", None), ("S1", 3), ("S2", 3), ("S2", None))
        alone = {}
        for strategy, budget in configs:
            fresh = make_spaces(self.rows, "R2", self.parse)
            alone[(strategy, budget)] = [canonical(r[:2]) for r in self.run_all(fresh, strategy, budget)]
        shared = make_spaces(self.rows, "R2", self.parse)
        for strategy, budget in reversed(configs):
            self.assertEqual([canonical(r[:2]) for r in self.run_all(shared, strategy, budget)],
                             alone[(strategy, budget)], (strategy, budget))
        # another seed changes the order of the queries of S1, not the rule
        a = self.run_all(self.spaces["R1"], "S1", 2, {"seed": 0})
        b = self.run_all(self.spaces["R1"], "S1", 2, {"seed": 1})
        self.assertNotEqual([r[0]["queried_sha256"] for r in a], [r[0]["queried_sha256"] for r in b])

    def test_full_traversal_finds_every_violation(self):
        checked = 0
        for mode in chain.MODES:
            for space in self.spaces[mode]:
                record, exports, queried = search.run(space, self.oracle, "S2", budget=None)
                if not record["searched"]:
                    continue
                states = states_of(space, 3)
                expected = [s.state_id for s in states if wrong(s.context)]
                found = [v["state_id"] for v in record["violations"]]
                self.assertEqual(sorted(found), sorted(expected))
                self.assertEqual(sorted(queried), sorted(s.state_id for s in states))
                self.assertEqual([queried[v["query_index"] - 1] for v in record["violations"]], found)
                self.assertEqual(found, sorted(found, key=queried.index))
                self.assertEqual(record["first_violation"], record["violations"][0] if found else None)
                for v in record["violations"]:
                    self.assertEqual(v["divergence"], "empty")
                    self.assertEqual(exports[v["state_id"]]["chain"]["state_id"], v["state_id"])
                    self.assertTrue(chain.admissible(exports[v["state_id"]]["chain"]["checks"]))
                s0, _, _ = search.run(space, self.oracle, "S0")
                self.assertEqual({v["state_id"] for v in s0["violations"]},
                                 {v["state_id"] for v in record["violations"] if v["depth"] == 1})
                checked += len(found)
        self.assertGreater(checked, 10)

    def test_skips(self):
        space = next(s for s in self.spaces["R1"] if s.admitted_source_moves)
        with tempfile.TemporaryDirectory() as directory:
            reader = FakeReader(sources=None)
            model = fake_oracle(directory, reader)
            record, _, _ = search.run(space, model, "S2", budget=4, excluded=True)
            self.assertEqual((record["skip_reason"], reader.pairs, record["source_prediction"]),
                             ("excluded_context", 0, None))
        empty = next(s for s in self.spaces["R1"] if s.root is not None and not s.admitted_source_moves)
        record, _, _ = search.run(empty, fake_oracle(self.temp.name, FakeReader({empty.source["context"]})), "S2")
        self.assertEqual((record["searched"], record["skip_reason"]), (False, "no_moves"))
        source = next(s for s in self.spaces["R1"] if s.admitted_source_moves and wrong(s.source["context"]))
        with tempfile.TemporaryDirectory() as directory:
            record, _, _ = search.run(source, fake_oracle(directory, FakeReader(None)), "S2")
        self.assertEqual((record["skip_reason"], record["queries"], record["source_correct"]),
                         ("source_incorrect", 0, False))

    def test_strategies_take_any_enumeration_of_moves(self):
        base = search.sentence_moves("P-base")

        def wide(row, parse, base_id):  # DEFER admitted too (as the profile P-wide of Задача 14а will do)
            moves = base(row, parse, base_id)
            for move in moves:
                if move["decision"]["status"] in ("ALLOW", "DEFER"):
                    move["profile_status"] = "ALLOW"
            return moves

        def only_time(row, parse, base_id):
            return [m for m in base(row, parse, base_id) if m["family"] == "time_group_move"]

        larger = 0
        for index in range(len(self.rows)):
            narrow = make_spaces(self.rows[index:index + 1], "R1", self.parse, [only_time])[0]
            normal = self.spaces["R1"][index]
            broad = search.Space(self.rows[index], CORPUS, index, "R1", "P-base", self.parse, [wide])
            ids = [{s.state_id for s in states_of(space, 2)} for space in (narrow, normal, broad)]
            self.assertTrue(ids[0] <= ids[1] <= ids[2])
            larger += len(ids[2]) > len(ids[1])
            record, _, queried = search.run(broad, self.oracle, "S2", budget=None, params={"depth": 2})
            if record["searched"]:
                self.assertEqual(set(queried), ids[2])
        self.assertGreater(larger, 0)

    def test_type_of_a_violation_equals_nir2_at_depth_one(self):
        events = {"consistent": False, "violation": True, "test_correct": False, "source_correct": True}
        compared = 0
        for mode in chain.MODES:
            for space in self.spaces[mode]:
                for state in (space.traverse(1)[0] if space.root else []):
                    move = state.moves[0]
                    test = {"mapped_answers": state.mapped_answers(), "primary": {"group": move["group"]},
                            "certificate": state.certificate()}
                    (begin, end), = search.group_images(state)
                    gold = state.mapped_answers()[0]
                    predictions = [dict(EMPTY),
                                   {"text": state.context[begin:end], "start": begin, "end": end, "empty": False},
                                   {"text": state.context[gold["start"]:gold["end"] + 3], "start": gold["start"],
                                    "end": gold["end"] + 3, "empty": False},
                                   {"text": state.context[:2], "start": 0, "end": 2, "empty": False}]
                    for p in predictions:
                        self.assertEqual(search.divergence(state, p), nir2_oracle.divergence(test, p, events))
                    compared += 1
        self.assertGreater(compared, 50)

    def test_images_of_moved_groups(self):
        checked = 0
        for mode in chain.MODES:
            for space in self.spaces[mode]:
                for state in states_of(space, 3):
                    if state.punctuation_changes():
                        continue
                    for move, (begin, end) in zip(state.moves, search.group_images(state)):
                        self.assertEqual(state.context[begin:end].lower(), move["group"]["text"].lower())
                        checked += 1
        self.assertGreater(checked, 100)


SAVED_NIR2 = cli.OUTPUT / "nir2_dev.json"
SAVED_DEV = cli.OUTPUT / "dev.json"


class SavedTest(unittest.TestCase):
    @unittest.skipUnless(SAVED_NIR2.exists(), "scripts/nir3_search.py nir2 not run")
    def test_s0_against_nir2_on_dev(self):
        report = json.loads(SAVED_NIR2.read_text(encoding="utf8"))
        for mode, part in report["modes"].items():
            self.assertEqual(part["questions_equal_up_to_excluded"], part["questions"], mode)
            self.assertEqual(part["s0_states_missing_in_nir2"], [])
            self.assertTrue(all(m["excluded_by"] for m in part["nir2_tests_missing_in_s0"]))
            self.assertEqual(part["nir2_allow_tests"], report["suite"]["allow_layer"])
        self.assertEqual(report["r1_r2_same_depth1_states"], report["modes"]["R1"]["questions"])

    @unittest.skipUnless(SAVED_DEV.exists(), "scripts/nir3_search.py dev not run")
    def test_dev_runs(self):
        report = json.loads(SAVED_DEV.read_text(encoding="utf8"))
        for mode, part in report["modes"].items():
            self.assertEqual(part["space"]["questions_same_as_task10"], report["questions"], mode)
            self.assertEqual(part["space"]["states_at_depth"], part["space"]["task10_states_at_depth"], mode)
            for name, repeat in part["repeat"].items():
                self.assertEqual(repeat, {"searches_identical": True, "states_identical": True, "model_calls": 0}, name)
            runs = part["runs"]
            self.assertLessEqual(runs["S2-B16"]["max_queries"], 16)
            self.assertEqual(runs["S2-all"]["stopped_by"].get("budget", 0), 0)
            self.assertEqual(runs["S0-all"]["searched"], runs["S2-all"]["searched"])
            # full traversal finds at least what S0 finds (S0 ⊆ S2 without budget)
            self.assertGreaterEqual(runs["S2-all"]["questions_with_violation"], runs["S0-all"]["questions_with_violation"])


if __name__ == "__main__":
    unittest.main()
