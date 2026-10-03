"""Resources and the parameters of the protocol (PLAN_NIR3.md, Задача 15; scripts/nir3_resources.py, NIR3.md §24).

A run with a smaller budget is the initial segment of the run with a larger one for every strategy of the grid (fake
model, first dev questions, both modes); the results at every budget and the distinct states of a setting from the
segments; the cost model and the order of the choice of §24.1 on synthetic measures; the saved files.
"""
import importlib.util
import json
import tempfile
import unittest

from nir3 import moves as mv, search
from scripts import nir3_resources as res
from tests.test_nir3_search import FakeReader, fake_oracle

HAS_NATASHA = importlib.util.find_spec("natasha") is not None
SEARCH = res.OUTPUT / "search_dev.json"
CHOICE = res.OUTPUT / "choice.json"


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class SegmentTest(unittest.TestCase):
    def test_smaller_budget_is_the_initial_segment(self):
        parse = mv.parser()
        rows = res.rows_of(res.DEV)[:40]
        sources = {row["context"] for row in rows}
        checked = cut = 0
        with tempfile.TemporaryDirectory() as directory:
            model = fake_oracle(directory, FakeReader(sources))
            for mode in ("R1", "R2"):
                for index, row in enumerate(rows):
                    space = search.Space(row, res.CORPUS, index, mode, "P-wide", parse,
                                         [search.sentence_moves("P-wide")])
                    for strategy, depth, beam in res.grid():
                        params = res.params_of(strategy, depth, beam)
                        full, _, order = search.run(space, model, strategy, params, max(res.BUDGETS))
                        for budget in (1, 2, 5, 8):
                            record, _, part = search.run(space, model, strategy, params, budget)
                            self.assertEqual(part, order[:budget])
                            self.assertEqual([(v["state_id"], v["query_index"]) for v in record["violations"]],
                                             [(v["state_id"], v["query_index"]) for v in full["violations"]
                                              if v["query_index"] <= budget])
                            self.assertEqual(record["space"]["complete"],
                                             full["space"]["complete"] and len(order) <= budget)
                            checked += 1
                            cut += len(order) > budget
        self.assertGreater(cut, 100)  # many runs are cut by the smaller budgets
        self.assertGreater(checked, 1000)


class CountingTest(unittest.TestCase):
    def test_results_at_every_budget(self):
        results = res.Results()
        run = {"searched": True, "skip": None, "order": tuple(range(20)), "violations": [(3, 1), (12, 2), (17, 3)],
               "complete": True}
        results.add("m", "R1|P-base", "S2", 3, None, run)
        results.add("m", "R1|P-base", "S2", 3, None, {"searched": False, "skip": "source_incorrect", "order": (),
                                                       "violations": [], "complete": False})
        rows = {r["budget"]: r for r in results.export()}
        self.assertEqual(rows[8]["queries"], 8)
        self.assertEqual((rows[8]["violations"], rows[16]["violations"], rows[32]["violations"]), (1, 2, 3))
        self.assertEqual((rows[8]["budget_cut"], rows[32]["budget_cut"]), (1, 0))
        self.assertEqual((rows[16].get("complete", 0), rows[32]["complete"]), (0, 1))
        self.assertEqual(rows[64]["queries_to_first_violation"], 3)
        self.assertEqual(rows[8].get("first_violation_depth_ge_2", 0), 0)
        self.assertEqual(rows[8]["skipped_source_incorrect"], 1)
        self.assertEqual(rows[8]["questions"], 2)

    def test_union_of_segments(self):
        runs = {("R1|P-base", "S0", 1, None): (0, 1, 2),
                ("R1|P-base", "S2", 3, None): (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
                ("R1|P-base", "S4", 3, 2): (0, 3, 10, 11),
                ("R1|P-base", "S4", 3, 3): (0, 3, 12, 13, 14),
                ("R2|P-wide", "S1", 2, None): tuple(range(100, 120)),
                ("R2|P-wide", "S1", 3, None): tuple(range(200, 230))}
        sizes = res.union_sizes(runs)
        self.assertEqual(sizes[("all", 3, 8, 2)], len(set(range(8)) | {10, 11} | set(range(200, 208))))
        self.assertEqual(sizes[("all", 3, 8, 3)], len(set(range(8)) | {12, 13, 14} | set(range(200, 208))))
        self.assertEqual(sizes[("all", 2, 16, 2)], len({0, 1, 2} | set(range(100, 116))))
        self.assertEqual(sizes[("R1|P-base", 3, 64, 4)], 10)
        self.assertEqual(sizes[("R2|P-wide", 3, 64, 2)], 30)
        self.assertEqual(sizes[("all", "any", 64, "any")], 10 + 5 + 20 + 30)

    def test_settings_of_a_run(self):
        self.assertTrue(res.in_setting("S0", 1, None, 4, 3))
        self.assertTrue(res.in_setting("S4", 3, 2, 3, 2))
        self.assertFalse(res.in_setting("S4", 3, 3, 3, 2))
        self.assertFalse(res.in_setting("S1", 2, None, 3, 2))
        self.assertEqual(len(list(res.grid())), 1 + 3 * (3 + 3))


def synthetic(c4=1.0, t=0.01):
    """Measures where the per-question costs grow with depth, budget and beam."""
    g = {(d, b, x): 1 + d * b / 8 + x / 10 for d in res.DEPTHS for b in res.BUDGETS for x in res.BEAMS}
    return {"c": {2: 0.05, 3: 0.1, 4: c4}, "g": {m: dict(g) for m in res.MODELS},
            "t": {m: t for m in res.MODELS},
            "s": {m: {(d, x): 0.01 * d for d in res.DEPTHS for x in res.BEAMS} for m in res.MODELS}}


class RuleTest(unittest.TestCase):
    def test_cost(self):
        measure = synthetic()
        got = res.cost(measure, 0.5, 3, 16, 2)
        questions = sum(n for n, _ in res.CORPORA.values())
        models = sum(n * len(m) for n, m in res.CORPORA.values())
        g = 1 + 3 * 16 / 8 + 0.2
        self.assertAlmostEqual(got["models"], 0.5 * models * g * 0.01)
        self.assertAlmostEqual(got["spaces"], 0.5 * questions * 0.1 / res.WORKERS)
        self.assertAlmostEqual(got["overhead"], 0.5 * models * 0.03)
        self.assertAlmostEqual(got["hours"], res.MARGIN * (got["models"] + got["spaces"] + got["overhead"]) / 3600)
        # a model absent on dev takes the largest g of the dev models and t of its architecture
        measure["g"]["mbert_tydiqa"] = {k: v * 3 for k, v in measure["g"]["mbert_tydiqa"].items()}
        measure["t"]["mdeberta_squad2"] = 0.02
        raised = res.cost(measure, 0.5, 3, 16, 2)
        self.assertGreater(raised["models"], got["models"])

    def test_choice_order(self):
        # everything fits
        self.assertEqual(res.choose_values(synthetic(), limit_hours=1e9),
                         {"fraction": 1.0, "depth": 4, "budget_max": 64, "beam": 4, "fits": True})
        # depth 4 is too slow to build: the largest depth that fits, then the largest budget and beam
        measure = synthetic(c4=50.0)
        limit = res.cost(measure, 1.0, 3, 64, 4)["hours"] + 0.01
        self.assertLess(limit, res.cost(measure, 1.0, 4, 8, 2)["hours"])
        self.assertEqual(res.choose_values(measure, limit_hours=limit),
                         {"fraction": 1.0, "depth": 3, "budget_max": 64, "beam": 4, "fits": True})
        # the budget is limited before the beam
        limit = res.cost(measure, 1.0, 3, 16, 4)["hours"] + 0.001
        chosen = res.choose_values(measure, limit_hours=limit)
        self.assertEqual((chosen["depth"], chosen["budget_max"]), (3, 16))
        self.assertTrue(res.cost(measure, 1.0, 3, 16, chosen["beam"])["hours"] <= limit)
        # the sample is reduced first
        limit = res.cost(measure, 0.5, 2, 8, 2)["hours"] + 0.001
        self.assertEqual(res.choose_values(measure, limit_hours=limit)["fraction"], 0.5)
        # nothing fits
        self.assertEqual(res.choose_values(measure, limit_hours=1e-9),
                         {"fraction": 0.125, "depth": 2, "budget_max": 8, "beam": 2, "fits": False})


@unittest.skipUnless(SEARCH.exists() and CHOICE.exists(), "run scripts/nir3_resources.py search and choose")
class SavedTest(unittest.TestCase):
    def test_saved_runs_and_choice(self):
        report = json.loads(SEARCH.read_text(encoding="utf8"))
        for model in res.MODELS:
            check = report["segments_check"][model]
            self.assertEqual(check["identical"], check["runs"])
            self.assertTrue(report["models_resources"][model]["union_check"])
        choice = json.loads(CHOICE.read_text(encoding="utf8"))
        measure = res.measures(report)
        self.assertEqual(res.choose_values(measure), choice["chosen"])
        chosen = choice["chosen"]
        hours = lambda f, d, b, x: res.cost(measure, f, d, b, x)["hours"]
        self.assertLessEqual(hours(chosen["fraction"], chosen["depth"], chosen["budget_max"], chosen["beam"]),
                             res.LIMIT_HOURS)
        larger = [x for x in res.BEAMS if x > chosen["beam"]]
        self.assertTrue(all(hours(chosen["fraction"], chosen["depth"], chosen["budget_max"], x) > res.LIMIT_HOURS
                            for x in larger))


if __name__ == "__main__":
    unittest.main()
