"""Recount of the spaces (PLAN_NIR3.md, Задача 14г; scripts/nir3_spaces.py recount, research/NIR3.md §23).

Sequences with multiplicity and the counts of the expansions of nir3.search.Space; the summary over questions
(percentiles, budgets); on the first questions of dev: S(D) of the search equals the states of Задача 10, the state
sets nest (P-strict ⊆ P-base ⊆ P-wide; without swaps ⊆ with swaps), sequences against Задача 10; the saved recount.
"""
import importlib.util
import itertools
import json
import math
import unittest

from nir3 import chain, profiles
from scripts import nir3_spaces as spaces
from tests import needs

HAS_PARSERS = (importlib.util.find_spec("natasha") is not None
               and importlib.util.find_spec("ufal") is not None)
SAVED = spaces.OUTPUT / "recount_dev.json"


class SummaryTest(unittest.TestCase):
    def test_distribution(self):
        values = list(range(1, 21))  # 1..20
        self.assertEqual(spaces.distribution(values), {"total": 210, "mean": 10.5, "median": 10.5, "p90": 18,
                                                       "p95": 19, "max": 20})
        self.assertEqual(spaces.distribution([0, 0, 7]), {"total": 7, "mean": 2.333, "median": 0, "p90": 7,
                                                          "p95": 7, "max": 7})

    def test_space_summary(self):
        def item(layers, sequences):
            return {"states_at_depth": layers, "states": list(itertools.accumulate(layers)),
                    "sequences": list(itertools.accumulate(sequences)), "source_moves": layers[0], "source_swaps": 0,
                    "counts": {"children": sum(sequences), "merged": 1}}
        items = [item([0, 0], [0, 0]), item([3, 2], [3, 4]), item([9, 30], [9, 60])]
        summary = spaces.space_summary(items, 2)
        self.assertEqual(summary["questions"], 3)
        first, second = summary["by_depth"]["1"], summary["by_depth"]["2"]
        self.assertEqual((first["questions_with_states_at_depth"], second["questions_with_states_at_depth"]), (2, 2))
        self.assertEqual(first["questions_over_budget"], {"8": 1, "16": 0, "32": 0, "64": 0})
        self.assertEqual(second["questions_over_budget"], {"8": 1, "16": 1, "32": 1, "64": 0})  # 39 states
        self.assertEqual(second["share_over_budget"]["8"], round(1 / 3, 4))
        self.assertEqual((first["sequences"], second["sequences"]), (12, 12 + 64))
        self.assertEqual(second["states"]["max"], 39)
        self.assertEqual(summary["expansion_counts"], {"children": 76, "merged": 3})


@unittest.skipUnless(HAS_PARSERS, "natasha or ufal.udpipe not installed")
@needs.udpipe
class QuestionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spaces.init_worker()
        rows = spaces.rows_of(spaces.DEV)[:12]
        cls.items = [item for _, item in map(spaces.recount_question, enumerate(rows)) if item is not None]

    def test_search_space_equals_task10_and_sets_nest(self):
        self.assertGreater(len(self.items), 5)
        for item in self.items:
            self.assertTrue(all(item["nested"].values()), item["nested"])
            for profile in profiles.PROFILES:
                for mode in chain.MODES:
                    found = item["spaces"][spaces.space_key(profile, mode, "moves")]
                    self.assertEqual(found["states"], item["task10"][profile][mode]["states"])
                    self.assertEqual(found["source_swaps"], 0)
                    with_swaps = item["spaces"][spaces.space_key(profile, mode, "moves+swaps")]
                    self.assertGreaterEqual(with_swaps["states"][-1], found["states"][-1])
                    self.assertEqual(with_swaps["source_moves"] - with_swaps["source_swaps"], found["source_moves"])

    def test_sequences(self):
        some = False
        for item in self.items:
            for profile in profiles.PROFILES:
                r1 = item["spaces"][spaces.space_key(profile, "R1", "moves")]
                task10 = item["task10"][profile]["R1"]
                if task10["excluded_by_checks"] == task10["merged"] == 0:  # every order of every set is a path
                    self.assertEqual(r1["sequences"], task10["sequences"])
                    some = some or r1["sequences"][1] > r1["states"][1]
                exact = [r1["states_at_depth"][k] * math.factorial(k + 1) for k in range(spaces.R1_DEPTH)]
                self.assertLessEqual(r1["sequences"], list(itertools.accumulate(exact)))
                r2 = item["spaces"][spaces.space_key(profile, "R2", "moves")]
                if r2["counts"].get("to_source", 0) == r2["counts"].get("duplicates", 0) == 0:
                    # Задача 10 also counts the paths back to the source and two moves to one child twice
                    self.assertEqual(r2["sequences"], item["task10"][profile]["R2"]["sequences"])
                self.assertEqual(r2["counts"]["children"] - r2["counts"]["merged"], r2["states"][-1])
        self.assertTrue(some)


@unittest.skipUnless(SAVED.exists(), "run scripts/nir3_spaces.py recount")
class SavedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(SAVED.read_text(encoding="utf8"))

    def test_task10_and_checks(self):
        report = self.report
        self.assertEqual(report["task10_reproduced"], {p: True for p in spaces.TASK10_PROFILES})
        self.assertTrue(all(v == 0 for v in report["nesting_violations"].values()))
        self.assertEqual(report["eligible_questions"], 584)
        for profile in profiles.PROFILES:
            for mode in chain.MODES:
                depth = spaces.DEPTHS[mode]
                summary = report["spaces"][spaces.space_key(profile, mode, "moves")]
                task10 = report["task10"][profile][mode]
                self.assertEqual(report["search_space_differs_from_task10"][f"{profile}|{mode}"],
                                 {"questions": 0, "states": 0})
                for d in range(1, depth + 1):
                    self.assertEqual(summary["by_depth"][str(d)]["states"]["total"], task10["states"][str(d)]["total"])
                    self.assertEqual(summary["by_depth"][str(d)]["questions_with_states_at_depth"],
                                     task10["states_at_depth"][str(d)]["questions_nonzero"])
                for d in range(1, depth + 1):
                    by_depth = summary["by_depth"][str(d)]
                    counts = [by_depth["questions_over_budget"][str(b)] for b in spaces.BUDGETS]
                    self.assertEqual(counts, sorted(counts, reverse=True))
                    self.assertLessEqual(by_depth["states"]["total"], by_depth["sequences"])

    def test_nesting_of_sizes(self):
        spaces_ = self.report["spaces"]
        for mode in chain.MODES:
            depth = str(spaces.DEPTHS[mode])
            for variant in spaces.VARIANTS:
                totals = [spaces_[spaces.space_key(p, mode, variant)]["by_depth"][depth]["states"]["total"]
                          for p in ("P-strict", "P-base", "P-wide")]
                self.assertEqual(totals, sorted(totals))
            for profile in profiles.PROFILES:
                self.assertLessEqual(spaces_[spaces.space_key(profile, mode, "moves")]["by_depth"][depth]["states"]["total"],
                                     spaces_[spaces.space_key(profile, mode, "moves+swaps")]["by_depth"][depth]["states"]["total"])


if __name__ == "__main__":
    unittest.main()
