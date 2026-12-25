"""The recorded results of Задача 3 (research/validity.md §10): the choice and the verdicts follow from the recorded numbers by
the rules of §9.4–9.6; the points of the retrospective are computed anew for XQuAD."""
import json
import unittest
from unittest import mock

import validity
from validity import estimate as e, retrospective, simulate as s

FOLDER = validity.ROOT / "outputs/validity/estimate"


def read(name):
    return json.loads((FOLDER / name).read_text(encoding="utf-8"))


def least(rows, method, quantities):
    return min(r["coverage"][method][q] for r in rows if r["u2"] for q in quantities)


class RecordTest(unittest.TestCase):
    def test_the_choice_and_u2(self):
        choice, check = read("choice.json"), read("check.json")
        for rows in (choice["scenarios"], check["scenarios"]):
            self.assertEqual([r["scenario"] for r in rows], list(s.scenarios()))
            self.assertEqual(sum(r["u2"] for r in rows), 27)
        for what, quantities in (("shares", s.JUDGED), ("gaps", e.GAPS)):
            first, second = (least(choice["scenarios"], m, quantities) for m in e.METHODS)
            self.assertEqual(choice[what]["method"], e.METHODS[0] if first >= .935 or first >= second else e.METHODS[1])
            self.assertEqual(check["method"][what], choice[what]["method"])
        self.assertEqual(check["u2"]["passed"], least(check["scenarios"], check["method"]["shares"], s.JUDGED) >= .93)

    def test_the_fork_and_the_precision(self):
        power, precision = read("power.json"), read("precision.json")
        h1 = [r[power["method"]]["h1"] for r in power["cells"] if r["labeller"] == "plan" and r["labels"] == 2000 and r["size"] != "TyDi"]
        self.assertEqual(power["fork_1"]["passed"], min(h1) >= .8)
        *grid, control = precision["grid"]
        self.assertEqual(precision["t1"], all(r["t1"]["ratio"] >= 2 for r in grid))
        self.assertEqual(precision["t2"], all(r["t2"]["ratio"] >= 1.05 and r["t2"]["interval"][0] > 1 for r in grid))
        self.assertEqual(precision["t3"], control["t2"]["interval"][0] <= 1 <= control["t2"]["interval"][1] <= 1.05)

    def test_the_points_of_the_retrospective(self):
        done = {r["reading"]: r for r in read("retrospective.json")["table"] if r["corpus"] == "xquad_ru"}
        with mock.patch.object(retrospective, "CORPORA", {"xquad_ru": retrospective.CORPORA["xquad_ru"]}):
            rows = retrospective.table(resamples=50)
        self.assertEqual(len(rows), 4)
        for r in rows:
            for k, v in r["point"].items():
                self.assertAlmostEqual(v, done[r["reading"]]["point"][k], places=12, msg=k)


class TydiTest(unittest.TestCase):
    """§11.7: the runs are complete, the records follow from them, the second way agrees."""

    def setUp(self):
        self.read = lambda name: json.loads((s.TYDI["runs"].parent / name).read_text(encoding="utf-8"))

    def test_the_gap_from_the_runs(self):
        gap, (rows, units, tests, models) = self.read("gap.json"), s.load_tydi()
        self.assertEqual((units, tests), (gap["article"]["units"], gap["article"]["tests"]))
        self.assertEqual((len(rows), list(models)), (sum(gap["together"]["pairs"]), list(gap["by_model"])))
        self.assertEqual(gap["testable"], gap["article"]["gap_naive"]["interval"][0] > 0)
        for i, m in enumerate(models):
            self.assertEqual(int(rows[rows[:, 4] == i, 3].sum()), sum(gap["by_model"][m]["violations"]))

    def test_the_chance_and_the_second_way(self):
        chance, second = self.read("chance.json"), self.read("recount.json")
        self.assertEqual(chance["tell_the_user"], chance["chance_at_3000"] < chance["threshold"])
        for r, other in zip(chance["cells"], second["chance"]):
            self.assertEqual((r["labeller"], r["labels"]), (other["labeller"], other["labels"]))
            self.assertLess(abs(r["both"] - other["formula"]["both"]), .03)
        for r in self.read("recount_precision.json")["grid"]:
            self.assertLess(abs(r["t1"]["ratio"] - r["project"]["t1"]["ratio"]), .15)


if __name__ == "__main__":
    unittest.main()
