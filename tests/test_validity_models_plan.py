"""The planning of Задача 5 (research/validity.md §14): the strata of tests, the choice and the correction of Holm."""
import json
import unittest

from scripts import validity_models_plan as plan

PAIRS = {("a", "t1"): ("c", "ALLOW", True), ("b", "t1"): ("c", "ALLOW", False), ("a", "t2"): ("c", "ALLOW", False), ("b", "t3"): ("d", "REJECT", False)}


class PlanTest(unittest.TestCase):
    def test_a_test_broken_by_one_model_is_in_the_broken_stratum(self):
        self.assertEqual(plan.strata(PAIRS), {"t1": ("ALLOW", True), "t2": ("ALLOW", False), "t3": ("REJECT", False)})
        self.assertEqual(plan.strata(dict(reversed(PAIRS.items()))), plan.strata(PAIRS))

    def test_holm(self):
        self.assertEqual([round(float(x), 10) for x in plan.holm([.01, .04, .03, .005])], [.03, .06, .06, .02])
        self.assertEqual(plan.holm([.6, .9]).tolist(), [1, 1])

    def test_the_family(self):
        four = ["mbert_squad1", "mbert_tydiqa", "mdeberta_squad2", "xlmr_large_squad2"]
        e = plan.comparisons("E", [*four, "mdeberta_ctrl", plan.LLM, *(m + plan.ON_E_A for m in four)])
        self.assertEqual((len(e), len(plan.comparisons("NER", "abcd")), plan.comparisons("xquad_ru", four)), (10, 6, []))
        self.assertFalse(any(plan.LLM in x for x in e))

    def test_the_recorded_size_of_ner(self):
        done = json.loads((plan.OUT / "plan_size.json").read_text(encoding="utf-8"))
        path = plan.ROOT / "outputs/ner/eval/runs/natasha/records.jsonl"
        if not path.exists():
            self.skipTest("no records of the runs")
        of_tests = plan.strata(plan.pairs_of("NER"))
        chosen = plan.select("NER", of_tests)
        self.assertEqual({s: [len(chosen[s, g]) for g in plan.validity.LAYERS] for s in plan.LABELS["NER"]}, done["NER"]["chosen"])
        self.assertEqual(sum(x["tests"] for c, x in done.items() if c != "total"), done["total"]["tests"])


if __name__ == "__main__":
    unittest.main()
