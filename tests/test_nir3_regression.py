"""Regression of the NIR-3 adapter (PLAN_NIR3.md, Задача 3; scripts/nir3_regression.py, research/NIR3.md §11).

Rules of the comparison; geometry of the windows on synthetic pairs; the saved summary against the numbers recorded
by NIR-2 (denominators of the layers, the revision's 591 / 816 / 9847 violations) and the revalidated hard tests.
"""
import json
import unittest

from nir2 import models, runner
from nir3 import adapter
from scripts import nir3_regression as regression
from tests import needs

SUMMARY = regression.OUTPUT / "summary.json"
FILLER = "Погода в тот день была тёплой, и жители долго гуляли по широкой набережной. "


class RulesTest(unittest.TestCase):
    def test_gold_seen(self):
        self.assertTrue(regression.gold_seen([("abc", 10)], 13))
        self.assertFalse(regression.gold_seen([("abc", 11)], 13))
        self.assertTrue(regression.gold_seen([("abc", 50), ("de", 0)], 13))

    def test_plan_covers_the_admitted_models(self):
        plan = regression.planned()
        self.assertEqual(len(plan), 30)
        spec = regression.CORPORA
        self.assertEqual(list(spec["sberquad_val_eval"]["models"]), list(regression.MAIN_EVAL) + ["mdeberta_ctrl"])
        self.assertEqual(list(spec["xquad_ru"]["models"]), list(regression.MAIN_XQUAD) + ["mdeberta_ctrl"])
        self.assertEqual(list(spec["E"]["models"]), list(regression.MAIN_EVAL))
        self.assertEqual(list(spec["E_A"]["models"]), ["mdeberta_ctrl"])
        for name in spec["sberquad_val_eval"]["models"]:
            self.assertTrue(models.spec_of(name)["sberquad_metrics"], name)
        for name in spec["xquad_ru"]["models"]:
            self.assertTrue(models.spec_of(name)["xquad_metrics"], name)
        self.assertTrue(set(spec["E"]["models"]) <= set(runner.EXTENSION_E))
        self.assertEqual({spec[k]["corpus"] for k in ("E", "E_A")}, {regression.E})

    @unittest.skipUnless(models.record_path("mbert_squad1").exists(), "model records missing")
    def test_identity_differs_from_nir2_by_the_adapter_only(self):
        for name in ("mbert_squad1", "mdeberta_ctrl"):
            ours, theirs = regression.identity(name), runner.model_identity(name)
            self.assertEqual({k: v for k, v in ours.items() if k not in ("settings_sha256", "adapter", "adapter_sha256")},
                             {k: v for k, v in theirs.items() if k != "settings_sha256"})
            self.assertEqual(ours["settings_sha256"], adapter.settings_sha256())
            self.assertNotEqual(ours["settings_sha256"], theirs["settings_sha256"])

    @unittest.skipUnless(regression.TYDIQA_E.exists(), "extension data manifest missing")
    def test_excluded_contexts_as_in_nir2(self):
        self.assertEqual(len(regression.excluded_contexts("sberquad_val_eval", "mbert_tydiqa")), 1)
        self.assertEqual(len(regression.excluded_contexts("E", "mbert_tydiqa")), 2)
        self.assertEqual(regression.excluded_contexts("E", "mbert_squad1"), set())
        self.assertEqual(regression.excluded_contexts("xquad_ru", "mdeberta_ctrl"), set())


@needs.need((models.model_dir("mdeberta_squad2") / "tokenizer.json").relative_to(needs.ROOT).as_posix())
class GeometryTest(unittest.TestCase):
    def test_windows_and_the_part_seen_by_nir2(self):
        tokenizer = regression.tokenizer_of("mdeberta_squad2")
        short, long_ = "Москва — столица России.", FILLER * 70 + "Пушкин родился в 1799 году."
        pairs = {"short": (short, "Какой город столица?", [("Москва", 0)]),
                 "long": (long_, "Когда родился Пушкин?", [("1799", long_.index("1799"))])}
        geometry = regression.geometry(tokenizer, pairs)
        self.assertEqual(geometry["short"], (1, len(short), False))
        windows, seen, cut = geometry["long"]
        self.assertGreater(windows, 2)
        self.assertTrue(cut)
        self.assertLess(seen, len(long_) // 2)
        self.assertFalse(regression.gold_seen(pairs["long"][2], seen))
        self.assertTrue(regression.gold_seen([("Погода", 0)], seen))


@unittest.skipUnless(SUMMARY.exists(), "run scripts/nir3_regression.py analysis")
class SummaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = json.loads(SUMMARY.read_text(encoding="utf8"))
        cls.main = json.loads((regression.ROOT / "outputs/nir2/eval/runs.json").read_text(encoding="utf8"))["corpora"]
        cls.extension = json.loads((regression.ROOT / "outputs/nir2/extension/runs.json").read_text(encoding="utf8"))["runs"]

    def recorded(self, key, model):
        """Layers of the S2 run as recorded by NIR-2."""
        if key in ("sberquad_val_eval", "xquad_ru") and model != "mdeberta_ctrl":
            return self.main[key][model]["S2"]["layers"]
        label = {"E": "sberquad_train_free", "E_A": "sberquad_train_free_a"}.get(key, key)
        return self.extension[f"{label}/{model}/S2"]["layers"]

    def test_nir2_side_reproduces_the_recorded_denominators(self):
        for key, entry in self.summary["corpora"].items():
            for model, result in entry["models"].items():
                for layer, recorded in self.recorded(key, model).items():
                    with self.subTest(corpus=key, model=model, layer=layer):
                        mine = result["layers"][layer]
                        self.assertEqual((mine["tests"], mine["source_correct_nir2"]),
                                         (recorded["tests"], recorded["source_correct"]))

    def test_revision_estimate(self):
        """The revision of 02.10.2026: answer beyond the window in 0 of 591 violations on ALLOW, 0 of 816 on DEFER and
        4 of 9847 on B. Under the NIR-2 admission B has 9846 violations; the 9847th is a violation of mbert_tydiqa in
        the E contexts excluded as TyDi QA passages."""
        totals = self.summary["totals"]["nir2_violations_beyond_window"]
        self.assertEqual({layer: (totals[layer]["violations"], totals[layer]["answer_beyond_nir2_window"])
                          for layer in regression.LAYERS},
                         {"ALLOW": (591, 0), "DEFER": (816, 0), "B": (9846, 4)})
        self.assertEqual(totals["B"]["violations"] + totals["B"]["excluded_context_violations"], 9847)

    def test_agreement_without_overflow(self):
        """User decision 01.10.2026: the answers of both adapters agree on every pair in one window."""
        self.assertEqual(self.summary["totals"]["answers"]["single_window/changed"], 0)
        for key, entry in self.summary["corpora"].items():
            for model, result in entry["models"].items():
                self.assertEqual(result["answers"]["single_window"]["changed"], 0, (key, model))

    def test_pairs_are_split_without_loss(self):
        for key, entry in self.summary["corpora"].items():
            for model, result in entry["models"].items():
                a = result["answers"]
                with self.subTest(corpus=key, model=model):
                    self.assertEqual(a["pairs"]["pairs"], entry["pairs"])
                    self.assertEqual(a["single_window"]["pairs"] + a["overflow"]["pairs"], a["pairs"]["pairs"])
                    self.assertEqual(a["overflow_gold_seen_by_nir2"]["pairs"] + a["overflow_gold_not_seen_by_nir2"]["pairs"],
                                     a["overflow"]["pairs"])
                    self.assertEqual(a["single_window"]["changed"] + a["overflow"]["changed"], a["pairs"]["changed"])
                    for layer in result["layers"].values():
                        self.assertEqual(layer["violations_nir2"] - layer["violation_removed"] + layer["violation_added"],
                                         layer["violations_nir3"])


@unittest.skipUnless(regression.HARD_REVALIDATED.exists(), "run scripts/nir3_regression.py analysis")
class HardTestsTest(unittest.TestCase):
    def test_revalidated_list(self):
        document = json.loads(regression.HARD_REVALIDATED.read_text(encoding="utf8"))
        self.assertEqual(document["total"], 74)
        self.assertEqual(len(document["tests"]), 74)
        kept = [t["test_id"] for t in document["tests"] if len(t["violated_models_nir3"]) >= 2]
        self.assertEqual(sorted(kept), document["kept_test_ids"])
        self.assertEqual(document["kept"], len(kept))
        for test in document["tests"]:
            self.assertEqual(test["kept"], test["test_id"] in kept)
            self.assertTrue(set(test["violated_models_nir3"]) <= set(test["source_correct_models_nir3"]))
            self.assertGreaterEqual(len(test["violated_models_nir2"]), 2)
            self.assertTrue(set(test["violated_models_nir2"]) <= set(document["models"][test["corpus"]]))
            if not test["kept"]:
                # dropped only where the old adapter did not see the gold answer of the test
                self.assertTrue(set(test["violated_models_nir2"]) - set(test["violated_models_nir3"])
                                <= set(test["test_gold_not_seen_by_nir2_models"]))


if __name__ == "__main__":
    unittest.main()
