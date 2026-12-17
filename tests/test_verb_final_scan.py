"""The measurement of the guard verb_final (scripts/verb_final_scan.py; research/method.md §23.4)."""
import json
from pathlib import Path
import unittest

from scripts import verb_final_scan as scan

ROOT = Path(__file__).resolve().parents[1]


class StrictMeasureTest(unittest.TestCase):
    def test_the_strict_measure(self):
        self.assertFalse(scan.strict_unfit({"grammar": "OK", "note": "Перенос места к сказуемому, естественно."}))
        self.assertTrue(scan.strict_unfit({"grammar": "BROKEN", "note": ""}))
        self.assertTrue(scan.strict_unfit({"grammar": "UNSURE"}))
        for note in ("Глагол в конце, порядок необычный, но допустимый (marked).", "непривычно, но допустимо",
                     "Маркированный порядок", "MARKED"):
            with self.subTest(note=note):
                self.assertTrue(scan.strict_unfit({"grammar": "OK", "note": note}))

    def test_share(self):
        self.assertEqual(scan.share(61, 67), 0.91)
        self.assertIsNone(scan.share(0, 0))


class SavedScanTest(unittest.TestCase):
    """The saved file holds the decision of its own numbers and no texts."""

    def setUp(self):
        path = ROOT / "outputs/nir4/verb_final/scan.json"
        if not path.exists():
            self.skipTest("outputs/nir4/verb_final/scan.json is not made")
        self.document = json.loads(path.read_text(encoding="utf8"))

    def test_the_decision_follows_the_rule(self):
        rule = self.document["rule"]
        self.assertEqual(rule["share"], scan.share(rule["strict_unfit_among_flagged_allowed"], rule["flagged_allowed"]))
        self.assertEqual(rule["accepted"], rule["share"] >= scan.THRESHOLD)
        flagged = [i for i in self.document["items"] if i["allowed"] and i["flagged"]]
        self.assertEqual(len(flagged), rule["flagged_allowed"])
        self.assertEqual(sum(i["strict_unfit"] for i in flagged), rule["strict_unfit_among_flagged_allowed"])

    def test_no_texts(self):
        for item in self.document["items"]:
            self.assertEqual(set(item), {"corpus", "item", "allowed", "flagged", "strict_unfit", "placed"})


if __name__ == "__main__":
    unittest.main()
