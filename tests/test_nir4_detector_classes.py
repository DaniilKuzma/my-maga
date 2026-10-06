"""The reproduction sets of the detector classes are fixed before the detectors (PLAN_NIR4.md, Задача 9;
research/method.md §18.1)."""
import json
import unittest

from scripts import nir4_detectors as det
from scripts.audit_sberquad import digest


class DetectorClassesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = det.OUTPUT / "classes.json"
        cls.document = json.loads(cls.path.read_text(encoding="utf-8"))

    def test_file_is_rebuilt_byte_for_byte(self):
        self.assertEqual(self.path.read_bytes(), det.dump(det.build_classes()).encode("utf-8"))
        self.assertNotIn(b"\r\n", self.path.read_bytes())

    def test_sources_are_the_frozen_review_of_nir3(self):
        for path, sha in self.document["sources"].items():
            self.assertEqual(digest((det.ROOT / path).read_bytes()), sha, path)

    def test_every_defective_label_once_and_only_those(self):
        labels = det.read_jsonl(det.LABELS)
        defective = sorted(r["item"] for r in labels if r["label"] == "defective_move")
        self.assertEqual([i["review_item"] for i in self.document["items"]], defective)
        self.assertEqual(len(defective), 198)

    def test_counts(self):
        counts = self.document["counts"]
        self.assertEqual((counts["casing"], counts["A"], counts["B"], counts["V"], counts["other"]),
                         (41, 38, 40, 31, 54))
        self.assertEqual(counts["several"], 6)
        for item in self.document["items"]:
            self.assertTrue(item["classes"] == ["other"] or "other" not in item["classes"])
            self.assertLessEqual(len(item["classes"]), 2)

    def test_casing_is_the_regression_set(self):
        regression = json.loads(det.REGRESSION.read_text(encoding="utf-8"))
        self.assertEqual(self.document["classes"]["casing"], sorted(r["review_item"] for r in regression["casing"]))
        by_item = {i["review_item"]: i for i in self.document["items"]}
        for row in regression["casing"]:
            self.assertEqual(by_item[row["review_item"]]["state_id"], row["state_id"])
        # a casing state enters a detector class only with a second mechanism in its note
        with_other = {r["review_item"] for r in regression["casing"] if r["other_defect"]}
        for name in det.CLASSES:
            self.assertLessEqual(set(self.document["classes"][name]) & set(self.document["classes"]["casing"]),
                                 with_other)

    def test_classes_a_b_v_are_disjoint(self):
        a, b, v = (set(self.document["classes"][name]) for name in det.CLASSES)
        self.assertFalse(a & b or a & v or b & v)

    def test_no_texts(self):
        text = self.path.read_text(encoding="utf-8")
        self.assertNotIn("«", text)
        notes = [row["note"] for row in det.read_jsonl(det.LABELS) if row["note"]]
        self.assertFalse([note for note in notes if note in text])


if __name__ == "__main__":
    unittest.main()
