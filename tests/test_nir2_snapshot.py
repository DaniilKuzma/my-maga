"""Verification snapshot of NIR-2 (PLAN_NIR2.md, Задача 19; scripts/nir2_snapshot.py)."""
import json
import os
import unittest

from scripts import nir2_snapshot as snapshot
from scripts.audit_sberquad import digest


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        self.document = json.loads(snapshot.VERIFICATION.read_text(encoding="utf8"))

    def test_nir1_history_is_kept(self):
        for key in ("clean_install", "history_2026_09_24_phase_a", "history_2026_09_22"):
            self.assertIn(key, self.document)
        if str(self.document.get("phase", "")).startswith("NIR-2"):
            archived = self.document[snapshot.ARCHIVE]
            self.assertTrue(archived["phase"].startswith("A+ completed"))
            self.assertEqual(archived["tests"]["run"], 255)

    def test_snapshot_of_the_main_experiment_is_kept(self):
        if self.document.get("phase") != snapshot.PHASE:
            self.skipTest("the snapshot with the extension is not written yet")
        archived = self.document[snapshot.MAIN_ARCHIVE]
        self.assertEqual(archived["phase"], snapshot.MAIN_PHASE)
        self.assertEqual(set(archived["checks"].values()), {"intact"})
        extension = self.document["nir2"]["extension"]
        self.assertFalse(extension["main_verdicts_revised"])
        self.assertEqual(self.document["nir2"]["verdicts"], archived["nir2"]["verdicts"])

    def test_nir2_snapshot_matches_the_files(self):
        if not str(self.document.get("phase", "")).startswith("NIR-2"):
            self.skipTest("the NIR-2 snapshot is not written yet (python scripts/nir2_snapshot.py)")
        if os.environ.get(snapshot.RUNNING):
            self.skipTest("run by scripts/nir2_snapshot.py: the stored snapshot is being replaced")
        self.assertTrue(self.document["tests"]["ok"])
        self.assertEqual(self.document["tests"]["failed"], 0)
        self.assertEqual(set(self.document["checks"].values()), {"intact"})
        for path in snapshot.DATA + snapshot.RESULTS:
            self.assertEqual(self.document["files"][path], digest((snapshot.ROOT / path).read_bytes()), path)


if __name__ == "__main__":
    unittest.main()
