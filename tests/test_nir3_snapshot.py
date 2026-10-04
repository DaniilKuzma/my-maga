"""Verification snapshot of NIR-3 (PLAN_NIR3.md, Задача 23; scripts/nir3_snapshot.py)."""
import json
import os
import unittest

from scripts import nir2_snapshot, nir3_snapshot as snapshot
from scripts.audit_sberquad import digest


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        self.document = json.loads(snapshot.VERIFICATION.read_text(encoding="utf8"))

    def written(self):
        if self.document.get("phase") != snapshot.PHASE:
            self.skipTest("the NIR-3 snapshot is not written yet (python scripts/nir3_snapshot.py)")

    def test_history_is_kept(self):
        for key in ("clean_install", "history_2026_09_22", "history_2026_09_24_phase_a",
                    nir2_snapshot.ARCHIVE, nir2_snapshot.MAIN_ARCHIVE):
            self.assertIn(key, self.document)
        self.written()
        archived = self.document[snapshot.ARCHIVE]
        self.assertEqual(archived["phase"], nir2_snapshot.PHASE)
        self.assertEqual(set(archived["checks"].values()), {"intact"})
        self.assertTrue(archived["tests"]["ok"])

    def test_results_of_nir2_did_not_change(self):
        self.written()
        archived = self.document[snapshot.ARCHIVE]["files"]
        for path in nir2_snapshot.DATA + nir2_snapshot.RESULTS:
            self.assertEqual(digest((snapshot.ROOT / path).read_bytes()), archived[path], path)

    def test_nir3_snapshot_matches_the_files(self):
        self.written()
        if os.environ.get(snapshot.RUNNING):
            self.skipTest("run by scripts/nir3_snapshot.py: the stored snapshot is being replaced")
        self.assertTrue(self.document["tests"]["ok"])
        self.assertEqual(self.document["tests"]["failed"], 0)
        self.assertEqual(set(self.document["checks"].values()), {"intact"})
        self.assertEqual(len(self.document["checks"]), 6)
        for path in snapshot.code_files() + snapshot.DATA + snapshot.result_files():
            self.assertEqual(self.document["files"][path], digest((snapshot.ROOT / path).read_bytes()), path)


if __name__ == "__main__":
    unittest.main()
