"""Verification snapshot of semester 4 (PLAN_NIR4.md, Задача 25; scripts/nir4_snapshot.py)."""
import json
import os
import unittest

from scripts import nir3_snapshot, nir4_snapshot as snapshot
from scripts.audit_sberquad import digest


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        self.document = json.loads(snapshot.VERIFICATION.read_text(encoding="utf8"))

    def written(self):
        if self.document.get("phase") != snapshot.PHASE:
            self.skipTest("the snapshot of semester 4 is not written yet (python scripts/nir4_snapshot.py)")

    def test_history_is_kept(self):
        for key in ("clean_install", "history_2026_09_22", "history_2026_09_24_phase_a", nir3_snapshot.ARCHIVE):
            self.assertIn(key, self.document)
        self.written()
        archived = self.document[snapshot.ARCHIVE]
        self.assertEqual(archived["phase"], nir3_snapshot.PHASE)
        self.assertEqual(set(archived["checks"].values()), {"intact"})
        self.assertTrue(archived["tests"]["ok"])

    def test_snapshot_matches_the_files(self):
        """Tests, the eight checks and the checks with the weights passed; documents, data and results as in the
        snapshot; a code file as in the snapshot or as a code revision documented in the addenda of the manifest of
        semester 4 after the snapshot was taken."""
        self.written()
        if os.environ.get(snapshot.RUNNING):
            self.skipTest("run by scripts/nir4_snapshot.py: the stored snapshot is being replaced")
        self.assertTrue(self.document["tests"]["ok"])
        self.assertEqual((self.document["tests"]["failed"], self.document["tests"]["errors"]), (0, 0))
        self.assertEqual(len(self.document["checks"]), 8)
        self.assertEqual(set(self.document["checks"].values()), {"intact"})
        self.assertEqual(set(self.document["weights"].values()), {"intact"})
        manifest = json.loads((snapshot.ROOT / "research/nir4_manifest.json").read_text(encoding="utf8"))
        revised = {}
        for entry in manifest["addenda"]:
            if entry.get("kind") == "code_revision" and entry["recorded_at_utc"] > self.document["checked_at_utc"]:
                revised.setdefault(entry["path"], set()).add(entry["revised_sha256"])
        code = set(snapshot.code_files())
        for path in snapshot.code_files() + snapshot.DATA + snapshot.result_files():
            actual = digest((snapshot.ROOT / path).read_bytes())
            if path in code and actual != self.document["files"].get(path):
                self.assertIn(actual, revised.get(path, set()), f"{path}: changed without a documented revision")
                continue
            self.assertEqual(self.document["files"].get(path), actual, path)

    def test_key_numbers_are_those_of_the_results(self):
        """As recomputed now; the addenda may only have grown since the snapshot (revisions recorded after it)."""
        self.written()
        stored, current = dict(self.document["nir4"]), snapshot.results()
        for key in ("addenda", "code_revisions"):
            self.assertLessEqual(stored.pop(key), current.pop(key), key)
        self.assertEqual(stored, current)
        self.assertEqual(self.document["nir4_remaining_percent"], 0)


if __name__ == "__main__":
    unittest.main()
