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
        if self.document["checks"] is None:
            # written before its checks (PLAN_REVIEW_FIXES.md, Задача 12): only while scripts/nir4_snapshot.py runs them
            self.assertTrue(self.document.get("checks_after_write") and os.environ.get(snapshot.CHECKING),
                            "a snapshot without its eight checks")
        else:
            self.assertEqual(len(self.document["checks"]), 8)
            self.assertEqual(set(self.document["checks"].values()), {"intact"})
        self.assertEqual(set(self.document["weights"].values()), {"intact"})
        manifest = json.loads((snapshot.ROOT / "research/nir4_manifest.json").read_text(encoding="utf8"))
        revised, recorded = {}, {}
        for entry in manifest["addenda"]:
            if entry["recorded_at_utc"] <= self.document["checked_at_utc"]:
                continue
            if entry.get("kind") == "code_revision":
                revised.setdefault(entry["path"], set()).add(entry["revised_sha256"])
            for path, value in (entry.get("files_sha256") or {}).items():
                recorded.setdefault(path, set()).add(value)
        code = set(snapshot.code_files())
        for path in snapshot.code_files() + snapshot.DATA + snapshot.result_files():
            actual = digest((snapshot.ROOT / path).read_bytes())
            if path in code and actual != self.document["files"].get(path):
                self.assertIn(actual, revised.get(path, set()), f"{path}: changed without a documented revision")
                continue
            if path not in code and path not in self.document["files"]:
                # a result written after the snapshot (fixes of the review, PLAN_REVIEW_FIXES.md, Задача 3; decision of
                # the user 08.10.2026): accepted only by files_sha256 of an addenda entry recorded after the snapshot
                self.assertIn(actual, recorded.get(path, set()), f"{path}: no addenda entry with this hash")
                continue
            self.assertEqual(self.document["files"].get(path), actual, path)

    def test_new_result_files_need_an_entry(self):
        """A file outside the snapshot is accepted only with the hash an entry recorded after the snapshot gives."""
        self.written()
        manifest = json.loads((snapshot.ROOT / "research/nir4_manifest.json").read_text(encoding="utf8"))
        later = [e for e in manifest["addenda"] if e["recorded_at_utc"] > self.document["checked_at_utc"]
                 and e.get("files_sha256")]
        for entry in later:
            for path, value in entry["files_sha256"].items():
                self.assertTrue((snapshot.ROOT / path).is_file(), path)
                self.assertNotIn(path, self.document["files"], f"{path}: a file of the snapshot is checked strictly")

    def test_key_numbers_are_those_of_the_results(self):
        """As recomputed now; the addenda may only have grown since the snapshot (revisions recorded after it)."""
        self.written()
        stored, current = dict(self.document["nir4"]), snapshot.results()
        for key in ("addenda", "code_revisions"):
            self.assertLessEqual(stored.pop(key), current.pop(key), key)
        self.assertEqual(stored, current)
        self.assertEqual(self.document["nir4_remaining_percent"], 0)


class OrderTest(unittest.TestCase):
    """PLAN_REVIEW_FIXES.md, Задача 12 (REVIEW.md, finding 7): the eight checks run after the snapshot is written, so
    the test of the snapshot checks it instead of skipping; then the snapshot is written again with the checks."""

    def test_checks_after_the_snapshot_is_written(self):
        import shutil
        import tempfile
        from unittest import mock
        seen = {}

        def eight_checks():
            stored = json.loads(path.read_text(encoding="utf8"))
            seen.update(checks=stored["checks"], after=stored.get("checks_after_write"),
                        variable=os.environ.get(snapshot.CHECKING), phase=stored["phase"])
            return {name: "intact" for name in ("a", "b")}
        with tempfile.TemporaryDirectory() as folder:
            path = __import__("pathlib").Path(folder) / "verification.json"
            shutil.copyfile(snapshot.VERIFICATION, path)
            with mock.patch.object(snapshot, "VERIFICATION", path), \
                    mock.patch.object(snapshot, "unit_tests", lambda: {"ok": True, "failed": 0, "errors": 0}), \
                    mock.patch.object(snapshot, "weight_checks", lambda: {"w": "intact"}), \
                    mock.patch.object(snapshot, "eight_checks", eight_checks):
                new = snapshot.snapshot()
            stored = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(seen, {"checks": None, "after": True, "variable": "1", "phase": snapshot.PHASE})
        self.assertIsNone(os.environ.get(snapshot.CHECKING))
        self.assertEqual((stored["checks"], stored["checks_after_write"]), ({"a": "intact", "b": "intact"}, True))
        self.assertEqual(stored["checked_at_utc"], new["checked_at_utc"])
        for key in ("clean_install", nir3_snapshot.ARCHIVE):
            self.assertIn(key, stored)


if __name__ == "__main__":
    unittest.main()
