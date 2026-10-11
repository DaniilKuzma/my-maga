"""Verification snapshot of semester 4 (PLAN_NIR4.md, Задача 25; scripts/nir4_snapshot.py)."""
from datetime import datetime
import json
import os
import unittest

from scripts import nir3_snapshot, nir4_snapshot as snapshot
from scripts.audit_sberquad import digest

# PLAN_REVIEW_FIXES.md, Задача 24: the tests a snapshot of the project may skip — those of the GPU and of the history
# of the snapshots (4 in the snapshot of Задача 22); a run without the caches of the project skips over a hundred
MAX_SKIPPED = 10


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

    def later(self):
        """The addenda of the manifest of semester 4 recorded after the snapshot, in their order."""
        manifest = json.loads((snapshot.ROOT / snapshot.MANIFEST).read_text(encoding="utf8"))
        moment = datetime.fromisoformat(self.document["checked_at_utc"])
        return [e for e in manifest["addenda"] if datetime.fromisoformat(e["recorded_at_utc"]) > moment]

    def test_snapshot_matches_the_files(self):
        """Tests, the eight checks and the checks with the weights passed; every file of the snapshot as in it, or:
        a code file — as a code revision recorded after the snapshot; a document or a test (PLAN_REVIEW_FIXES.md,
        Задача 13, decision of the user 08.10.2026) — as the last addenda entry of its path recorded after it
        (files_sha256); a result written after the snapshot — the same; the manifest of semester 4 — as it was at the
        snapshot (its addenda cut to the entries until checked_at_utc)."""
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
        revised, recorded = {}, {}
        for entry in self.later():
            if entry.get("kind") == "code_revision":
                revised.setdefault(entry["path"], set()).add(entry["revised_sha256"])
            recorded.update(entry.get("files_sha256") or {})  # the last entry of a path counts
        code, files = set(snapshot.code_files()), self.document["files"]
        documents = set(snapshot.DOCUMENTS) - {snapshot.MANIFEST}
        tests = set(snapshot.test_files()) | {p for p in files if p.startswith("tests/")}
        self.assertEqual(snapshot.manifest_at(snapshot.MANIFEST, self.document["checked_at_utc"]),
                         self.document["manifest_sha256_at_snapshot"], "the manifest of semester 4 until the snapshot")
        # every key of the snapshot is checked as well (PLAN_REVIEW_FIXES.md, Задача 24): a file of the snapshot that is
        # gone (a result removed) is not left out of the comparison; the manifest — by its truncated hash above
        for path in sorted(set(snapshot.code_files()) | documents | tests | set(snapshot.DATA)
                           | set(snapshot.result_files()) | (set(files) - {snapshot.MANIFEST})):
            actual = digest((snapshot.ROOT / path).read_bytes()) if (snapshot.ROOT / path).is_file() else None
            if path in code and actual != files.get(path):
                self.assertIn(actual, revised.get(path, set()), f"{path}: changed without a documented revision")
            elif path in documents or path in tests:
                self.assertEqual(actual, recorded.get(path, files.get(path)),
                                 f"{path}: a document or a test changed without its entry (review_fixes.py documents)")
            elif path not in files:
                # a result written after the snapshot (PLAN_REVIEW_FIXES.md, Задача 3): by files_sha256 of an entry
                self.assertEqual(actual, recorded.get(path), f"{path}: no addenda entry with this hash")
            else:
                self.assertEqual(files[path], actual, path)

    def test_the_tests_of_the_snapshot(self):
        """The snapshot counts the tests it ran and the tests unittest discovers; the count now is that of the snapshot,
        or of the last entry recorded after it (tests_discovered)."""
        self.written()
        if os.environ.get(snapshot.RUNNING):
            self.skipTest("run by scripts/nir4_snapshot.py: the stored snapshot is being replaced")
        tests = self.document["tests"]
        self.assertEqual(tests["run"], tests["discovered"])  # a skipped test is run (and counted) by unittest
        self.assertLessEqual(tests["skipped"], MAX_SKIPPED, "a snapshot whose tests were mostly skipped")
        entries = [e for e in self.later() if "tests_discovered" in e]
        expected = entries[-1]["tests_discovered"] if entries else tests["discovered"]
        found = snapshot.discovered()  # as the snapshot counts them (tests/ is not a package)
        self.assertEqual(found, expected, "tests added or removed without an entry (review_fixes.py documents)")
        self.assertTrue(set(snapshot.test_files()) <= set(self.document["files"]) | set(self.recorded_paths()))

    def recorded_paths(self):
        return {p for e in self.later() for p in (e.get("files_sha256") or {})}

    def test_new_result_files_need_an_entry(self):
        """Entries after the snapshot name files that exist; an entry of documents names only documents and tests; any
        other entry only files outside the snapshot (a result of the snapshot is checked strictly)."""
        self.written()
        documents = set(snapshot.DOCUMENTS) - {snapshot.MANIFEST}
        for entry in self.later():
            for path, value in (entry.get("files_sha256") or {}).items():
                self.assertTrue((snapshot.ROOT / path).is_file(), path)
                if entry.get("kind") == "documents":
                    nir3_only = path in nir3_snapshot.DOCUMENTS
                    self.assertTrue(path in documents or path.startswith("tests/") or nir3_only, path)
                else:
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
        before = os.environ.get(snapshot.CHECKING)  # set when the checks of a real snapshot run this test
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
        self.assertEqual(os.environ.get(snapshot.CHECKING), before)  # restored, not removed
        self.assertEqual((stored["checks"], stored["checks_after_write"]), ({"a": "intact", "b": "intact"}, True))
        self.assertEqual(stored["checked_at_utc"], new["checked_at_utc"])
        for key in ("clean_install", nir3_snapshot.ARCHIVE):
            self.assertIn(key, stored)


if __name__ == "__main__":
    unittest.main()
