"""Verification snapshot of semester 4 (PLAN_NIR4.md, Задача 25; scripts/nir4_snapshot.py).

Since PLAN_NIR4_FINISH.md, Задача 3а (rule 12, «заморозить прошлое, не замораживать новое»; tag freeze-end) the test
checks only the past: the code the snapshot freezes (as in it or as a code revision recorded after it), the frozen
documents (the protocol of semester 4 and the three files of pins), the data and the results of the snapshot, the
results pinned by files_sha256 of an entry after it (any kind but "documents"), the manifest of semester 4 until the
snapshot and the key numbers. A document, a test or a new result file changes without an entry, and the number of
tests is not recorded: their history is that of git. The snapshot itself is not written again.
"""
from datetime import datetime
import json
import os
import unittest

from scripts import nir3_snapshot, nir4_snapshot as snapshot
from scripts.audit_sberquad import digest
from tests import needs

# PLAN_REVIEW_FIXES.md, Задача 24: the tests a snapshot of the project may skip — those of the GPU and of the history
# of the snapshots (4 in the snapshot of Задача 22); a run without the caches of the project skips over a hundred
MAX_SKIPPED = 10
# the documents of the snapshot that stay frozen (rule 12): the protocol of semester 4 and the files of pins; the
# definitions (research/method.md, research/NIR2.md) are compared by scripts/nir4_protocol.py verify
FROZEN_DOCUMENTS = ("research/nir4_protocol.md", "requirements-lock.txt", "requirements-qa.txt", "requirements-web.txt")


def current(path):
    """SHA-256 of a file of the project now (None: missing)."""
    file = needs.located(path)
    return digest(file.read_bytes()) if file.is_file() else None


def departures(document, entries, actual=current):
    """[message] of the files that left the snapshot `document`; `entries` — the addenda of the manifest of semester 4
    recorded after it, `actual(path)` — SHA-256 of a file now. Checked: the code (as in the snapshot or as a code
    revision), the data, the results and the frozen documents of the snapshot (as in it), the files pinned by
    files_sha256 of an entry after it (as its last entry of that path; entries of kind "documents" pin nothing). Not
    checked: the other documents, the tests, the result files no entry names, the manifest of semester 4 (by its
    truncated hash, SnapshotTest)."""
    revised, pinned = {}, {}
    for entry in entries:
        if entry.get("kind") == "code_revision":
            revised.setdefault(entry["path"], set()).add(entry["revised_sha256"])
        elif entry.get("kind") != "documents":
            pinned.update(entry.get("files_sha256") or {})  # the last entry of a path counts
    files, code = document["files"], set(snapshot.code_files())
    free = (set(snapshot.DOCUMENTS) - set(FROZEN_DOCUMENTS)) | {p for p in files if p.startswith("tests/")}
    problems = []
    # every key of the snapshot is checked (PLAN_REVIEW_FIXES.md, Задача 24): a file of the snapshot that is gone (a
    # result removed) is not left out of the comparison
    for path in sorted(code | set(snapshot.DATA) | set(files) | set(pinned)):
        if path in free or path == snapshot.MANIFEST:
            continue
        now = actual(path)
        if path in code:
            if now != files.get(path) and now not in revised.get(path, set()):
                problems.append(f"{path}: changed without a documented revision")
        elif path in files:
            if now != files[path]:
                problems.append(f"{path}: a file of the snapshot changed")
        elif now != pinned[path]:
            problems.append(f"{path}: differs from its addenda entry")
    return problems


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
        """Tests, the eight checks and the checks with the weights passed; the past as in the snapshot (departures);
        the manifest of semester 4 as it was at the snapshot (its addenda cut to the entries until checked_at_utc)."""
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
        self.assertEqual(snapshot.manifest_at(snapshot.MANIFEST, self.document["checked_at_utc"]),
                         self.document["manifest_sha256_at_snapshot"], "the manifest of semester 4 until the snapshot")
        self.assertEqual(departures(self.document, self.later()), [])

    def test_the_tests_of_the_snapshot(self):
        """The snapshot counts the tests it ran and the tests unittest discovers; the number now is not recorded."""
        self.written()
        tests = self.document["tests"]
        self.assertEqual(tests["run"], tests["discovered"])  # a skipped test is run (and counted) by unittest
        self.assertLessEqual(tests["skipped"], MAX_SKIPPED, "a snapshot whose tests were mostly skipped")

    def test_the_entries_after_the_snapshot(self):
        """An entry after the snapshot (but one of kind "documents") names files that exist, outside the snapshot: a file
        of the snapshot is checked strictly."""
        self.written()
        for entry in self.later():
            if entry.get("kind") == "documents":
                continue
            for path in entry.get("files_sha256") or {}:
                self.assertTrue(needs.located(path).is_file(), path)
                self.assertNotIn(path, self.document["files"], f"{path}: a file of the snapshot is checked strictly")

    def test_key_numbers_are_those_of_the_results(self):
        """As recomputed now; the addenda may only have grown since the snapshot (revisions recorded after it)."""
        self.written()
        stored, current_ = dict(self.document["nir4"]), snapshot.results()
        for key in ("addenda", "code_revisions"):
            self.assertLessEqual(stored.pop(key), current_.pop(key), key)
        self.assertEqual(stored, current_)
        self.assertEqual(self.document["nir4_remaining_percent"], 0)


class FrozenPastTest(unittest.TestCase):
    """PLAN_NIR4_FINISH.md, Задача 3а: a changed document or test and a new result file need no entry; a changed result
    of the snapshot or of an entry, frozen code without its code revision and a changed file of pins do not pass."""

    @classmethod
    def setUpClass(cls):
        case = SnapshotTest()
        case.setUp()
        cls.document = case.document
        if cls.document.get("phase") != snapshot.PHASE:
            raise unittest.SkipTest("the snapshot of semester 4 is not written yet")
        cls.entries = case.later()
        cls.hashes = {}

    def actual(self, changed):
        """`current` with the files of `changed` replaced by another hash."""
        def read(path):
            if path in changed:
                return "0" * 64
            if path not in self.hashes:
                self.hashes[path] = current(path)
            return self.hashes[path]
        return read

    def test_the_new_need_no_entry(self):
        new = "outputs/nir4/finish/a_new_result.json"
        changed = {"README.md", "TESTING.md", "docs/cli.md", "research/NIR4.md", "research/method.md",
                   "tests/test_nir4_snapshot.py", "tests/test_nir4_finish.py", new}
        asked = []
        read = self.actual(changed)
        self.assertEqual(departures(self.document, self.entries, lambda p: asked.append(p) or read(p)), [])
        self.assertNotIn(new, asked)
        self.assertTrue(set(changed).isdisjoint(asked))

    def test_the_past_does_not_change(self):
        result = next(p for p in sorted(self.document["files"]) if p.startswith("outputs/nir4/eval/"))
        pinned = next(p for e in self.entries if e.get("kind") not in ("documents", "code_revision")
                      for p in e.get("files_sha256") or {} if p.startswith("outputs/"))
        changed = {result, pinned, "nir4/jobs.py", "requirements-web.txt", "research/nir4_protocol.md",
                   "data/sberquad_val_eval.jsonl"}
        problems = departures(self.document, self.entries, self.actual(changed))
        self.assertEqual(sorted(problems), sorted([
            f"{result}: a file of the snapshot changed", f"{pinned}: differs from its addenda entry",
            "nir4/jobs.py: changed without a documented revision", "requirements-web.txt: a file of the snapshot changed",
            "research/nir4_protocol.md: a file of the snapshot changed",
            "data/sberquad_val_eval.jsonl: a file of the snapshot changed"]))

    def test_a_code_revision_admits_the_code(self):
        revision = {"kind": "code_revision", "path": "nir4/jobs.py", "revised_sha256": "0" * 64}
        read = self.actual({"nir4/jobs.py"})
        self.assertEqual(departures(self.document, self.entries + [revision], read), [])
        # a documents entry pins nothing: a result it names is still checked by the entry that pinned it
        pinned = next(p for e in self.entries if e.get("kind") == "correction" for p in e.get("files_sha256") or {}
                      if p.startswith("outputs/"))
        documents = {"kind": "documents", "files_sha256": {pinned: "0" * 64}}
        self.assertEqual(departures(self.document, self.entries + [documents], self.actual({pinned})),
                         [f"{pinned}: differs from its addenda entry"])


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
            # PLAN_NIR4.md is in docs/archive since 26.12.2026; the snapshot itself is not taken again (freeze-end)
            documents = [needs.located(name).relative_to(snapshot.ROOT).as_posix() for name in snapshot.DOCUMENTS]
            with mock.patch.object(snapshot, "VERIFICATION", path), mock.patch.object(snapshot, "DOCUMENTS", documents), \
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
