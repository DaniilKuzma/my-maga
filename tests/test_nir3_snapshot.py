"""Verification snapshot of NIR-3 (PLAN_NIR3.md, Задача 23; scripts/nir3_snapshot.py). Since the snapshot of semester 4
(PLAN_NIR4.md, Задача 25; scripts/nir4_snapshot.py) it is kept in the history of research/verification.json and is
checked there."""
from datetime import datetime
import json
import os
import unittest

from scripts import nir2_snapshot, nir3_snapshot as snapshot, nir4_snapshot
from scripts.audit_sberquad import digest
from tests import needs


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        self.whole = json.loads(snapshot.VERIFICATION.read_text(encoding="utf8"))
        self.archived = self.whole.get("phase") == nir4_snapshot.PHASE
        self.document = self.whole[nir4_snapshot.ARCHIVE] if self.archived else self.whole

    def written(self):
        if self.document.get("phase") != snapshot.PHASE:
            self.skipTest("the NIR-3 snapshot is not written yet (python scripts/nir3_snapshot.py)")

    def test_history_is_kept(self):
        for key in ("clean_install", "history_2026_09_22", "history_2026_09_24_phase_a",
                    nir2_snapshot.ARCHIVE, nir2_snapshot.MAIN_ARCHIVE):
            self.assertIn(key, self.whole)
        self.written()
        archived = self.whole[snapshot.ARCHIVE]
        self.assertEqual(archived["phase"], nir2_snapshot.PHASE)
        self.assertEqual(set(archived["checks"].values()), {"intact"})
        self.assertTrue(archived["tests"]["ok"])

    def test_results_of_nir2_did_not_change(self):
        self.written()
        archived = self.whole[snapshot.ARCHIVE]["files"]
        for path in nir2_snapshot.DATA + nir2_snapshot.RESULTS:
            self.assertEqual(digest((snapshot.ROOT / path).read_bytes()), archived[path], path)

    def test_nir3_snapshot_matches_the_files(self):
        """Data and results as in the snapshot; a code file as in the snapshot or as a code revision documented in the
        addenda of the NIR-3 manifest after the snapshot was taken (the mechanism of verify; semester 4, PLAN_NIR4.md
        Задача 8 revised scripts/nir3_protocol.py this way)."""
        self.written()
        if os.environ.get(snapshot.RUNNING) and not self.archived:
            self.skipTest("run by scripts/nir3_snapshot.py: the stored snapshot is being replaced")
        self.assertTrue(self.document["tests"]["ok"])
        self.assertEqual(self.document["tests"]["failed"], 0)
        self.assertEqual(set(self.document["checks"].values()), {"intact"})
        self.assertEqual(len(self.document["checks"]), 6)
        manifest = json.loads((snapshot.ROOT / "research/nir3_manifest.json").read_text(encoding="utf8"))
        revised = {}
        for entry in manifest["addenda"]:
            if entry.get("kind") == "code_revision" and entry["recorded_at_utc"] > self.document["checked_at_utc"]:
                revised.setdefault(entry["path"], set()).add(entry["revised_sha256"])
        code = set(snapshot.code_files())
        for path in snapshot.code_files() + snapshot.DATA + snapshot.result_files():
            actual = digest((snapshot.ROOT / path).read_bytes())
            if path in code and actual != self.document["files"][path]:
                self.assertIn(actual, revised.get(path, set()), f"{path}: changed without a documented revision")
                continue
            self.assertEqual(self.document["files"][path], actual, path)

    def test_documents_of_nir3(self):
        """PLAN_REVIEW_FIXES.md, Задача 13: the documents of the snapshot of NIR-3 — its manifest as it was then (the
        addenda cut to the entries until the snapshot); a document the snapshot of semester 4 holds is checked there;
        any other as in the snapshot of NIR-3 or as the last entry files_sha256 of the manifest of semester 4 recorded
        after it."""
        self.written()
        moment = datetime.fromisoformat(self.document["checked_at_utc"])
        later = json.loads((snapshot.ROOT / nir4_snapshot.MANIFEST).read_text(encoding="utf8"))["addenda"]
        recorded = {}
        for entry in later:
            if datetime.fromisoformat(entry["recorded_at_utc"]) > moment:
                recorded.update(entry.get("files_sha256") or {})
        for path in snapshot.DOCUMENTS:
            if path == "research/nir3_manifest.json":
                self.assertEqual(nir4_snapshot.manifest_at(path, self.document["checked_at_utc"]),
                                 self.document["files"][path], path)
            elif path not in nir4_snapshot.DOCUMENTS:
                actual = digest(needs.located(path).read_bytes())
                self.assertEqual(actual, recorded.get(path, self.document["files"][path]), path)


if __name__ == "__main__":
    unittest.main()
