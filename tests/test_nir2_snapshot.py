"""Verification snapshot of NIR-2 (PLAN_NIR2.md, Задача 19; scripts/nir2_snapshot.py). Since the snapshot of NIR-3 the
snapshots of NIR-2 are kept in the history of research/verification.json and are checked there."""
from datetime import datetime
import json
import unittest

from scripts import nir2_snapshot as snapshot, nir3_snapshot, nir4_snapshot
from scripts.audit_sberquad import digest
from tests import needs
from tests.test_nir4_snapshot import FROZEN_DOCUMENTS

EXTENSION_ARCHIVE = nir3_snapshot.ARCHIVE  # the snapshot of NIR-2 with the extension, archived by that of NIR-3
MANIFESTS = ["research/main_experiment_manifest.json", "research/nir2_manifest.json",
             "research/nir2_extension_manifest.json", "research/nir3_manifest.json", "research/nir4_manifest.json"]
DEFINITIONS = {"research/method.md", "research/NIR2.md"}  # the paths the entries of kind definitions pin
# PLAN_NIR4_FINISH.md, Задача 3а (rule 12): the living documents the snapshot of semester 4 holds change without a record
# (README.md, TESTING.md), as tests/test_nir3_snapshot.py leaves them to it; the definitions and the pins stay checked
LIVING = set(nir4_snapshot.DOCUMENTS) - DEFINITIONS - set(FROZEN_DOCUMENTS) - {nir4_snapshot.MANIFEST}


def later_records(checked_at):
    """({code path: revised SHA-256}, {document: SHA-256 of its last record}) of the addenda of every manifest recorded
    after `checked_at`: code_revision; files_sha256; definitions_sha256 of research/method.md and research/NIR2.md."""
    moment = datetime.fromisoformat(checked_at)
    entries = [e for m in MANIFESTS for e in json.loads((snapshot.ROOT / m).read_text(encoding="utf8"))["addenda"]
               if e.get("recorded_at_utc") and datetime.fromisoformat(e["recorded_at_utc"]) > moment]
    revised, recorded = {}, {}
    for entry in sorted(entries, key=lambda e: datetime.fromisoformat(e["recorded_at_utc"])):
        if entry.get("kind") == "code_revision":
            revised.setdefault(entry["path"], set()).add(entry["revised_sha256"])
        recorded.update(entry.get("files_sha256") or {})
        if entry.get("kind") == "definitions":
            recorded.update({p: h for p, h in (entry.get("definitions_sha256") or {}).items() if p in DEFINITIONS})
    return revised, recorded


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

    # Since the snapshot of NIR-3 the snapshots of NIR-2 are kept in the history of research/verification.json and are
    # checked there, like tests/test_nir3_snapshot.py does with NIR-3 (second review, Задача 21; decision of the user
    # 13.10.2026): before, these two tests were skipped on every machine.

    def archives(self):
        return {snapshot.MAIN_ARCHIVE: self.document[snapshot.MAIN_ARCHIVE],
                EXTENSION_ARCHIVE: self.document[EXTENSION_ARCHIVE]}

    def test_snapshot_of_the_main_experiment_is_kept(self):
        archived, extension = self.document[snapshot.MAIN_ARCHIVE], self.document[EXTENSION_ARCHIVE]
        self.assertEqual(archived["phase"], snapshot.MAIN_PHASE)
        self.assertEqual(extension["phase"], snapshot.PHASE)
        self.assertEqual(set(archived["checks"].values()), {"intact"})
        self.assertFalse(extension["nir2"]["extension"]["main_verdicts_revised"])
        self.assertEqual(extension["nir2"]["verdicts"], archived["nir2"]["verdicts"])

    def test_nir2_snapshot_matches_the_files(self):
        """Every file of the two archived snapshots of NIR-2: code — as in the snapshot or as a code_revision recorded
        after it; documents — as in the snapshot or as the last files_sha256 recorded after it (research/method.md and
        research/NIR2.md also as the last definitions_sha256; README.md and TESTING.md — not checked since
        PLAN_NIR4_FINISH.md, Задача 3а); manifests — with their addenda cut to the moment of the
        snapshot; any other file as in the snapshot; a file left out of git and missing on a clone is a skip through
        tests/needs.py."""
        for key, archive in self.archives().items():
            self.assertTrue(archive["tests"]["ok"], key)
            self.assertEqual(archive["tests"]["failed"], 0, key)
            self.assertEqual(set(archive["checks"].values()), {"intact"}, key)
            revised, recorded = later_records(archive["checked_at_utc"])
            code = set(snapshot.code_files())
            for path, expected in sorted(archive["files"].items()):
                with self.subTest(archive=key, path=path):
                    if not (snapshot.ROOT / path).exists():
                        needs.require(path)
                    if path.startswith("research/") and path.endswith("_manifest.json"):
                        self.assertEqual(nir4_snapshot.manifest_at(path, archive["checked_at_utc"]), expected)
                        continue
                    actual = digest((snapshot.ROOT / path).read_bytes())
                    if path in code or path.endswith(".py"):
                        if actual != expected:
                            self.assertIn(actual, revised.get(path, set()), "changed without a documented revision")
                    elif path in LIVING:
                        continue
                    elif path in snapshot.DOCUMENTS:
                        self.assertEqual(actual, recorded.get(path, expected), "changed without a record")
                    else:
                        self.assertEqual(actual, expected)

    def test_a_change_without_a_record_fails(self):
        """Without the records after the snapshots (code revisions, files_sha256, definitions) the changed documents of
        NIR-2 — PLAN_NIR2.md among them (correction plan_nir2_texts) — are not accepted."""
        from unittest import mock
        case = SnapshotTest("test_nir2_snapshot_matches_the_files")
        result = unittest.TestResult()
        with mock.patch(f"{__name__}.later_records", lambda checked_at: ({}, {})):
            case.run(result)
        failed = " ".join(str(test) for test, _ in result.failures)
        self.assertIn("PLAN_NIR2.md", failed)
        self.assertIn("research/NIR2.md", failed)


if __name__ == "__main__":
    unittest.main()
