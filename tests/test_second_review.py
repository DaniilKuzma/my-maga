"""The second review (SECOND_REVIEW.md; PLAN_SECOND_REVIEW.md; scripts/review2.py)."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from scripts import nir4_protocol, review2, review_fixes
from scripts.audit_sberquad import digest

ROOT = review2.ROOT


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class DefinitionsTest(unittest.TestCase):
    """Задача 1: the definitions of the analyses are pinned before they are counted."""

    def test_the_file_is_that_of_its_last_entry(self):
        entry = review2.last_entry(review2.DEFINITIONS_KEY)
        self.assertIsNotNone(entry, "the definitions are not registered (scripts/review2.py addendum)")
        self.assertEqual(entry["kind"], "protocol_addendum")
        self.assertEqual(entry["files_sha256"], {review2.DEFINITIONS: digest((ROOT / review2.DEFINITIONS).read_bytes())})

    def test_line_endings_lf(self):
        for path in (review2.DEFINITIONS, "scripts/review2.py", "tests/test_second_review.py"):
            self.assertNotIn(b"\r\n", (ROOT / path).read_bytes(), path)


class WrappersTest(unittest.TestCase):
    """Задача 1: the commands of registration call those of scripts/review_fixes.py with the task «Второе ревью, …»."""

    def test_the_task(self):
        self.assertEqual(review2.task_of("Задача 3"), "Второе ревью, Задача 3")

    def test_the_new_script_is_code_of_semester_4(self):
        self.assertIn("scripts/review2.py", nir4_protocol.code_files())
        self.assertEqual(review_fixes.freezing("scripts/review2.py"), ["research/nir4_manifest.json"])

    def test_calls(self):
        task = "Второе ревью, Задача 7"
        cases = (
            (["revise", "--path", "nir4/jobs.py", "--task", "Задача 7", "--reason", "R"], review_fixes, "revise",
             (("nir4/jobs.py", task, "R"), {})),
            (["reference", "--task", "Задача 7"], review_fixes, "reference", ((task,), {})),
            (["documents", "--task", "Задача 7", "--reason", "R"], review_fixes, "register_documents",
             ((task, "R"), {})),
            (["definitions", "--task", "Задача 7", "--reason", "R"], nir4_protocol, "record_definitions",
             (("Задача 7: R", task), {})))
        for argv, module, name, expected in cases:
            with mock.patch.object(module, name, return_value=[]) as called, mock.patch("builtins.print"):
                review2.main(argv)
            self.assertEqual((called.call_args.args, called.call_args.kwargs), expected, name)


class AddendumTest(unittest.TestCase):
    """Задача 1: `addendum` writes one entry with files_sha256 into (a copy of) the manifest of semester 4."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.manifest = Path(self.folder.name) / "nir4_manifest.json"
        shutil.copyfile(nir4_protocol.MANIFEST, self.manifest)
        self.before = load(self.manifest)

    def tearDown(self):
        self.folder.cleanup()

    def add(self, kind="correction", key="k", files=(review2.DEFINITIONS,), fields=None, reason="причина"):
        return review2.addendum(kind, key, "Задача 2", reason, files, fields, manifest=self.manifest)

    def test_the_entry(self):
        added = self.add(fields={"totals": {"n": 1}})
        document = load(self.manifest)
        self.assertEqual(document["addenda"][:-1], self.before["addenda"])
        entry = document["addenda"][-1]
        self.assertEqual(added, [entry])
        self.assertEqual({k: entry[k] for k in ("kind", "key", "reason", "task", "totals", "files_sha256")},
                         {"kind": "correction", "key": "k", "reason": "Второе ревью, Задача 2: причина",
                          "task": "Второе ревью, Задача 2", "totals": {"n": 1},
                          "files_sha256": {review2.DEFINITIONS: digest((ROOT / review2.DEFINITIONS).read_bytes())}})
        self.assertIn("recorded_at_utc", entry)
        self.assertEqual(review2.last_entry("k", manifest=self.manifest), entry)

    def test_once(self):
        self.add(fields={"totals": {"n": 1}})
        self.assertEqual(self.add(fields={"totals": {"n": 1}}), [])  # the same entry: nothing added
        with self.assertRaisesRegex(SystemExit, "already hold a different"):
            self.add(fields={"totals": {"n": 2}})
        self.add(key="k-2", fields={"totals": {"n": 2}})
        self.assertEqual(review2.last_entry("k", manifest=self.manifest)["key"], "k-2")
        self.assertEqual(len(load(self.manifest)["addenda"]), len(self.before["addenda"]) + 2)

    def test_refused(self):
        for kind in ("code_revision", "documents", "definitions", "anything"):
            with self.assertRaisesRegex(SystemExit, "not a kind of this plan"):
                self.add(kind=kind)
        with self.assertRaisesRegex(SystemExit, "may not set"):
            self.add(fields={"files_sha256": {}})
        with self.assertRaisesRegex(SystemExit, "no such file"):
            self.add(files=("research/missing.md",))
        with self.assertRaisesRegex(SystemExit, "outside the project"):
            self.add(files=(str(self.manifest),))
        self.assertEqual(load(self.manifest), self.before)


class NewKindsTest(unittest.TestCase):
    """PLAN_SECOND_REVIEW.md, rule 4: the kinds new to the manifest of semester 4 (protocol_addendum; llm_run of Задача
    15) are accepted by scripts/nir4_protocol.py verify and by the test of the snapshot."""

    def entries(self):
        files = {review2.DEFINITIONS: digest((ROOT / review2.DEFINITIONS).read_bytes())}
        return [{"kind": kind, "key": f"test_{kind}", "reason": "тест", "files_sha256": files, "task": "тест",
                 "recorded_at_utc": "2099-01-01T00:00:00+00:00"} for kind in ("protocol_addendum", "llm_run")]

    def test_verify(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = Path(folder) / "nir4_manifest.json"
            document = load(nir4_protocol.MANIFEST)
            document["addenda"].extend(self.entries())
            manifest.write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            self.assertEqual(nir4_protocol.verify(manifest), nir4_protocol.verify())

    def snapshot_test(self, entries):
        from tests import test_nir4_snapshot
        case = test_nir4_snapshot.SnapshotTest("test_new_result_files_need_an_entry")
        result = unittest.TestResult()
        with mock.patch.object(test_nir4_snapshot.SnapshotTest, "later", lambda self: entries):
            case.run(result)
        self.assertEqual(result.skipped, [], "the snapshot of semester 4 is not written")
        return result.wasSuccessful()

    def test_the_test_of_the_snapshot(self):
        self.assertTrue(self.snapshot_test(self.entries()))
        wrong = [{**self.entries()[0], "files_sha256": {"README.md": digest((ROOT / "README.md").read_bytes())}}]
        self.assertFalse(self.snapshot_test(wrong))  # a file of the snapshot is checked strictly


if __name__ == "__main__":
    unittest.main()
