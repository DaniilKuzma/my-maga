"""Post-freeze patches of the NIR-1 core (PLAN_NIR2.md, Задача 9а; research/NIR2.md §18).

A JSONL line `null` no longer breaks --resume; a raw U+2028/U+2029/U+0085 inside a JSON string no longer splits a
record (tests/test_streaming.py); verify() accepts exactly the documented patches; the regression is clean.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts import generate_qa
from scripts import main_experiment as experiment
from scripts.audit_sberquad import canonical, digest
from tests import needs

ROOT = experiment.ROOT
QA = {"id": 1, "title": "t", "context": "В 1900 году Макс Планк установил закон излучения.",
      "question": "Когда Планк установил закон?", "answers": {"text": ["В 1900 году"], "answer_start": [0]}}


def setUpModule():
    # the temporary directories of these tests live in .cache/, which a clone does not have
    # (REVIEW.md, finding 13; PLAN_REVIEW_FIXES.md, Задача 17)
    (ROOT / ".cache").mkdir(exist_ok=True)


class NullLineResumeTest(unittest.TestCase):
    def test_resume_after_a_null_line(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as name:
            source = Path(name) / "null.jsonl"
            source.write_text("null\n" + json.dumps(QA, ensure_ascii=False) + "\n", encoding="utf-8")
            output = Path(name) / "run" / "run.jsonl"
            command = [sys.executable, str(ROOT / "scripts/generate_qa.py"), str(source), "--output", str(output)]
            first = subprocess.run(command + ["--max-records", "1"], capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(first.returncode, 0, first.stderr[-1000:])
            resumed = subprocess.run(command + ["--resume"], capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(resumed.returncode, 0, resumed.stderr[-1000:])
            records = [json.loads(l) for l in output.read_text(encoding="utf8").splitlines()]
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0]["decision"]["status"], "DEFER")  # the null line stays a record

    def test_checkpoints_longer_than_the_input_are_still_refused(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            record = {"input_index": 0, "run_sha256": "r", "source_sha256": digest(canonical(QA))}
            record["record_sha256"] = digest(canonical(record))
            for index in range(2):
                (directory / f"{index:06d}.json").write_text(json.dumps(dict(record, input_index=index)), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "not a valid input prefix"):
                generate_qa.load_checkpoints(directory, [QA], "r")


# verify hashes the UDPipe model of .cache/udpipe (main_experiment.py::environment), which a clone does not have
@needs.udpipe
class VerifyTest(unittest.TestCase):
    def setUp(self):
        self.document = json.loads(experiment.MANIFEST.read_text(encoding="utf8"))

    def verify_with(self, document):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "manifest.json"
            path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf8")
            return experiment.verify(path)

    def test_documented_patches_are_accepted(self):
        self.assertEqual(experiment.verify(), [])
        patches = experiment.documented_patches(self.document)
        # the two edge-case fixes of Задача 9а, then the casing patch of semester 4 (PLAN_NIR4.md Задача 8)
        expected = {"scripts/generate_qa.py", "nir1/inputs.py"}
        if any(a.get("patch_id") == "recase_2026_10_05" for a in self.document["addenda"]):
            expected |= {"scripts/audit_sberquad.py", "nir1/families.py", "nir1/generator.py"}
        self.assertEqual(set(patches), expected)
        for path, patch in patches.items():
            self.assertEqual(patch["frozen_sha256"], self.document["frozen"]["code_sha256"][path])
            self.assertEqual(patch["patched_sha256"], digest((ROOT / path).read_bytes()))

    def test_undocumented_changes_are_still_reported(self):
        document = json.loads(json.dumps(self.document))
        document["addenda"] = [a for a in document["addenda"] if a.get("kind") != "post_freeze_patches"]
        problems = self.verify_with(document)
        self.assertIn("code changed: nir1/inputs.py", problems)
        self.assertIn("code changed: scripts/generate_qa.py", problems)
        self.assertTrue(any(p.startswith("run identity changed") for p in problems))
        wrong = json.loads(json.dumps(self.document))
        for entry in wrong["addenda"]:
            if entry.get("kind") == "post_freeze_patches":
                entry["patches"][0]["patched_sha256"] = "0" * 64
        self.assertIn(f"code changed: {wrong_path(wrong)}", self.verify_with(wrong))

    def test_regression_record(self):
        entry = next(a for a in self.document["addenda"] if a.get("kind") == "post_freeze_patches")
        regression = ROOT / entry["regression"]["path"]
        self.assertEqual(digest(regression.read_bytes()), entry["regression"]["sha256"])
        result = json.loads(regression.read_text(encoding="utf8"))
        self.assertTrue(result["all_records_equal"] and result["all_exports_equal"]
                        and result["ranks_1_100_manifest_differs_only_in_patched_code"])
        self.assertEqual(set(result["cases"]), {"demo", "checked_demo", "annotations_demo", "train_ranks_1_100_S2"})
        self.assertEqual(entry["verifier"]["patched_sha256"], digest((ROOT / "scripts/main_experiment.py").read_bytes()))


def wrong_path(document):
    return next(a for a in document["addenda"] if a.get("kind") == "post_freeze_patches")["patches"][0]["path"]


if __name__ == "__main__":
    unittest.main()
