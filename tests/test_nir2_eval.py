"""Suites of the main experiment on the eval corpora (PLAN_NIR2.md, Задача 11; research/nir2_protocol.md §3)."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from nir1.ext import attachment
from scripts import nir2_eval as evaluation
from scripts import nir2_protocol as protocol
from scripts.audit_sberquad import digest

COUNTS = evaluation.OUTPUT / "suites/counts.json"
LAYER = {"tests": 3, "contexts": 2, "source_questions": 2, "by_family": {"f": 3}, "by_position": {"p": 3},
         "by_status": {"ALLOW": 3}, "by_reason_code": {}}


def fake_counts():
    suite = {"generator": {"records": 5, "complete": True}, "checker": {"records": 3, "failures": 0},
             "joined_export_log": 3, "tests": 3, "build_errors": 0, "suite_sha256": "0" * 64,
             "layers": {"ALLOW": LAYER, "DEFER": LAYER, "B": LAYER}}
    corpus = {"input": {"path": "x", "sha256": "1" * 64}, "layer_B": {"tests": 3, "threshold": 50000, "sampled": False},
              "S2_S3": {"S2_allow": 3, "S3_allow": 3}, "S2": suite, "S3": suite}
    return {"corpora": {c: corpus for c in evaluation.INPUTS}}


class RegisterTest(unittest.TestCase):
    def test_one_entry_and_no_silent_change(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"addenda": [{"kind": "code_revision"}]}), encoding="utf8")
            (root / "suites").mkdir()
            (root / "suites/counts.json").write_text("{}", encoding="utf8")
            with mock.patch.object(protocol, "MANIFEST", manifest), mock.patch.object(evaluation, "OUTPUT", root):
                evaluation.register(fake_counts())
                evaluation.register(fake_counts())
                addenda = json.loads(manifest.read_text(encoding="utf8"))["addenda"]
                self.assertEqual([e["kind"] for e in addenda], ["code_revision", "suites"])
                self.assertEqual(addenda[1]["task"], "Задача 11")
                self.assertNotIn("by_status", addenda[1]["corpora"]["xquad_ru"]["S2"]["layers"]["ALLOW"])
                changed = fake_counts()
                changed["corpora"]["xquad_ru"]["S2"] = {**changed["corpora"]["xquad_ru"]["S2"], "tests": 4}
                with self.assertRaises(SystemExit):
                    evaluation.register(changed)

    def test_protocol_configuration(self):
        self.assertEqual(set(evaluation.INPUTS), set(protocol.PROTOCOL_SETTINGS["corpora"]))
        self.assertEqual(evaluation.SUITES["S3"], ("scripts/generate_ext.py", ["--attachment-guards", "tree"]))
        self.assertEqual(evaluation.SUITES["S2"][0], "scripts/generate_qa.py")
        self.assertIn("--candidates", evaluation.GENERATOR)
        self.assertEqual(evaluation.GENERATOR[evaluation.GENERATOR.index("--positions") + 1], "clause")


@unittest.skipUnless(COUNTS.exists(), "eval suites not built (python scripts/nir2_eval.py suites)")
class SuitesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.counts = json.loads(COUNTS.read_text(encoding="utf8"))
        manifest = json.loads(protocol.MANIFEST.read_text(encoding="utf8"))
        cls.entries = [e for e in manifest["addenda"] if e.get("kind") == "suites"]

    def test_registered_once_with_these_counts(self):
        self.assertEqual(len(self.entries), 1)
        self.assertEqual(self.entries[0]["counts"]["sha256"], digest(COUNTS.read_bytes()))
        self.assertEqual(self.counts["frozen_sha256"],
                         json.loads(protocol.MANIFEST.read_text(encoding="utf8"))["frozen_sha256"])

    def test_suite_files_match_their_hashes(self):
        for corpus, data in self.counts["corpora"].items():
            for name in evaluation.SUITES:
                directory = evaluation.suite_dir(corpus, name)
                summary = json.loads((directory / "suite.json").read_text(encoding="utf8"))
                self.assertEqual(summary["suite"], name)
                self.assertEqual(summary["corpus"], corpus)
                self.assertEqual(summary["suite_sha256"], data[name]["suite_sha256"])
                if (directory / "suite.jsonl").exists():
                    self.assertEqual(digest((directory / "suite.jsonl").read_bytes()), data[name]["suite_sha256"])
                self.assertEqual(summary["input_sha256"], data["input"]["sha256"])

    def test_checker_and_layers(self):
        for corpus, data in self.counts["corpora"].items():
            for name in evaluation.SUITES:
                suite = data[name]
                self.assertTrue(suite["generator"]["complete"])
                self.assertTrue(suite["checker"]["formal_checks_passed"])
                self.assertEqual(suite["checker"]["records"], suite["joined_export_log"])
                layers = suite["layers"]
                self.assertEqual(layers["B"]["tests"], suite["tests"])
                self.assertLessEqual(layers["ALLOW"]["tests"] + layers["DEFER"]["tests"], layers["B"]["tests"])
                for layer in layers.values():
                    self.assertEqual(sum(layer["by_family"].values()), layer["tests"])
                    self.assertEqual(sum(layer["by_position"].values()), layer["tests"])
            self.assertFalse(data["layer_B"]["sampled"])

    def test_s3_is_s2_with_guards(self):
        for data in self.counts["corpora"].values():
            overlap = data["S2_S3"]
            self.assertEqual(overlap["S3_not_S2"], 0)
            self.assertEqual(overlap["both"] + overlap["S2_not_S3"], overlap["S2_allow"])
            self.assertLessEqual(set(overlap["S2_not_S3_by_guard"]), set(attachment.GUARDS))
            self.assertEqual(data["S2"]["tests"], data["S3"]["tests"])


if __name__ == "__main__":
    unittest.main()
