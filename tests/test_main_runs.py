"""Registered main-experiment runs (PLAN.md, З18-З19): intact files, frozen fingerprints, certified ALLOW.

Only hashes and counts are compared, so a failure never prints texts that are read first in З21-З22.
"""
import json
import unittest

from scripts import main_experiment as experiment
from scripts.audit_sberquad import digest
from tests import needs

ROOT = experiment.ROOT


class MainRunsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        document = json.loads(experiment.MANIFEST.read_text(encoding="utf8"))
        cls.frozen = document["frozen"]
        cls.data = {a["path"]: a for a in document["addenda"] if a.get("kind") == "data"}
        cls.runs = [a for a in document["addenda"] if a.get("kind") == "run"]

    def test_each_corpus_has_all_five_methods_once(self):
        corpora = {r["corpus"] for r in self.runs}
        for corpus in corpora:
            methods = [r["method"] for r in self.runs if r["corpus"] == corpus]
            self.assertEqual(sorted(methods), sorted(experiment.METHODS), corpus)

    @needs.main_runs
    def test_runs_are_intact_frozen_complete_and_certified(self):
        for run in self.runs:
            label = f"{run['corpus']} {run['method']}"
            output = ROOT / run["path"]
            self.assertEqual(digest(output.read_bytes()), run["results_sha256"], label)
            self.assertEqual(digest(output.with_suffix(".allowed.jsonl").read_bytes()), run["allowed_sha256"], label)
            self.assertTrue(run["complete"], label)
            self.assertTrue(run["identity_matches_frozen"], label)
            input_path = self.frozen["data"][run["corpus"]]["output"]
            expected = dict(self.frozen["methods"][run["method"]]["expected_identity"],
                            input_sha256=self.data[input_path]["sha256"])
            manifest = json.loads(output.with_suffix(".manifest.json").read_text(encoding="utf8"))
            self.assertEqual(manifest, expected, label)
            self.assertEqual(run["arguments"], experiment.METHODS[run["method"]] + experiment.COMMON, label)
            self.assertEqual(run["statistics"]["questions"], self.data[input_path]["checks"]["questions"], label)
            self.assertEqual(run["checker"]["violations"], 0, label)
            self.assertEqual(run["checker"]["cli_exit_code"], 0, label)
            self.assertEqual(run["checker"]["records"], run["statistics"]["candidate_states"].get("ALLOW", 0), label)

    @needs.main_runs
    def test_recorded_statistics_are_recomputed(self):
        for run in self.runs:
            self.assertEqual(experiment.run_statistics(ROOT / run["path"]), run["statistics"],
                             f"{run['corpus']} {run['method']}")


if __name__ == "__main__":
    unittest.main()
