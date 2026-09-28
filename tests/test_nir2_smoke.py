"""End-to-end run of the NIR-2 system (PLAN_NIR2.md, Задача 9; research/NIR2.md §17): the stored outputs of
scripts/nir2_smoke.py agree with each other. The chain itself needs the GPU and the models; these tests only read."""
import json
import unittest

from nir2 import models, runner
from scripts.audit_sberquad import digest

ROOT = models.ROOT
SMOKE = ROOT / "outputs/nir2/smoke"


def load(path):
    return json.loads((SMOKE / path).read_text(encoding="utf8"))


@unittest.skipUnless((SMOKE / "resources.json").exists(), "smoke run not made (python scripts/nir2_smoke.py run)")
class SmokeTest(unittest.TestCase):
    def test_input_is_train_ranks_1_100(self):
        resources = load("resources.json")
        self.assertEqual(resources["input"]["sha256"], digest((SMOKE / "input.jsonl").read_bytes()))
        rows = [json.loads(l) for l in (SMOKE / "input.jsonl").read_text(encoding="utf8").splitlines()]
        self.assertEqual(len({r["context"] for r in rows}), 100)
        self.assertEqual(len(rows), resources["input"]["questions"])

    def test_every_step_ran_and_every_model_used_the_gpu(self):
        resources = load("resources.json")
        for model in models.MODELS:
            for name in ("sources", "S2", "S3"):
                self.assertIn(f"run {model} {name}", resources["steps_seconds"])
            self.assertEqual(resources["models"][model]["device"]["device"], "cuda")
        for step in ("generator S2", "generator S3", "suite S2", "suite S3", "summary", "review packet"):
            self.assertIn(step, resources["steps_seconds"])
        self.assertFalse(resources["sampling_needed"])
        self.assertLess(resources["total_hours_estimate"], resources["limit_hours"])

    def test_suites_and_runs_agree(self):
        resources = load("resources.json")
        for name in ("S2", "S3"):
            suite = load(f"suites/{name}/suite.json")
            self.assertEqual(suite["suite"], name)
            self.assertEqual(resources["suites"][name]["tests"], suite["tests"])
            self.assertEqual(suite["build_errors"], [])
            for model in models.MODELS:
                run = load(f"runs/{model}/{name}/run.json")
                self.assertEqual(run["status"], "complete")
                self.assertEqual(run["items"], suite["tests"])
        # layer B does not depend on the decisions, so it is the same in S2 and S3
        self.assertEqual(load("suites/S2/suite.json")["layers"]["B"]["tests"],
                         load("suites/S3/suite.json")["layers"]["B"]["tests"])
        self.assertLessEqual(load("suites/S3/suite.json")["layers"]["ALLOW"]["tests"],
                             load("suites/S2/suite.json")["layers"]["ALLOW"]["tests"])

    def test_summary_and_review_packet(self):
        summary = load("summary.json")
        corpus = summary["corpora"]["smoke_train_1_100"]
        self.assertEqual(set(corpus["suites"]), {"S2", "S3"})
        self.assertEqual(set(corpus["suites"]["S2"]["layers"]["B"]["models"]), set(models.MODELS))
        self.assertIn("S3 - S2", corpus["suite_differences"])
        key = load("review/key.json")
        self.assertEqual(key["counts"]["tests"], key["counts"]["to_review"] + key["counts"]["with_prior_label"])
        self.assertEqual(digest((SMOKE / "review/packet.jsonl").read_bytes()), key["packet_sha256"])


@unittest.skipUnless((SMOKE / "pilot_check.json").exists(), "pilot check not made (python scripts/nir2_smoke.py pilot)")
class PilotCheckTest(unittest.TestCase):
    def test_the_system_reproduces_the_pilot(self):
        check = load("pilot_check.json")
        for corpus, entry in check["corpora"].items():
            self.assertEqual(entry["common_tests"], entry["pilot_tests"], corpus)  # every pilot test is in the suite
            self.assertGreaterEqual(entry["identical_source_prediction"] / entry["common_tests"], 0.99, corpus)
            self.assertGreaterEqual(entry["identical_test_prediction"] / entry["common_tests"], 0.99, corpus)
            self.assertEqual(entry["allow_violation_rate"]["pilot_tests"], entry["allow_violation_rate"]["nir2_tests"])


class CheckCorporaTest(unittest.TestCase):
    def test_check_corpora_admit_every_model(self):
        for corpus in ("smoke_train_1_100", "nir1_m2_sberquad", "nir1_m2_xquad"):
            self.assertIsNone(runner.CORPORA[corpus])
            for model in models.MODELS:
                self.assertTrue(runner.admitted(model, corpus))


if __name__ == "__main__":
    unittest.main()
