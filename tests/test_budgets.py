"""Time and memory budgets (PLAN.md, З15): a graceful stop between records and an exact resume."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from nir1.resources import Budget, current_memory_mb
from scripts import audit_sberquad as audit

ROOT = audit.ROOT
DEMO = ROOT / "data/generator_demo.jsonl"


def setUpModule():
    # the temporary directories of these tests live in .cache/, which a clone does not have
    # (REVIEW.md, finding 13; PLAN_REVIEW_FIXES.md, Задача 17)
    (ROOT / ".cache").mkdir(exist_ok=True)


class BudgetLogicTest(unittest.TestCase):
    def test_time_budget_with_a_fake_clock(self):
        ticks = iter([0.0, 5.0, 9.99, 10.0])
        budget = Budget(seconds=10, clock=lambda: next(ticks))
        self.assertIsNone(budget.exceeded())
        self.assertIsNone(budget.exceeded())
        self.assertEqual(budget.exceeded(), {"reason": "time_budget", "limit_seconds": 10, "elapsed_seconds": 10.0})

    def test_memory_limit_with_a_fake_meter(self):
        readings = iter([120.0, 199.9, 200.0])
        budget = Budget(megabytes=200, clock=lambda: 0.0, memory=lambda: next(readings))
        self.assertIsNone(budget.exceeded())
        self.assertIsNone(budget.exceeded())
        self.assertEqual(budget.exceeded()["reason"], "memory_limit")
        self.assertIsNone(Budget(megabytes=1, memory=lambda: None).exceeded())  # unknown memory never stops a run

    def test_invalid_budgets_and_real_meter(self):
        for kwargs in [{"seconds": 0}, {"seconds": -1}, {"megabytes": 0}]:
            with self.assertRaises(ValueError):
                Budget(**kwargs)
        self.assertGreater(current_memory_mb(), 5)
        self.assertIsNone(Budget().exceeded())


class BudgetCliTest(unittest.TestCase):
    def run_cli(self, output, *args):
        return subprocess.run([sys.executable, str(ROOT / "scripts/generate_qa.py"), str(DEMO), "--output", str(output), *args],
                              capture_output=True, text=True, encoding="utf8")

    def assert_resumes_to_uninterrupted(self, directory, stopped_output, limit_args, reason):
        stopped = self.run_cli(stopped_output, *limit_args)
        self.assertEqual(stopped.returncode, 75, stopped.stderr)
        self.assertIn("--resume", stopped.stderr)
        summary = json.loads(stopped_output.with_suffix(".summary.json").read_text(encoding="utf8"))
        self.assertEqual(summary["stopped_by"]["reason"], reason)
        self.assertFalse(summary["complete"])
        new_records = summary["stopped_by"]["new_records"]
        self.assertEqual(summary["processed_records"], new_records)
        self.assertEqual(len(list(stopped_output.with_suffix(".checkpoints").glob("*.json"))), new_records)
        resumed = self.run_cli(stopped_output, "--resume")
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        uninterrupted = directory / "full" / "run.jsonl"
        if not uninterrupted.exists():
            self.assertEqual(self.run_cli(uninterrupted).returncode, 0)
        for suffix in [".jsonl", ".allowed.jsonl", ".review-template.jsonl", ".summary.json"]:
            self.assertEqual(stopped_output.with_suffix(suffix).read_bytes(), uninterrupted.with_suffix(suffix).read_bytes(), suffix)
        return new_records

    def test_time_budget_stops_before_any_record_and_resumes_exactly(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as name:
            directory = Path(name)
            new = self.assert_resumes_to_uninterrupted(directory, directory / "timed" / "run.jsonl",
                                                       ["--time-budget", "0.001"], "time_budget")
            self.assertEqual(new, 0)

    def test_memory_limit_stops_between_records_and_resumes_exactly(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as name:
            directory = Path(name)
            # Models load during the first record, so a 100 MB soft limit stops the run part-way.
            new = self.assert_resumes_to_uninterrupted(directory, directory / "memory" / "run.jsonl",
                                                       ["--max-memory", "100"], "memory_limit")
            self.assertLess(new, 9)

    def test_budgets_are_validated_before_a_run_exists(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as name:
            output = Path(name) / "bad" / "run.jsonl"
            result = self.run_cli(output, "--time-budget", "0")
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.with_suffix(".manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
