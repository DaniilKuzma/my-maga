"""scripts/measure_resources.py (PLAN.md, З13)."""
from pathlib import Path
import tempfile
import unittest

from scripts.measure_resources import ROOT, median, run_measured


def setUpModule():
    # the temporary directories of these tests live in .cache/, which a clone does not have
    # (REVIEW.md, finding 13; PLAN_REVIEW_FIXES.md, Задача 17)
    (ROOT / ".cache").mkdir(exist_ok=True)


class MeasureResourcesTest(unittest.TestCase):
    def test_peak_is_reported_by_the_real_interpreter(self):
        # A venv python.exe on Windows is a launcher; its own peak (a few MB) would hide the models.
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as name:
            work = Path(name)
            seconds, peak, code, stderr = run_measured(
                [str(ROOT / "scripts/generate_qa.py"), str(ROOT / "data/generator_demo.jsonl"),
                 "--output", str(work / "run" / "run.jsonl")], ROOT, work / "peak.json")
            self.assertEqual(code, 0, stderr)
            self.assertGreater(seconds, 0)
            self.assertGreater(peak, 50 * 2**20)

    def test_median(self):
        self.assertEqual(median([3.0, 1.0, 2.0]), 2.0)


if __name__ == "__main__":
    unittest.main()
