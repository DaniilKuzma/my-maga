"""scripts/validity_tydi_chance.py and simulate.load_tydi on made-up runs (research/validity.md §11.5): the unit is the article,
all five finished runs are required. No model is run."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from scripts import validity_tydi_chance as c
from validity import simulate as s


class ChanceTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root, rng = Path(folder.name), np.random.default_rng(0)
        units = {f"c{i}": f"a{i // 2}" for i in range(600)}  # two paragraphs in an article
        (root / "units.json").write_text(json.dumps(units), encoding="utf-8")
        for m in c.MODELS:
            (root / m).mkdir()
            rows = [{"model": m, "test_id": f"{i}-{g}-{k}", "context_cluster": f"c{i}", "status": g, "source_correct": bool(rng.random() < .8)}
                    for i in range(600) for g in ("ALLOW", "DEFER", "REJECT") for k in range(1 + (g == "REJECT"))]
            for r in rows:
                r["violation"] = bool(r["source_correct"] and rng.random() < {"ALLOW": .05, "DEFER": .06, "REJECT": .25}[r["status"]])
            (root / m / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            (root / m / "run.json").write_text(json.dumps({"status": "complete", "items": len(rows)}), encoding="utf-8")
        self.root, self.saved = root, {}
        for patch in (mock.patch.dict(s.TYDI, {"runs": root, "units": root / "units.json"}), mock.patch.object(c, "write", self.saved.__setitem__),
                      mock.patch("builtins.print")):
            patch.start()
            self.addCleanup(patch.stop)
        s.load_tydi.cache_clear()
        self.addCleanup(s.load_tydi.cache_clear)

    def test_the_gap(self):
        c.gap(None)
        d = self.saved["gap.json"]
        self.assertEqual((d["article"]["units"], d["paragraph"]["units"]), (300, 600))
        answered = {r["test_id"] for m in c.MODELS for r in map(json.loads, (self.root / m / "predictions.jsonl").open(encoding="utf-8")) if r["source_correct"]}
        self.assertEqual(d["article"]["tests"], len(answered))
        self.assertTrue(d["testable"])
        n, v = (np.sum([d["by_model"][m][k] for m in c.MODELS], axis=0).tolist() for k in ("pairs", "violations"))
        self.assertEqual((n, v), (d["together"]["pairs"], d["together"]["violations"]))
        self.assertAlmostEqual(d["article"]["gap_naive"]["value"], sum(v) / sum(n) - v[0] / n[0])

    def test_a_repetition_keeps_the_pairs(self):
        _, _, out = s.budget(("plan", 0, 2, 50, "real", False))
        self.assertEqual(out.shape, (2, 4, 4))
        self.assertTrue((np.diff(out[:, :, 3], axis=1) >= 0).all())
        self.assertEqual(s.Population(np.random.default_rng(0), size="real").contexts, 300)

    def test_an_unfinished_run_stops_the_count(self):
        (self.root / c.MODELS[0] / "run.json").write_text(json.dumps({"status": "partial"}), encoding="utf-8")
        with self.assertRaises(SystemExit):
            c.gap(None)


if __name__ == "__main__":
    unittest.main()
