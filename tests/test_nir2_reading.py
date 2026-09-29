"""Reading rules of the main experiment (PLAN_NIR2.md, Задача 14; research/nir2_protocol.md §8)."""
import json
from pathlib import Path
import tempfile
import unittest

from nir2 import metrics, reading

MODELS = ["mbert_squad1", "mdeberta_squad2", "xlmr_large_sberquad", "xlmr_large_squad2"]


def record(model, i, violated, family, position="sentence_start", divergence="boundary_shift", empty=False):
    violation = violated
    return {"schema": "nir2_prediction", "model": model, "test_id": f"t{i}", "corpus": "xquad_ru",
            "context_cluster": f"c{i % 40}", "family": family, "position": position, "status": "ALLOW",
            "layers": ["ALLOW", "B"], "source_prediction": {"empty": False, "start": 0},
            "test_prediction": {"empty": empty, "start": -1 if empty else 0},
            "source_em": 1.0, "source_f1": 1.0, "test_em": 0.0 if violation else 1.0,
            "test_f1": 0.0 if violation else 1.0, "source_correct": True, "test_correct": not violation,
            "violation": violation, "consistent": not violation, "degradation": -1.0 if violation else 0.0,
            "divergence": divergence if violation else None}


def write_run(root, model, records, suite="S2"):
    directory = Path(root) / model / suite
    directory.mkdir(parents=True)
    (directory / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf8")
    (directory / "run.json").write_text(json.dumps({
        "status": "complete", "input_path": str(Path(root) / "missing/suite.jsonl"), "predictions_sha256": "x",
        "fingerprint": {"input_kind": "suite", "model": {"model": model}, "corpus": "xquad_ru",
                        "input_sha256": "y"}}), encoding="utf8")
    return directory


def runs(root, critical_models, divergences=None):
    """Four models on 160 tests; for critical models every second test of family f is violated."""
    named = []
    for model in MODELS:
        records = []
        for i in range(160):
            family = "f" if i % 2 == 0 else "g"
            violated = model in critical_models and family == "f" and i % 4 == 0
            kind = (divergences or {}).get(model, "boundary_shift")
            records.append(record(model, i, violated, family, "a" if i % 3 else "b",
                                  kind if i % 16 else "wrong_span", empty=model == "xlmr_large_squad2" and i % 5 == 0))
        named.append(("S2", write_run(root, model, records)))
    return named


class VerdictTest(unittest.TestCase):
    def test_verdicts(self):
        self.assertEqual(reading.verdict({"value": 0.1, "ci95": [0.01, 0.2]}), "above_0")
        self.assertEqual(reading.verdict({"value": -0.1, "ci95": [-0.2, -0.01]}), "below_0")
        self.assertEqual(reading.verdict({"value": 0.1, "ci95": [-0.01, 0.2]}), "not_shown")
        self.assertEqual(reading.verdict({"value": 0.1, "ci95": [0.01, 0.2], "low_data": True}), "insufficient_data")
        self.assertEqual(reading.verdict(None), "no_data")

    def test_protocol_constants(self):
        from scripts import nir2_protocol as protocol
        self.assertEqual(reading.MAJORITY, 3)
        self.assertIn("3 of 4", protocol.PROTOCOL_SETTINGS["reading_family_majority"])
        self.assertEqual(reading.MAIN_B2, ("xlmr_large_sberquad", "xlmr_large_squad2"))
        self.assertEqual(reading.LAYERS["S2"], ("S2", "ALLOW"))
        self.assertEqual(reading.LAYERS["B"], ("S2", "B"))


class ReadTest(unittest.TestCase):
    def read(self, critical, divergences=None):
        with tempfile.TemporaryDirectory() as name:
            return reading.read(runs(name, critical, divergences), count=300)["corpora"]["xquad_ru"]

    def test_majority_of_models(self):
        three = self.read(MODELS[:3])
        pair = three["B1"]["family"]["pairs"]["f - g"]
        self.assertEqual(pair["above_0"], sorted(MODELS[:3]))
        self.assertEqual(pair["reading"], "f more critical than g")
        self.assertEqual(three["B1"]["family"]["critical"], ["f more critical than g"])
        self.assertEqual(pair["models"]["xlmr_large_squad2"]["verdict"], "not_shown")
        two = self.read(MODELS[:2])
        self.assertEqual(two["B1"]["family"]["pairs"]["f - g"]["reading"], "not shown by the majority")
        self.assertEqual(two["B1"]["family"]["critical"], [])

    def test_b2_main_comparison_and_empty_answers(self):
        result = self.read(["xlmr_large_sberquad"])
        main = result["B2"]["main"]
        self.assertTrue(result["B2"]["read"])
        self.assertEqual(main["comparison"], "xlmr_large_sberquad - xlmr_large_squad2")
        self.assertGreater(main["violation_rate"]["difference"]["value"], 0)
        self.assertEqual(main["violation_rate"]["verdict"], "above_0")
        self.assertEqual(main["reading"], "difference shown: the violation rate is higher for xlmr_large_sberquad")
        self.assertEqual(result["B2"]["empty_test_answers"]["xlmr_large_squad2"]["count"], 32)
        self.assertEqual(result["B2"]["empty_test_answers"]["mbert_squad1"]["count"], 0)

    def test_b4_most_frequent_type(self):
        result = self.read(MODELS, {"mbert_squad1": "empty"})
        mbert = result["B4"]["models"]["mbert_squad1"]
        self.assertEqual(mbert["violations"], 40)
        self.assertEqual(mbert["most_frequent"]["type"], "empty")
        self.assertEqual(mbert["most_frequent"]["verdict"], "above_0")
        self.assertEqual(sum(s["count"] for s in mbert["shares"].values()), 40)
        self.assertEqual(mbert["inconsistent"]["pairs"], 40)
        self.assertEqual((mbert["shares"]["wrong_span"]["count"], mbert["shares"]["empty"]["count"]), (10, 30))

    def test_b6_hard_tests_and_summary_agreement(self):
        with tempfile.TemporaryDirectory() as name:
            named = runs(name, MODELS[:2])
            result = reading.read(named, count=300)["corpora"]["xquad_ru"]
            summary = metrics.summarize([d for _, d in named], count=300)["corpora"]["xquad_ru"]
        hard = result["B6"]["S2"]
        self.assertEqual((hard["tests"], hard["count"], hard["exists"]), (160, 40, True))
        self.assertEqual(hard["by_models_violated"], {2: 40})
        self.assertEqual(hard["list"], summary["suites"]["other"]["layers"]["ALLOW"]["hard_tests"]["tests"])
        ours = result["B1"]["models"]["mbert_squad1"]["violation_rate"]
        theirs = summary["suites"]["other"]["layers"]["ALLOW"]["models"]["mbert_squad1"]["violation_rate"]
        self.assertEqual(ours, theirs)
        family = summary["suites"]["other"]["layers"]["ALLOW"]["models"]["mbert_squad1"]["family_differences"]
        self.assertEqual(result["B1"]["family"]["pairs"]["f - g"]["models"]["mbert_squad1"]["difference"]["value"],
                         -family["g - f"]["violation_rate"]["value"])

    def test_documents_split_lists(self):
        with tempfile.TemporaryDirectory() as name:
            document = reading.read(runs(name, MODELS[:2]), count=100)
        stripped = reading.strip_lists(document)
        self.assertNotIn("list", stripped["corpora"]["xquad_ru"]["B6"]["S2"])
        self.assertIn("list", document["corpora"]["xquad_ru"]["B6"]["S2"])
        hard = reading.hard_tests_document(document)
        self.assertEqual(hard["corpora"]["xquad_ru"]["S2"]["count"], 40)


if __name__ == "__main__":
    unittest.main()
