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


def group(corpus, suite, layer, model, items, violations=None):
    violations = len(items) if violations is None else violations
    return {"corpus": corpus, "suite": suite, "layer": layer, "model": model, "violations": violations,
            "selected": len(items), "inclusion_probability": len(items) / violations if violations else None,
            "source_correct": 100, "items": [{"test_id": t, "context_cluster": f"c{int(t[1:]) % 40}",
                                              "divergence": "boundary_shift"} for t in items]}


class FalseAlarmTest(unittest.TestCase):
    def test_pooled_share_weights_groups_by_inclusion(self):
        corpus = metrics.Corpus({f"c{i}" for i in range(40)}, count=300)
        rows = [{"context_cluster": f"c{i}", "label": "transformation_defect" if i < 2 else "model_error",
                 "weight": 1.0} for i in range(10)]
        rows += [{"context_cluster": f"c{i}", "label": "source_defect" if i < 25 else "ambiguous" if i < 27 else
                  "model_error", "weight": 2.0} for i in range(20, 30)]
        result, draws = reading.pooled(corpus, rows, source_correct=100)
        self.assertEqual(result["false_alarm"]["value"], 0.4)           # (2 + 5 * 2) / (10 + 10 * 2)
        self.assertEqual(result["ambiguous"]["value"], round(4 / 30, 4))
        self.assertEqual(result["false_alarm_upper"]["value"], round(16 / 30, 4))
        self.assertEqual(result["per_100_tests"], {"lower": 12.0, "upper": 16.0, "source_correct": 100})
        self.assertNotIn("low_data", result["false_alarm"])
        small, _ = reading.pooled(corpus, rows[:5])
        self.assertTrue(small["false_alarm"]["low_data"])

    def test_readings_of_b3_and_b5(self):
        s2 = [f"t{i}" for i in range(40)]
        s3 = s2[10:]
        b = s2 + [f"t{i}" for i in range(100, 140)]
        defer = [f"t{i}" for i in range(200, 240)]
        corpus = "sberquad_val_eval"
        key = {"groups": {"a": group(corpus, "S2", "ALLOW", "m", s2), "b": group(corpus, "S3", "ALLOW", "m", s3),
                          "c": group(corpus, "S2", "B", "m", b, violations=160),
                          "d": group(corpus, "S2", "DEFER", "m", defer)}}
        labels = {t: {"label": "transformation_defect" if t in s2[:10] or int(t[1:]) >= 100 else "model_error"}
                  for t in set(s2) | set(b) | set(defer)}
        document = reading.false_alarm_reading(key, labels, {corpus: {"S2": set(s2), "S3": set(s3)}},
                                               {corpus: {t: ["date_split"] for t in s2[:10]}}, {corpus: 0.94},
                                               count=300)
        data = document["corpora"][corpus]
        self.assertEqual(data["layers"]["S2"]["false_alarm"]["value"], 0.25)
        self.assertEqual(data["layers"]["S3"]["false_alarm"]["value"], 0.0)
        self.assertEqual(data["layers"]["B∖S2"]["false_alarm"]["value"], 1.0)
        self.assertEqual(data["layers"]["S2∖S3"]["reviewed"], 10)
        self.assertEqual(data["layers"]["B"]["weighted_violations"], 160.0)
        self.assertEqual(data["reading"]["B3_allow_vs_B"]["verdict"], "above_0")
        self.assertEqual(data["reading"]["B3_guards"]["verdict"], "above_0")
        self.assertTrue(data["reading"]["S3_recommended"]["recommended"])
        self.assertEqual(data["reading"]["B5_defer_vs_allow"]["reading"], "confirmed")
        self.assertEqual(data["S2∖S3_by_guard"], {"date_split": {"transformation_defect": 10}})

    def test_review_cap_rule(self):
        from unittest import mock
        from nir2 import triage
        from scripts import nir2_eval as evaluation
        groups = {(f"c", "S2", "B", f"m{g}"): {"violations": [{"test_id": f"t{g}-{i}", "model": f"m{g}"}
                                                              for i in range(100)], "source_correct": 500}
                  for g in range(8)}
        tests = {f"t{g}-{i}": {"test_key": f"k{g}-{i}"} for g in range(8) for i in range(100)}
        with mock.patch.object(triage, "violations", lambda runs: (groups, [])), \
                mock.patch.object(triage, "suite_tests", lambda runs: tests), \
                mock.patch.object(triage, "prior_labels", lambda: {}):
            cap, new = evaluation.review_cap([])
        self.assertEqual((cap, new[100], new[76], new[75]), (75, 800, 608, 600))
        with mock.patch.object(triage, "violations", lambda runs: (groups, [])), \
                mock.patch.object(triage, "suite_tests", lambda runs: tests), \
                mock.patch.object(triage, "prior_labels", lambda: {f"k{g}-{i}": {} for g in range(4) for i in range(100)}):
            cap, new = evaluation.review_cap([])
        self.assertEqual((cap, new[100]), (100, 400))


if __name__ == "__main__":
    unittest.main()
