"""Review of violations (PLAN_NIR2.md, Задача 7; research/NIR2.md §15): selection, hidden packet, prior labels,
ingest. Suites are built from outputs/generator/extended_demo.*; runs are synthetic prediction records."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from nir2 import suite, triage
from scripts.audit_sberquad import digest

ROOT = triage.ROOT
DEMO = ROOT / "outputs/generator/extended_demo.jsonl"
COUNT = 200


def make_run(root, tests, model, suite_name, violated, corpus="smoke_train_1_100"):
    """A complete run: every test with a correct source; `violated` test ids fail on the test."""
    run = Path(root) / f"run_{model}_{suite_name}"
    run.mkdir(parents=True)
    lines = []
    for test in tests:
        bad = test["test_id"] in violated
        lines.append({"schema": "nir2_prediction", "model": model, "test_id": test["test_id"], "corpus": corpus,
                      "context_cluster": test["context_cluster"], "family": test["primary"]["family"],
                      "position": test["primary"]["position"], "status": test["status"], "layers": test["layers"],
                      "source_prediction": {"text": "исходный ответ", "start": 0, "end": 1, "score": 1.0,
                                            "empty": False, "cache_key": "k"},
                      "test_prediction": {"text": "другой ответ" if bad else "исходный ответ", "start": 0, "end": 1,
                                          "score": 1.0, "empty": False, "cache_key": "k"},
                      "source_em": 1.0, "source_f1": 1.0, "source_correct": True, "test_em": 0.0 if bad else 1.0,
                      "test_f1": 0.0 if bad else 1.0, "test_correct": not bad, "violation": bad,
                      "consistent": not bad, "degradation": -1.0 if bad else 0.0,
                      "divergence": "wrong_span" if bad else None})
    text = "".join(json.dumps(l, ensure_ascii=False) + "\n" for l in lines)
    (run / "predictions.jsonl").write_text(text, encoding="utf-8")
    (run / "run.json").write_text(json.dumps({
        "status": "complete", "input_path": (Path(root) / f"suite_{suite_name}" / "suite.jsonl").as_posix(),
        "predictions_sha256": digest(text), "fingerprint": {"model": {"model": model}, "corpus": corpus,
                                                             "input_kind": "suite", "input_sha256": "x"}}),
        encoding="utf-8")
    return run


class PacketTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.tests, summary = suite.build(DEMO, "smoke_train_1_100")
        suite.write(self.tests, summary, self.root / "suite_S2")
        allow = [t["test_id"] for t in self.tests if t["status"] == "ALLOW"]
        defer = [t["test_id"] for t in self.tests if t["status"] == "DEFER"]
        self.violated_a = set(allow[:6] + defer[:4])
        self.violated_b = set(allow[3:8])
        self.runs = [make_run(self.root, self.tests, "mbert_squad1", "S2", self.violated_a),
                     make_run(self.root, self.tests, "xlmr_large_squad2", "S2", self.violated_b)]
        self.prior_key = next(t["test_key"] for t in self.tests if t["test_id"] == allow[3])
        self.prior = {self.prior_key: {"label": "transformation_defect", "from": "outputs/x#R1"}}

    def tearDown(self):
        self.tmp.cleanup()

    def packet(self, cap=4):
        with mock.patch.object(triage, "prior_labels", return_value=self.prior):
            return triage.build_packet(self.runs, self.root / "review", cap=cap)

    def test_selection_caps_and_inclusion(self):
        counts = self.packet(cap=4)
        key = json.loads((self.root / "review/key.json").read_text(encoding="utf8"))
        allow_a = key["groups"]["smoke_train_1_100/S2/ALLOW/mbert_squad1"]
        self.assertEqual((allow_a["violations"], allow_a["selected"], allow_a["inclusion_probability"]), (6, 4, 0.666667))
        b_b = key["groups"]["smoke_train_1_100/S2/B/xlmr_large_squad2"]
        self.assertEqual((b_b["violations"], b_b["selected"]), (5, 4))
        self.assertEqual(b_b["source_correct"], 105)
        self.assertEqual(counts["tests"], len(key["tests"]))
        # the prior label is taken, not reviewed again
        prior_tests = [t for t in key["tests"].values() if t["prior"]]
        self.assertTrue(all(t["review_item"] is None for t in prior_tests))
        self.assertEqual(counts["to_review"] + counts["with_prior_label"], counts["tests"])

    def test_packet_hides_models_layers_corpus_and_family(self):
        self.packet()
        text = (self.root / "review/packet.jsonl").read_text(encoding="utf8")
        for hidden in ("mbert", "xlmr", "ALLOW", "DEFER", "REJECT", "smoke_train", "\"S2\"", "group_move",
                       "sentence_start", "test_id", "layers"):
            self.assertNotIn(hidden, text)
        item = json.loads(text.splitlines()[0])
        self.assertEqual(set(item), {"item", "question", "gold_before", "gold_after", "sentence_before",
                                     "sentence_after", "answers", "context", "new_context"})
        self.assertTrue(all(a["answer"] in "AB" for a in item["answers"]))

    def test_packet_is_made_once(self):
        self.packet()
        with self.assertRaises(triage.ReviewError):
            self.packet()

    def fill(self, label_of):
        template = json.loads((self.root / "review/reviews.template.json").read_text(encoding="utf8"))
        template.update(reviewer="assistant", procedure="test")
        for item, review in template["reviews"].items():
            review["label"] = label_of(item)
        (self.root / "review/reviews.json").write_text(json.dumps(template, ensure_ascii=False), encoding="utf-8")
        return template

    def test_ingest_shares_bounds_and_differences(self):
        self.packet(cap=150)
        labels = ["model_error", "transformation_defect", "ambiguous", "source_defect"]
        self.fill(lambda item: labels[int(item[1:]) % 4])
        summary = triage.ingest(self.root / "review", count=COUNT)
        groups = summary["corpora"]["smoke_train_1_100"]["groups"]
        a = groups["smoke_train_1_100/S2/ALLOW/mbert_squad1"]
        shares = a["model_error"]["value"] + a["false_alarm"]["value"] + a["ambiguous"]["value"]
        self.assertAlmostEqual(shares, 1.0, places=3)
        self.assertEqual(a["reviewed"], 6)
        self.assertEqual(a["per_100_tests"]["inclusion_probability"], 1.0)
        self.assertEqual(sum(a["origin"].values()), 6)
        self.assertEqual(a["origin"].get("prior"), 1)
        differences = summary["corpora"]["smoke_train_1_100"]["differences"]
        self.assertIn("S2 DEFER - ALLOW / mbert_squad1", differences)
        self.assertIn("false_alarm", differences["S2 B - ALLOW / mbert_squad1"])
        self.assertEqual(summary["independent"], False)

    def test_ingest_refusals(self):
        self.packet()
        template = self.fill(lambda item: "model_error")
        self.assertTrue(triage.ingest(self.root / "review", count=COUNT))
        for change, message in (({"independent": True}, "independent"), ({"packet_sha256": "0" * 64}, "belong")):
            (self.root / "review/reviews.json").write_text(json.dumps({**template, **change}), encoding="utf-8")
            with self.assertRaisesRegex(triage.ReviewError, message):
                triage.ingest(self.root / "review", count=COUNT)
        first = next(iter(template["reviews"]))
        for review, message in (({"label": "maybe"}, "unknown label"),
                                ({"label": "ambiguous", "model_error_types": {"A": "empty"}}, "only for model_error"),
                                ({"label": "model_error", "model_error_types": {"Z": "empty"}}, "bad error type")):
            broken = json.loads(json.dumps(template))
            broken["reviews"][first] = review
            (self.root / "review/reviews.json").write_text(json.dumps(broken), encoding="utf-8")
            with self.assertRaisesRegex(triage.ReviewError, message):
                triage.ingest(self.root / "review", count=COUNT)

    def test_reviewed_error_type_overrides_the_automatic_one(self):
        self.packet(cap=150)
        template = self.fill(lambda item: "model_error")
        first = next(iter(template["reviews"]))
        template["reviews"][first]["model_error_types"] = {"A": "boundary_shift"}
        (self.root / "review/reviews.json").write_text(json.dumps(template), encoding="utf-8")
        summary = triage.ingest(self.root / "review", count=COUNT)
        groups = summary["corpora"]["smoke_train_1_100"]["groups"]
        reviewed = sum(g["model_error_types_reviewed"]["boundary_shift"] for g in groups.values())
        automatic = sum(g["model_error_types_automatic"]["boundary_shift"] for g in groups.values())
        self.assertGreater(reviewed, automatic)

    def test_cli(self):
        # the CLI uses the real prior labels; the demo tests have none of them
        command = [sys.executable, str(ROOT / "scripts/nir2_review.py"), "packet", "--output",
                   str(self.root / "cli"), "--cap", "3"] + sum((["--run", str(r)] for r in self.runs), [])
        done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertIn("to_review", done.stdout)
        again = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
        self.assertIn("made once", again.stderr)


class PriorLabelTest(unittest.TestCase):
    def test_nir1_labels_are_mapped_by_test_key(self):
        labels = triage.prior_labels()
        self.assertGreater(len(labels), 300)
        self.assertTrue(all(v["label"] in triage.LABELS for v in labels.values()))
        self.assertTrue(all(len(k.split(":")) == 3 for k in labels))
        sources = {v["from"].split("#")[0] for v in labels.values()}
        self.assertTrue({"outputs/main_experiment/sberquad", "outputs/main_experiment/xquad",
                         "outputs/qa_pilot/review"} <= sources)
        # a pilot review label is carried over as written in the pilot
        pilot = json.loads((ROOT / "outputs/qa_pilot/review/reviews.json").read_text(encoding="utf8"))["reviews"]
        key = json.loads((ROOT / "outputs/qa_pilot/review/key.json").read_text(encoding="utf8"))
        item = next(i for i in key["items"] if i["review_item"])
        if item["key"] in labels and labels[item["key"]]["from"].startswith("outputs/qa_pilot"):
            self.assertEqual(labels[item["key"]]["label"], pilot[item["review_item"]]["label"])


if __name__ == "__main__":
    unittest.main()
