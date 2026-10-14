"""QA-model pilot (PLAN.md, З30; research/qa_pilot_protocol.md).

Metric and span-decoding tests need no model. Model tests run only when requirements-qa.txt is installed
and the pinned model has been downloaded (python scripts/qa_pilot.py model).
"""
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from scripts import qa_pilot as pilot
from scripts.audit_sberquad import digest
from tests import needs


def in_a_copy(test):
    """Run `test(copy)` with pilot.OUTPUT and pilot.REVIEW in a temporary copy of outputs/qa_pilot: a summary made again
    is written there and compared with the stored file, which is never written (THIRD_REVIEW.md, finding 7)."""
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / "qa_pilot"
        shutil.copytree(pilot.OUTPUT, copy)
        with mock.patch.object(pilot, "OUTPUT", copy), mock.patch.object(pilot, "REVIEW", copy / "review"):
            return test(copy)

ROOT = pilot.ROOT
HAS_MODEL = (importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None
             and (pilot.OUTPUT / "model.json").exists()
             and (pilot.MODEL_DIR / "model.safetensors").exists())


class MetricTest(unittest.TestCase):
    def test_squad_metrics(self):
        self.assertEqual(pilot.exact("В 1707 году.", "в 1707 году"), 1.0)
        self.assertAlmostEqual(pilot.f1("в 1707 году", "1707"), 0.5)
        self.assertEqual(pilot.f1("Швеция", "1707"), 0.0)

    def test_correct_is_em_or_high_f1_over_all_golds(self):
        self.assertEqual(pilot.score("1707", ["в 1707 году", "1707"]), (1.0, 1.0, True))
        em, value, correct = pilot.score("родился в 1707 году", ["в 1707 году"])
        self.assertEqual((em, correct), (0.0, True))  # F1 0.857 >= 0.8
        self.assertFalse(pilot.score("году", ["в 1707 году"])[2])


class SpanTest(unittest.TestCase):
    # [CLS] q q [SEP] c0 c1 c2 [SEP]; context tokens are 4..6.
    SEQUENCE = [None, 0, 0, None, 1, 1, 1, None]
    OFFSETS = [(0, 0), (0, 3), (4, 7), (0, 0), (0, 5), (6, 10), (11, 15), (0, 0)]

    def test_best_span_stays_inside_the_context(self):
        start = [9, 9, 0, 0, 1, 5, 0, 0]  # the question tokens have the highest start logits
        end = [0, 0, 9, 0, 0, 1, 6, 0]
        self.assertEqual(pilot.best_span(start, end, self.SEQUENCE, self.OFFSETS)[:2], (6, 15))

    def test_end_before_start_and_length_are_rejected(self):
        start = [0, 0, 0, 0, 0, 0, 9, 0]
        end = [0, 0, 0, 0, 9, 0, 1, 0]
        self.assertEqual(pilot.best_span(start, end, self.SEQUENCE, self.OFFSETS)[:2], (11, 15))
        self.assertEqual(pilot.best_span(start, end, self.SEQUENCE, self.OFFSETS, max_tokens=0), None)


class SourceQuestionsTest(unittest.TestCase):
    @needs.main_runs
    def test_only_questions_with_an_m2_candidate(self):
        rows = pilot.source_questions()
        self.assertEqual(len({(r["corpus"], r["input_index"]) for r in rows}), len(rows))
        self.assertEqual(counts_by_corpus(rows), {c: records_with_candidates(c) for c in ("sberquad", "xquad")})


def counts_by_corpus(rows):
    counts = {}
    for row in rows:
        counts[row["corpus"]] = counts.get(row["corpus"], 0) + 1
    return counts


def records_with_candidates(corpus):
    with (ROOT / pilot.CORPORA[corpus]).open(encoding="utf-8") as stream:
        return sum(bool(json.loads(line).get("candidates")) for line in stream)


class OriginalsTest(unittest.TestCase):
    def test_predictions_match_the_summary_and_the_model_record(self):
        directory = pilot.OUTPUT / "originals"
        if not (directory / "summary.json").exists():
            self.skipTest("originals not computed")
        summary = json.loads((directory / "summary.json").read_text(encoding="utf8"))
        self.assertEqual(summary["protocol_sha256"], digest(pilot.PROTOCOL.read_bytes()))
        self.assertEqual(summary["model"], json.loads((pilot.OUTPUT / "model.json").read_text(encoding="utf8")))
        for corpus, facts in summary["corpora"].items():
            path = directory / f"{corpus}.jsonl"
            self.assertEqual(digest(path.read_bytes()), facts["predictions_sha256"])
            lines = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
            self.assertEqual(len(lines), facts["questions"])
            self.assertAlmostEqual(sum(line["em"] for line in lines) / len(lines), facts["em"]["value"], places=4)

    @unittest.skipUnless(HAS_MODEL, needs.reason((pilot.MODEL_DIR / "model.safetensors").relative_to(needs.ROOT)
                                                 .as_posix()) or "requirements-qa.txt is not installed")
    def test_saved_predictions_are_reproduced(self):
        path = pilot.OUTPUT / "originals/xquad.jsonl"
        if not path.exists():
            self.skipTest("originals not computed")
        saved = {json.loads(line)["key"]: json.loads(line)["prediction"]
                 for line in path.read_text(encoding="utf8").splitlines()}
        rows = [r for r in pilot.source_questions() if r["corpus"] == "xquad"][:6]
        predictions = pilot.run_predictions(pilot.Reader(), rows)
        for row, prediction in zip(rows, predictions):
            expected = saved[pilot.pair_key(row["context"], row["question"])]
            self.assertEqual((prediction["text"], prediction["start"]), (expected["text"], expected["start"]))
            self.assertAlmostEqual(prediction["score"], expected["score"], places=2)


class ClassMetricsTest(unittest.TestCase):
    def test_group_metrics_on_synthetic_lines(self):
        import numpy as np
        line = lambda c, ok, bad, same: {"context_cluster": c, "source_correct": ok, "violation": ok and bad,
                                         "agreement": same, "test_em": 0.0 if bad else 1.0,
                                         "test_f1": 0.0 if bad else 1.0}
        lines = [line("a", True, True, False), line("a", True, False, True), line("b", False, True, False)]
        weights = np.ones((5, 2))
        result, _ = pilot.group_metrics(lines, weights, {"a": 0, "b": 1})
        self.assertEqual((result["tests"], result["source_correct"], result["violations"]), (3, 2, 1))
        self.assertEqual(result["violation_rate"]["value"], 0.5)  # only tests with a correct source count
        self.assertAlmostEqual(result["agreement"]["value"], 1 / 3, places=4)

    def test_h1_reading(self):
        metrics = {c: {"violation_rate": {"value": v}} for c, v in zip(pilot.CLASSES, (0.1, 0.2, 0.3))}
        self.assertEqual(pilot.read_h1(metrics, {"ci95": [0.05, 0.3]}), "confirmed")
        self.assertTrue(pilot.read_h1(metrics, {"ci95": [-0.01, 0.3]}).startswith("insufficient"))
        self.assertEqual(pilot.read_h1(metrics, {"ci95": [-0.3, -0.1]}), "refuted")


@needs.main_runs
class TestsRunTest(unittest.TestCase):
    """З31: the saved test predictions follow the protocol definitions; the summary is reproduced."""

    @classmethod
    def setUpClass(cls):
        cls.directory = pilot.OUTPUT / "tests"
        if not (cls.directory / "selection.json").exists():
            raise unittest.SkipTest("tests not computed")
        cls.selection = json.loads((cls.directory / "selection.json").read_text(encoding="utf8"))

    def test_classes_and_files_are_reproduced(self):
        for corpus in pilot.CORPORA:
            classes, sizes = pilot.test_classes(corpus)
            self.assertEqual(sizes, self.selection["sizes"][corpus])
            path = self.directory / f"{corpus}.jsonl"
            self.assertEqual(digest(path.read_bytes()), self.selection["files"][corpus])
            lines = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
            self.assertEqual([(l["class"], l["key"]) for l in lines],
                             [(name, key) for name in pilot.CLASSES for key, _ in classes[name]])

    def test_lines_follow_the_definitions(self):
        for corpus in pilot.CORPORA:
            tests = {}
            for name, rows in pilot.test_classes(corpus)[0].items():
                tests.update({key: test for key, test in rows})
            for raw in (self.directory / f"{corpus}.jsonl").read_text(encoding="utf8").splitlines():
                line = json.loads(raw)
                item = tests[line["key"]]["item"]
                target = pilot.score(line["test_prediction"]["text"], [a["text"] for a in item["new_answers"]])
                self.assertEqual(target, (line["test_em"], line["test_f1"], line["test_correct"]))
                self.assertEqual(line["violation"], line["source_correct"] and not line["test_correct"])

    def test_summary_is_reproduced(self):
        saved = (pilot.OUTPUT / "summary.json").read_bytes()
        again = in_a_copy(lambda copy: (pilot.summarize_tests(), (copy / "summary.json").read_bytes())[1])
        self.assertEqual(again, saved)


class ReviewTest(unittest.TestCase):
    """З32: prior reviews mapped by the protocol rule; packet, labels and summary reproduced."""

    def test_prior_label_rule(self):
        review = lambda source, overall: {"source": source, "overall_status": overall}
        self.assertEqual(pilot.prior_label(review("DEFECT", "REJECT")), "source_defect")
        self.assertEqual(pilot.prior_label(review("OK", "REJECT")), "transformation_defect")
        self.assertEqual(pilot.prior_label(review("QUESTIONABLE", "REVIEW")), "ambiguous")
        self.assertEqual(pilot.prior_label(review("OK", "PLAUSIBLE")), "model_error")

    @needs.main_runs
    def test_packet_key_labels_and_summary(self):
        directory = pilot.REVIEW
        if not (directory / "reviews.json").exists():
            self.skipTest("review not done")
        key = json.loads((directory / "key.json").read_text(encoding="utf8"))
        items, packet = pilot.review_items()
        self.assertEqual(items, key["items"])
        self.assertEqual(digest((directory / "packet.jsonl").read_bytes()), key["packet_sha256"])
        self.assertEqual("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in packet),
                         (directory / "packet.jsonl").read_text(encoding="utf8"))
        self.assertTrue(all("class" not in p and "corpus" not in p for p in packet))  # the class is hidden
        rows, reviews = pilot.labelled_violations()
        self.assertFalse(reviews["independent"])
        self.assertEqual(len(rows), sum(json.loads(line)["violation"] for c in pilot.CORPORA
                                        for line in (pilot.OUTPUT / f"tests/{c}.jsonl").read_text(encoding="utf8").splitlines()))
        saved = (directory / "summary.json").read_bytes()
        again = in_a_copy(lambda copy: (pilot.summarize_review(), (copy / "review/summary.json").read_bytes())[1])
        self.assertEqual(again, saved)


if __name__ == "__main__":
    unittest.main()
