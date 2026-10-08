"""NIR-2 oracle divergence types and metrics (PLAN_NIR2.md, Задача 6; research/NIR2.md §6.3-6.7), on synthetic data."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from nir2 import metrics, oracle, suite
from scripts.audit_sberquad import digest

ROOT = metrics.models.ROOT
COUNT = 300  # resamples in tests; the experiment uses metrics.RESAMPLES


def fake_test(group=(0, 5), gold=(10, 16), runs=None):
    runs = runs if runs is not None else [{"source_start": 0, "source_end": 5, "target_start": 20},
                                          {"source_start": 5, "source_end": 20, "target_start": 5}]
    return {"mapped_answers": [{"text": "Москва", "start": gold[0], "end": gold[1]}],
            "primary": {"group": {"start": group[0], "end": group[1]}},
            "certificate": {"character_map": {"runs": runs}}}


def prediction(text, start, end=None, empty=False):
    return {"text": text, "start": -1 if empty else start, "end": -1 if empty else (end or start + len(text)),
            "empty": empty}


VIOLATION = {"violation": True, "consistent": False, "source_correct": True, "test_correct": False}


def events(source_correct, test_correct, consistent=False):
    return {"source_correct": source_correct, "test_correct": test_correct, "consistent": consistent,
            "violation": source_correct and not test_correct}


class DivergenceTest(unittest.TestCase):
    """§6.5 as revised on 28.09.2026 (before the protocol)."""

    def test_types_of_an_incorrect_test_in_priority_order(self):
        test = fake_test()
        self.assertEqual(oracle.divergence(test, prediction("", -1, empty=True), VIOLATION), "empty")
        self.assertEqual(oracle.divergence(test, prediction("Москва стоит", 10, 22), VIOLATION), "boundary_shift")
        self.assertEqual(oracle.divergence(test, prediction("групп", 21, 24), VIOLATION), "inside_moved_group")
        self.assertEqual(oracle.divergence(test, prediction("иное", 30, 34), VIOLATION), "wrong_span")
        # the same types when the source was incorrect too (inconsistent, not a violation)
        self.assertEqual(oracle.divergence(test, prediction("иное", 30, 34), events(False, False)), "wrong_span")

    def test_correct_tests_come_first(self):
        test = fake_test()
        both = oracle.divergence(test, prediction("Москва", 10), events(True, True))
        self.assertEqual(both, "both_correct")  # e.g. «1983 году» on the source, «в 1983 году» on the test
        self.assertEqual(oracle.divergence(test, prediction("Москва", 10), events(False, True)), "improved")
        # a correct test prediction outside the gold span is still both_correct/improved (checked before spans)
        self.assertEqual(oracle.divergence(test, prediction("Москва", 30), events(False, True)), "improved")

    def test_only_inconsistent_pairs_get_a_type(self):
        test = fake_test()
        self.assertIsNone(oracle.divergence(test, prediction("x", 30, 31), events(True, True, consistent=True)))
        self.assertIsNone(oracle.divergence(test, prediction("x", 30, 31), events(False, False, consistent=True)))
        with self.assertRaises(ValueError):  # a violation is always inconsistent
            oracle.divergence(test, prediction("x", 30, 31), events(True, False, consistent=True))

    def test_every_violation_has_a_type_of_group_three(self):
        test = fake_test()
        for p in (prediction("", -1, empty=True), prediction("Москва стоит", 10, 22), prediction("групп", 21, 24),
                  prediction("иное", 30, 34)):
            self.assertIn(oracle.divergence(test, p, VIOLATION), oracle.DIVERGENCES[2:])

    def test_mapped_span_of_a_real_clause_swap(self):
        runs = [{"source_end": 21, "source_start": 0, "target_start": 32},
                {"source_end": 23, "source_start": 21, "target_start": 30},
                {"source_end": 53, "source_start": 23, "target_start": 0},
                {"source_end": 54, "source_start": 53, "target_start": 53}]
        self.assertEqual(oracle.mapped_span({"runs": runs}, 23, 53), (0, 30))
        self.assertIsNone(oracle.mapped_span({"runs": runs}, 60, 70))

    def test_demo_suite_groups_map_onto_their_text(self):
        """For every demo test the image of the moved group reads as the group text (up to case changes)."""
        tests, _ = suite.build(ROOT / "outputs/generator/extended_demo.jsonl", "smoke_train_1_100")
        for test in tests:
            group = test["primary"]["group"]
            start, end = oracle.mapped_span(test["certificate"]["character_map"], group["start"], group["end"])
            self.assertEqual(test["new_context"][start:end].lower(), group["text"].lower(), test["test_id"])


def record(test_id, context, *, source_correct=True, violation=False, consistent=True, family="time_group_move",
           position="sentence_start", layers=("ALLOW", "B"), status="ALLOW", divergence=None, f1=1.0):
    return {"test_id": test_id, "context_cluster": context, "source_correct": source_correct, "violation": violation,
            "consistent": consistent, "family": family, "position": position, "layers": list(layers),
            "status": status, "divergence": divergence, "test_em": float(not violation), "test_f1": 0.0 if violation else f1,
            "source_em": 1.0, "source_f1": 1.0, "degradation": -1.0 if violation else 0.0}


def records(n_contexts=30, per=2, violating=(), model_shift=0):
    rows = []
    for c in range(n_contexts):
        for k in range(per):
            v = (c, k) in violating or (model_shift and c < model_shift and k == 0)
            rows.append(record(f"t{c}-{k}", f"ctx{c:03d}", violation=v, consistent=not v,
                               divergence="wrong_span" if v else None,
                               family="time_group_move" if k == 0 else "argument_group_move"))
    return rows


class GroupTest(unittest.TestCase):
    def setUp(self):
        self.corpus = metrics.Corpus({f"ctx{c:03d}" for c in range(30)}, count=COUNT)

    def test_rates_and_divergences(self):
        rows = records(violating={(0, 0), (1, 1), (2, 0)})
        result, _ = metrics.group(self.corpus, rows)
        self.assertEqual((result["tests"], result["source_correct"], result["violations"]), (60, 60, 3))
        self.assertEqual(result["violation_rate"]["value"], 0.05)
        self.assertEqual(result["consistency_rate"]["value"], 0.95)
        low, high = result["violation_rate"]["ci95"]
        self.assertTrue(0 <= low <= 0.05 <= high)
        self.assertEqual(result["divergence_of_violations"],
                         {"empty": 0, "boundary_shift": 0, "inside_moved_group": 0, "wrong_span": 3})
        self.assertEqual(sum(result["divergence_of_inconsistent"].values()), result["inconsistent"])
        self.assertEqual(list(result["divergence_of_inconsistent"]), list(oracle.DIVERGENCES))
        self.assertNotIn("low_data", result["violation_rate"])

    def test_source_incorrect_tests_are_not_in_the_denominator(self):
        rows = records(n_contexts=10)
        for row in rows[:5]:
            row["source_correct"] = False
        rows[0]["violation"] = False
        result, _ = metrics.group(self.corpus, rows)
        self.assertEqual(result["source_correct"], 15)
        self.assertTrue(result["violation_rate"]["low_data"])  # 15 < 20
        self.assertNotIn("low_data", result["consistency_rate"])

    def test_improved_rate_and_both_correct_share(self):
        rows = records(n_contexts=30)
        for row in rows[:24]:  # 24 pairs with an incorrect source: 6 improved
            row["source_correct"] = False
        for row in rows[:6]:
            row.update(consistent=False, divergence="improved")
        for row in rows[40:44]:  # 4 both_correct among 10 inconsistent pairs
            row.update(consistent=False, divergence="both_correct")
        result, _ = metrics.group(self.corpus, rows)
        self.assertEqual((result["improved"], result["source_incorrect"]), (6, 24))
        self.assertEqual(result["improved_rate"]["value"], 0.25)
        self.assertEqual(result["both_correct_share"]["value"], 0.4)
        self.assertTrue(result["both_correct_share"]["low_data"])  # 10 inconsistent pairs < 20
        self.assertEqual(result["divergence_of_inconsistent"]["improved"], 6)
        self.assertEqual(result["violations"], 0)  # neither type is a violation

    def test_untyped_inconsistency_is_an_error(self):
        rows = records(n_contexts=3)
        rows[0]["consistent"] = False
        with self.assertRaises(ValueError):
            metrics.group(self.corpus, rows)

    def test_paired_difference_of_identical_groups_is_zero(self):
        rows = records(violating={(0, 0), (5, 1)})
        a = metrics.group(self.corpus, rows)
        diff = metrics.difference(a[0], a[0], a[1], a[1], "violation_rate")
        self.assertEqual((diff["value"], diff["ci95"]), (0.0, [0.0, 0.0]))

    def test_difference_between_models(self):
        base = metrics.group(self.corpus, records())
        worse = metrics.group(self.corpus, records(model_shift=15))
        diffs = metrics.differences({"a": base[0], "b": worse[0]}, {"a": base[1], "b": worse[1]})
        entry = diffs["b - a"]["violation_rate"]
        self.assertEqual(entry["value"], 0.25)
        self.assertGreater(entry["ci95"][0], 0)


class KnownIntervalTest(unittest.TestCase):
    """PLAN_REVIEW_FIXES.md, Задача 15 (REVIEW.md, finding 9): 40 contexts with one test each, 20 violations and 20
    without — the resampled share is Binomial(40, 0.5) / 40, so its 95 % interval (percentiles 2.5–97.5) lies about
    [0.35; 0.65]; percentiles 25–75 would give about [0.45; 0.55], 0.05–99.95 about [0.25; 0.75]."""

    def test_known_interval(self):
        contexts = [f"c{i:02d}" for i in range(40)]
        rows = [record(c, c, violation=i < 20, consistent=i >= 20, divergence="wrong_span" if i < 20 else None)
                for i, c in enumerate(contexts)]
        result, _ = metrics.group(metrics.Corpus(set(contexts)), rows)  # the seed and resamples of the protocol
        low, high = result["violation_rate"]["ci95"]
        self.assertTrue(0.30 < low < 0.40 and 0.60 < high < 0.70, (low, high))
        self.assertEqual(result["violation_rate"]["value"], 0.5)
        # regression: the interval of the seed 20260924 and 10 000 resamples
        self.assertAlmostEqual(low, 0.35, delta=1e-9)
        self.assertAlmostEqual(high, 0.65, delta=1e-9)


class AdmissionAndHardTest(unittest.TestCase):
    def test_admission_and_excluded_contexts(self):
        rows = [record("t1", "8bf7f9628c15df3a669afcda7abf30054add9504be833be8374f271e8963ddde"),
                record("t2", "other")]
        kept, dropped = metrics.admitted(rows, "mbert_tydiqa", "sberquad_val_eval")
        self.assertEqual(([r["test_id"] for r in kept], dropped), (["t2"], 1))
        self.assertEqual(metrics.admitted(rows, "mbert_tydiqa", "xquad_ru"), ([], 2))
        self.assertEqual(metrics.admitted(rows, "xlmr_large_sberquad", "sberquad_val_eval"), ([], 2))
        self.assertEqual(len(metrics.admitted(rows, "mbert_squad1", "xquad_ru")[0]), 2)

    def test_hard_tests(self):
        a = [record("t1", "c", violation=True), record("t2", "c")]
        b = [record("t1", "c", violation=True), record("t2", "c", violation=True)]
        c = [record("t1", "c", source_correct=False), record("t2", "c")]
        hard = metrics.hard_tests({"a": a, "b": b, "c": c})
        self.assertEqual([h["test_id"] for h in hard], ["t1"])
        self.assertEqual((hard[0]["violated_models"], hard[0]["source_correct_models"]), (["a", "b"], ["a", "b"]))


class FalseAlarmTest(unittest.TestCase):
    def test_three_shares_bounds_and_per_100(self):
        corpus = metrics.Corpus({f"c{i}" for i in range(10)}, count=COUNT)
        labels = ["model_error"] * 5 + ["transformation_defect"] * 2 + ["source_defect"] + ["ambiguous"] * 2
        rows = [{"context_cluster": f"c{i}", "label": label} for i, label in enumerate(labels)]
        result = metrics.false_alarms(rows, corpus, violations_total=20, source_correct_total=400)
        shares = [result[k]["value"] for k in ("model_error", "false_alarm", "ambiguous")]
        self.assertEqual(shares, [0.5, 0.3, 0.2])
        self.assertAlmostEqual(sum(shares), 1.0)
        self.assertEqual(result["false_alarm_bounds"]["upper"]["value"], 0.5)
        # 3 false alarms among 10 reviewed of 20 violations -> 6 in the layer; 6 / 400 tests * 100 = 1.5
        self.assertEqual(result["per_100_tests"], {"lower": 1.5, "upper": 2.5, "inclusion_probability": 0.5})
        with self.assertRaises(ValueError):
            metrics.false_alarms([{"context_cluster": "c0", "label": "maybe"}], corpus, 1, 1)


def write_run(directory, model, corpus, suite_name, rows):
    directory = Path(directory)
    (directory / "suite").mkdir(parents=True, exist_ok=True)
    (directory / "suite" / "suite.json").write_text(json.dumps({"suite": suite_name}), encoding="utf-8")
    (directory / "suite" / "suite.jsonl").write_text("", encoding="utf-8")
    run = directory / f"run_{model}_{suite_name}"
    run.mkdir()
    text = "".join(json.dumps({**r, "model": model, "corpus": corpus}, ensure_ascii=False) + "\n" for r in rows)
    (run / "predictions.jsonl").write_text(text, encoding="utf-8")
    (run / "run.json").write_text(json.dumps({
        "status": "complete", "input_path": (directory / "suite" / "suite.jsonl").as_posix(),
        "predictions_sha256": digest(text), "fingerprint": {"model": {"model": model}, "corpus": corpus,
                                                             "input_kind": "suite", "input_sha256": "x"}}),
        encoding="utf-8")
    return run


class SummaryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        mixed = records(violating={(1, 0), (2, 1)})
        for row in mixed[:10]:
            row["layers"], row["status"] = ["DEFER", "B"], "DEFER"
        self.runs = [write_run(root / "s2", "mbert_squad1", "sberquad_val_eval", "S2", mixed),
                     write_run(root / "s2", "xlmr_large_squad2", "sberquad_val_eval", "S2", records(model_shift=6)),
                     write_run(root / "s3", "mbert_squad1", "sberquad_val_eval", "S3", records(violating={(1, 0)}))]

    def tearDown(self):
        self.tmp.cleanup()

    def test_structure_and_determinism(self):
        summary = metrics.summarize(self.runs, count=COUNT)
        corpus = summary["corpora"]["sberquad_val_eval"]
        self.assertEqual(set(corpus["suites"]), {"S2", "S3"})
        allow = corpus["suites"]["S2"]["layers"]["ALLOW"]
        self.assertEqual(set(allow["models"]), {"mbert_squad1", "xlmr_large_squad2"})
        self.assertIn("xlmr_large_squad2 - mbert_squad1", allow["model_differences"])
        self.assertIn("argument_group_move", allow["models"]["mbert_squad1"]["by_family"])
        self.assertIn("time_group_move - argument_group_move",
                      allow["models"]["mbert_squad1"]["family_differences"])
        self.assertIn("DEFER - ALLOW", corpus["suites"]["S2"]["layer_differences"]["mbert_squad1"])
        self.assertIn("ALLOW/mbert_squad1", corpus["suite_differences"]["S3 - S2"])
        hard = corpus["suites"]["S2"]["layers"]["B"]["hard_tests"]
        self.assertEqual(hard["count"], 1)  # t1-0 or t2-1 violated by both models
        self.assertEqual(metrics.dumps(summary), metrics.dumps(metrics.summarize(self.runs, count=COUNT)))

    def test_guards(self):
        with self.assertRaises(ValueError):
            metrics.summarize(self.runs + [self.runs[0]], count=COUNT)
        manifest = json.loads((self.runs[0] / "run.json").read_text(encoding="utf8"))
        (self.runs[0] / "run.json").write_text(json.dumps({**manifest, "status": "partial"}), encoding="utf-8")
        with self.assertRaises(ValueError):
            metrics.summarize(self.runs, count=COUNT)

    def test_cli_is_byte_reproducible(self):
        outputs = []
        for name in ("a.json", "b.json"):
            path = Path(self.tmp.name) / name
            command = [sys.executable, str(ROOT / "scripts/nir2_summary.py"), "--output", str(path),
                       "--resamples", str(COUNT)] + sum((["--run", str(r)] for r in self.runs), [])
            done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            outputs.append(path.read_bytes())
        self.assertEqual(outputs[0], outputs[1])


if __name__ == "__main__":
    unittest.main()
