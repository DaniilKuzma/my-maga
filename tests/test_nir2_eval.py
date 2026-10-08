"""Suites of the main experiment on the eval corpora (PLAN_NIR2.md, Задача 11; research/nir2_protocol.md §3)."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from nir1.ext import attachment
from scripts import nir2_eval as evaluation
from scripts import nir2_protocol as protocol
from scripts.audit_sberquad import digest

COUNTS = evaluation.OUTPUT / "suites/counts.json"
LAYER = {"tests": 3, "contexts": 2, "source_questions": 2, "by_family": {"f": 3}, "by_position": {"p": 3},
         "by_status": {"ALLOW": 3}, "by_reason_code": {}}


def fake_counts():
    suite = {"generator": {"records": 5, "complete": True}, "checker": {"records": 3, "failures": 0},
             "joined_export_log": 3, "tests": 3, "build_errors": 0, "suite_sha256": "0" * 64,
             "layers": {"ALLOW": LAYER, "DEFER": LAYER, "B": LAYER}}
    corpus = {"input": {"path": "x", "sha256": "1" * 64}, "layer_B": {"tests": 3, "threshold": 50000, "sampled": False},
              "S2_S3": {"S2_allow": 3, "S3_allow": 3}, "S2": suite, "S3": suite}
    return {"corpora": {c: corpus for c in evaluation.INPUTS}}


class RegisterTest(unittest.TestCase):
    def test_one_entry_and_no_silent_change(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"addenda": [{"kind": "code_revision"}]}), encoding="utf8")
            (root / "suites").mkdir()
            (root / "suites/counts.json").write_text("{}", encoding="utf8")
            with mock.patch.object(protocol, "MANIFEST", manifest), mock.patch.object(evaluation, "OUTPUT", root):
                evaluation.register(fake_counts())
                evaluation.register(fake_counts())
                addenda = json.loads(manifest.read_text(encoding="utf8"))["addenda"]
                self.assertEqual([e["kind"] for e in addenda], ["code_revision", "suites"])
                self.assertEqual(addenda[1]["task"], "Задача 11")
                self.assertNotIn("by_status", addenda[1]["corpora"]["xquad_ru"]["S2"]["layers"]["ALLOW"])
                changed = fake_counts()
                changed["corpora"]["xquad_ru"]["S2"] = {**changed["corpora"]["xquad_ru"]["S2"], "tests": 4}
                with self.assertRaises(SystemExit):
                    evaluation.register(changed)

    def test_protocol_configuration(self):
        self.assertEqual(set(evaluation.INPUTS), set(protocol.PROTOCOL_SETTINGS["corpora"]))
        self.assertEqual(evaluation.SUITES["S3"], ("scripts/generate_ext.py", ["--attachment-guards", "tree"]))
        self.assertEqual(evaluation.SUITES["S2"][0], "scripts/generate_qa.py")
        self.assertIn("--candidates", evaluation.GENERATOR)
        self.assertEqual(evaluation.GENERATOR[evaluation.GENERATOR.index("--positions") + 1], "clause")


class RunsTest(unittest.TestCase):
    def test_addenda_register_once(self):
        with tempfile.TemporaryDirectory() as name:
            manifest = Path(name) / "manifest.json"
            manifest.write_text(json.dumps({"addenda": [{"kind": "suites"}]}), encoding="utf8")
            entry = {"kind": "run", "key": "xquad_ru/m/sources", "predictions_sha256": "a"}
            with mock.patch.object(protocol, "MANIFEST", manifest):
                self.assertEqual(len(evaluation.add_addenda([entry], "Задача 12")), 1)
                self.assertEqual(evaluation.add_addenda([entry], "Задача 12"), [])
                with self.assertRaises(SystemExit):
                    evaluation.add_addenda([{**entry, "predictions_sha256": "b"}], "Задача 12")
            addenda = json.loads(manifest.read_text(encoding="utf8"))["addenda"]
            self.assertEqual([(e["kind"], e.get("task")) for e in addenda], [("suites", None), ("run", "Задача 12")])

    def test_source_metrics(self):
        contexts = ["один", "два", "три"]
        rows = [{"id": str(i), "context": c, "question": "q", "answers": {"text": ["x"], "answer_start": [0]}}
                for i, c in enumerate(contexts + ["один"])]
        scores = [(1, 1.0, True, False), (0, 0.5, False, False), (0, 0.0, False, True), (0, 0.9, True, False)]
        predictions = [{"id": r["id"], "context_cluster": digest(r["context"]),
                        "source_prediction": {"empty": empty, "start": -1 if empty else 0},
                        "source_em": em, "source_f1": f1, "source_correct": correct}
                       for r, (em, f1, correct, empty) in zip(rows, scores)]
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "in.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                           encoding="utf8")
            (root / "run").mkdir()
            (root / "run/predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in predictions),
                                                        encoding="utf8")
            with mock.patch.dict(evaluation.INPUTS, {"xquad_ru": str(root / "in.jsonl")}):
                result = evaluation.source_metrics("xquad_ru", {"mbert_squad1": root / "run"}, count=200)
        self.assertEqual((result["questions_in_corpus"], result["contexts_in_corpus"]), (4, 3))
        model = result["models"]["mbert_squad1"]
        self.assertEqual((model["questions"], model["contexts"], model["correct"]), (4, 3, 2))
        self.assertEqual(model["em"]["value"], 0.25)
        self.assertEqual(model["f1"]["value"], 0.6)
        self.assertEqual(model["correct_share"]["value"], 0.5)
        self.assertEqual(model["empty_share"]["value"], 0.25)
        low, high = model["f1"]["ci95"]
        self.assertTrue(0 <= low <= 0.6 <= high <= 1)
        self.assertIn("SQuAD v1.1", model["finetuning_data"])

    def test_denominators_by_layer(self):
        rows = [{"layers": ["ALLOW", "B"], "source_correct": True}, {"layers": ["DEFER", "B"], "source_correct": False},
                {"layers": ["B"], "source_correct": True}]
        with tempfile.TemporaryDirectory() as name:
            (Path(name) / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
            self.assertEqual(evaluation.denominators(Path(name)),
                             {"ALLOW": {"tests": 1, "source_correct": 1}, "DEFER": {"tests": 1, "source_correct": 0},
                              "B": {"tests": 3, "source_correct": 2}})

    def test_gpu_budget(self):
        with tempfile.TemporaryDirectory() as name:
            manifest = Path(name) / "manifest.json"
            addenda = [{"kind": "run", "seconds": 7200.0}, {"kind": "run", "seconds": 18000.0}, {"kind": "suites"}]
            manifest.write_text(json.dumps({"addenda": addenda}), encoding="utf8")
            with mock.patch.object(protocol, "MANIFEST", manifest):
                budget = evaluation.gpu_budget()
        self.assertEqual((budget["runs"], budget["hours"], budget["limit_hours"]), (2, 7.0, 6))
        self.assertEqual((budget["exceeded"], budget["exceeded_twice"]), (True, False))

    def test_admitted_models_follow_the_protocol(self):
        self.assertEqual(evaluation.admitted_models("sberquad_val_eval"),
                         ["mbert_squad1", "xlmr_large_squad2", "mdeberta_squad2", "mbert_tydiqa"])
        self.assertEqual(evaluation.admitted_models("xquad_ru"),
                         ["mbert_squad1", "xlmr_large_squad2", "mdeberta_squad2", "xlmr_large_sberquad"])


@unittest.skipUnless(COUNTS.exists(), "eval suites not built (python scripts/nir2_eval.py suites)")
class SuitesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.counts = json.loads(COUNTS.read_text(encoding="utf8"))
        manifest = json.loads(protocol.MANIFEST.read_text(encoding="utf8"))
        cls.entries = [e for e in manifest["addenda"] if e.get("kind") == "suites"]

    def test_registered_once_with_these_counts(self):
        self.assertEqual(len(self.entries), 1)
        self.assertEqual(self.entries[0]["counts"]["sha256"], digest(COUNTS.read_bytes()))
        self.assertEqual(self.counts["frozen_sha256"],
                         json.loads(protocol.MANIFEST.read_text(encoding="utf8"))["frozen_sha256"])

    def test_suite_files_match_their_hashes(self):
        for corpus, data in self.counts["corpora"].items():
            for name in evaluation.SUITES:
                directory = evaluation.suite_dir(corpus, name)
                summary = json.loads((directory / "suite.json").read_text(encoding="utf8"))
                self.assertEqual(summary["suite"], name)
                self.assertEqual(summary["corpus"], corpus)
                self.assertEqual(summary["suite_sha256"], data[name]["suite_sha256"])
                if (directory / "suite.jsonl").exists():
                    self.assertEqual(digest((directory / "suite.jsonl").read_bytes()), data[name]["suite_sha256"])
                self.assertEqual(summary["input_sha256"], data["input"]["sha256"])

    def test_checker_and_layers(self):
        for corpus, data in self.counts["corpora"].items():
            for name in evaluation.SUITES:
                suite = data[name]
                self.assertTrue(suite["generator"]["complete"])
                self.assertTrue(suite["checker"]["formal_checks_passed"])
                self.assertEqual(suite["checker"]["records"], suite["joined_export_log"])
                layers = suite["layers"]
                self.assertEqual(layers["B"]["tests"], suite["tests"])
                self.assertLessEqual(layers["ALLOW"]["tests"] + layers["DEFER"]["tests"], layers["B"]["tests"])
                for layer in layers.values():
                    self.assertEqual(sum(layer["by_family"].values()), layer["tests"])
                    self.assertEqual(sum(layer["by_position"].values()), layer["tests"])
            self.assertFalse(data["layer_B"]["sampled"])

    def test_s3_is_s2_with_guards(self):
        for data in self.counts["corpora"].values():
            overlap = data["S2_S3"]
            self.assertEqual(overlap["S3_not_S2"], 0)
            self.assertEqual(overlap["both"] + overlap["S2_not_S3"], overlap["S2_allow"])
            self.assertLessEqual(set(overlap["S2_not_S3_by_guard"]), set(attachment.GUARDS))
            self.assertEqual(data["S2"]["tests"], data["S3"]["tests"])


SOURCES = evaluation.OUTPUT / "sources.json"


@unittest.skipUnless(SOURCES.exists(), "source runs not done (python scripts/nir2_eval.py sources)")
class SourcesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = json.loads(SOURCES.read_text(encoding="utf8"))
        cls.addenda = json.loads(protocol.MANIFEST.read_text(encoding="utf8"))["addenda"]

    def test_every_admitted_run_is_registered(self):
        runs = {e["key"]: e for e in self.addenda if e.get("kind") == "run"}
        for corpus in evaluation.INPUTS:
            for model in evaluation.admitted_models(corpus):
                entry = runs[f"{corpus}/{model}/sources"]
                directory = evaluation.run_dir(corpus, model, "sources")
                self.assertEqual(entry["predictions_sha256"], digest((directory / "predictions.jsonl").read_bytes()))
                self.assertEqual(entry["answer_devices"], ["cuda"])
                self.assertEqual(entry["items"], self.document["corpora"][corpus]["questions_in_corpus"])
            self.assertEqual(set(self.document["corpora"][corpus]["models"]), set(evaluation.admitted_models(corpus)))
        summary = [e for e in self.addenda if e.get("kind") == "sources"]
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["sha256"], digest(SOURCES.read_bytes()))

    def test_admission_and_exclusions(self):
        sberquad = self.document["corpora"]["sberquad_val_eval"]
        self.assertEqual((sberquad["questions_in_corpus"], sberquad["contexts_in_corpus"]), (3139, 2468))
        self.assertEqual(sberquad["models"]["mbert_tydiqa"]["dropped_excluded_contexts"], 2)
        self.assertEqual(sberquad["models"]["mbert_tydiqa"]["contexts"], 2467)
        self.assertNotIn("xlmr_large_sberquad", sberquad["models"])
        self.assertNotIn("mbert_tydiqa", self.document["corpora"]["xquad_ru"]["models"])
        for data in self.document["corpora"].values():
            for model in data["models"].values():
                for measure in ("em", "f1", "correct_share", "empty_share"):
                    low, high = model[measure]["ci95"]
                    self.assertLessEqual(low, model[measure]["value"])
                    self.assertLessEqual(model[measure]["value"], high)
                self.assertLessEqual(model["em"]["value"], model["correct_share"]["value"])


RUNS = evaluation.OUTPUT / "runs.json"


@unittest.skipUnless(RUNS.exists() and COUNTS.exists(), "suite runs not done (python scripts/nir2_eval.py runs)")
class SuiteRunsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = json.loads(RUNS.read_text(encoding="utf8"))
        cls.counts = json.loads(COUNTS.read_text(encoding="utf8"))
        cls.addenda = json.loads(protocol.MANIFEST.read_text(encoding="utf8"))["addenda"]

    def test_every_admitted_model_on_both_suites(self):
        runs = {e["key"]: e for e in self.addenda if e.get("kind") == "run"}
        for corpus in evaluation.INPUTS:
            self.assertEqual(set(self.document["corpora"][corpus]), set(evaluation.admitted_models(corpus)))
            for model in evaluation.admitted_models(corpus):
                for name in evaluation.SUITES:
                    entry = runs[f"{corpus}/{model}/{name}"]
                    directory = evaluation.run_dir(corpus, model, name)
                    self.assertEqual(entry["input_kind"], "suite")
                    self.assertEqual(entry["input_sha256"], self.counts["corpora"][corpus][name]["suite_sha256"])
                    self.assertEqual(entry["predictions_sha256"],
                                     digest((directory / "predictions.jsonl").read_bytes()))
                    self.assertEqual(entry["answer_devices"], ["cuda"])
                    layers = self.document["corpora"][corpus][model][name]["layers"]
                    for layer, data in layers.items():
                        self.assertEqual(data["tests"], self.counts["corpora"][corpus][name]["layers"][layer]["tests"])
                        self.assertLessEqual(data["source_correct"], data["tests"])

    def test_budget_and_registration(self):
        budget = [e for e in self.addenda if e.get("kind") == "gpu_budget"]
        self.assertEqual(len(budget), 1)
        self.assertEqual(budget[0]["runs"], 8 + 16)
        self.assertEqual(budget[0]["exceeded"], budget[0]["seconds"] > 6 * 3600)
        self.assertEqual(budget[0]["hours"], self.document["gpu_budget"]["hours"])
        registered = [e for e in self.addenda if e.get("kind") == "runs"]
        self.assertEqual(registered[0]["sha256"], digest(RUNS.read_bytes()))


READING = evaluation.OUTPUT / "reading.json"
HARD = evaluation.ROOT / "outputs/nir2/hard_tests.json"


@unittest.skipUnless(READING.exists() and HARD.exists(), "analysis not done (python scripts/nir2_eval.py analysis)")
class AnalysisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reading = json.loads(READING.read_text(encoding="utf8"))
        cls.hard = json.loads(HARD.read_text(encoding="utf8"))
        cls.summary = json.loads((evaluation.OUTPUT / "summary.json").read_text(encoding="utf8"))
        cls.addenda = json.loads(protocol.MANIFEST.read_text(encoding="utf8"))["addenda"]

    def test_registered(self):
        entries = {e["key"]: e["sha256"] for e in self.addenda if e.get("kind") == "analysis"}
        for path in ("outputs/nir2/eval/summary.json", "outputs/nir2/eval/reading.json", "outputs/nir2/hard_tests.json"):
            self.assertEqual(entries[path], digest((evaluation.ROOT / path).read_bytes()))

    def test_reading_agrees_with_the_summary(self):
        for corpus, data in self.reading["corpora"].items():
            layers = self.summary["corpora"][corpus]["suites"]["S2"]["layers"]
            self.assertEqual(data["models"], sorted(evaluation.admitted_models(corpus)))
            for model, group in data["B1"]["models"].items():
                self.assertEqual(group["violation_rate"], layers["ALLOW"]["models"][model]["violation_rate"])
                self.assertEqual(group["consistency_rate"], layers["ALLOW"]["models"][model]["consistency_rate"])
            for layer, name in (("S2", "ALLOW"), ("B", "B")):
                self.assertEqual(self.hard["corpora"][corpus][layer]["list"], layers[name]["hard_tests"]["tests"])
                self.assertEqual(data["B6"][layer]["count"], layers[name]["hard_tests"]["count"])
            self.assertEqual(data["B2"]["read"], corpus == "xquad_ru")
        self.assertIn("main", self.reading["corpora"]["xquad_ru"]["B2"])
        self.assertNotIn("main", self.reading["corpora"]["sberquad_val_eval"]["B2"])


FALSE_ALARMS = evaluation.OUTPUT / "false_alarms.json"


@unittest.skipUnless(FALSE_ALARMS.exists(), "review not ingested (python scripts/nir2_eval.py review)")
class ReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = json.loads(FALSE_ALARMS.read_text(encoding="utf8"))
        cls.key = json.loads((evaluation.REVIEW / "key.json").read_text(encoding="utf8"))
        cls.reviews = json.loads((evaluation.REVIEW / "reviews.json").read_text(encoding="utf8"))
        cls.addenda = json.loads(protocol.MANIFEST.read_text(encoding="utf8"))["addenda"]

    def test_packet_by_the_protocol_rule(self):
        packet = [e for e in self.addenda if e.get("kind") == "review_packet"]
        self.assertEqual(len(packet), 1)
        self.assertEqual(packet[0]["cap"], self.key["cap"])
        by_cap = {int(c): n for c, n in packet[0]["tests_to_review_by_cap"].items()}
        self.assertLessEqual(by_cap[self.key["cap"]], protocol.PROTOCOL_SETTINGS["review_new_items_limit"])
        if self.key["cap"] < protocol.PROTOCOL_SETTINGS["review_cap_per_group"]:
            self.assertGreater(by_cap[self.key["cap"] + 1], protocol.PROTOCOL_SETTINGS["review_new_items_limit"])
        for group in self.key["groups"].values():
            self.assertEqual(group["selected"], min(group["violations"], self.key["cap"]))

    def test_labels_of_the_assistant(self):
        self.assertEqual(self.reviews["reviewer"], "assistant")
        self.assertIs(self.reviews["independent"], False)
        self.assertEqual(self.reviews["packet_sha256"], self.key["packet_sha256"])
        self.assertEqual(len(self.reviews["reviews"]), self.key["counts"]["to_review"])
        entries = {e["key"]: e["sha256"] for e in self.addenda if e.get("kind") == "review"}
        for path in ("outputs/nir2/eval/review/reviews.json", "outputs/nir2/eval/review/summary.json",
                     "outputs/nir2/eval/false_alarms.json"):
            self.assertEqual(entries[path], digest((evaluation.ROOT / path).read_bytes()))

    def test_pooled_layers_and_readings(self):
        for corpus, data in self.document["corpora"].items():
            b = data["layers"]["B"]
            self.assertAlmostEqual(b["weighted_violations"], b["violations"], places=1)
            for layer in ("S2", "S3", "D"):
                self.assertEqual(data["layers"][layer]["reviewed"], data["layers"][layer]["violations"])
            reading = data["reading"]
            self.assertEqual(reading["S3_recommended"]["recommended"],
                             corpus == "sberquad_val_eval" and reading["B3_guards"]["verdict"] == "above_0"
                             and reading["S3_recommended"]["coverage"] >= 0.9)
            types = data["model_error_types_S2"]["automatic"]
            self.assertEqual(sum(types.values()), data["layers"]["S2"]["labels"].get("model_error", 0))


class VerdictWordsTest(unittest.TestCase):
    def test_mapping_of_protocol_verdicts(self):
        c, n, i, r = evaluation.CONFIRMED, evaluation.NOT_CONFIRMED, evaluation.INSUFFICIENT, evaluation.REFUTED
        # an interval below 0 is «опровергнуто» (protocol §8; REVIEW.md, finding 10; PLAN_REVIEW_FIXES.md, Задача 18)
        self.assertEqual(r, "опровергнуто")
        self.assertEqual([evaluation.one_sided(v) for v in ("above_0", "below_0", "not_shown", "insufficient_data",
                                                            "no_data")], [c, r, n, i, i])
        self.assertEqual([evaluation.two_sided(v) for v in ("above_0", "below_0", "not_shown", "insufficient_data")],
                         [c, c, n, i])
        self.assertEqual([evaluation.defer_rule(v) for v in ("above_0", "below_0", "not_shown", "insufficient_data")],
                         [c, r, i, i])
        self.assertEqual(evaluation.summary_of([c, c, c, i]), c)
        self.assertEqual(evaluation.summary_of([i, i, i, n]), i)
        self.assertEqual(evaluation.summary_of([i, n, n, c]), n)
        self.assertEqual(evaluation.summary_of([i, i, n, n]), i)


CONCLUSIONS = evaluation.OUTPUT / "conclusions.json"


@unittest.skipUnless(CONCLUSIONS.exists(), "conclusions not written (python scripts/nir2_eval.py conclusions)")
class ConclusionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = json.loads(CONCLUSIONS.read_text(encoding="utf8"))
        cls.reading = json.loads(READING.read_text(encoding="utf8"))["corpora"]
        cls.fa = json.loads(FALSE_ALARMS.read_text(encoding="utf8"))["corpora"]

    def test_registered(self):
        addenda = json.loads(protocol.MANIFEST.read_text(encoding="utf8"))["addenda"]
        entry = [e for e in addenda if e.get("kind") == "conclusions"]
        self.assertEqual(len(entry), 1)
        self.assertEqual(entry[0]["sha256"], digest(CONCLUSIONS.read_bytes()))

    def test_verdicts_follow_the_readings(self):
        q = self.document["questions"]
        main = self.reading["xquad_ru"]["B2"]["main"]["violation_rate"]["verdict"]
        self.assertEqual(q["B2"]["verdict"], evaluation.two_sided(main))
        self.assertEqual(q["B3"]["verdict"]["allow_vs_B"],
                         evaluation.one_sided(self.fa["sberquad_val_eval"]["reading"]["B3_allow_vs_B"]["verdict"]))
        self.assertEqual(q["B3"]["verdict"]["guards"],
                         evaluation.one_sided(self.fa["sberquad_val_eval"]["reading"]["B3_guards"]["verdict"]))
        self.assertEqual(q["B5"]["verdict"],
                         evaluation.defer_rule(self.fa["sberquad_val_eval"]["reading"]["B5_defer_vs_allow"]["verdict"]))
        critical = self.reading["sberquad_val_eval"]["B1"]["family"]["critical"] + \
            self.reading["sberquad_val_eval"]["B1"]["position"]["critical"]
        self.assertEqual(q["B1"]["verdict"], evaluation.CONFIRMED if critical else evaluation.NOT_CONFIRMED)

    def test_hard_tests_of_s2_are_all_reviewed(self):
        for corpus in evaluation.INPUTS:
            s2 = self.document["questions"]["B6"][corpus]["S2"]
            self.assertEqual(s2["reviewed"]["tests"], s2["count"])
            b = self.document["questions"]["B6"][corpus]["B"]
            self.assertLessEqual(b["reviewed"]["tests"], b["count"])


if __name__ == "__main__":
    unittest.main()
