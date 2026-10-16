"""Stages generate and test of the pipeline (PLAN_NIR4.md, Задача 3; nir4/pipeline.py, research/NIR4.md §4.3).

On the demonstration corpus with the stub, without the GPU: the stage manifests hold the hashes of inputs, code and
outputs; the generator is called as in NIR-2; the metrics equal the summary of NIR-2 on the same run; a complete stage
is not repeated; the records are byte-identical in another directory; a stopped generator and a stopped model run
continue from their checkpoints to the same records; changed settings, code or inputs are refused.
"""
import copy
from contextlib import chdir
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from nir2 import metrics, suite
from nir4 import pipeline, registry, settings
from scripts import nir2_eval
from scripts.audit_sberquad import canonical, digest

HAS_NATASHA = importlib.util.find_spec("natasha") is not None
DEMO = settings.load(registry.ROOT / "nir4/data/demo_settings.json")


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.manifests = pipeline.run_stages(DEMO, "test", root=cls.root / "a")
        cls.run_dir = cls.root / "a" / DEMO["output"]

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def stage(self, name):
        return json.loads((self.run_dir / name / "stage.json").read_text(encoding="utf8"))

    def test_stage_manifests(self):
        for name in ("generate", "test"):
            manifest = self.stage(name)
            self.assertEqual((manifest["schema"], manifest["stage"], manifest["status"]), ("nir4_stage", name, "complete"))
            self.assertEqual(manifest["settings_sha256"], settings.settings_sha256(DEMO))
            self.assertEqual(manifest["progress"]["done"], manifest["progress"]["total"])
            for path, value in manifest["outputs"].items():
                self.assertEqual(digest((self.root / "a" / path).read_bytes()), value, path)
            self.assertIn("nir4/pipeline.py", manifest["code"])
        generate, test = self.stage("generate"), self.stage("test")
        self.assertEqual(generate["inputs"], {"nir4/data/demo.jsonl": registry.expected_sha256("demo")})
        self.assertIn("nir1/families.py", generate["code"])
        self.assertIn("nir2/metrics.py", test["code"])
        self.assertTrue(set(generate["outputs"]) <= set(test["inputs"]))
        self.assertEqual(test["device"], {"device": "cpu", "model": "stub"})
        stored = json.loads((self.run_dir / "settings.json").read_text(encoding="utf8"))
        self.assertEqual(stored, DEMO)

    def test_generator_as_in_nir2(self):
        directory = self.run_dir / "generate"
        self.assertEqual((directory / "input.jsonl").read_bytes(), registry.corpus_path("demo").read_bytes())
        manifest = json.loads((directory / "run.manifest.json").read_text(encoding="utf8"))
        self.assertEqual(suite.configuration(manifest), suite.CONFIG)
        self.assertEqual(manifest["input_sha256"], registry.expected_sha256("demo"))
        command = pipeline.generator_command(DEMO["generator"], "in.jsonl", "out.jsonl", False)
        nir2_options = [a for a in nir2_eval.GENERATOR if a not in ("--parse-cache", ".cache/parses")]
        self.assertEqual(Path(command[0]).relative_to(registry.ROOT).as_posix(), "scripts/generate_qa.py")
        self.assertEqual(command[4:-2], nir2_options)
        checked = json.loads((directory / "checker.json").read_text(encoding="utf8"))
        built = json.loads((self.run_dir / "test/suite.json").read_text(encoding="utf8"))
        self.assertEqual(checked["records"], built["joined_export_log"])
        self.assertEqual(self.stage("generate")["counts"]["questions"], 11)

    def test_the_export_checkers(self):
        """PLAN_SECOND_REVIEW.md, Задача 10: the ALLOW export of generate goes through scripts/check_qa_export.py and
        scripts/check_word_integrity.py; a forgery that the first passes (W2: the letters outside the answer
        upper-cased, the changes listed) stops the stage."""
        from tests.test_check_word_integrity import Forgeries
        directory = self.run_dir / "generate"
        self.assertIn("scripts/check_word_integrity.py", self.stage("generate")["code"])
        text = (directory / "run.allowed.jsonl").read_text(encoding="utf8")
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
        with tempfile.TemporaryDirectory() as temp:
            shutil.copy(directory / "run.allowed.jsonl", temp)
            self.assertEqual(pipeline.check_export(Path(temp)), json.loads(
                (directory / "checker.json").read_text(encoding="utf8")))
            forged, _ = Forgeries(records[0]).upper_case()
            Path(temp, "run.allowed.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in [forged, *records[1:]]), encoding="utf8")
            with self.assertRaisesRegex(pipeline.PipelineError, "(?s)check_word_integrity.py.*W2"):
                pipeline.check_export(Path(temp))

    def test_options_after_the_freeze(self):
        options = {**DEMO["generator"], "locality": "boundary", "casing": "lexicon"}
        command = pipeline.generator_command(options, "in.jsonl", "out.jsonl", True, max_records=2)
        self.assertEqual(Path(command[0]).name, "generate_ext.py")
        for part in (["--casing", "lexicon"], ["--locality", "boundary", "--attachment-guards", "none"],
                     ["--resume", "--max-records", "2"]):
            self.assertIn(" ".join(part), " ".join(command))
        self.assertNotIn("--parser-check", command)

    def test_suite_and_predictions(self):
        tests = [json.loads(l) for l in (self.run_dir / "test/suite.jsonl").read_text(encoding="utf8").splitlines()]
        for test in tests:
            starts = [a["start"] for a in test["mapped_answers"]]
            self.assertEqual(test["test_id"], digest(canonical(["demo", test["source_sha256"], test["new_context"], starts])))
            self.assertEqual(test["generator"]["log"], DEMO["output"] + "/generate/run.jsonl")
        records = pipeline.records_of(self.run_dir / "test/run/predictions.jsonl")
        self.assertEqual([r["test_id"] for r in records], [t["test_id"] for t in tests])
        counts = self.stage("test")["counts"]
        self.assertEqual(counts["violations"]["B"], sum(r["violation"] for r in records))
        self.assertTrue(0 < counts["violations"]["B"] < counts["tests"])  # the stub breaks a part of the tests

    def test_metrics_equal_the_summary_of_nir2(self):
        document = json.loads((self.run_dir / "test/metrics.json").read_text(encoding="utf8"))
        with mock.patch.object(metrics, "admitted", lambda records, model, corpus: (records, 0)), chdir(self.root / "a"):
            summary = metrics.summarize([self.run_dir / "test/run"])  # run.json holds the input path from the root
        self.assertEqual(json.loads((self.run_dir / "test/suite.json").read_text(encoding="utf8"))["suite"], "S2")
        layers = summary["corpora"]["demo"]["suites"]["S2"]["layers"]
        self.assertEqual(set(document["layers"]), set(layers))
        for layer, data in layers.items():
            self.assertEqual(document["layers"][layer], json.loads(json.dumps(data["models"]["stub"])), layer)
        differences = summary["corpora"]["demo"]["suites"]["S2"]["layer_differences"]["stub"]
        self.assertEqual(document["layer_differences"], json.loads(json.dumps(differences)))
        self.assertEqual(document["sources"]["questions"], 11)
        self.assertEqual(document["bootstrap"]["resamples"], 10000)

    def test_complete_stages_are_not_repeated(self):
        before = {name: self.stage(name) for name in ("generate", "test")}
        again = pipeline.run_stages(DEMO, "test", root=self.root / "a")
        self.assertEqual({name: again[name] for name in before}, before)

    def test_records_are_reproducible_in_another_directory(self):
        other = pipeline.run_stages(DEMO, "test", root=self.root / "b")
        for name in ("generate", "test"):
            self.assertEqual(other[name]["outputs"], self.manifests[name]["outputs"])
        self.assertNotIn("generate/run.summary.json", "".join(other["generate"]["outputs"]))
        self.assertTrue(any(p.endswith("test/metrics.json") for p in other["test"]["outputs"]))
        manifest = json.loads((self.root / "b" / DEMO["output"] / "test/run/run.json").read_text(encoding="utf8"))
        self.assertEqual(manifest["input_path"], DEMO["output"] + "/test/suite.jsonl")  # no path of the machine

    def test_stopped_stages_continue_from_their_checkpoints(self):
        root = self.root / "c"
        run = pipeline.Run(DEMO, root).open()
        with self.assertRaisesRegex(pipeline.PipelineError, "генератор остановился"):
            pipeline.generate(run, max_records=4)
        self.assertEqual(run.stage("generate").manifest["status"], "partial")
        manifest = pipeline.generate(run)
        self.assertEqual(manifest["outputs"], self.manifests["generate"]["outputs"])

        calls = {"n": 0}

        class Flaky(registry.StubReader):
            def predict(self, pairs):
                calls["n"] += 1
                if calls["n"] == 3:
                    raise RuntimeError("остановка процесса")
                return super().predict(pairs)

        with mock.patch.object(pipeline, "CHUNK", 4), \
                mock.patch.object(registry, "make_reader", lambda *a: Flaky(registry.rows_of("demo"))):
            with self.assertRaisesRegex(RuntimeError, "остановка процесса"):
                pipeline.test(run)
            partial = run.stage("test").manifest
            self.assertEqual(partial["status"], "partial")
            self.assertEqual(partial["checkpoint"]["part"], "sources")
            self.assertGreater(partial["progress"]["done"], 0)
            manifest = pipeline.test(run)
        self.assertEqual(manifest["outputs"], self.manifests["test"]["outputs"])
        invocations = json.loads((run.stage("test").dir / "sources/run.json").read_text(encoding="utf8"))["invocations"]
        self.assertEqual([i["model_calls"] for i in invocations], [8, 3])  # 11 sources: 8 cached before the stop

    def test_the_refusal_names_a_field_that_differs_in_the_type_of_a_number(self):
        """FOURTH_REVIEW.md, О3: 1 and 1.0 compare equal but hash differently; the list of differing fields was empty."""
        root = self.root / "n"
        pipeline.Run({**DEMO, "sample": {**DEMO["sample"], "fraction": 1}}, root).open()
        with self.assertRaisesRegex(pipeline.PipelineError, r"другими настройками \(различаются: sample\)"):
            pipeline.Run({**DEMO, "sample": {**DEMO["sample"], "fraction": 1.0}}, root).open()

    def test_changes_are_refused(self):
        copied = self.root / "d" / DEMO["output"]
        shutil.copytree(self.run_dir, copied)
        with self.assertRaisesRegex(pipeline.PipelineError, "другими настройками .*budgets"):
            pipeline.Run({**DEMO, "budgets": [8, 16]}, self.root / "d").open()
        path = copied / "generate/stage.json"
        manifest = json.loads(path.read_text(encoding="utf8"))
        tampered = copy.deepcopy(manifest)
        tampered["code"]["nir1/families.py"] = "0" * 64
        path.write_text(json.dumps(tampered), encoding="utf-8")
        with self.assertRaisesRegex(pipeline.PipelineError, r"изменились code \(nir1/families.py\)"):
            pipeline.run_stages(DEMO, "generate", root=self.root / "d")
        tampered = copy.deepcopy(manifest)
        tampered["inputs"]["nir4/data/demo.jsonl"] = "0" * 64
        path.write_text(json.dumps(tampered), encoding="utf-8")
        with self.assertRaisesRegex(pipeline.PipelineError, r"изменились inputs \(nir4/data/demo.jsonl\)"):
            pipeline.run_stages(DEMO, "generate", root=self.root / "d")

    def test_order_space_and_foreign_directories(self):
        run = pipeline.Run({**DEMO, "name": "other", "output": "outputs/nir4/runs/other"}, self.root / "e").open()
        with self.assertRaisesRegex(pipeline.PipelineError, "требует завершённого этапа generate"):
            pipeline.test(run)
        greedy = pipeline.Run({**DEMO, "name": "greedy", "output": "outputs/nir4/runs/greedy",
                               "min_free_disk_gb": 10 ** 9}, self.root / "e").open()
        with self.assertRaisesRegex(pipeline.PipelineError, "свободно"):
            pipeline.generate(greedy)
        foreign = self.root / "f" / DEMO["output"]
        foreign.mkdir(parents=True)
        (foreign / "notes.txt").write_text("x", encoding="utf-8")
        with self.assertRaisesRegex(pipeline.PipelineError, "не пуст и не является прогоном"):
            pipeline.Run(DEMO, self.root / "f").open()
        with self.assertRaisesRegex(pipeline.PipelineError, "ещё не реализован"):
            pipeline.run_stages(DEMO, "web", root=self.root / "a")


class WriteTest(unittest.TestCase):
    def test_rename_is_retried(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "stage.json"
            calls = {"n": 0}
            original = Path.replace

            def busy_twice(self, target):
                calls["n"] += 1
                if calls["n"] < 3:
                    raise PermissionError("файл занят")
                return original(self, target)

            with mock.patch.object(Path, "replace", busy_twice):
                pipeline.write_atomic(path, "{}\n")
            self.assertEqual((path.read_text(encoding="utf8"), calls["n"]), ("{}\n", 3))

            def always_busy(self, target):
                raise PermissionError("файл занят")

            with mock.patch.object(Path, "replace", always_busy), mock.patch.object(pipeline.time, "sleep"):
                with self.assertRaises(PermissionError):
                    pipeline.write_atomic(path, "[]\n", attempts=3)

    def test_progress_is_written_at_most_every_second(self):
        with tempfile.TemporaryDirectory() as temp:
            run = pipeline.Run(DEMO, temp).open()
            stage = run.stage("generate")
            stage.begin({}, {}, total=10)
            stage.progress(1, 10)
            stored = lambda: json.loads(stage.path.read_text(encoding="utf8"))["progress"]  # noqa: E731
            self.assertEqual(stored(), {"done": 0, "total": 10})  # written by begin a moment ago
            stage.progress(10, 10)
            self.assertEqual(stored(), {"done": 10, "total": 10})  # the end is always written
            with mock.patch.object(pipeline, "PROGRESS_SECONDS", 0.0):
                stage.progress(4, 10)
            self.assertEqual(stored(), {"done": 4, "total": 10})


class SampleTest(unittest.TestCase):
    def test_sample_by_context_hash_and_limit(self):
        rows = registry.rows_of("demo")
        everything = pipeline.sample_lines("demo", DEMO["sample"])
        self.assertEqual(b"".join(everything), registry.corpus_path("demo").read_bytes())
        half = {"fraction": 0.5, "seed": "nir4-sample", "limit": None}
        chosen = [json.loads(line) for line in pipeline.sample_lines("demo", half)]
        expected = [r for r in rows if int(digest("nir4-sample\n" + r["context"])[:16], 16) / 2 ** 64 < 0.5]
        self.assertEqual(chosen, expected)
        self.assertTrue(0 < len(chosen) < len(rows))
        contexts = {r["context"] for r in chosen}
        self.assertEqual([r for r in rows if r["context"] in contexts], chosen)  # questions of a context go together
        limited = pipeline.sample_lines("demo", {**DEMO["sample"], "limit": 3})
        self.assertEqual(limited, everything[:3])
        with self.assertRaisesRegex(pipeline.PipelineError, "нет ни одного вопроса"):
            pipeline.sample_lines("demo", {"fraction": 1e-9, "seed": "nir4-sample", "limit": None})


class ExclusionTest(unittest.TestCase):
    def record(self, context, family, violation):
        return {"context_cluster": context, "layers": ["ALLOW", "B"], "family": family, "position": "sentence_start",
                "source_correct": True, "violation": violation, "consistent": not violation,
                "divergence": "empty" if violation else None, "test_em": float(not violation),
                "test_f1": float(not violation), "source_em": 1.0, "source_f1": 1.0,
                "degradation": -1.0 if violation else 0.0}

    def test_excluded_contexts_are_dropped(self):
        excluded = sorted(registry.excluded_contexts("mbert_tydiqa", "sberquad_val_eval"))[0]
        records = [self.record(excluded, "time_group_move", True)] + \
            [self.record(digest(str(i)), "time_group_move", i % 4 == 0) for i in range(30)]
        s = {**DEMO, "model": "mbert_tydiqa", "corpus": "sberquad_val_eval", "bootstrap": {"resamples": 200, "seed": 1}}
        document = pipeline.test_metrics(s, records, [])
        self.assertEqual((document["excluded_contexts"], document["records_dropped_by_exclusion"]), (1, 1))
        self.assertEqual(document["layers"]["ALLOW"]["tests"], 30)
        self.assertEqual(document["layers"]["ALLOW"]["violations"], 8)
        self.assertNotIn("DEFER", document["layers"])
        self.assertIsNone(document["sources"])


if __name__ == "__main__":
    unittest.main()
