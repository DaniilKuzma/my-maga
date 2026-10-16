"""The stages of NER in the complex (PLAN_NER.md, Задача 14; nir4/ner_stages.py): the stub on the demonstration corpus
(CPU), the continuation after a stop, the code lists of the stages."""
import json
import tempfile
import unittest
from unittest import mock

from nir4 import ner_stages, pipeline, settings
from tests import test_nir4_stage_code as stage_code

STUB = {"schema": "nir4_settings", "name": "ner_stub", "task": "ner", "model": "stub_ner", "corpus": "demo_ner",
        "device": "cpu", "bootstrap": {"resamples": 200, "seed": 20260924}}


def outputs(run):
    """{relative path: SHA-256} of the outputs of every complete stage of a run."""
    found = {}
    for name in pipeline.IMPLEMENTED:
        manifest = run.stage(name).manifest
        found.update({path.split("/", 3)[-1]: value for path, value in manifest["outputs"].items()})
    return found


class StagesTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = directory.name

    def test_every_stage_up_to_report(self):
        normalized = settings.normalize(dict(STUB))
        done = pipeline.run_stages(normalized, root=self.root)
        self.assertEqual({k: v["status"] for k, v in done.items()},
                         {"generate": "complete", "test": "complete", "search": "skipped", "minimize": "skipped",
                          "packet": "skipped", "read": "complete", "report": "complete"})
        self.assertEqual(done["search"]["reason"], ner_stages.SKIP_REASON)
        self.assertEqual(done["generate"]["counts"]["checker_failures"], 0)
        run = pipeline.Run(normalized, self.root)
        report = json.loads((run.dir / "report.json").read_text(encoding="utf8"))
        self.assertEqual(report["task"], "ner")
        self.assertIsNone(report["verdicts"])
        self.assertEqual(report["notes"], [ner_stages.DEMO_NOTE, ner_stages.STUB_NOTE])
        text = (run.dir / "report.md").read_text(encoding="utf8")
        self.assertIn("демонстрация, а не измерение", text)
        self.assertEqual(ner_stages.render_file(run), text)
        records = (run.stage("test").dir / "records.jsonl").read_text(encoding="utf8")
        self.assertNotIn("context", records)  # ids, types, positions and events only
        metrics = json.loads((run.stage("test").dir / "metrics.json").read_text(encoding="utf8"))
        self.assertEqual(set(metrics["rates"]["soft"]), {"ALLOW", "DEFER", "ALLOW+DEFER", "B"})
        self.assertEqual(done["test"]["counts"]["tests"], done["generate"]["counts"]["tests"])
        from scripts import nir4 as cli
        self.assertEqual(cli.verify(run), [])
        # a second invocation does nothing new: the outputs are those before it (FOURTH_REVIEW.md, Т1)
        before = outputs(run)
        again = pipeline.run_stages(normalized, root=self.root)
        self.assertEqual(outputs(run), before)
        self.assertEqual(again["test"]["counts"], done["test"]["counts"])

    def test_the_continuation_gives_the_same_outputs(self):
        whole = settings.normalize(dict(STUB))
        pipeline.run_stages(whole, root=self.root)
        expected = outputs(pipeline.Run(whole, self.root))
        with tempfile.TemporaryDirectory() as other:
            stopped = settings.normalize(dict(STUB))
            run = pipeline.Run(stopped, other)
            with run.locked():
                run.open()
                with self.assertRaises(pipeline.PipelineError):
                    ner_stages.generate(run, max_windows=1)
                self.assertEqual(run.stage("generate").manifest["status"], "partial")
                self.assertEqual(run.stage("generate").manifest["progress"]["done"], 1)
            pipeline.run_stages(stopped, root=other)
            self.assertEqual(outputs(pipeline.Run(stopped, other)), expected)

    def test_a_qa_run_keeps_its_stages(self):
        qa = settings.load(pipeline.ROOT / "nir4/data/demo_settings.json")
        self.assertIs(pipeline.stages_of(qa), pipeline.STAGES)
        self.assertIs(pipeline.stages_of(settings.normalize(dict(STUB))), ner_stages.STAGES)


class StageCodeTest(unittest.TestCase):
    """Every module of the project whose definitions an NER stage uses (found statically, as tests/test_nir4_stage_code
    does, with the package nir_ner) lies in the code list of the stage."""

    def test_every_used_module_is_in_the_code_of_its_stage(self):
        units = {"generate": ner_stages.GENERATE_CODE, "test": ner_stages.TEST_CODE, "read": ner_stages.READ_CODE,
                 "report": ner_stages.REPORT_CODE}
        with mock.patch.object(stage_code, "PACKAGES", (*stage_code.PACKAGES, "nir_ner")):
            for name, patterns in units.items():
                with self.subTest(stage=name):
                    found = stage_code.used([("nir4/ner_stages.py", name)])
                    self.assertIn("nir4/ner_stages.py", found)
                    self.assertEqual(sorted(found - stage_code.listed(patterns)), [])
            self.assertIn("nir_ner/suites.py", stage_code.used([("nir4/ner_stages.py", "generate")]))
            self.assertIn("nir_ner/oracle.py", stage_code.used([("nir4/ner_stages.py", "test")]))


if __name__ == "__main__":
    unittest.main()
