"""NER in the interface of the complex (PLAN_NER.md, Задача 15): the form of «Прогоны» with the task, the tables of
«Результаты», the reference of the demonstration of NER, and one pass as a user would go — the demonstration of NER
(the real Natasha on CPU, demo_ner) from the form through the queue (real separate processes) to its results.
"""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from nir4 import jobs, pipeline, registry, settings
from nir4.web import create_app, runs
from scripts import ner_eval
from tests.test_ner_stages import STUB
from tests.test_nir4_web_flow import BASE, HX, form_data, wait

ROOT = jobs.ROOT
DEMO = settings.load(ROOT / ner_eval.DEMO_SETTINGS)
RAW_DEMO = json.loads((ROOT / ner_eval.DEMO_SETTINGS).read_text(encoding="utf8"))


def fields_of(groups):
    return {item["name"]: item for item in groups["main"] + groups["more"]}


class FormTest(unittest.TestCase):
    def test_the_task_is_a_main_field(self):
        main = [item["name"] for item in runs.layout()["main"]]
        self.assertEqual(main[:3], ["name", "task", "model"])

    def test_an_ner_form_offers_ner_models_and_corpora_and_hides_the_chains(self):
        shown = fields_of(runs.layout(RAW_DEMO))
        self.assertEqual(shown["model"]["fields"][0]["choices"], registry.ner_model_names())
        self.assertEqual(shown["corpus"]["fields"][0]["choices"], list(registry.NER_CORPORA))
        for name in runs.NER_HIDDEN:
            self.assertNotIn(name, shown)
        qa = fields_of(runs.layout())
        self.assertNotIn("natasha", qa["model"]["fields"][0]["choices"])
        self.assertNotIn("demo_ner", qa["corpus"]["fields"][0]["choices"])
        self.assertIn("strategies", qa)

    def test_the_settings_file_comes_back_unchanged(self):
        """The demonstration file through the form: the same normalized settings (settings_sha256)."""
        data = form_data(RAW_DEMO, "report")
        posted = runs.parse(_Form(data))
        self.assertEqual(settings.normalize(posted), DEMO)
        self.assertNotIn("strategies", posted)
        self.assertNotIn("kind", posted)

    def test_a_qa_form_is_as_before(self):
        qa = settings.load(ROOT / "nir4/data/demo_settings.json")
        raw = json.loads((ROOT / "nir4/data/demo_settings.json").read_text(encoding="utf8"))
        posted = runs.parse(_Form(form_data(raw, "report")))
        self.assertEqual(settings.settings_sha256(settings.normalize(posted)), settings.settings_sha256(qa))

    def test_a_change_of_the_task(self):
        qa = {"name": "x", "model": "stub", "corpus": "demo", "device": "cuda", "task": "ner"}
        self.assertEqual(runs.switched(qa), {"name": "x", "model": "natasha", "corpus": "demo_ner", "device": "cpu",
                                             "task": "ner"})
        back = runs.switched({"name": "x", "model": "natasha", "corpus": "demo_ner", "device": "cpu", "task": "qa"})
        self.assertEqual(back, {"name": "x", "device": "cpu", "task": "qa"})

    def test_the_check_of_an_ner_run(self):
        result = runs.check(dict(RAW_DEMO))
        summary = result["summary"]
        self.assertTrue(summary["ner"])
        self.assertEqual(summary["sample"], (3, 3))
        self.assertEqual(summary["skipped"], ("search", "minimize", "packet"))
        self.assertEqual([e["what"] for e in summary["environment"]], ["Корпус", "Модель NER"])
        self.assertTrue(summary["environment"][0]["ok"])
        self.assertEqual(runs.recommended(dict(RAW_DEMO)), RAW_DEMO)


class _Form(dict):
    """A posted form for runs.parse: {path: [values]}."""

    def get(self, key, default=None):
        values = super().get(key)
        return values[0] if values else default

    def getlist(self, key):
        return list(super().get(key) or [])


class PagesTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        pipeline.run_stages(settings.normalize(dict(STUB)), root=self.root)
        queue = jobs.Queue(root=self.root, gpu_probe=lambda: None)
        self.client = TestClient(create_app(queue, run_scheduler=False), base_url=BASE)
        self.addCleanup(self.client.close)

    def test_the_pages(self):
        runs_page = self.client.get("/runs")
        self.assertEqual(runs_page.status_code, 200)
        self.assertIn("NER — корпуса и модели", runs_page.text)
        listing = self.client.get("/results").text
        self.assertIn("NER, single_step", listing)
        page = self.client.get("/results/run", params={"run": "runs/ner_stub"})
        self.assertEqual(page.status_code, 200)
        for title in ("Слои", "Типы сущностей", "Переходы позиций", "Персона в начале предложения", "95 % ДИ"):
            self.assertIn(title, page.text)
        self.assertIn("Демонстрация, а не измерение", page.text)
        self.assertNotIn("Критические цепочки", page.text)
        for url in ("/results/chains", "/results/chain", "/results/record"):
            params = {"run": "runs/ner_stub", "state": "0" * 64}
            self.assertEqual(self.client.get(url, params=params).status_code, 404, url)
        self.assertEqual(self.client.get("/results/download", params={"run": "runs/ner_stub",
                                                                       "file": "chains.csv"}).status_code, 404)
        report = self.client.get("/results/download", params={"run": "runs/ner_stub", "file": "report.md"})
        self.assertIn("— NER", report.text)

    def test_a_small_sample_without_a_delta(self):
        """FOURTH_REVIEW.md, О1: with one window a layer has no PER mention of one of the two groups of the former
        form, reading.json holds delta None, and the page of the run answered HTTP 500."""
        small = settings.normalize({**STUB, "name": "ner_small", "sample": {"limit": 1}})
        pipeline.run_stages(small, root=self.root)
        reading = json.loads((pipeline.Run(small, self.root).stage("read").dir / "reading.json")
                             .read_text(encoding="utf8"))
        self.assertIn(None, [entry["delta"] for entry in reading["former_form"].values()])
        page = self.client.get("/results/run", params={"run": "runs/ner_small"})
        self.assertEqual(page.status_code, 200)
        self.assertIn("Персона в начале предложения", page.text)
        self.assertIn("NER, single_step", self.client.get("/results").text)

    def test_the_form_drawn_again_for_the_task(self):
        data = {"name": ["x"], "task": ["ner"], "model": ["stub"], "corpus": ["demo"], "device": ["cuda"],
                "strategies": ["S1"], "kind": ["chains"], "schema": ["nir4_settings"]}
        response = self.client.post("/runs/task", data=data, headers=HX)
        self.assertEqual(response.status_code, 200)
        self.assertIn("Настройки прошли проверку", response.text)
        self.assertNotIn('name="strategies"', response.text)
        self.assertIn('value="natasha" selected', response.text)


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        self.reference = json.loads((ROOT / ner_eval.DEMO_REFERENCE).read_text(encoding="utf8"))

    def test_the_reference(self):
        self.assertEqual(self.reference["settings"], DEMO)
        self.assertEqual(self.reference["settings_sha256"], settings.settings_sha256(DEMO))
        self.assertEqual(DEMO["model"], "natasha")  # the real model, not the stub (решение пользователя 16.10.2026)
        self.assertEqual({k: v["status"] for k, v in self.reference["stages"].items()},
                         {"generate": "complete", "test": "complete", "search": "skipped", "minimize": "skipped",
                          "packet": "skipped", "read": "complete", "report": "complete"})

    def test_comparison_with_the_reference(self):
        observed = copy.deepcopy(self.reference["stages"])
        self.assertEqual(ner_eval.compare_demo_reference(observed, self.reference), [])
        name = next(iter(observed["read"]["outputs"]))
        observed["read"]["outputs"][name] = "0" * 64
        observed["test"]["code"] = {}
        del observed["report"]
        self.assertEqual(ner_eval.compare_demo_reference(observed, self.reference),
                         [f"read: отличаются {name}", "report: состояние None вместо complete"])
        self.assertEqual(ner_eval.demo_code_changed(observed, self.reference), ["test"])

    def test_the_demonstration_gives_its_outputs(self):
        """The demonstration of NER by the command line (Natasha on CPU, a temporary root) gives the reference."""
        with tempfile.TemporaryDirectory(prefix="ner-reference-test-") as temp:
            code, output, records = ner_eval.demo_run(sys.executable, temp, Path(temp) / "demo.log")
            self.assertEqual(code, 0, output[-ner_eval.DEMO_TAIL:])
        self.assertEqual(ner_eval.compare_demo_reference(records, self.reference), [])


class FlowTest(unittest.TestCase):
    """The demonstration of NER from the form of «Прогоны» through the queue to the page of its results."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.queue = jobs.Queue(root=self.root, gpu_probe=lambda: None)
        self.client = TestClient(create_app(self.queue, run_scheduler=False), base_url=BASE)

    def tearDown(self):
        for job in self.queue.jobs():
            if job["state"] in ("running", "stopping") and job["pid"]:
                jobs.kill_tree(job["pid"], job["pid_created"])
        self.client.close()
        self.temp.cleanup()

    def test_from_the_form_to_the_results(self):
        submitted = self.client.post("/runs/submit", data=form_data(RAW_DEMO, "report"), headers=HX)
        self.assertIn("поставлена в очередь", submitted.text)
        [job] = self.queue.jobs()
        self.assertEqual(job["settings"], DEMO)
        self.assertEqual(job["needs_gpu"], 0)
        done = wait(self.queue, job["id"])
        self.assertEqual(done["state"], "complete", done["error"])
        jobs_page = self.client.get("/runs/jobs").text
        self.assertIn("завершена", jobs_page)
        self.assertIn("окон 3", jobs_page)
        page = self.client.get("/results/run", params={"run": "runs/demo_ner"})
        self.assertEqual(page.status_code, 200)
        self.assertIn("Переходы позиций", page.text)
        self.assertIn("Демонстрация, а не измерение", page.text)
        reference = json.loads((ROOT / ner_eval.DEMO_REFERENCE).read_text(encoding="utf8"))
        records = ner_eval.demo_stage_records(self.root / DEMO["output"])
        self.assertEqual(ner_eval.compare_demo_reference(records, reference), [])


if __name__ == "__main__":
    unittest.main()
