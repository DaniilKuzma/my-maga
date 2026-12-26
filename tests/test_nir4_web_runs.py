"""The page «Прогоны» (PLAN_NIR4.md, Задача 16; nir4/web/runs.py; research/NIR4.md §20).

HTMX is the recorded file (version, size, SHA-256, license) and is loaded from the project only; the form is built
from the schema of the settings with every field and its default, and a settings object comes back from the form
unchanged (the same settings_sha256); the check shows the messages of the schema; an uploaded settings file fills the
form; a job is queued, stopped and continued from the pages; the progress and the estimate of the remaining time come
from the manifests and checkpoints of the stages; the log of a job is shown and refreshed while the job is active;
the actions need a request of the pages and the local host; a job queued through the form runs as a separate process
and its records equal those of the command line with the same settings. No GPU and no network.
"""
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from starlette.datastructures import FormData

from nir4 import jobs, pipeline, registry, settings
from nir4.web import create_app, runs
from nir4.web.views import duration

ROOT = jobs.ROOT
STATIC = ROOT / "nir4/web/static"
DEMO = json.loads((ROOT / "nir4/data/demo_settings.json").read_text(encoding="utf-8"))
HTMX_SHA256 = "e209dda5c8235479f3166defc7750e1dbcd5a5c1808b7792fc2e6733768fb447"  # htmx.org@2.0.4 dist/htmx.min.js
HTMX_SIZE = 50917
HX = {"HX-Request": "true"}
BASE = "http://127.0.0.1"
EXTERNAL = re.compile(r"(https?:)?//[a-z0-9.-]+\.[a-z]{2,}", re.I)
RICH = {"schema": "nir4_settings", "name": "rich-1", "model": "stub", "corpus": "sberquad_val_dev", "device": "cpu",
        "kind": "chains", "chain_mode": "R2", "profile": "P-wide", "strategies": ["S4", "S0", "S2"],
        "budgets": [4, 8, 16], "depth": 3, "depth_cap": 500, "seed": 7, "strategy_params": {"S1": {"tries": 8}},
        "k_int": 5, "generator": {"guards": ["coordination", "predicate_attachment"], "candidates": "first",
                                  "families": ["source_group_move", "time_group_move"]},
        "reader": "nir2", "sample": {"fraction": 0.25, "seed": "x", "limit": 40},
        "prediction_cache": "outputs/nir4/cache/x", "review": {"cap_per_group": 10}, "bootstrap": {"resamples": 100},
        "min_free_disk_gb": 12.5, "output": "outputs/nir4/runs/rich"}


def form_pairs(raw=None, until=None):
    """The (name, value) pairs a browser posts for the form filled with a settings object."""
    pairs = []
    groups = runs.layout(raw)
    for item in groups["main"] + groups["more"]:
        for field in item["fields"]:
            if field["widget"] == "checkboxes":
                pairs += [(field["path"], value) for value in field["value"]]
            else:
                pairs.append((field["path"], field["value"]))
    if until:
        pairs.append(("until", until))
    return pairs


def form_data(raw=None, until=None):
    data = {}
    for key, value in form_pairs(raw, until):
        data.setdefault(key, []).append(value)
    return data


class FakeProcess:
    pid = 4_100_000

    def poll(self):
        return None


class VendorTest(unittest.TestCase):
    def test_htmx_is_the_recorded_file(self):
        record = json.loads((STATIC / "htmx.json").read_text(encoding="utf-8"))
        data = (STATIC / "htmx.min.js").read_bytes()
        self.assertEqual((record["package"], record["version"], record["package_file"]),
                         ("htmx.org", "2.0.4", "dist/htmx.min.js"))
        self.assertEqual((len(data), hashlib.sha256(data).hexdigest()), (HTMX_SIZE, HTMX_SHA256))
        self.assertEqual((record["size"], record["sha256"]), (HTMX_SIZE, HTMX_SHA256))
        self.assertIn(b'version:"2.0.4"', data)
        self.assertEqual(len(record["mirrors"]), 2)
        self.assertTrue(any("unpkg.com" in m for m in record["mirrors"]))
        self.assertTrue(any("jsdelivr.net" in m for m in record["mirrors"]))
        self.assertTrue(record["mirrors_identical"])
        license_bytes = (STATIC / record["license_file"]).read_bytes()
        self.assertEqual(hashlib.sha256(license_bytes).hexdigest(), record["license_sha256"])
        self.assertEqual(record["license"], "0BSD")
        self.assertIn(b"Zero-Clause BSD", license_bytes)
        self.assertNotIn(b"\r", data)
        self.assertFalse(EXTERNAL.findall(data.decode("utf-8")))

    def test_the_pages_load_htmx_from_the_project(self):
        with tempfile.TemporaryDirectory() as temp:
            queue = jobs.Queue(root=temp, gpu_probe=lambda: None, disk_probe=lambda p: 50.0, launcher=None)
            with TestClient(create_app(queue, run_scheduler=False), base_url=BASE) as client:
                for path in ("/", "/runs"):
                    page = client.get(path).text
                    self.assertIn('<script src="/static/htmx.min.js"></script>', page)
                    config = json.loads(re.search(r'name="htmx-config" content=\'([^\']+)\'', page).group(1))
                    self.assertEqual((config["allowEval"], config["selfRequestsOnly"], config["disableInheritance"],
                                      config["historyCacheSize"]), (False, True, True, 0))
                    self.assertNotIn("<script>", page)  # no inline script: only the file of the project
                served = client.get("/static/htmx.min.js")
                self.assertEqual(hashlib.sha256(served.content).hexdigest(), HTMX_SHA256)


class FormTest(unittest.TestCase):
    def test_every_field_of_the_schema_has_a_widget(self):
        top = [name for name, _ in runs.specs()]
        self.assertEqual(top, list(settings.FIELDS))
        paths = {spec["path"] for spec in runs.flat_specs()}

        def leaves(prefix, value):
            if isinstance(value, dict):
                return {leaf for k, v in value.items() for leaf in leaves(f"{prefix}.{k}", v)}
            return {prefix}
        expected = {"schema"} | {leaf for name, value in settings.DEFAULTS.items() for leaf in leaves(name, value)}
        expected |= {name for name in settings.FIELDS if name not in settings.DEFAULTS and name not in ("custom_model", "validity")}
        expected |= {"custom_model.hf_id", "custom_model.revision", "custom_model.abstains"}  # second review, Задача 17
        expected |= {"validity.violations", "validity.others"}  # PLAN_VALIDITY.md, Задача 8
        expected |= {"custom_model.kind", "custom_model.quantization"}  # PLAN_NIR4_FINISH.md, Задача 2
        self.assertEqual(paths, expected)
        widgets = {spec["path"]: spec["widget"] for spec in runs.flat_specs()}
        self.assertEqual((widgets["model"], widgets["strategies"], widgets["budgets"], widgets["depth"],
                          widgets["sample.limit"], widgets["generator.guards"], widgets["generator.casing"],
                          widgets["output"], widgets["min_free_disk_gb"], widgets["schema"]),
                         ("select", "checkboxes", "intlist", "int", "int_or_null", "checkboxes", "select", "path",
                          "number", "hidden"))

    def test_defaults_are_filled_in(self):
        values = {f["path"]: f["value"] for g in runs.layout().values() for item in g for f in item["fields"]}
        self.assertEqual((values["budgets"], values["depth"], values["profile"], values["chain_mode"],
                          values["strategies"], values["sample.fraction"], values["sample.limit"], values["device"],
                          values["generator.guards"], values["output"], values["prediction_cache"],
                          values["schema"]),
                         ("16", "4", "P-strict", "R1", ["S1"], "1.0", "", "cuda", [], "", "", "nir4_settings"))
        self.assertEqual(values["generator.families"], list(settings.FAMILIES))
        self.assertEqual((values["name"], values["model"], values["corpus"]), ("", "", ""))

    def test_settings_come_back_from_the_form_unchanged(self):
        for raw in (DEMO, RICH, {**DEMO, "sample": {"fraction": 1}}):
            back = runs.parse(FormData(form_pairs(raw)))
            self.assertEqual(settings.normalize(back), settings.normalize(raw))
            self.assertEqual(settings.settings_sha256(settings.normalize(back)),
                             settings.settings_sha256(settings.normalize(raw)))
        self.assertIsInstance(runs.parse(FormData(form_pairs({**DEMO, "sample": {"fraction": 1}})))["sample"]
                              ["fraction"], int)  # the form keeps what was written; the schema makes it 1.0 (О3)

    def test_wrong_values_reach_the_messages_of_the_schema(self):
        pairs = [(k, v) for k, v in form_pairs(DEMO) if k not in ("name", "depth", "budgets", "sample.fraction")]
        pairs += [("name", "  "), ("depth", "abc"), ("budgets", "16, 8"), ("sample.fraction", "2,5")]
        value = runs.parse(FormData(pairs))
        self.assertNotIn("name", value)
        self.assertEqual((value["depth"], value["budgets"], value["sample"]["fraction"]), ("abc", [16, 8], 2.5))
        with self.assertRaises(settings.SettingsError) as error:
            settings.normalize(value)
        text = "\n".join(error.exception.problems)
        for part in ("нет обязательного поля `name`", "поле `depth`", "поле `budgets`", "поле `sample.fraction`"):
            self.assertIn(part, text)

    def test_duration(self):
        self.assertEqual([duration(s) for s in (None, 0, 40, 200, 3599, 3700)],
                         [None, "0 с", "40 с", "3 мин", "1 ч 00 мин", "1 ч 02 мин"])


class PageTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.killed = []
        self.queue = jobs.Queue(root=self.root, gpu_probe=lambda: None, disk_probe=lambda path: 50.0,
                                launcher=lambda *a: FakeProcess(), killer=lambda pid, created: self.killed.append(pid))
        self.client = TestClient(create_app(self.queue, run_scheduler=False), base_url=BASE)

    def tearDown(self):
        self.client.close()
        self.temp.cleanup()

    def post(self, path, data=None, files=None, headers=HX):
        return self.client.post(path, data=data, files=files, headers=headers)

    def test_runs_page(self):
        page = self.client.get("/runs")
        self.assertEqual(page.status_code, 200)
        text = page.text
        for spec in runs.flat_specs():
            self.assertIn(f'name="{spec["path"]}"', text, spec["path"])
        self.assertIn('<option value="P-strict" selected>', text)
        self.assertIn('name="strategies" value="S1" checked', text)
        self.assertIn('name="budgets" id="f-budgets" value="16"', text)
        self.assertIn('<a href="/runs" class="current">Прогоны</a>', text)
        demo_sha = registry.CORPORA["demo"]["sha256"]
        self.assertIn(demo_sha[:16], text)
        self.assertIn("совпадает", text)
        for model in registry.model_names():
            self.assertIn(f"<code>{model}</code>", text)
        self.assertIn("Задач пока нет", text)
        self.assertFalse(EXTERNAL.findall(text))

    def test_numbers_that_are_not_numbers(self):
        """PLAN_REVIEW_FIXES.md, Задача 11 (REVIEW.md, finding 12): a field that is not a number of ASCII digits (at most
        18) stays text and the schema answers with its message; no error 500, no Infinity in a settings file."""
        cases = [("depth", "9" * 5000), ("depth", "²"), ("depth", "٣"), ("bootstrap.resamples", "9" * 5000),
                 ("budgets", "16, " + "9" * 5000), ("sample.limit", "1e400"), ("min_free_disk_gb", "inf"),
                 ("min_free_disk_gb", "nan"), ("min_free_disk_gb", "1e400"), ("min_free_disk_gb", "9" * 5000),
                 ("sample.fraction", "inf"), ("sample.fraction", "nan")]
        for field, text in cases:
            data = form_data(DEMO)
            data[field] = [text]
            for path in ("/runs/check", "/runs/submit"):
                response = self.post(path, data)
                self.assertEqual(response.status_code, 200, (path, field, text[:12]))
                self.assertIn("Настройки не прошли проверку", response.text, (path, field, text[:12]))
                self.assertIn(f"`{field}", response.text, (path, field, text[:12]))
        self.assertEqual(self.queue.jobs(), [])
        decimal = form_data(DEMO)
        decimal["min_free_disk_gb"] = ["12,5"]
        self.assertIn("Настройки прошли проверку", self.post("/runs/check", decimal).text)

    def test_a_number_typed_without_a_fraction_keeps_the_hash(self):
        """FOURTH_REVIEW.md, О3: settings_sha256 hashes the canonical JSON, where 1 != 1.0; «1» typed into a float field
        (sample.fraction, default 1.0) or «20.0» into an int field (min_free_disk_gb, default 20) gave another hash than
        the settings file with the same values, and Run.open refused the directory with an empty list of differences."""
        expected = settings.settings_sha256(settings.normalize(DEMO))
        data = form_data(DEMO)
        data["sample.fraction"], data["min_free_disk_gb"] = ["1"], ["20.0"]
        normalized = settings.normalize(runs.parse(FormData([(k, v) for k, vs in data.items() for v in vs])))
        self.assertIsInstance(normalized["sample"]["fraction"], float)  # the schema brings the type in line
        self.assertIsInstance(normalized["min_free_disk_gb"], int)
        self.assertEqual(settings.settings_sha256(normalized), expected)
        text = self.post("/runs/check", data).text
        self.assertIn("Настройки прошли проверку", text)
        self.assertIn(expected[:16], text)
        data["sample.fraction"], data["min_free_disk_gb"] = ["0,5"], ["12,5"]  # real fractions stay floats
        normalized = settings.normalize(runs.parse(FormData([(k, v) for k, vs in data.items() for v in vs])))
        self.assertEqual((normalized["sample"]["fraction"], normalized["min_free_disk_gb"]), (0.5, 12.5))

    def test_check_shows_the_messages_of_the_schema(self):
        bad = form_data({**DEMO, "name": "", "device": "cuda"})
        text = self.post("/runs/check", bad).text
        self.assertIn("Настройки не прошли проверку", text)
        self.assertIn("нет обязательного поля `name`", text)
        self.assertIn("модель stub не использует GPU", text)
        text = self.post("/runs/check", form_data({**DEMO, "corpus": "sberquad_val_eval"})).text
        self.assertIn("не допущена к корпусу `sberquad_val_eval`", text)
        good = self.post("/runs/check", form_data(DEMO)).text
        self.assertIn("Настройки прошли проверку", good)
        self.assertIn(settings.settings_sha256(settings.normalize(DEMO))[:16], good)
        self.assertIn("11 вопросов, 10 контекстов", good)
        self.assertIn("<code>device</code> = <code>&#34;cpu&#34;</code>", good)
        self.assertIn("outputs/nir4/runs/demo", good)
        empty = self.post("/runs/check", form_data({**DEMO, "sample": {"fraction": 1e-9}})).text
        self.assertIn("0 вопросов, 0 контекстов", empty)
        self.assertIn("пустая: этап generate откажет", empty)
        self.assertEqual(self.queue.jobs(), [])  # a check queues nothing

    def test_submit_queues_a_job_with_the_settings_of_the_form(self):
        response = self.post("/runs/submit", form_data(DEMO, until="test"))
        self.assertEqual(response.headers.get("HX-Trigger"), "jobs-changed")
        self.assertIn("поставлена в очередь", response.text)
        [job] = self.queue.jobs()
        self.assertEqual(job["settings"], settings.normalize(DEMO))
        self.assertEqual(job["settings_sha256"], settings.settings_sha256(settings.normalize(DEMO)))
        self.assertEqual((job["until"], job["state"], job["needs_gpu"]), ("test", "queued", 0))
        self.assertIn(f'href="/runs/{job["id"]}"', response.text)
        again = self.post("/runs/submit", form_data(DEMO))
        self.assertIn("Задача не поставлена", again.text)
        self.assertIn("занят задачей", again.text)
        wrong = self.post("/runs/submit", form_data({**DEMO, "depth": 9}))
        self.assertIn("поле `depth`", wrong.text)
        self.assertNotIn("HX-Trigger", wrong.headers)
        self.assertEqual(len(self.queue.jobs()), 1)

    def test_upload_fills_the_form(self):
        data = json.dumps({**DEMO, "name": "from-file", "budgets": [4, 16]}).encode("utf-8")
        text = self.post("/runs/upload", files={"settings_file": ("demo.json", data, "application/json")}).text
        self.assertIn('name="name" id="f-name" value="from-file"', text)
        self.assertIn('name="budgets" id="f-budgets" value="4, 16"', text)
        self.assertIn('<option value="stub" selected>', text)
        self.assertIn('id="check" hx-swap-oob="innerHTML"', text)
        self.assertIn("Настройки прошли проверку", text)
        self.assertIn("demo.json", text)
        self.assertEqual(self.queue.jobs(), [])  # an upload only fills the form
        cases = [(json.dumps({**DEMO, "budget": [16]}).encode(), "неизвестное поле `budget`"),
                 (b"{\"schema\": ", "ошибка JSON в строке 1"),
                 (b"[1, 2]", "настройки — один JSON-объект"),
                 ("{}".encode("utf-16"), "не в кодировке UTF-8"),
                 (b" " * (runs.UPLOAD_LIMIT + 1), "больше 64 КБ"),
                 # an integer of 5000 digits: ValueError of json.loads, not HTTP 500 (PLAN_REVIEW_FIXES.md, Задача 24)
                 (('{"depth": ' + "9" * 5000 + "}").encode(), "файл настроек не разбирается")]
        for content, message in cases:
            text = self.post("/runs/upload", files={"settings_file": ("x.json", content, "application/json")}).text
            self.assertIn(message, text, message)
        self.assertIn("файл настроек не выбран", self.post("/runs/upload", data={}).text)

    def test_actions_need_the_pages_and_the_local_host(self):
        job = self.queue.submit(DEMO)
        for path in ("/runs/check", "/runs/submit", "/runs/upload", f"/runs/{job['id']}/stop",
                     f"/runs/{job['id']}/resume"):
            self.assertEqual(self.post(path, form_data(DEMO), headers={}).status_code, 403, path)
            self.assertEqual(self.post(path, form_data(DEMO),
                                       headers={**HX, "Origin": "http://evil.example"}).status_code, 403, path)
        self.assertEqual(self.queue.get(job["id"])["state"], "queued")
        self.assertEqual(len(self.queue.jobs()), 1)
        self.assertEqual(self.post("/runs/check", form_data(DEMO), headers={**HX, "Origin": BASE + ":8000"})
                         .status_code, 200)
        self.assertEqual(self.client.get("/runs", headers={"Host": "evil.example"}).status_code, 400)
        with TestClient(create_app(self.queue, run_scheduler=False), base_url="http://localhost:8000") as local:
            self.assertEqual(local.get("/runs").status_code, 200)

    def test_stop_and_continue_from_the_pages(self):
        job = self.queue.submit(DEMO)
        listing = self.client.get("/runs/jobs").text
        self.assertIn(job["id"], listing)
        self.assertIn("в очереди", listing)
        self.assertIn(f'hx-post="/runs/{job["id"]}/stop"', listing)
        stopped = self.post(f"/runs/{job['id']}/stop")
        self.assertEqual(stopped.headers.get("HX-Trigger"), "jobs-changed")
        self.assertIn("остановлена", stopped.text)
        self.assertIn(f'hx-post="/runs/{job["id"]}/resume"', self.client.get("/runs/jobs").text)
        resumed = self.post(f"/runs/{job['id']}/resume")
        self.assertIn("снова в очереди", resumed.text)
        self.assertEqual(self.queue.get(job["id"])["state"], "queued")
        self.assertIn("продолжить можно остановленную или упавшую", self.post(f"/runs/{job['id']}/resume").text)
        self.queue.tick()  # running with the fake process
        self.post(f"/runs/{job['id']}/stop")
        self.assertEqual(self.killed, [FakeProcess.pid])
        self.assertEqual(self.queue.get(job["id"])["state"], "stopping")
        for path in ("/runs/j20261006T000000-00000000", "/runs/nothing", "/runs/j20261006T000000-00000000/log"):
            self.assertEqual(self.client.get(path).status_code, 404, path)
        self.assertEqual(self.post("/runs/j20261006T000000-00000000/stop").status_code, 404)

    def write_manifest(self, run, name, status, progress, seconds, **extra):
        directory = run.dir / name
        directory.mkdir(parents=True, exist_ok=True)
        manifest = {"schema": "nir4_stage", "stage": name, "status": status, "progress": progress,
                    "seconds": seconds, "checkpoint": None, "started_utc": "2026-10-06T00:00:00+00:00", **extra}
        (directory / "stage.json").write_text(json.dumps(manifest), encoding="utf-8")
        return directory

    def test_progress_and_the_estimate_of_the_remaining_time(self):
        job = self.queue.submit(DEMO)
        run = pipeline.Run(job["settings"], self.root)
        self.write_manifest(run, "generate", "complete", {"done": 11, "total": 11}, 2.0)
        self.write_manifest(run, "test", "partial", {"done": 10, "total": 44}, 5.0)
        stage, progress, checkpoint = self.queue.progress_of(self.queue.get(job["id"]))
        self.assertEqual((stage, checkpoint), ("test", "generate"))
        self.assertEqual(progress["test"], {"done": 10, "total": 44, "seconds": 5.0, "eta_seconds": 17})
        self.assertEqual(progress["generate"], {"done": 11, "total": 11, "seconds": 2.0, "eta_seconds": None})
        self.queue.update(job["id"], state="running", stage=stage, progress=progress, checkpoint=checkpoint)
        listing = self.client.get("/runs/jobs").text
        self.assertIn("test 10/44", listing)
        self.assertIn("<td>17 с</td>", listing)
        self.assertIn('value="0.1753"', listing)  # (1 + 10/44) / 7 stages
        page = self.client.get(f"/runs/{job['id']}").text
        self.assertIn("пар «текст — вопрос»", page)
        self.assertIn("Осталось: 17 с", page)

    def test_progress_of_the_generator_by_its_checkpoints(self):
        job = self.queue.submit(DEMO)
        run = pipeline.Run(job["settings"], self.root)
        directory = self.write_manifest(run, "generate", "partial", {"done": 0, "total": None}, 0.0)
        (directory / "input.jsonl").write_bytes(b"{}\n" * 11)
        points = directory / "run.checkpoints"
        points.mkdir()
        start = time.time() - 100
        for number in range(4):
            path = points / f"{number:06d}.json"
            path.write_text("{}", encoding="utf-8")
            os.utime(path, (start + 2 * number, start + 2 * number))
        _, progress, _ = self.queue.progress_of(self.queue.get(job["id"]))
        self.assertEqual(progress["generate"], {"done": 4, "total": 11, "seconds": 0.0, "eta_seconds": 14})

    def test_job_page_and_its_log(self):
        job = self.queue.submit(DEMO)
        log = self.root / job["log"]
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("== задача, попытка 1\ngenerate: завершён (11/11, 1.0 с)\n", encoding="utf-8")
        page = self.client.get(f"/runs/{job['id']}").text
        for part in ("generate: завершён (11/11, 1.0 с)", job["log"], "Нормализованные настройки",
                     "&#34;model&#34;: &#34;stub&#34;", "не начат", "hx-trigger=\"every 2s, jobs-changed from:body\""):
            self.assertIn(part, page)
        self.queue.update(job["id"], state="complete")
        fragment = self.client.get(f"/runs/{job['id']}/log").text
        self.assertIn('hx-trigger="jobs-changed from:body"', fragment)  # a finished job is not polled
        self.assertNotIn("every 2s", self.client.get(f"/runs/{job['id']}/state").text)
        log.write_text("первая строка\n" + "x" * jobs.LOG_TAIL + "\nпоследняя строка\n", encoding="utf-8")
        fragment = self.client.get(f"/runs/{job['id']}/log").text
        self.assertIn("показан конец журнала", fragment)
        self.assertIn("последняя строка", fragment)
        self.assertNotIn("первая строка", fragment)
        self.assertFalse(EXTERNAL.findall(fragment))


class EndToEndTest(unittest.TestCase):
    """A job queued through the form runs as a separate process; its records equal those of the command line."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.queue = jobs.Queue(root=self.root / "web")

    def tearDown(self):
        for job in self.queue.jobs():
            if job["state"] in ("running", "stopping") and job["pid"]:
                jobs.kill_tree(job["pid"], job["pid_created"])
        self.temp.cleanup()

    def test_form_to_records(self):
        with TestClient(create_app(self.queue, run_scheduler=False), base_url=BASE) as client:
            response = client.post("/runs/submit", data=form_data(DEMO, until="test"), headers=HX)
            self.assertIn("поставлена в очередь", response.text)
            [job] = self.queue.jobs()
            deadline = time.time() + 300
            while self.queue.get(job["id"])["state"] not in ("complete", "failed") and time.time() < deadline:
                self.queue.tick()
                time.sleep(0.5)
            done = self.queue.get(job["id"])
            self.assertEqual(done["state"], "complete", done["error"])
            listing = client.get("/runs/jobs").text
            self.assertIn("завершена", listing)
            self.assertIn("generate 11/11", listing)
            self.assertIn("test: завершён", client.get(f"/runs/{job['id']}/log").text)
        (self.root / "cli").mkdir()
        settings_path = self.root / "settings.json"
        settings_path.write_text(json.dumps(DEMO), encoding="utf-8")
        command = [str(self.queue.python), str(ROOT / "scripts/nir4.py"), "run", str(settings_path), "--until", "test",
                   "--root", str(self.root / "cli")]
        finished = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", cwd=ROOT,
                                  env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        self.assertEqual(finished.returncode, 0, finished.stderr)
        for stage in ("generate", "test"):
            web, cli = (json.loads((self.root / side / "outputs/nir4/runs/demo" / stage / "stage.json")
                                   .read_text(encoding="utf-8")) for side in ("web", "cli"))
            self.assertEqual(web["outputs"], cli["outputs"], stage)
            self.assertEqual(web["settings_sha256"], cli["settings_sha256"])


if __name__ == "__main__":
    unittest.main()
