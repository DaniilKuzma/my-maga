"""The interface as a whole (PLAN_NIR4.md, Задача 19; research/NIR4.md §23).

One pass through the pages as a user would go, with the stub on the demonstration corpus and real separate processes of
the queue (no GPU): the job is created by the form of «Прогоны» → it runs to the end → its results are opened → its
packet is labelled on «Разбор», the key opened and the reading computed again by a job → the report is downloaded with
the shares of false alarms. Then the checks are run by the button of «Целостность». At the end every page and fragment
reachable from the main page is visited and none refers to an external address: no src, href, action or hx-*
attribute with a scheme or «//», no frame, no url() of an external address in the styles, no address and no network
call of its own in the scripts (nir4/web/static/review-keys.js included; htmx.min.js has no address).
"""
import json
import os
import re
import tempfile
import time
import unittest
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlsplit

from fastapi.testclient import TestClient

from nir4 import checks, jobs
from nir4.web import create_app, runs
from scripts import nir4_snapshot
from tests import needs

ROOT = jobs.ROOT
BASE = "http://127.0.0.1"
HX = {"HX-Request": "true"}
STATIC = ROOT / "nir4/web/static"
SETTINGS = {"schema": "nir4_settings", "name": "demo-flow", "model": "stub", "corpus": "demo", "device": "cpu"}
LINK_ATTRIBUTES = ("src", "href", "action", "formaction", "hx-get", "hx-post", "hx-put", "hx-patch", "hx-delete",
                   "data", "poster", "srcset", "background", "cite", "manifest", "ping")
SCHEME = re.compile(r"^\s*([a-z][a-z0-9+.-]*:|//)", re.I)
ADDRESS = re.compile(r"(https?:)?//[a-z0-9.-]+\.[a-z]{2,}", re.I)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links, self.tags = [], []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        for name, value in attrs:
            if value and (name in LINK_ATTRIBUTES or (name == "style" and "url(" in value)):
                self.links.append((tag, name, value))


def form_data(value, until):
    data = {}
    groups = runs.layout(value)
    for item in groups["main"] + groups["more"]:
        for field in item["fields"]:
            values = field["value"] if field["widget"] == "checkboxes" else [field["value"]]
            data.setdefault(field["path"], []).extend(values)
    data["until"] = [until]
    return data


def wait(queue, job_id, seconds=600):
    deadline = time.time() + seconds
    while time.time() < deadline:
        queue.tick()
        job = queue.get(job_id)
        if job["state"] in ("complete", "failed"):
            return job
        time.sleep(0.5)
    raise AssertionError(f"{job_id}: {queue.get(job_id)['state']}")


def links_of(html):
    parser = Links()
    parser.feed(html)
    return parser


class FlowTest(unittest.TestCase):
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

    def get(self, url, **params):
        response = self.client.get(url, params=params or None)
        self.assertEqual(response.status_code, 200, (url, params, response.text[:300]))
        return response.text

    def first_link(self, html, pattern):
        found = re.search(pattern, html)
        self.assertIsNotNone(found, pattern)
        return found.group(1).replace("&amp;", "&")

    @needs.udpipe
    def test_from_a_job_to_the_report_and_no_external_address(self):
        # 1. a job from the form of «Прогоны», run to the end by the queue
        submitted = self.client.post("/runs/submit", data=form_data(SETTINGS, "report"), headers=HX)
        self.assertIn("поставлена в очередь", submitted.text)
        [job] = self.queue.jobs()
        done = wait(self.queue, job["id"])
        self.assertEqual(done["state"], "complete", done["error"])
        self.assertIn("завершена", self.get("/runs/jobs"))
        # 2. the results of the run and one critical chain
        run_url = self.first_link(self.get("/results"), r'href="(/results/run\?run=runs%2Fdemo-flow)"')
        run_page = self.get(run_url)
        self.assertIn("Критические цепочки", run_page)
        chain = self.get(self.first_link(run_page, r'href="(/results/chain\?[^"]+)"'))
        self.assertIn("Вопрос:", chain)
        # 3. the packet labelled on «Разбор», the key opened, the reading computed again by a job
        packet_url = self.first_link(self.get("/review"), r'href="(/review/packet\?packet=[0-9a-f]{16})"')
        packet = parse_qs(urlsplit(packet_url).query)["packet"][0]
        target = self.first_link(self.get(packet_url), r'href="(/review/item\?[^"]+)" ?>Начать разметку')
        labelled = 0
        while "/review/item" in target:
            item = parse_qs(urlsplit(target).query)["item"][0]
            self.assertIn(f"Элемент {item}", self.get(target))
            label = {"label": "defective_move", "move": "1"} if labelled == 0 else {"label": "sound", "move": ""}
            saved = self.client.post("/review/label", data={"packet": packet, "item": item, "note": "",
                                                            "reviewer": "assistant", **label}, headers=HX)
            target = saved.headers["HX-Redirect"]
            labelled += 1
        self.assertGreater(labelled, 0)
        self.assertIn("HX-Redirect", self.client.post("/review/open-key", data={"packet": packet}, headers=HX).headers)
        self.assertIn("поставлена", self.client.post("/review/reread", data={"packet": packet}, headers=HX).text)
        [reread] = [j for j in self.queue.jobs() if j["id"] != job["id"]]  # jobs of one second sort by their id
        self.assertEqual(wait(self.queue, reread["id"])["state"], "complete")
        # 4. the report with the shares of false alarms, downloaded from «Результаты»
        report = self.client.get("/results/download", params={"run": "runs/demo-flow", "file": "report.md"})
        self.assertEqual(report.status_code, 200)
        self.assertIn("Ложные тревоги, нижняя граница", report.text)
        self.assertIn(f"Меток {labelled}; оценщики: assistant — {labelled}; independent: нет.", report.text)
        reading = json.loads(self.client.get("/results/download", params={"run": "runs/demo-flow",
                                                                           "file": "reading.json"}).text)
        self.assertEqual(reading["review"]["status"], "complete")
        # 5. every page reachable from the main page, and the static files: no external address
        self.no_external_address()
        # 6. the checks by the button of «Целостность»: the check of the protocol of NIR-3 reads a file left out of git
        # (THIRD_REVIEW.md, finding 1) — on a clone without it this step is skipped with its command
        needs.require(needs.EXTENSION_SOURCES_A)
        self.assertIn("поставлена", self.client.post("/integrity/run", headers=HX).text)
        [check_job] = [j for j in self.queue.jobs() if j["kind"] == "checks"]
        checked = wait(self.queue, check_job["id"])
        if os.environ.get(nir4_snapshot.RUNNING):
            # the run of the suite by scripts/nir4_snapshot.py: the stored snapshot is being replaced and the test of
            # the snapshot skips, which is not intact (PLAN_REVIEW_FIXES.md, Задача 12); every other check passes
            statuses = {c["name"]: c["status"] for c in self.queue.checks_result(checked)["checks"]}
            self.assertEqual(sorted(statuses), sorted(checks.CHECKS))
            self.assertEqual({n: s for n, s in statuses.items() if n != "snapshot"},
                             {n: "intact" for n in checks.CHECKS if n != "snapshot"})
        else:
            self.assertEqual(checked["state"], "complete", checked["error"])
            self.assertEqual(self.get("/integrity").count("✓ intact"), len(checks.CHECKS))

    def no_external_address(self):
        queue, seen, pages = ["/"], set(), 0
        while queue and pages < 400:
            url = queue.pop(0)
            if url in seen:
                continue
            seen.add(url)
            response = self.client.get(url)
            self.assertEqual(response.status_code, 200, url)
            if "text/html" not in response.headers.get("content-type", ""):
                continue
            pages += 1
            parsed = links_of(response.text)
            self.assertFalse({"iframe", "frame", "object", "embed"} & set(parsed.tags), url)
            for tag, name, value in parsed.links:
                self.assertIsNone(SCHEME.match(value), (url, tag, name, value))
                if name in ("href", "hx-get") and tag in ("a", "div", "section") and value.startswith("/") \
                        and not value.startswith(("/results/download", "/results/record", "/static/")):
                    queue.append(urljoin(url, value.replace("&amp;", "&")).split("#")[0])
            for tag, name, value in parsed.links:
                if name == "src":
                    self.assertTrue(value.startswith("/static/"), (url, value))
        self.assertGreater(pages, 15)
        for path in sorted(STATIC.iterdir()):
            text = path.read_text(encoding="utf-8")
            if path.suffix == ".css":
                self.assertNotIn("@import", text)
                for found in re.findall(r"url\(([^)]*)\)", text):
                    self.assertIsNone(SCHEME.match(found.strip("'\"")), (path.name, found))
            if path.suffix == ".js":
                self.assertFalse(ADDRESS.findall(text), path.name)
            if path.name == "review-keys.js":
                for call in ("fetch(", "XMLHttpRequest", "WebSocket", "EventSource", "sendBeacon", "import(", "eval("):
                    self.assertNotIn(call, text)
                self.assertIn("target.tagName === \"TEXTAREA\"", text)  # no keys while typing


if __name__ == "__main__":
    unittest.main()
