"""The page «Целостность» and the jobs of checks (PLAN_NIR4.md, Задача 19; nir4/checks.py, nir4/web/integrity.py;
research/NIR4.md §23).

The checks run in their fixed order, a check is intact by its exit code and its last line, a broken one is reported
with its output; a job of the kind `checks` is queued without the schema of the settings, runs `scripts/nir4.py checks`
as a list of arguments, is not held back by the card or the disk, reports its progress by its result file, fails when a
check fails, and only one runs at a time; a real job of two checks runs to the end. The page shows the newest result of
every check, queues the job by its button, lists the manifests, the patches of the frozen core and the revisions of
code as they are in the manifests, opens only the documents of its list, and changes nothing. No GPU, no network.
"""
import json
import os
import re
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient
from markupsafe import escape

from nir4 import checks, jobs
from nir4.web import create_app, integrity
from nir4.web.views import job_view
from scripts import nir4_snapshot
from tests import needs

ROOT = jobs.ROOT
HX = {"HX-Request": "true"}


class ExitedProcess:
    pid = 4_300_000

    def __init__(self, code):
        self.code = code

    def poll(self):
        return self.code


def wait(queue, job_id, seconds=180):
    deadline = time.time() + seconds
    while time.time() < deadline:
        queue.tick()
        job = queue.get(job_id)
        if job["state"] in ("complete", "failed"):
            return job
        time.sleep(0.3)
    raise AssertionError(f"{job_id}: {queue.get(job_id)['state']}")


class ChecksTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_names_and_the_rule_of_a_pass(self):
        self.assertEqual(checks.names(), list(checks.CHECKS))
        self.assertEqual(len(checks.CHECKS), 8)  # six of NIR-1–3, the snapshot, the protocol of semester 4
        self.assertEqual(list(checks.CHECKS)[-1], "nir4_protocol")
        self.assertEqual(checks.names(["snapshot", "nir1_core"]), ["nir1_core", "snapshot"])  # the fixed order
        for wrong in (["nothing"], ["nir1_core", "nir1_core"]):
            with self.assertRaises(checks.ChecksError):
                checks.names(wrong)
        self.assertTrue(checks.passed(0, "...\nintact\n", "intact"))
        self.assertFalse(checks.passed(1, "intact", "intact"))
        self.assertFalse(checks.passed(0, "intact\nlater line", "intact"))
        # a skipped test checks nothing (REVIEW.md, finding 7; PLAN_REVIEW_FIXES.md, Задача 12)
        self.assertFalse(checks.passed(0, "Ran 3 tests\n\nOK (skipped=1)", "OK"))
        self.assertFalse(checks.passed(0, "Ran 6 tests\n\nOK (skipped=3)", "OK"))
        self.assertTrue(checks.passed(0, "Ran 3 tests\n\nOK", "OK"))
        self.assertTrue(checks.passed(0, "Ran 3 tests\n\nOK (skipped=0)", "OK"))
        self.assertFalse(checks.passed(1, "Ran 3 tests\n\nFAILED (failures=1)", "OK"))
        self.assertEqual([checks.skipped_of(t) for t in ("OK (skipped=3)", "OK", "FAILED (failures=1, skipped=2)")],
                         [3, 0, 2])

    @needs.udpipe
    def test_a_run_writes_its_result(self):
        broken = ("сломанная проверка", ("-c", "import sys; print('not intact'); sys.exit(1)"), "intact")
        with mock.patch.dict(checks.CHECKS, {"broken": broken}):
            said = []
            document = checks.run(["nir1_core", "broken"], self.root, "job-1", say=said.append)
        self.assertEqual([(c["name"], c["status"]) for c in document["checks"]],
                         [("nir1_core", "intact"), ("broken", "failed")])
        self.assertEqual(document["checks"][1]["output_tail"], "not intact")
        self.assertEqual(json.loads(checks.result_path(self.root, "job-1").read_text(encoding="utf-8")), document)
        self.assertTrue(document["finished_utc"])
        self.assertEqual(len(said), 2)
        newest = checks.latest(self.root)
        self.assertEqual((newest["nir1_core"]["status"], newest["nir1_core"]["job"]), ("intact", "job-1"))


class CheckJobsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.launched = []

        def launcher(command, log, env):
            self.launched.append(command)
            return ExitedProcess(None)
        self.queue = jobs.Queue(root=self.root, gpu_probe=lambda: None, disk_probe=lambda path: 1.0,
                                launcher=launcher, killer=lambda pid, created: None)

    def tearDown(self):
        self.temp.cleanup()

    def test_a_job_of_checks(self):
        job = self.queue.submit(None, kind="checks")
        self.assertEqual((job["kind"], job["run"], job["needs_gpu"], job["until"], job["output"]),
                         ("checks", "checks", 0, None, "outputs/nir4/logs/checks"))
        self.assertEqual(job["settings"], {"schema": "nir4_checks", "checks": list(checks.CHECKS)})
        with self.assertRaises(jobs.JobError):
            self.queue.submit(None, kind="checks")  # one at a time
        self.queue.tick()  # no card and 1 GB of disk: the checks are not held back
        job = self.queue.get(job["id"])
        self.assertEqual(job["state"], "running")
        command = self.launched[0]
        self.assertEqual(command[1:5], [str(jobs.CLI), "checks", "--root", str(self.root)])
        self.assertEqual(command[5:8], ["--job", job["id"], "--only"])
        self.assertEqual(command[8:], list(checks.CHECKS))
        view = job_view(job)
        self.assertEqual((view["job_kind"], view["model"], view["results_url"], view["until"]),
                         ("checks", None, None, "checks"))

    def test_progress_failure_and_errors(self):
        job = self.queue.submit({"checks": ["snapshot", "nir1_core"]}, kind="checks")
        self.assertEqual(job["settings"]["checks"], ["nir1_core", "snapshot"])
        for wrong in ({"checks": ["nothing"]}, {"other": 1}):
            with self.assertRaises(jobs.JobError):
                jobs.Queue(root=self.root / "other").submit(wrong, kind="checks")
        with self.assertRaises(jobs.JobError):
            self.queue.submit({}, kind="unknown")
        self.queue.tick()
        path = checks.result_path(self.root, job["id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"checks": [{"name": "nir1_core", "status": "intact", "seconds": 2.0}],
                                    "finished_utc": None}), encoding="utf-8")
        stage, progress, checkpoint = self.queue.progress_of(self.queue.get(job["id"]))
        self.assertEqual((stage, checkpoint), ("checks", None))
        self.assertEqual(progress["checks"], {"done": 1, "total": 2, "seconds": 2.0, "eta_seconds": 2})
        path.write_text(json.dumps({"checks": [{"name": "nir1_core", "status": "intact", "seconds": 2.0},
                                               {"name": "snapshot", "status": "failed", "seconds": 1.0}],
                                    "finished_utc": "2026-10-06T00:00:00+00:00"}), encoding="utf-8")
        self.queue.processes[job["id"]] = ExitedProcess(1)  # the command line ends with 1 when a check fails
        self.queue.tick()
        failed = self.queue.get(job["id"])
        self.assertEqual((failed["state"], failed["exit_code"], failed["checkpoint"]), ("failed", 1, "checks"))

    @needs.udpipe
    def test_a_real_job_of_two_checks(self):
        queue = jobs.Queue(root=self.root / "real")
        # while scripts/nir4_snapshot.py runs the suite the stored snapshot is being replaced, and the test of the
        # snapshot skips — a skip is not intact (PLAN_REVIEW_FIXES.md, Задача 12): another check takes its place
        second = "nir2_protocol" if os.environ.get(nir4_snapshot.RUNNING) else "snapshot"
        job = queue.submit({"checks": ["nir1_core", second]}, kind="checks")
        done = wait(queue, job["id"])
        self.assertEqual(done["state"], "complete", done["error"])
        self.assertEqual(done["progress"]["checks"]["done"], 2)
        result = queue.checks_result(done)
        self.assertEqual([c["status"] for c in result["checks"]], ["intact", "intact"])
        log = (queue.root / done["log"]).read_text(encoding="utf-8")
        self.assertIn("все проверки: intact", log)


class PageTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.queue = jobs.Queue(root=self.root, gpu_probe=lambda: None, disk_probe=lambda path: 50.0,
                                launcher=lambda *a: ExitedProcess(None), killer=lambda pid, created: None)
        self.client = TestClient(create_app(self.queue, run_scheduler=False), base_url="http://127.0.0.1")

    def tearDown(self):
        self.client.close()
        self.temp.cleanup()

    @needs.udpipe
    def test_checks_on_the_page(self):
        page = self.client.get("/integrity").text
        self.assertIn('<a href="/integrity" class="current">Целостность</a>', page)
        self.assertEqual(page.count("не запускалась"), 8)
        for name, (title, arguments, _) in checks.CHECKS.items():
            self.assertIn(f"<code>{name}</code>", page)
            self.assertIn("python " + " ".join(arguments), page)
        self.assertEqual(self.client.post("/integrity/run").status_code, 403)
        queued = self.client.post("/integrity/run", headers=HX)
        self.assertEqual(queued.headers.get("HX-Trigger"), "jobs-changed")
        [job] = self.queue.jobs()
        self.assertEqual(job["kind"], "checks")
        self.assertIn("уже в очереди", self.client.post("/integrity/run", headers=HX).text)
        self.queue.tick()
        fragment = self.client.get("/integrity/checks").text
        self.assertIn("every 2s", fragment)  # polled while the job runs
        checks.run(["nir1_core"], self.root, job["id"], say=lambda text: None)
        self.queue.processes[job["id"]] = ExitedProcess(0)
        self.queue.tick()
        page = self.client.get("/integrity").text
        self.assertIn("✓ intact", page)
        self.assertEqual(page.count("не запускалась"), 7)
        self.assertNotIn("every 2s", self.client.get("/integrity/checks").text)
        listing = self.client.get("/runs/jobs").text
        self.assertIn("проверки", listing)
        job_page = self.client.get(f"/runs/{job['id']}")
        self.assertEqual(job_page.status_code, 200)
        self.assertIn("проверки целостности", job_page.text)

    def test_manifests_patches_revisions_protocols(self):
        page = self.client.get("/integrity").text
        rows = integrity.manifest_rows(ROOT)
        for row in rows:
            self.assertIn(f"<code>{row['name']}</code>", page)
            if row["exists"]:
                self.assertIn(row["sha256"][:12], page)
        if (ROOT / "research/nir4_manifest.json").exists():  # frozen with the protocol of Задача 22
            self.assertIn('href="/integrity/document?name=nir4_manifest.json"', page)
            self.assertNotIn("ещё нет: появится с протоколом Задачи 22", page)
        else:
            self.assertIn("ещё нет: появится с протоколом Задачи 22", page)
        main = json.loads((ROOT / "research/main_experiment_manifest.json").read_text(encoding="utf-8"))
        patches = [e for e in main["addenda"] if e["kind"] == "post_freeze_patches"]
        self.assertEqual(len(integrity.patch_rows(ROOT)), len(patches))
        self.assertIn("recase_2026_10_05", page)
        for item in patches[-1]["patches"]:
            self.assertIn(f"<code>{item['path']}</code>", page)
        revisions = sum(1 for name in integrity.MANIFESTS if (ROOT / "research" / name).exists()
                        for e in json.loads((ROOT / "research" / name).read_text(encoding="utf-8")).get("addenda", [])
                        if e.get("kind") == "code_revision")
        self.assertEqual(len(integrity.revision_rows(ROOT)), revisions)
        for path in sorted((ROOT / "research").glob("*_protocol.md")):
            self.assertIn(f"research/{path.name}", page)

    def test_documents_read_only(self):
        manifest = self.client.get("/integrity/document", params={"name": "nir3_manifest.json",
                                                                   "kind": "code_revision"}).text
        value = json.loads((ROOT / "research/nir3_manifest.json").read_text(encoding="utf-8"))
        kinds = [e["kind"] for e in value["addenda"]]
        rows = re.findall(r"<tr><td>\d+</td><td><code>([a-z_]+)</code>", manifest)
        self.assertEqual(rows, ["code_revision"] * kinds.count("code_revision"))
        whole = self.client.get("/integrity/document", params={"name": "nir3_manifest.json"}).text
        self.assertEqual(len(re.findall(r"<tr><td>\d+</td><td><code>", whole)), len(kinds))
        protocol = self.client.get("/integrity/document", params={"name": "nir3_protocol.md"}).text
        first = (ROOT / "research/nir3_protocol.md").read_text(encoding="utf-8").splitlines()[0]
        self.assertIn(str(escape(first)), protocol)
        self.assertEqual(self.client.get("/integrity/document", params={"name": "verification.json"}).status_code, 200)
        if (ROOT / "research/nir4_manifest.json").exists():
            self.assertEqual(self.client.get("/integrity/document", params={"name": "nir4_manifest.json"}).status_code,
                             200)
            self.assertIn("research/nir4_protocol.md", self.client.get("/integrity").text)
        for name in ("../README.md", "nir5_manifest.json", "settings.json", "research/nir3_manifest.json"):
            self.assertEqual(self.client.get("/integrity/document", params={"name": name}).status_code, 404, name)
        self.assertEqual(self.client.post("/integrity/document", params={"name": "nir3_manifest.json"},
                                          headers=HX).status_code, 405)


if __name__ == "__main__":
    unittest.main()
