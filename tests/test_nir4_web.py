"""The web layer (PLAN_NIR4.md, block 5, Задача 15; nir4/web/; requirements-web.txt).

The main page and /api/state with the queue, the device and the disk; the warnings of a busy card, of a missing
nvidia-smi and of a small disk; no external address in the pages, templates and styles, the documentation pages of
FastAPI switched off; the server only on 127.0.0.1; the scheduler thread; the pins of requirements-web.txt are the
installed versions and do not touch the pinned packages of requirements-lock.txt and requirements-qa.txt.
No GPU and no network.
"""
from importlib import metadata
import json
import re
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from nir4 import jobs
from nir4.web import app as web_app, create_app

ROOT = jobs.ROOT
DEMO = json.loads((ROOT / "nir4/data/demo_settings.json").read_text(encoding="utf-8"))
CARD = {"gpu": "test card", "memory_used_mib": 1000, "memory_total_mib": 12282, "memory_free_mib": 11282,
        "utilization_percent": 10, "driver": "0", "processes": 1}
EXTERNAL = re.compile(r"(https?:)?//[a-z0-9.-]+\.[a-z]{2,}", re.I)


def pins(path):
    result = {}
    for line in (ROOT / path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith(("#", "-")) and "==" in line:
            name, version = line.split("==", 1)
            result[name.strip().lower().replace("_", "-")] = version.strip()
    return result


class PageTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.card, self.disk = dict(CARD), 55.5
        self.queue = jobs.Queue(root=Path(self.temp.name), gpu_probe=lambda: self.card,
                                disk_probe=lambda path: self.disk, launcher=lambda *a: None)
        self.client = TestClient(create_app(self.queue, run_scheduler=False), base_url="http://127.0.0.1")

    def tearDown(self):
        self.client.close()
        self.temp.cleanup()

    def test_main_page(self):
        job = self.queue.submit(DEMO, until="test")
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        for part in ("Устройство", "test card", "свободно <strong>11282</strong> МиБ", "55.5 ГБ свободно",
                     "Задач: 1", job["id"], "в очереди", "stub", "demo"):
            self.assertIn(part, page.text)
        self.assertNotIn("class=\"warn\"", page.text)

    def test_warnings(self):
        self.card = {**CARD, "memory_used_mib": 10000, "memory_free_mib": 2282}
        self.disk = 5.0
        page = self.client.get("/").text
        self.assertIn("Свободно меньше 3072 МиБ", page)
        self.assertIn("Места меньше порога", page)
        self.card = None
        self.assertIn("nvidia-smi недоступен", self.client.get("/").text)

    def test_state_as_json(self):
        self.queue.submit(DEMO)
        state = self.client.get("/api/state").json()
        self.assertEqual(state["counts"]["queued"], 1)
        self.assertEqual(state["device"]["disk_free_gb"], 55.5)
        job = state["jobs"][0]
        self.assertEqual((job["model"], job["corpus"], job["state"], job["until"]), ("stub", "demo", "queued", "report"))
        self.assertNotIn("settings", job)  # only what the pages show

    def test_no_external_address(self):
        self.queue.submit(DEMO)
        for path in ("/", "/api/state", "/static/style.css", "/runs", "/runs/jobs", "/static/htmx.min.js"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200, path)
            self.assertFalse(EXTERNAL.findall(response.text), path)
        for path in ("/docs", "/redoc", "/openapi.json"):  # they would load scripts from a CDN
            self.assertEqual(self.client.get(path).status_code, 404, path)
        for file in sorted((ROOT / "nir4/web").rglob("*")):
            if file.suffix in {".html", ".css", ".js"}:
                self.assertFalse(EXTERNAL.findall(file.read_text(encoding="utf-8")), file)


class ServerTest(unittest.TestCase):
    def test_only_the_loopback_address(self):
        self.assertEqual(web_app.HOST, "127.0.0.1")
        from nir4.web import __main__ as entry
        with tempfile.TemporaryDirectory() as root, mock.patch("uvicorn.run") as run:
            entry.main(["--port", "8123", "--root", root])
        self.assertEqual(run.call_args.kwargs["host"], "127.0.0.1")
        self.assertEqual(run.call_args.kwargs["port"], 8123)

    def test_scheduler_thread(self):
        class Counting:
            ticks = 0
            last_error = None
            root = Path(tempfile.mkdtemp())  # the lock of the root (PLAN_REVIEW_FIXES.md, Задача 9)

            seen = []

            def tick(self):
                Counting.ticks += 1
                Counting.seen.append(self.last_error)  # the error shown before this pass
                if Counting.ticks == 2:
                    raise RuntimeError("one bad pass")
        queue = Counting()
        with TestClient(create_app(queue, run_scheduler=True, interval=0.05)):
            deadline = time.time() + 10
            while Counting.ticks < 4 and time.time() < deadline:
                time.sleep(0.05)
        self.assertGreaterEqual(Counting.ticks, 4)  # a failed pass does not stop the scheduler
        self.assertEqual(Counting.seen[2], "RuntimeError: one bad pass")  # shown until the next pass
        # a pass that succeeds clears it (second review, finding 10; PLAN_SECOND_REVIEW.md, Задача 16)
        self.assertIsNone(queue.last_error)


class ServerLockTest(unittest.TestCase):
    """PLAN_REVIEW_FIXES.md, Задача 9 (REVIEW.md, finding 3): one server per root."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root, self.other = Path(self.temp.name) / "a", Path(self.temp.name) / "b"

    def tearDown(self):
        self.temp.cleanup()

    def test_the_lock(self):
        import os
        first = web_app.ServerLock(self.root).acquire()
        self.assertEqual((self.root / web_app.LOCK).read_text(encoding="ascii").strip(), str(os.getpid()))
        with self.assertRaisesRegex(web_app.ServerLockError, f"pid {os.getpid()}"):
            web_app.ServerLock(self.root).acquire()
        web_app.ServerLock(self.other).acquire().release()  # another root
        first.release()
        web_app.ServerLock(self.root).acquire().release()  # free again

    def test_a_second_application_on_the_same_root(self):
        queue = jobs.Queue(root=self.root, disk_probe=lambda path: 100.0)
        with TestClient(create_app(queue, run_scheduler=True, interval=60)):
            with self.assertRaises(web_app.ServerLockError):
                with TestClient(create_app(jobs.Queue(root=self.root, disk_probe=lambda path: 100.0),
                                           run_scheduler=True, interval=60)):
                    pass
            other = jobs.Queue(root=self.other, disk_probe=lambda path: 100.0)
            with TestClient(create_app(other, run_scheduler=True, interval=60),
                            base_url="http://127.0.0.1") as client:
                self.assertEqual(client.get("/api/state").status_code, 200)
        web_app.ServerLock(self.root).acquire().release()  # released when the server stops

    def test_a_second_server_process(self):
        import socket
        import subprocess
        import sys

        def port():
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                return probe.getsockname()[1]
        server = subprocess.Popen([sys.executable, "-m", "nir4.web", "--root", str(self.root), "--port", str(port())],
                                  cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            lock = self.root / web_app.LOCK
            deadline = time.time() + 60
            while time.time() < deadline and not (lock.exists() and lock.read_text(encoding="ascii").strip()):
                time.sleep(0.2)
            holder = lock.read_text(encoding="ascii").strip()  # the interpreter (.venv's python.exe starts it)
            self.assertTrue(jobs.process_created(int(holder)))
            second = subprocess.run([sys.executable, "-m", "nir4.web", "--root", str(self.root), "--port",
                                     str(port())], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                                    errors="replace", timeout=120, env={**__import__("os").environ,
                                                                        "PYTHONIOENCODING": "utf-8"})
            self.assertEqual(second.returncode, 1)
            self.assertIn(f"pid {holder}", second.stderr)
        finally:
            server.kill()
            server.wait()
            # the launcher of .venv is gone, the interpreter it started dies a moment later: until then Windows keeps
            # jobs.lock open and tearDown cannot remove the directory
            deadline = time.time() + 30
            while time.time() < deadline:
                try:
                    (self.root / web_app.LOCK).unlink(missing_ok=True)
                    break
                except PermissionError:
                    time.sleep(0.05)


class RequirementsTest(unittest.TestCase):
    def test_web_pins_are_installed_and_new(self):
        web, lock, qa = pins("requirements-web.txt"), pins("requirements-lock.txt"), pins("requirements-qa.txt")
        self.assertTrue({"fastapi", "uvicorn", "python-multipart", "starlette", "pydantic"} <= set(web))
        self.assertFalse(set(web) & (set(lock) | set(qa)))
        for name, version in web.items():
            self.assertEqual(metadata.version(name), version, name)

    def test_pinned_environment_unchanged(self):
        """The installation of the web layer did not move a version pinned by the frozen files."""
        # the local label of a version (+cu130, +cpu) is the build the index gives, not a version the web layer could
        # move: CI installs torch for the CPU (second review, Задача 21)
        for path in ("requirements-lock.txt", "requirements-qa.txt"):
            for name, version in pins(path).items():
                self.assertEqual(metadata.version(name).split("+")[0], version.split("+")[0], f"{path}: {name}")


if __name__ == "__main__":
    unittest.main()
