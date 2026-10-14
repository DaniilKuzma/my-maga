"""The job queue of the complex (PLAN_NIR4.md, Задача 15; nir4/jobs.py; contract research/NIR4.md §4.4).

The registry and its fields; settings checked by the schema; a job of the stub on the demonstration corpus run as a
separate process to the end; stop and resume of a running job (the run continues from its checkpoints); one job with
the GPU at a time and the jobs without the GPU beside it; a job with the GPU refused while the card is busy, without
nvidia-smi or with little disk (it stays queued with the reason); the command is a list of arguments, no shell.
No GPU is used: the jobs with the GPU get a fake launcher.
"""
import importlib.util
import json
import re
import tempfile
import time
import unittest
from pathlib import Path

from nir4 import jobs, pipeline, settings
from tests import needs

ROOT = jobs.ROOT
DEMO = json.loads((ROOT / "nir4/data/demo_settings.json").read_text(encoding="utf-8"))
GPU = {"schema": "nir4_settings", "name": "gpu-job", "model": "mbert_squad1", "corpus": "sberquad_val_dev"}
HAS_NATASHA = importlib.util.find_spec("natasha") is not None
FREE_CARD = {"gpu": "test card", "memory_used_mib": 1000, "memory_total_mib": 12282, "memory_free_mib": 11282,
             "utilization_percent": 10, "driver": "0", "processes": 1}
BUSY_CARD = {**FREE_CARD, "memory_used_mib": 10000, "memory_free_mib": 2282, "utilization_percent": 95}


class FakeProcess:
    """A process that runs until it is told to end."""
    count = 0

    def __init__(self):
        FakeProcess.count += 1
        self.pid = 4_000_000 + FakeProcess.count  # never a real process: the killer is fake too
        self.code = None

    def poll(self):
        return self.code


class FakeLauncher:
    def __init__(self):
        self.calls = []

    def __call__(self, command, log, env):
        process = FakeProcess()
        self.calls.append((command, log, process))
        return process


def wait(queue, job_id, states, seconds=300):
    deadline = time.time() + seconds
    while time.time() < deadline:
        queue.tick()
        job = queue.get(job_id)
        if job["state"] in states:
            return job
        time.sleep(0.5)
    raise AssertionError(f"{job_id}: {queue.get(job_id)['state']} after {seconds} s")


class RegistryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.queue = jobs.Queue(root=self.root, gpu_probe=lambda: FREE_CARD, disk_probe=lambda path: 100.0,
                                launcher=FakeLauncher(), killer=lambda pid, created: None)

    def tearDown(self):
        self.temp.cleanup()

    def test_fields_of_the_contract(self):
        job = self.queue.submit(DEMO)
        self.assertEqual(set(job), set(jobs.COLUMNS))
        self.assertRegex(job["id"], r"^j\d{8}T\d{6}-[0-9a-f]{8}$")
        self.assertEqual(job["id"][-8:], settings.settings_sha256(settings.normalize(DEMO))[:8])
        self.assertEqual((job["state"], job["needs_gpu"], job["attempts"], job["kind"]), ("queued", 0, 0, "pipeline"))
        self.assertEqual(job["log"], f"outputs/nir4/logs/{job['id']}.log")
        self.assertEqual(job["output"], "outputs/nir4/runs/demo")
        self.assertTrue((self.root / jobs.DB).exists())
        self.assertEqual(self.queue.submit(GPU)["needs_gpu"], 1)
        # the same settings under another name in the same second: the id gets a suffix
        twin = self.queue.submit({**GPU, "name": "gpu-twin"})
        self.assertRegex(twin["id"], r"^j\d{8}T\d{6}-[0-9a-f]{8}(-\d+)?$")
        self.assertEqual(len({j["id"] for j in self.queue.jobs()}), 3)

    def test_settings_are_checked_by_the_schema(self):
        with self.assertRaises(settings.SettingsError) as caught:
            self.queue.submit({**DEMO, "budget": [16]})
        self.assertIn("budgets", str(caught.exception))
        with self.assertRaises(jobs.JobError):
            self.queue.submit(DEMO, until="nowhere")
        with self.assertRaises(jobs.JobError):
            self.queue.submit(DEMO, kind="checks")
        self.assertEqual(self.queue.jobs(), [])

    def test_one_active_job_per_run_directory(self):
        self.queue.submit(DEMO)
        with self.assertRaises(jobs.JobError):
            self.queue.submit({**DEMO, "budgets": [8]})

    def test_command_is_a_list_without_a_shell(self):
        job = self.queue.submit(GPU, until="test")
        self.queue.tick()
        command, log, _ = self.queue.launcher.calls[0]
        self.assertIsInstance(command, list)
        self.assertEqual(command[1:4], [str(jobs.CLI), "run", str(self.root / "outputs/nir4/logs" /
                                                                    f"{job['id']}.settings.json")])
        self.assertEqual(command[4:], ["--until", "test", "--root", str(self.root), "--job", job["id"]])
        stored = json.loads((self.root / "outputs/nir4/logs" / f"{job['id']}.settings.json").read_text(encoding="utf-8"))
        self.assertEqual(stored, job["settings"])
        self.assertIn("попытка 1", (self.root / job["log"]).read_text(encoding="utf-8"))


class SchedulerTest(unittest.TestCase):
    """The rules of the queue with fake processes."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.card, self.disk = dict(FREE_CARD), 100.0
        self.launcher, self.killed = FakeLauncher(), []
        self.queue = jobs.Queue(root=self.root, gpu_probe=lambda: self.card, disk_probe=lambda path: self.disk,
                                launcher=self.launcher, killer=lambda pid, created: self.killed.append(pid))

    def tearDown(self):
        self.temp.cleanup()

    def test_one_job_with_the_gpu_at_a_time_and_the_cpu_beside_it(self):
        first = self.queue.submit(GPU)
        second = self.queue.submit({**GPU, "name": "gpu-job-2"})
        cpu = self.queue.submit(DEMO)
        self.queue.tick()
        states = {j["id"]: j["state"] for j in self.queue.jobs()}
        self.assertEqual((states[first["id"]], states[second["id"]], states[cpu["id"]]),
                         ("running", "queued", "running"))
        self.launcher.calls[0][2].code = 1  # the first job with the GPU fails
        self.queue.tick()
        states = {j["id"]: j["state"] for j in self.queue.jobs()}
        self.assertEqual((states[first["id"]], states[second["id"]]), ("failed", "running"))
        self.assertIn("попытка 1", self.queue.get(first["id"])["error"])

    def test_the_card_is_checked_before_a_job_with_the_gpu(self):
        job = self.queue.submit(GPU)
        self.card = dict(BUSY_CARD)
        self.queue.tick()
        refused = self.queue.get(job["id"])
        self.assertEqual(refused["state"], "queued")
        self.assertIn("карта занята: свободно 2282 МиБ", refused["error"])
        self.assertEqual(refused["device"]["gpu"]["memory_free_mib"], 2282)
        self.assertEqual(self.launcher.calls, [])
        self.card = None
        self.queue.tick()
        self.assertIn("nvidia-smi недоступен", self.queue.get(job["id"])["error"])
        self.card = dict(FREE_CARD)
        self.queue.tick()
        started = self.queue.get(job["id"])
        self.assertEqual((started["state"], started["error"], started["attempts"]), ("running", None, 1))
        self.assertEqual(started["device"]["gpu"]["memory_free_mib"], 11282)

    def test_the_threshold_of_the_model(self):
        """THIRD_REVIEW.md, finding 3: a job with the LLM waits while the card has less than the memory of its record
        (7680 MiB), an extractive one starts at the threshold of the queue (3072 MiB)."""
        from nir4 import registry
        need = registry.min_free_mib(registry.LLM)
        self.assertGreater(need, 5000)
        self.card = {**FREE_CARD, "memory_used_mib": 7282, "memory_free_mib": 5000}
        llm = self.queue.submit({**GPU, "name": "llm-job", "model": registry.LLM, "corpus": "demo"})
        self.queue.tick()
        waiting = self.queue.get(llm["id"])
        self.assertEqual(waiting["state"], "queued")
        self.assertIn(f"карта занята: свободно 5000 МиБ видеопамяти из 12282, нужно не меньше {need}", waiting["error"])
        self.assertEqual(self.launcher.calls, [])
        extractive = self.queue.submit(GPU)
        self.queue.tick()
        self.assertEqual(self.queue.get(extractive["id"])["state"], "running")
        self.assertEqual(self.queue.get(llm["id"])["state"], "queued")

    def test_jobs_without_the_gpu_do_not_look_at_the_card(self):
        self.card = None
        job = self.queue.submit(DEMO)
        self.queue.tick()
        self.assertEqual(self.queue.get(job["id"])["state"], "running")

    def test_little_disk(self):
        job = self.queue.submit(DEMO)
        self.disk = 5.0
        self.queue.tick()
        refused = self.queue.get(job["id"])
        self.assertEqual(refused["state"], "queued")
        self.assertIn("мало места на диске: свободно 5.0 ГБ", refused["error"])

    def test_stop_and_resume(self):
        job = self.queue.submit(GPU)
        queued = self.queue.submit({**GPU, "name": "gpu-waiting"})
        self.assertEqual(self.queue.stop(queued["id"])["state"], "stopped")  # a queued job stops at once
        self.queue.tick()
        running = self.queue.get(job["id"])
        self.assertEqual(self.queue.stop(job["id"])["state"], "stopping")
        self.assertEqual(self.killed, [running["pid"]])
        self.launcher.calls[0][2].code = 1  # the process ends
        self.queue.tick()
        stopped = self.queue.get(job["id"])
        self.assertEqual((stopped["state"], stopped["pid"]), ("stopped", None))
        with self.assertRaises(jobs.JobError):
            self.queue.stop(job["id"])
        self.assertEqual(self.queue.resume(job["id"])["state"], "queued")
        self.queue.tick()
        again = self.queue.get(job["id"])
        self.assertEqual((again["state"], again["attempts"], again["id"]), ("running", 2, job["id"]))
        with self.assertRaises(jobs.JobError):
            self.queue.resume(job["id"])


class AtomicTest(unittest.TestCase):
    """PLAN_REVIEW_FIXES.md, Задача 8 (REVIEW.md, findings 3 and 12): the transitions of a job are conditional on its
    state, so two schedulers on one registry launch it once, a stop during the launch ends the new process, a failed
    launch fails the job once, and a job whose process still runs is not resumed."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.killed = []

    def tearDown(self):
        self.temp.cleanup()

    def queue(self, launcher):
        return jobs.Queue(root=self.root, disk_probe=lambda path: 100.0, launcher=launcher,
                          killer=lambda pid, created: self.killed.append(pid))

    def submit(self, queue, name="atomic"):
        return queue.submit({**DEMO, "name": name, "output": f"outputs/nir4/runs/{name}"})

    def test_two_schedulers_launch_a_job_once(self):
        launches = []
        second = self.queue(lambda command, log, env: launches.append(2) or FakeProcess())

        def first_launcher(command, log, env):
            launches.append(1)
            second.tick()  # the other scheduler ticks while the first one launches
            return FakeProcess()
        first = self.queue(first_launcher)
        job = self.submit(first)
        first.tick()
        self.assertEqual(launches, [1])
        self.assertEqual(first.get(job["id"])["state"], "running")

    def test_two_schedulers_in_two_threads(self):
        """PLAN_REVIEW_FIXES.md, Задача 24: two schedulers tick at once in two threads, both pass the check of the card
        and the disk (held back by a delay), and only one of them takes the job."""
        import threading
        import time
        launches, barrier = [], threading.Barrier(2)
        queues = [self.queue(lambda command, log, env, n=n: launches.append(n) or FakeProcess()) for n in (1, 2)]
        for queue in queues:
            refusal = queue.refusal

            def slow(job, refusal=refusal):
                barrier.wait(timeout=10)  # both schedulers read the job as queued and check it at once
                time.sleep(0.2)
                return refusal(job)
            queue.refusal = slow
        job = self.submit(queues[0])
        threads = [threading.Thread(target=queue.tick) for queue in queues]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        self.assertEqual(len(launches), 1, launches)
        self.assertEqual(queues[0].get(job["id"])["state"], "running")
        self.assertEqual(queues[0].get(job["id"])["attempts"], 1)

    def test_a_repeated_stop_ends_a_living_process_again(self):
        """PLAN_REVIEW_FIXES.md, Задача 24: «Остановить» on a stopping job whose process is still alive ends it again;
        once the process has ended, nothing is ended."""
        process = FakeProcess()
        queue = self.queue(lambda command, log, env: process)
        job = self.submit(queue)
        queue.tick()
        self.assertEqual(queue.stop(job["id"])["state"], "stopping")
        self.assertEqual(len(self.killed), 1)
        self.assertEqual(queue.stop(job["id"])["state"], "stopping")  # the process outlived the first ending
        self.assertEqual(len(self.killed), 2)
        process.code = 1
        queue.stop(job["id"])
        self.assertEqual(len(self.killed), 2)

    def test_a_stop_during_the_launch_ends_the_new_process(self):
        holder = {}

        def launcher(command, log, env):
            self.assertEqual(holder["queue"].stop(holder["id"])["state"], "stopping")  # taken, not launched yet
            holder["process"] = FakeProcess()
            return holder["process"]
        queue = holder["queue"] = self.queue(launcher)
        holder["id"] = self.submit(queue)["id"]
        queue.tick()
        job = queue.get(holder["id"])
        self.assertEqual((job["state"], job["pid"]), ("stopping", holder["process"].pid))
        self.assertEqual(self.killed, [holder["process"].pid])
        holder["process"].code = 1  # the process is ended
        queue.tick()
        self.assertEqual(queue.get(holder["id"])["state"], "stopped")

    def test_a_failed_launch_fails_the_job_once(self):
        calls = []

        def launcher(command, log, env):
            calls.append(command)
            raise OSError("нет такого интерпретатора")
        queue = self.queue(launcher)
        job = self.submit(queue)
        for _ in range(3):
            queue.tick()
        failed = queue.get(job["id"])
        self.assertEqual((failed["state"], failed["attempts"], len(calls)), ("failed", 1, 1))
        self.assertIn("нет такого интерпретатора", failed["error"])
        log = (self.root / failed["log"]).read_text(encoding="utf-8")
        self.assertEqual(log.count("попытка"), 1)

    def test_no_resume_while_the_process_runs(self):
        queue = self.queue(lambda command, log, env: FakeProcess())
        job = self.submit(queue)
        queue.tick()
        queue.update(job["id"], state="stopped")  # shown stopped while its process still runs (the race of the review)
        with self.assertRaisesRegex(jobs.JobError, "ещё работает"):
            queue.resume(job["id"])
        queue.processes[job["id"]].code = 0
        self.assertEqual(queue.resume(job["id"])["state"], "queued")

    def test_a_launch_interrupted_by_the_end_of_the_server(self):
        queue = self.queue(lambda command, log, env: FakeProcess())
        job = self.submit(queue)
        queue.update(job["id"], state="starting")
        queue.tick()
        self.assertEqual(queue.get(job["id"])["state"], "starting")  # another scheduler may be launching it
        with queue.connect() as db:
            db.execute("UPDATE jobs SET updated_utc = ? WHERE id = ?", ("2026-10-08T00:00:00+00:00", job["id"]))
        queue.tick()
        stuck = queue.get(job["id"])
        self.assertEqual((stuck["state"], stuck["error"]), ("failed", jobs.INTERRUPTED))
        self.assertEqual(queue.resume(job["id"])["state"], "queued")


class RestartTest(unittest.TestCase):
    """PLAN_REVIEW_FIXES.md, Задача 7 (REVIEW.md, finding 2): after the server is started again the process of a running
    job is known by its pid and its creation time; a process that only has the pid is not the job's and is not ended."""

    def setUp(self):
        import subprocess
        import sys
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.created = jobs.process_created(self.other.pid)
        first = jobs.Queue(root=self.root, launcher=FakeLauncher(), killer=lambda pid, created: None,
                           disk_probe=lambda path: 100.0)
        self.job = first.submit({**DEMO, "name": "restart", "output": "outputs/nir4/runs/restart"})
        first.tick()
        self.assertEqual(first.get(self.job["id"])["state"], "running")

    def tearDown(self):
        self.other.kill()
        self.other.wait()
        self.temp.cleanup()

    def again(self, pid, created):
        """The server started again: a new queue without the process objects of the former one."""
        queue = jobs.Queue(root=self.root, disk_probe=lambda path: 100.0, launcher=FakeLauncher())
        queue.update(self.job["id"], state="running", pid=pid, pid_created=created)
        return queue

    def test_creation_time(self):
        self.assertIsNotNone(self.created)
        self.assertTrue(jobs.alive(self.other.pid, self.created))
        self.assertFalse(jobs.alive(self.other.pid, self.created + 1))
        self.assertFalse(jobs.alive(self.other.pid, None))
        self.assertFalse(jobs.kill_tree(self.other.pid, self.created + 1))
        self.assertIsNone(self.other.poll())

    def test_another_process_with_the_pid_is_not_the_job(self):
        queue = self.again(self.other.pid, self.created + 1)  # the pid of the job, now taken by another process
        queue.tick()
        job = queue.get(self.job["id"])
        self.assertEqual((job["state"], job["error"], job["pid"]), ("failed", jobs.LOST, None))
        queue = self.again(self.other.pid, self.created + 1)
        stopped = queue.stop(self.job["id"])
        self.assertEqual((stopped["state"], stopped["error"]), ("failed", jobs.LOST))
        self.assertIsNone(self.other.poll())  # nothing was ended

    def test_the_process_of_the_job_is_known_and_stopped(self):
        queue = self.again(self.other.pid, self.created)
        queue.tick()
        self.assertEqual(queue.get(self.job["id"])["state"], "running")
        self.assertEqual(queue.stop(self.job["id"])["state"], "stopping")
        self.assertIsNotNone(self.other.wait(timeout=30))
        queue.tick()
        self.assertEqual(queue.get(self.job["id"])["state"], "stopped")

    def test_a_row_of_the_former_schema(self):
        import sqlite3
        old = self.root / "old"
        (old / jobs.DB).parent.mkdir(parents=True)
        columns = {k: v for k, v in jobs.COLUMNS.items() if k != "pid_created"}
        with sqlite3.connect(old / jobs.DB) as db:
            db.execute(f"CREATE TABLE jobs ({', '.join(f'{k} {v}' for k, v in columns.items())})")
            row = {**{k: None for k in columns}, "id": "j1", "kind": "pipeline", "state": "running",
                   "settings": json.dumps(settings.normalize({**DEMO, "name": "old", "output": "outputs/nir4/runs/old"})),
                   "output": "outputs/nir4/runs/old", "pid": self.other.pid, "needs_gpu": 0, "attempts": 1,
                   "progress": "{}", "log": "outputs/nir4/logs/j1.log", "created_utc": jobs.now()}
            db.execute(f"INSERT INTO jobs ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})", tuple(row.values()))
        db.close()
        queue = jobs.Queue(root=old, disk_probe=lambda path: 100.0, launcher=FakeLauncher())
        self.assertIsNone(queue.get("j1")["pid_created"])
        queue.tick()
        job = queue.get("j1")
        self.assertEqual((job["state"], job["error"]), ("failed", jobs.LOST))
        self.assertIsNone(self.other.poll())  # the pid without the time: not the job's, not ended


@unittest.skipUnless(HAS_NATASHA, "natasha not installed")
class RealProcessTest(unittest.TestCase):
    """The stub on the demonstration corpus, as a real separate process (no GPU)."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.queue = jobs.Queue(root=self.root)

    def tearDown(self):
        for job in self.queue.jobs():
            if job["state"] in ("running", "stopping") and job["pid"]:
                jobs.kill_tree(job["pid"], job["pid_created"])
        self.temp.cleanup()

    def test_a_job_runs_to_the_end(self):
        job = self.queue.submit(DEMO, until="test")
        done = wait(self.queue, job["id"], ("complete", "failed"))
        self.assertEqual(done["state"], "complete", done["error"])
        self.assertEqual((done["exit_code"], done["checkpoint"], done["stage"]), (0, "test", None))
        self.assertEqual(done["progress"]["generate"], {"done": 11, "total": 11, "seconds": done["progress"]["generate"]
                         ["seconds"], "eta_seconds": None})  # research/NIR4.md §4.4, Задача 16
        log = (self.root / done["log"]).read_text(encoding="utf-8")
        self.assertIn(f"задача {job['id']}: прогон outputs/nir4/runs/demo", log)
        self.assertIn("test: завершён", log)
        self.assertEqual(json.loads((self.root / "outputs/nir4/runs/demo/test/stage.json").read_text(
            encoding="utf-8"))["status"], "complete")

    @needs.udpipe
    def test_stop_and_resume_continue_from_the_checkpoints(self):
        job = self.queue.submit(DEMO, until="minimize")
        self.queue.tick()
        run = pipeline.Run(self.queue.get(job["id"])["settings"], self.root)
        deadline = time.time() + 120
        while not (run.stage("generate").manifest or {}).get("status") == "complete" and time.time() < deadline:
            time.sleep(0.5)
        self.queue.stop(job["id"])
        stopped = wait(self.queue, job["id"], ("stopped",), 60)
        self.assertNotEqual((run.stage("minimize").manifest or {}).get("status"), "complete")
        generate = run.stage("generate").manifest
        self.queue.resume(job["id"])
        done = wait(self.queue, job["id"], ("complete", "failed"))
        self.assertEqual(done["state"], "complete", done["error"])
        self.assertEqual(done["attempts"], 2)
        self.assertEqual(run.stage("generate").manifest["finished_utc"], generate["finished_utc"])  # not repeated
        self.assertEqual(stopped["id"], done["id"])
        log = (self.root / done["log"]).read_text(encoding="utf-8")
        self.assertEqual(len(re.findall(r"== задача .*попытка", log)), 2)


if __name__ == "__main__":
    unittest.main()
