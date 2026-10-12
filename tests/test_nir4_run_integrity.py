"""The integrity of a run of the complex and of its continuation (second review, finding 10; PLAN_SECOND_REVIEW.md,
Задача 16): one process in a run directory (<run>/run.lock), the cut lines of the five appended files of search and
minimize, stage.json read while it is replaced, the fields of a choice given a list or an object, review.cap_per_group
without an upper bound, the labels against the opened key, the inputs of a complete stage and the order of the stages
in `verify`."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from nir4 import jobs, pipeline, reading, review, settings
from scripts import nir4 as cli
from scripts.audit_sberquad import digest
from tests import needs
from tests.test_nir4_chains import BASE, CHAINS, HAS_NATASHA, HAS_UDPIPE

ROOT = pipeline.ROOT
HOLD = ("import os, sys; sys.path.insert(0, {root!r}); from nir4 import pipeline; "
        "lock = pipeline.RunLock({directory!r}).acquire(); print('locked', os.getpid(), flush=True); sys.stdin.read()")


def call(argv, root):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = cli.main(argv, root=root)
    return code, out.getvalue(), err.getvalue()


class Holder:
    """Another process that holds the lock of a run directory until it is closed."""

    def __init__(self, directory):
        self.process = subprocess.Popen([sys.executable, "-c", HOLD.format(root=str(ROOT), directory=str(directory))],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        word, _, self.pid = self.process.stdout.readline().strip().partition(" ")
        if word != "locked":  # the pid of the interpreter itself (the launcher of .venv on Windows is its parent)
            raise RuntimeError("the holder did not take the lock")

    def close(self):
        self.process.stdin.close()
        self.process.wait(timeout=30)
        self.process.stdout.close()


class LockTest(unittest.TestCase):
    def test_a_second_process_is_refused(self):
        s = settings.normalize({**BASE, "name": "locked"})
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = pipeline.Run(s, root)
            holder = Holder(run.dir)
            try:
                pid = holder.pid
                self.assertEqual(pipeline.lock_holder(run.dir), pid)
                with self.assertRaisesRegex(pipeline.PipelineError, f"занят другим процессом \\(pid {pid}\\)"):
                    pipeline.run_stages(s, "generate", root=root)
                self.assertFalse((run.dir / "settings.json").exists())  # nothing written under the lock of another
                path = root / "settings.json"
                path.write_text(json.dumps({**BASE, "name": "locked"}), encoding="utf-8")
                code, _, err = call(["run", str(path), "--until", "generate", "--root", str(root)], root)
                self.assertEqual(code, 1)
                self.assertIn(f"pid {pid}", err)
                self.assertNotIn("Traceback", err)
                queue = jobs.Queue(root=root, gpu_probe=lambda: None, disk_probe=lambda p: 100.0,
                                   launcher=lambda *a: self.fail("a job started on a locked run"))
                job = queue.submit(s)
                queue.tick()
                job = queue.get(job["id"])
                self.assertEqual(job["state"], "queued")
                self.assertIn(f"занят другим процессом (pid {pid})", job["error"])
            finally:
                holder.close()
            self.assertIsNone(pipeline.lock_holder(run.dir))
            with run.locked():  # free again; the lock file is no record of the run
                run.open()
            self.assertEqual(sorted(p.name for p in run.dir.iterdir()), ["run.lock", "settings.json"])

    def test_the_lock_is_given_back(self):
        s = settings.normalize({**BASE, "name": "again"})
        with tempfile.TemporaryDirectory() as temp:
            run = pipeline.Run(s, temp)
            with self.assertRaises(RuntimeError):
                with run.locked():
                    raise RuntimeError("остановка")
            with run.locked():
                self.assertIsNotNone(pipeline.RunLock(run.dir).holder())


@unittest.skipUnless(HAS_NATASHA and HAS_UDPIPE, "natasha or ufal.udpipe not installed")
@needs.udpipe
class CutLinesTest(unittest.TestCase):
    def test_a_cut_line_in_each_file_is_continued(self):
        """A process that died in the middle of a line of any of the five appended files of search and minimize: the
        continuation drops the cut line and the lines of the unfinished question and reaches the end with the records
        of the run without a stop."""
        files = {"search": ("searches.jsonl", "states.jsonl", "spaces.jsonl"),
                 "minimize": ("minimizations.jsonl", "minimal_states.jsonl")}
        with tempfile.TemporaryDirectory() as temp:
            pipeline.run_stages(CHAINS, "minimize", root=Path(temp) / "a")
            whole = pipeline.Run(CHAINS, Path(temp) / "a").dir
            for stage, names in files.items():
                for name in names:
                    with self.subTest(file=name):
                        run = pipeline.Run(CHAINS, Path(temp) / f"b-{name}").open()
                        pipeline.generate(run)
                        pipeline.test(run)
                        if stage == "minimize":
                            pipeline.search_stage(run)
                        function = pipeline.search_stage if stage == "search" else pipeline.minimize_stage
                        target = "build_space" if stage == "search" else "minimize_question"
                        original, calls = getattr(pipeline, target), {"n": 0}

                        def once(*args, original=original, calls=calls):
                            calls["n"] += 1
                            if calls["n"] == 2:
                                raise RuntimeError("остановка процесса")
                            return original(*args)
                        with mock.patch.object(pipeline, target, once):
                            with self.assertRaisesRegex(RuntimeError, "остановка"):
                                function(run)
                        with open(run.dir / stage / name, "ab") as stream:
                            stream.write(b'{"input_index": 0, "cut')
                        function(run)
                        for other in names:
                            self.assertEqual((run.dir / stage / other).read_bytes(),
                                             (whole / stage / other).read_bytes(), other)
                        if stage == "search":
                            pipeline.minimize_stage(run)
                        for other in files["minimize"]:
                            self.assertEqual((run.dir / "minimize" / other).read_bytes(),
                                             (whole / "minimize" / other).read_bytes(), other)

    def test_keep_lines_drops_a_cut_line(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "x.jsonl"
            path.write_text('{"input_index": 1}\n{"input_index": 2}\n{"input_index": 0, "cu', encoding="utf-8")
            self.assertEqual(pipeline.keep_lines(path, lambda r: r["input_index"] < 2), ['{"input_index": 1}'])


class StageReadTest(unittest.TestCase):
    def test_retries_on_permission_error(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "stage.json"
            path.write_text('{"status": "partial"}', encoding="utf-8")
            real, calls = Path.read_text, {"n": 0}

            def flaky(self, *args, **kwargs):
                calls["n"] += 1
                if calls["n"] <= 2:
                    raise PermissionError(13, "доступ запрещён")
                return real(self, *args, **kwargs)
            with mock.patch.object(Path, "read_text", flaky):
                self.assertEqual(pipeline.read_json(path), {"status": "partial"})
            self.assertEqual(calls["n"], 3)

    def test_read_while_replaced(self):
        """A reader of stage.json while another thread replaces it atomically: no PermissionError comes out."""
        s = settings.normalize({**BASE, "name": "readers"})
        with tempfile.TemporaryDirectory() as temp:
            run = pipeline.Run(s, temp).open()
            stage = run.stage("generate")
            stage.manifest = {"status": "partial", "settings_sha256": run.sha256, "inputs": {}, "code": {},
                              "progress": {"done": 0, "total": 10}}
            stage.write()
            stop, errors = threading.Event(), []

            def writer():
                number = 0
                while not stop.is_set():
                    number += 1
                    stage.manifest["progress"]["done"] = number
                    try:
                        stage.write()
                    except OSError as error:
                        errors.append(error)
            thread = threading.Thread(target=writer)
            thread.start()
            try:
                deadline = time.time() + 2
                reads = 0
                while time.time() < deadline:
                    self.assertEqual(run.stage("generate").manifest["status"], "partial")
                    reads += 1
            finally:
                stop.set()
                thread.join()
            self.assertGreater(reads, 50)
            self.assertEqual(errors, [])


class ChoiceFieldsTest(unittest.TestCase):
    FIELDS = ("model", "corpus", "kind", "chain_mode", "profile", "reader", "device")
    NESTED = {"generator": ("candidates", "positions", "casing", "parser_check", "locality", "attachment_guards")}
    LISTS = {"strategies": None, "generator": ("families", "guards")}

    def cases(self):
        for value in ([], {}, ["P-strict"], {"a": 1}):
            for field in self.FIELDS:
                yield field, {**BASE, field: value}
            for key in self.NESTED["generator"]:
                yield f"generator.{key}", {**BASE, "generator": {key: value}}
            yield "strategies", {**BASE, "strategies": [value]}
            for key in self.LISTS["generator"]:
                yield f"generator.{key}", {**BASE, "generator": {key: [value]}}

    def test_a_list_or_an_object_is_a_message(self):
        count = 0
        for field, raw in self.cases():
            with self.subTest(field=field, value=raw.get(field.split(".")[0])):
                with self.assertRaises(settings.SettingsError) as caught:
                    settings.normalize(raw)
                self.assertIn(f"поле `{field}`", str(caught.exception))
                count += 1
        self.assertEqual(count, 4 * (len(self.FIELDS) + 6 + 1 + 2))

    def test_command_line_and_queue(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for value in ([], {}):
                path = root / "bad.json"
                path.write_text(json.dumps({**BASE, "profile": value}), encoding="utf-8")
                code, _, err = call(["run", str(path), "--root", str(root)], root)
                self.assertEqual(code, 1)
                self.assertIn("поле `profile`", err)
                self.assertNotIn("Traceback", err)
                queue = jobs.Queue(root=root, gpu_probe=lambda: None, disk_probe=lambda p: 100.0)
                with self.assertRaisesRegex(settings.SettingsError, "поле `profile`"):
                    queue.submit({**BASE, "profile": value})

    def test_upload_page(self):
        from fastapi.testclient import TestClient
        from nir4.web import create_app
        with tempfile.TemporaryDirectory() as temp:
            queue = jobs.Queue(root=Path(temp), gpu_probe=lambda: None, disk_probe=lambda p: 50.0)
            with TestClient(create_app(queue, run_scheduler=False), base_url="http://127.0.0.1") as client:
                for field, raw in self.cases():
                    data = json.dumps(raw).encode("utf-8")
                    response = client.post("/runs/upload", headers={"HX-Request": "true"},
                                           files={"settings_file": ("x.json", data, "application/json")})
                    self.assertEqual(response.status_code, 200, (field, raw))
                    self.assertIn(f"поле `{field}`", response.text, field)


class CapTest(unittest.TestCase):
    @staticmethod
    def former(items, review_settings):
        """The selection before the bound (the loop over range(cap_per_group + 1))."""
        from collections import defaultdict
        groups = defaultdict(list)
        for state_id, item in items.items():
            groups[review.group_of(item)].append(state_id)
        total = lambda c: sum(min(c, len(keys)) for keys in groups.values())  # noqa: E731
        return max(c for c in range(review_settings["cap_per_group"] + 1)
                   if total(c) <= review_settings["new_labels_limit"])

    def test_large_cap_is_fast_and_the_same(self):
        rng = random.Random(16)
        for trial in range(200):
            items = {digest(f"{trial}-{i}"): {"corpus": "c", "length": rng.randint(1, 4),
                                              "generator_statuses": ["ALLOW"] * rng.randint(1, 3)}
                     for i in range(rng.randint(0, 40))}
            chosen = {"cap_per_group": rng.randint(1, 60), "new_labels_limit": rng.randint(1, 50), "order_seed": "s"}
            self.assertEqual(review.selection(items, chosen)[0], self.former(items, chosen), chosen)
        items = {digest(str(i)): {"corpus": "c", "length": 1 + i % 3, "generator_statuses": ["ALLOW"]}
                 for i in range(30)}
        started = time.perf_counter()
        cap, _, chosen = review.selection(items, {"cap_per_group": 10 ** 18, "new_labels_limit": 600,
                                                  "order_seed": "s"})
        self.assertLess(time.perf_counter() - started, 1.0)
        self.assertEqual(cap, 10 ** 18)  # every item kept: the cap stays cap_per_group, as before
        self.assertEqual(sum(len(k) for k in chosen.values()), 30)
        cap, _, _ = review.selection(items, {"cap_per_group": 10 ** 18, "new_labels_limit": 12, "order_seed": "s"})
        self.assertEqual(cap, 4)


@unittest.skipUnless(HAS_NATASHA and HAS_UDPIPE, "natasha or ufal.udpipe not installed")
@needs.udpipe
class LabelsAndVerifyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.s = settings.normalize({**BASE, "name": "labels", "kind": "single_step"})
        pipeline.run_stages(cls.s, "read", root=cls.root)
        cls.made = pipeline.Run(cls.s, cls.root)
        directory = cls.made.stage("packet").dir
        key = json.loads((directory / "key.json").read_text(encoding="utf8"))
        packet = pipeline.records_of(directory / "packet.jsonl")
        labels = [{"item": p["item"], "label": "sound", "move": None, "note": "", "reviewer": "assistant",
                   "independent": False, "packet_sha256": key["packet_sha256"]} for p in packet]
        (directory / "labels.jsonl").write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in labels),
                                                encoding="utf-8")
        review.open_key(directory)
        pipeline.run_stages(cls.s, "report", root=cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_1_intact(self):
        self.assertEqual(cli.verify(self.made), [])

    def test_2_labels_edited_after_the_key(self):
        path = self.made.stage("packet").dir / "labels.jsonl"
        before = path.read_bytes()
        rows = [json.loads(l) for l in before.decode("utf8").splitlines()]
        rows[0]["label"] = "defective_move"
        rows[0]["move"] = 1
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        try:
            with self.assertRaisesRegex(pipeline.PipelineError, "изменены после открытия ключа"):
                reading.read_stage(self.made)
            problems = cli.verify(self.made)
            self.assertTrue(any("изменены после открытия ключа" in p for p in problems), problems)
            self.assertTrue(any(p.startswith("read: вход") for p in problems), problems)  # read used the old labels
        finally:
            path.write_bytes(before)
        self.assertEqual(cli.verify(self.made), [])

    def test_3_changed_input_of_a_complete_stage(self):
        """generate made again with other outputs (its stage.json consistent with them): the complete stage test was
        made from the former ones, and verify says so."""
        generate = self.made.stage("generate")
        path = generate.dir / "checker.json"
        name = self.made.relative(path)
        before, manifest_before = path.read_bytes(), generate.path.read_bytes()
        path.write_bytes(before + b" ")
        generate.manifest["outputs"][name] = digest(path.read_bytes())
        generate.write()
        try:
            problems = cli.verify(self.made)
            self.assertEqual([p for p in problems if p.startswith("test:")],
                             [f"test: вход {name} изменился после этапа"])
            self.assertFalse(any(p.startswith("generate:") for p in problems))
        finally:
            path.write_bytes(before)
            generate.path.write_bytes(manifest_before)
        self.assertEqual(cli.verify(self.made), [])

    def test_4_complete_after_unfinished(self):
        packet = self.made.stage("packet")
        before = packet.path.read_bytes()
        packet.manifest["status"] = "partial"
        packet.write()
        try:
            problems = cli.verify(self.made)
            self.assertIn("read: этап завершён, а предыдущий этап packet — нет", problems)
            self.assertIn("report: этап завершён, а предыдущий этап packet — нет", problems)
        finally:
            packet.path.write_bytes(before)
        self.assertEqual(cli.verify(self.made), [])


class SchedulerErrorTest(unittest.TestCase):
    def test_a_pass_that_succeeds_clears_the_error(self):
        from nir4.web import app as app_module

        class Queue:
            calls = 0
            last_error = None

            def tick(self):
                Queue.calls += 1
                if Queue.calls == 1:
                    raise PermissionError("stage.json занят")

        queue, stop = Queue(), threading.Event()
        seen = []

        def watch():
            while not stop.is_set():
                seen.append(queue.last_error)
                if Queue.calls >= 3:
                    stop.set()
                time.sleep(0.005)
        watcher = threading.Thread(target=watch)
        watcher.start()
        app_module.scheduler(queue, 0.01, stop)
        watcher.join()
        self.assertIn("PermissionError: stage.json занят", seen)
        self.assertIsNone(queue.last_error)


if __name__ == "__main__":
    unittest.main()
