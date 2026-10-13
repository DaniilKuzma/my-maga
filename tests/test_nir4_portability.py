"""Portability of the complex (second review, finding 12; PLAN_SECOND_REVIEW.md, Задача 18): the process of a job known
without /proc (macOS, BSD: `ps -o lstart=`), the card checked is the one CUDA_VISIBLE_DEVICES makes visible (an index
or a UUID), the reserved directories and the directories of jobs compared without case where the file system ignores
it, the commands of the documents for POSIX accepted by their test. Windows and Linux keep their ways."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from nir4 import jobs, pipeline, settings

ROOT = pipeline.ROOT
DEMO = json.loads((ROOT / "nir4/data/demo_settings.json").read_text(encoding="utf-8"))
WINDOWS_CASE = lambda path: path.lower().replace("/", "\\")  # noqa: E731 — os.path.normcase of Windows


def done(stdout, code=0):
    return subprocess.CompletedProcess([], code, stdout=stdout, stderr="")


class ProcessTest(unittest.TestCase):
    def test_ps_started(self):
        self.assertEqual(jobs.ps_started(7, run=lambda *a, **k: done("S    Mon Oct 12 18:30:00 2026\n")),
                         "Mon Oct 12 18:30:00 2026")
        self.assertEqual(jobs.ps_started(7, run=lambda *a, **k: done("Ss+  Tue Oct 13  9:05:01 2026\n")),
                         "Tue Oct 13 9:05:01 2026")
        self.assertIsNone(jobs.ps_started(7, run=lambda *a, **k: done("Z    Mon Oct 12 18:30:00 2026\n")))  # zombie
        self.assertIsNone(jobs.ps_started(7, run=lambda *a, **k: done("", 1)))  # no such process

        def missing(*args, **kwargs):
            raise FileNotFoundError("ps")
        self.assertIsNone(jobs.ps_started(7, run=missing))

    def test_without_proc_the_job_is_known_by_ps(self):
        """macOS: no /proc — the start time of ps identifies the process; a process with another start is not the
        job's, so a stop does not end it."""
        fake_path = mock.Mock(return_value=mock.Mock(exists=mock.Mock(return_value=False)))
        with mock.patch.object(jobs.os, "name", "posix"), mock.patch.object(jobs, "Path", fake_path), \
                mock.patch.object(jobs, "ps_started", lambda pid: "Mon Oct 12 18:30:00 2026"):
            self.assertEqual(jobs.process_created(4321), "Mon Oct 12 18:30:00 2026")
            self.assertTrue(jobs.alive(4321, "Mon Oct 12 18:30:00 2026"))
            self.assertFalse(jobs.alive(4321, "Mon Oct 12 18:29:59 2026"))

    def test_kill_tree_ends_a_group_only_when_the_job_leads_it(self):
        """POSIX (second review, Задача 21, the first CI run on Linux): a job launched with start_new_session leads its
        group, and the group is ended; a process in another group — in the group of this process above all — is ended
        alone, so the server or the test runner with its shell is not."""
        for group, own, expected in ((4321, 99, "killpg"), (77, 99, "kill"), (4321, 4321, "kill")):
            calls = []
            with mock.patch.object(jobs.os, "name", "posix"), mock.patch.object(jobs, "alive", lambda p, c: True), \
                    mock.patch.object(jobs.os, "getpgid", lambda pid: group, create=True), \
                    mock.patch.object(jobs.os, "getpgrp", lambda: own, create=True), \
                    mock.patch.object(jobs.os, "killpg", lambda g, s: calls.append(("killpg", g)), create=True), \
                    mock.patch.object(jobs.os, "kill", lambda p, s: calls.append(("kill", p))):
                self.assertTrue(jobs.kill_tree(4321, "t"))
            self.assertEqual(calls, [(expected, 4321)], (group, own))

    def test_this_process_on_this_system(self):
        self.assertIsNotNone(jobs.process_created(os.getpid()))
        self.assertTrue(jobs.alive(os.getpid(), jobs.process_created(os.getpid())))


ROWS = [{"index": "0", "uuid": "GPU-aaaa-0000", "gpu": "A"}, {"index": "1", "uuid": "GPU-bbbb-1111", "gpu": "B"}]


class VisibleCardTest(unittest.TestCase):
    def test_visible_card(self):
        cases = [(None, "A"), ("1", "B"), ("1,0", "B"), ("0", "A"), ("GPU-bbbb", "B"), ("GPU-bbbb-1111", "B"),
                 ("", None), ("-1", None), ("7", None), ("GPU-cccc", None)]
        for visible, expected in cases:
            with self.subTest(visible=visible):
                row = pipeline.visible_card(ROWS, visible)
                self.assertEqual(row["gpu"] if row else None, expected)

    def test_gpu_state_reads_the_visible_card(self):
        cards = ("0, GPU-aaaa-0000, A, 11000, 12000, 90, 610\n"
                 "1, GPU-bbbb-1111, B, 1000, 24000, 5, 610\n")
        apps = "100, GPU-aaaa-0000\n101, GPU-aaaa-0000\n102, GPU-bbbb-1111\n"

        def run(command, **kwargs):
            return done(apps if "--query-compute-apps=pid,gpu_uuid" in command else cards)
        with mock.patch.object(pipeline.subprocess, "run", run):
            first = pipeline.gpu_state({})
            second = pipeline.gpu_state({"CUDA_VISIBLE_DEVICES": "1"})
            none = pipeline.gpu_state({"CUDA_VISIBLE_DEVICES": ""})
        self.assertEqual((first["gpu"], first["memory_free_mib"], first["processes"], first["index"]), ("A", 1000, 2, 0))
        self.assertEqual((second["gpu"], second["memory_free_mib"], second["processes"], second["index"]),
                         ("B", 23000, 1, 1))
        self.assertIsNone(none)
        with mock.patch.object(pipeline.subprocess, "run", run), \
                mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}):
            s = settings.normalize({**DEMO, "model": "mbert_squad1", "device": "cuda"})
            self.assertEqual(pipeline.require_gpu(s, 20000)["gpu"], "B")  # the threshold on the visible card
            with self.assertRaisesRegex(pipeline.PipelineError, "свободно 23000 МиБ"):
                pipeline.require_gpu(s, 23001)


class CaseTest(unittest.TestCase):
    def test_reserved_directories_without_case(self):
        with mock.patch.object(settings.os.path, "normcase", WINDOWS_CASE):
            for output in ("outputs/nir4/Cache/x", "outputs/nir4/LOGS/x", "outputs/nir4/cache/x"):
                with self.subTest(output=output):
                    with self.assertRaisesRegex(settings.SettingsError, "заняты кэшем и журналами"):
                        settings.normalize({**DEMO, "output": output})
            self.assertEqual(settings.normalize({**DEMO, "output": "outputs/nir4/runs/Mine"})["output"],
                             "outputs/nir4/runs/Mine")  # the case of a valid path is kept
        with self.assertRaises(settings.SettingsError):  # this system: at least the lower case is refused
            settings.normalize({**DEMO, "output": "outputs/nir4/cache/x"})

    def test_jobs_of_one_directory_in_other_case(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(settings.os.path, "normcase", WINDOWS_CASE):
            queue = jobs.Queue(root=Path(temp), gpu_probe=lambda: None, disk_probe=lambda p: 100.0)
            queue.submit({**DEMO, "name": "a", "output": "outputs/nir4/runs/a"})
            with self.assertRaisesRegex(jobs.JobError, "занят задачей"):
                queue.submit({**DEMO, "name": "b", "output": "outputs/nir4/RUNS/A"})

    def test_former_settings_are_the_same(self):
        self.assertEqual(settings.fold("outputs/nir4/runs/demo"), os.path.normcase("outputs/nir4/runs/demo")
                         .replace("\\", "/"))


class DocumentsTest(unittest.TestCase):
    def test_both_interpreters(self):
        from tests import test_nir4_docs as docs
        for word in ("python", ".venv\\Scripts\\python.exe", ".venv/bin/python"):
            self.assertTrue(docs.INTERPRETER.match(word), word)
        lines = docs.code_lines(docs.text("user_guide.md"))
        self.assertTrue(any(line.startswith(".venv/bin/python") for line in lines))
        self.assertTrue(any(line.startswith(".venv\\Scripts\\python.exe") for line in lines))
        self.assertIn(".venv/bin/python", (ROOT / "TESTING.md").read_text(encoding="utf-8"))
        self.assertIn("Python 3.12.1", (ROOT / "TESTING.md").read_text(encoding="utf-8"))
        self.assertIn("Python 3.12.1", (ROOT / "README.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
