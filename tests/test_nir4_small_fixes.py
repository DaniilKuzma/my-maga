"""Small fixes of the third review (THIRD_REVIEW.md, finding 9; PLAN_NIR4_FINISH.md, Задача 4, item 9).

fold() drops the dots and spaces at the end of a component on Windows; prepare_model checks config.json before any
weights and takes the weights of the root of the repository only; guard_explanation explains a code of a detector on
the first call; the page of the queue shows «—» for an unknown count; the long status of a chain wraps; a command of
scripts/review2.py with --register refuses before writing over a result file an addenda entry pins, and case-scan
--broad --register counts like the other commands.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from nir4 import jobs, pipeline, registry, settings
from scripts import review2
from tests.test_nir4_custom import SPEC, FakeHub, FastTokenizer, Sandbox

ROOT = pipeline.ROOT
DEMO = json.loads((ROOT / "nir4/data/demo_settings.json").read_text(encoding="utf-8"))


class FreeSpaceTest(unittest.TestCase):
    """The threshold min_free_disk_gb of the settings reaches the parse cache (it used to keep the 20 GB of NIR-3)."""

    def test_the_threshold_of_the_settings(self):
        from nir3 import parse_cache
        s = settings.normalize({**DEMO, "min_free_disk_gb": 1, "profile": "P-base"})
        with mock.patch.object(parse_cache, "free_gb", return_value=5.0):
            parser, _ = pipeline.engines(s)
            self.assertEqual(parser.disk.min_free_gb, 1)
            with self.assertRaises(parse_cache.DiskSpaceError):
                pipeline.engines({**s, "min_free_disk_gb": 6})
            with self.assertRaises(parse_cache.DiskSpaceError):
                pipeline.cached_parser()  # without settings: the 20 GB of NIR-3


class FoldTest(unittest.TestCase):
    def test_windows_drops_dots_and_spaces_at_the_end_of_a_component(self):
        for path in ("outputs/nir4/cache./x", "outputs/nir4/cache /x", "outputs/nir4/Cache. ./x"):
            self.assertEqual(settings.fold(path, windows=True), "outputs/nir4/cache/x", path)
        self.assertEqual(settings.fold("outputs/nir4/runs/../x", windows=True), "outputs/nir4/runs/../x")
        self.assertEqual(settings.fold("outputs/nir4/cachex/y", windows=True), "outputs/nir4/cachex/y")

    def test_the_reserved_directories(self):
        if settings.os.name != "nt":
            self.skipTest("the rule of the file system of Windows")
        for output in ("outputs/nir4/cache./x", "outputs/nir4/cache /x", "outputs/nir4/logs./x"):
            with self.subTest(output=output), self.assertRaises(settings.SettingsError):
                settings.normalize({**DEMO, "output": output})
        self.assertEqual(settings.normalize({**DEMO, "output": "outputs/nir4/runs/demo"})["output"],
                         "outputs/nir4/runs/demo")


class PrepareModelTest(Sandbox):
    def test_the_architecture_before_the_weights(self):
        hub = FakeHub(architectures=("BertForMaskedLM",))
        with self.assertRaisesRegex(registry.RegistryError, "только AutoModelForQuestionAnswering"):
            registry.prepare_model(SPEC, fetch=hub.fetch, listing=hub.listing)
        self.assertEqual(hub.fetched, ["config.json"])

    def test_the_weights_of_the_root_only(self):
        hub = FakeHub()
        hub.files.update({"checkpoint-500/model.safetensors": "old weights", "onnx/model.safetensors": "onnx"})
        with mock.patch("transformers.AutoTokenizer", FastTokenizer):
            record = registry.prepare_model(SPEC, fetch=hub.fetch, listing=hub.listing)
        self.assertEqual(sorted(record["files"]), ["README.md", "config.json", "model.safetensors", "tokenizer.json"])
        self.assertEqual(hub.fetched[0], "config.json")
        self.assertNotIn("checkpoint-500/model.safetensors", hub.fetched)


class ExplanationTest(unittest.TestCase):
    def test_the_first_call(self):
        """In a fresh interpreter: the first call explains a code of a detector, as the second does."""
        import subprocess
        import sys
        code = ("from nir4 import pipeline; a = pipeline.guard_explanation('coordination_split'); "
                "b = pipeline.guard_explanation('coordination_split'); print(bool(a) and a == b)")
        done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(done.stdout.strip(), "True", done.stderr[-500:])


class PagesTest(unittest.TestCase):
    def test_an_unknown_count_on_the_page_of_the_queue(self):
        from fastapi.testclient import TestClient
        from nir4.web import create_app
        with tempfile.TemporaryDirectory() as temp:
            queue = jobs.Queue(root=temp, gpu_probe=lambda: None, disk_probe=lambda path: 100.0)
            job = queue.submit(DEMO)
            queue.update(job["id"], progress={"read": {"done": 0, "total": None}, "report": {"done": None,
                                                                                           "total": None}})
            with TestClient(create_app(queue, run_scheduler=False), base_url="http://127.0.0.1") as client:
                page = client.get("/").text
        self.assertIn("read 0/—", page)
        self.assertNotIn("None", page)

    def test_the_long_status_wraps(self):
        chain = (ROOT / "nir4/web/templates/chain.html").read_text(encoding="utf-8")
        self.assertIn('<p class="muted wrap">Статус: <code>{{ v.status }}</code>', chain)
        self.assertIn(".wrap, .wrap code { overflow-wrap: anywhere; }",
                      (ROOT / "nir4/web/static/style.css").read_text(encoding="utf-8"))


class RegisterTest(unittest.TestCase):
    def test_a_pinned_result_is_not_written_over(self):
        before = (ROOT / "outputs/nir4/finish/case_scan.json").read_bytes()
        for argv in (["case-scan", "--register"], ["case-scan", "--broad", "--register"], ["mutations", "--register"]):
            with self.subTest(argv=argv), mock.patch.object(review2, "case_scan") as scan, \
                    mock.patch.object(review2, "case_broad") as broad, mock.patch.object(review2, "mutations") as mut:
                with self.assertRaisesRegex(SystemExit, "уже закреплён записью addenda"):
                    review2.main(argv)
                self.assertFalse(scan.called or broad.called or mut.called)
        self.assertEqual((ROOT / "outputs/nir4/finish/case_scan.json").read_bytes(), before)

    def test_broad_with_register_counts(self):
        """A file no entry pins: case-scan --broad --register counts (case_broad), then registers."""
        counted = {"decision": {}, "broad_reading": {}}
        with mock.patch.object(review2, "pinned_files", return_value=set()), \
                mock.patch.object(review2, "case_broad", return_value=counted) as broad, \
                mock.patch.object(review2, "case_summary", return_value={"n": 1}), \
                mock.patch.object(review2, "addendum") as added, mock.patch("builtins.print"):
            review2.main(["case-scan", "--broad", "--register"])
        self.assertTrue(broad.called)
        self.assertEqual(added.call_args.args[:2], ("correction", "case_guard-2"))


if __name__ == "__main__":
    unittest.main()
