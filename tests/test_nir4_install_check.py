"""The clean installation (PLAN_NIR4.md, Задача 20; scripts/nir4_install_check.py; research/NIR4.md §24).

The three files of pins agree; pip freeze is compared with them; the summary of unittest is read; the demonstration
run gives the outputs of its reference, and the comparison with it finds a changed output and a missing stage, while a
changed code of a stage is a fact it reports (PLAN_NIR4_FINISH.md, Задача 3а); the stored result outputs/nir4/clean_install.json passed
and was made with the current files of pins; the jobs of the queue run with the interpreter of the server. The
installation itself is not repeated here (it needs the network or the cache of pip and some minutes).
"""
import copy
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from nir4 import jobs, settings
from tests import needs

ROOT = jobs.ROOT
sys.path.insert(0, str(ROOT))
from scripts import nir4_install_check as check  # noqa: E402
from scripts.audit_sberquad import digest  # noqa: E402


class PinsTest(unittest.TestCase):
    def test_the_three_files_agree(self):
        pinned = check.pins()
        self.assertEqual(pinned["torch"][0], "2.14.0+cu130")
        self.assertEqual(pinned["fastapi"], ("0.142.2", "requirements-web.txt"))
        self.assertEqual(pinned["pymorphy3"][1], "requirements-lock.txt")
        lines = sum(1 for f in check.PINS for l in (ROOT / f).read_text(encoding="utf-8").splitlines()
                    if "==" in l and not l.lstrip().startswith("#"))
        self.assertLessEqual(len(pinned), lines)

    def test_freeze_against_the_pins(self):
        pinned = {"torch": ("2.14.0+cu130", "a"), "jinja2": ("3.1.6", "b"), "python-multipart": ("0.0.32", "c")}
        freeze = "torch==2.14.0+cu130\nJinja2==3.1.5\nextra_package==1.0\n"
        result = check.compare_freeze(freeze, pinned)
        self.assertEqual(result["matched"], 1)
        self.assertEqual(result["mismatched"], {"jinja2": {"pinned": "3.1.6", "installed": "3.1.5"}})
        self.assertEqual((result["missing"], result["not_pinned"]), (["python-multipart"], ["extra-package"]))

    def test_summary_of_unittest(self):
        self.assertEqual(check.unittest_counts("...\nRan 823 tests in 951.431s\n\nOK (skipped=2)\n"),
                         {"ran": 823, "seconds": 951.431, "failures": 0, "errors": 0, "skipped": 2, "ok": True})
        failed = check.unittest_counts("Ran 5 tests in 1.0s\n\nFAILED (failures=1, errors=2, skipped=3)\n")
        self.assertEqual((failed["failures"], failed["errors"], failed["skipped"], failed["ok"]), (1, 2, 3, False))
        self.assertFalse(check.unittest_counts("Traceback ...")["ok"])
        verbose = ("test_a (tests.test_x.A.test_a) ... ok\n"
                   "test_b (tests.test_x.A.test_b) ... skipped 'CUDA not available'\n"
                   "test_c (test_y.B.test_c)\nA docstring ... skipped 'being made'\n")
        self.assertEqual(check.skipped_tests(verbose), ["test_y.B.test_c: being made",
                                                        "tests.test_x.A.test_b: CUDA not available"])


class CachesTest(unittest.TestCase):
    """PLAN_REVIEW_FIXES.md, Задача 17 (REVIEW.md, finding 13): the check is a new Python environment with the caches
    kept, and its result records which caches were present."""

    def test_the_caches_are_those_of_the_code(self):
        from nir1.second_parser import DEFAULT_MODEL
        from nir2 import data, extension, models
        from nir4 import pipeline, registry
        from scripts import audit_sberquad as audit
        caches = {name: (ROOT / directory, file and ROOT / file) for name, (directory, file) in check.CACHES.items()}
        self.assertEqual(caches["udpipe"], (DEFAULT_MODEL.parent, DEFAULT_MODEL))
        self.assertEqual(caches["sberquad_audit"], (data.CACHE, data.CACHE / f"train-{audit.REVISION}.parquet"))
        self.assertEqual(caches["parses"][0], pipeline.PARSE_CACHE)
        self.assertEqual(caches["weights_nir2"][0], models.CACHE)
        self.assertEqual(caches["weights_nir4"][0], registry.NEW_CACHE)
        self.assertEqual(caches["weights_trained"][0], (ROOT / extension.TRAINING["weights_dir"]).parent)

    def test_the_state_of_the_caches(self):
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            self.assertEqual({s["present"] for s in check.cache_state(project).values()}, {False})  # a clone
            self.assertEqual({s["entries"] for s in check.cache_state(project).values()}, {0})
            (project / ".cache/udpipe").mkdir(parents=True)
            (project / ".cache/udpipe/model.json").write_text("{}", encoding="utf-8")
            (project / ".cache/parses/abc").mkdir(parents=True)
            state = check.cache_state(project)
            self.assertEqual(state["udpipe"], {"path": ".cache/udpipe", "present": False, "entries": 1})  # no model
            self.assertEqual(state["parses"], {"path": ".cache/parses", "present": True, "entries": 1})
            (project / check.CACHES["udpipe"][1]).write_bytes(b"model")
            self.assertTrue(check.cache_state(project)["udpipe"]["present"])
        self.assertEqual(check.CHECK, "новое окружение Python при сохранённых кэшах")


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        self.reference = json.loads((ROOT / check.REFERENCE).read_text(encoding="utf-8"))

    def test_the_reference(self):
        """Made with the settings of the demonstration, every stage complete; the stages whose code changed since are a
        fact (Задача 3а), not a failure."""
        self.assertEqual(self.reference["settings"], settings.load(ROOT / check.DEMO))
        self.assertEqual(self.reference["settings_sha256"], settings.settings_sha256(settings.load(ROOT / check.DEMO)))
        self.assertEqual(sorted(self.reference["stages"]), sorted(check.STAGES))
        self.assertTrue(all(s["status"] == "complete" for s in self.reference["stages"].values()))
        self.assertLessEqual(set(check.stale_stages(self.reference)), set(check.STAGES))

    def test_comparison_with_the_reference(self):
        observed = copy.deepcopy(self.reference["stages"])
        self.assertEqual((check.compare_demo(observed, self.reference), check.code_changed(observed, self.reference)),
                         ([], []))
        name = next(iter(observed["read"]["outputs"]))
        observed["read"]["outputs"][name] = "0" * 64
        observed["search"]["code"] = {}
        observed["minimize"]["code"] = {"nir4/pipeline.py": "0" * 64}
        del observed["packet"]
        problems = check.compare_demo(observed, self.reference)
        self.assertEqual(problems, ["packet: этап не завершён", f"read: отличаются {name}"])
        self.assertEqual(check.code_changed(observed, self.reference), ["search", "minimize"])

    @unittest.skipUnless(importlib.util.find_spec("natasha") and importlib.util.find_spec("ufal"),
                         "natasha or ufal.udpipe not installed")
    @needs.udpipe  # the profile P-strict of the demonstration parses with UDPipe
    def test_the_demonstration_gives_its_outputs(self):
        """The demonstration run (the stub, every stage, a temporary root) gives the outputs of the reference."""
        with tempfile.TemporaryDirectory(prefix="nir4-reference-test-") as temp:
            code, output, _, records = check.demo_run(sys.executable, temp, Path(temp) / "demo.log")
            self.assertEqual(code, 0, output[-check.TAIL:])
        self.assertEqual(check.compare_demo(records, self.reference), [])
        self.assertEqual(list(records), list(check.STAGES))


class ResultTest(unittest.TestCase):
    @unittest.skipIf(os.environ.get(check.RUNNING) == "1", "идёт проверка установки: её результат ещё пишется")
    def test_the_stored_clean_installation(self):
        """The check of Задача 20 (a frozen basis of the protocol) and, once written, that of Задача 25."""
        for path in (check.RESULT, check.HANDOVER):
            if (ROOT / path).exists() or path == check.RESULT:
                with self.subTest(path=path.as_posix()):
                    self.stored(path)

    def stored(self, path):
        result = json.loads((ROOT / path).read_text(encoding="utf-8"))
        self.assertTrue(result["ok"])
        self.assertEqual(result["pins"], {f: digest((ROOT / f).read_bytes()) for f in check.PINS},
                         "файлы закреплений изменились: python scripts/nir4_install_check.py check")
        steps = result["steps"]
        self.assertTrue(steps["install"]["ok"] and steps["pip_check"]["ok"] and steps["freeze"]["ok"])
        self.assertEqual(steps["freeze"]["matched"], steps["freeze"]["pinned"])
        self.assertTrue(steps["tests"]["ok"])
        self.assertGreater(steps["tests"]["ran"], 800)
        self.assertTrue(steps["demo"]["equal"])
        self.assertEqual(steps["demo"]["stages"], list(check.STAGES))

    def test_the_queue_runs_the_interpreter_of_the_server(self):
        self.assertEqual(jobs.PYTHON, Path(sys.executable))
        with tempfile.TemporaryDirectory() as temp:
            self.assertEqual(jobs.Queue(root=temp).python, Path(sys.executable))


if __name__ == "__main__":
    unittest.main()
