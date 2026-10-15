"""The rule of tests/needs.py (REVIEW.md, finding 13; PLAN_REVIEW_FIXES.md, Задача 17; decision of the user 08.10.2026):
a test is skipped only because a file outside git is missing — every path the tests name through it is ignored by git
and not tracked, every command names a script of the project, the constants are those of the code."""
from pathlib import Path
import re
import subprocess
import unittest

from tests import needs

TESTS = Path(__file__).resolve().parent


def named_paths():
    """The paths of tests/needs.py and the literal paths the tests pass to needs.need / needs.require."""
    from nir2 import models
    paths = {needs.UDPIPE, needs.SBERQUAD, needs.SBERQUAD_SHA256, needs.QUALITY_RUN, needs.EXTENSION_SUITE,
             needs.EXTENSION_SOURCES_A, *needs.main_experiment_runs()}
    for name in [*models.MODELS, *models.DIAGNOSTIC, *models.TRAINED]:
        if models.record_path(name).exists():
            paths.update(needs.weights(name))
    from nir4 import registry
    for name in registry.NEW:
        paths.update(needs.new_weights(name))
    for path in TESTS.glob("test_*.py"):
        if path.name == Path(__file__).name:  # its own examples name absent paths on purpose
            continue
        text = path.read_text(encoding="utf8")
        for call in re.findall(r'needs\.(?:need|require)\(((?:\s*"[^"]+"\s*,?)+)\)', text):
            paths.update(re.findall(r'"([^"]+)"', call))
    return sorted(paths)


class NeedsTest(unittest.TestCase):
    def test_constants_are_those_of_the_code(self):
        from nir1.second_parser import DEFAULT_MODEL, MODEL_URL
        from scripts import audit_sberquad as audit
        self.assertEqual(needs.ROOT / needs.UDPIPE, DEFAULT_MODEL)
        self.assertEqual(needs.UDPIPE_URL, MODEL_URL)
        self.assertEqual(needs.REVISION, audit.REVISION)
        from scripts import nir2_ner  # the corpus of the NER pilot and of the NER experiment (PLAN_NER.md, Задача 1)
        self.assertEqual(needs.ROOT / needs.NER_CORPUS, nir2_ner.CORPUS)
        self.assertEqual((needs.NER_REPOSITORY, needs.NER_COMMIT), (nir2_ner.REPOSITORY, nir2_ner.COMMIT))

    def test_every_named_path_is_outside_git(self):
        paths = named_paths()
        self.assertGreater(len(paths), 20)
        tracked = subprocess.run(["git", "-C", str(needs.ROOT), "ls-files", "--", *paths], capture_output=True,
                                 text=True, encoding="utf-8").stdout.split()
        self.assertEqual(tracked, [], "a file in git is never a reason to skip")
        for path in paths:
            with self.subTest(path=path):
                ignored = subprocess.run(["git", "-C", str(needs.ROOT), "check-ignore", "-q", "--no-index", path])
                self.assertEqual(ignored.returncode, 0, f"{path} is not ignored by git")
                needs.command_of(path)  # and it has the command that brings it

    def test_every_command_names_a_script(self):
        for prefix, command in needs.COMMANDS.items():
            with self.subTest(prefix=prefix):
                scripts = re.findall(r"python (scripts/\w+\.py)", command)
                if prefix != needs.UDPIPE:  # the UDPipe model is downloaded by its pinned address
                    self.assertTrue(scripts, command)
                for script in scripts:
                    self.assertTrue((needs.ROOT / script).is_file(), script)

    def test_a_missing_file_is_a_skip_with_its_reason(self):
        absent = "outputs/quality/no-such-run.jsonl"
        self.assertEqual(needs.missing(absent, "README.md"), [absent])
        self.assertIn(f"missing (not in git): {absent} — python scripts/generate_qa.py", needs.reason(absent))
        self.assertEqual(needs.reason("README.md"), "")

        @needs.need(absent)
        def skipped():
            pass
        self.assertTrue(skipped.__unittest_skip__)
        self.assertIn(absent, skipped.__unittest_skip_why__)
        with self.assertRaises(unittest.SkipTest):
            needs.require(absent)
        with self.assertRaises(KeyError):  # a path without its command is refused
            needs.need("outputs/unknown/run.jsonl")

    def test_without_cuda_a_skip_with_its_reason(self):
        """A GPU with CUDA is not a file: the same rule, with the reason and what brings it (second review, Задача 21)."""
        from unittest import mock
        ran = []

        @needs.cuda
        def on_the_gpu():
            ran.append(True)
        for reason in ("нет GPU с CUDA", "драйвером CUDA 13", "torch 2.14.0+cu130", "requirements-qa.txt"):
            self.assertIn(reason, needs.CUDA_REASON)
        with mock.patch.object(needs, "cuda_available", lambda: False):
            with self.assertRaisesRegex(unittest.SkipTest, "нет GPU с CUDA"):
                on_the_gpu()
            with self.assertRaises(unittest.SkipTest):
                needs.require_cuda()
        with mock.patch.object(needs, "cuda_available", lambda: True):
            on_the_gpu()
            needs.require_cuda()
        self.assertEqual(ran, [True])


if __name__ == "__main__":
    unittest.main()
