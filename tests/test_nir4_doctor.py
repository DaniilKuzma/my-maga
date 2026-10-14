"""A run on another machine (THIRD_REVIEW.md, finding 2; PLAN_NIR4_FINISH.md, Задача 5).

scripts/nir4.py doctor: line endings CRLF (by git and, without git, by the demonstration corpus), no model of UDPipe,
no Jinja2, little disk; the download of the model checks its SHA-256 before it is put in place. Clear errors instead of
a traceback: a corpus with CRLF names the line endings and the command of the clone; a stage that parses with UDPipe
is refused before the first stage when the model is missing; the form shows the readiness of the environment apart
from the schema; a check that names a missing file left out of git is «no data», not «data changed».
requirements-demo.txt: Jinja2 and MarkupSafe of requirements-qa.txt over the lock and the web layer; outputs/nir4/runs/
is ignored by git; with --root the command line prints the full path of the report.
"""
from __future__ import annotations

from importlib import metadata
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from nir4 import checks, doctor, jobs, pipeline, registry, settings
from scripts import nir4 as cli
from scripts.audit_sberquad import digest
from tests.test_nir4_custom import call

ROOT = pipeline.ROOT
DEMO = json.loads((ROOT / "nir4/data/demo_settings.json").read_text(encoding="utf-8"))
SINGLE = {**DEMO, "kind": "single_step"}


class Done:
    def __init__(self, stdout="", returncode=0):
        self.stdout, self.returncode = stdout, returncode


class DoctorTest(unittest.TestCase):
    def test_crlf_by_git(self):
        listing = "i/lf    w/crlf  attr/                 nir4/data/demo.jsonl\ni/lf    w/lf    attr/                 README.md\n"
        found = doctor.check_line_endings(run=lambda *a, **k: Done(listing))
        self.assertEqual(found["status"], doctor.PROBLEM)
        self.assertIn("1 файлов хранятся в git с LF", found["message"])
        self.assertIn("git clone -c core.autocrlf=false", found["commands"]["powershell"])
        self.assertIn("git clone -c core.autocrlf=false", found["commands"]["posix"])
        self.assertNotIn("&&", found["commands"]["powershell"])  # Windows PowerShell 5.1 has no &&
        self.assertEqual(doctor.check_line_endings(run=lambda *a, **k: Done(listing.splitlines()[1]))["status"],
                         doctor.OK)

    def test_crlf_without_git(self):
        with tempfile.TemporaryDirectory() as temp:
            corpus = Path(temp) / registry.CORPORA["demo"]["file"]
            corpus.parent.mkdir(parents=True)
            corpus.write_bytes((ROOT / registry.CORPORA["demo"]["file"]).read_bytes().replace(b"\n", b"\r\n"))
            found = doctor.check_line_endings(temp, run=lambda *a, **k: Done("", 128))
            self.assertEqual(found["status"], doctor.PROBLEM)
            self.assertIn("CRLF", found["message"])
            shutil.copyfile(ROOT / registry.CORPORA["demo"]["file"], corpus)
            self.assertEqual(doctor.check_line_endings(temp, run=lambda *a, **k: Done("", 128))["status"], doctor.NOTE)

    def test_no_udpipe(self):
        found = doctor.check_udpipe(ROOT / ".cache/udpipe/absent.udpipe")
        self.assertEqual((found["status"], found["blocks_demo"]), (doctor.PROBLEM, True))
        self.assertIn("doctor --download-udpipe", found["commands"]["posix"])
        self.assertIn(r".venv\Scripts\python.exe scripts/nir4.py doctor --download-udpipe",
                      found["commands"]["powershell"])

    def test_no_jinja2(self):
        def version_of(name):
            if name.lower() == "jinja2":
                raise metadata.PackageNotFoundError(name)
            return doctor.pins(doctor.DEMO_REQUIREMENTS)[name]
        found = doctor.check_demo_packages(version_of=version_of)
        self.assertEqual(found["status"], doctor.PROBLEM)
        self.assertIn("Jinja2", found["message"])
        self.assertIn("pip install -r requirements-demo.txt", found["commands"]["posix"])
        exact = doctor.check_demo_packages(version_of=lambda name: doctor.pins(doctor.DEMO_REQUIREMENTS)[name])
        self.assertEqual(exact["status"], doctor.OK)

    def test_little_disk(self):
        found = doctor.check_disk(free=5.0)
        self.assertEqual((found["status"], found["blocks_demo"]), (doctor.PROBLEM, True))
        self.assertIn("min_free_disk_gb = 20", found["message"])
        self.assertEqual(doctor.check_disk(free=50.0)["status"], doctor.OK)

    def test_the_gpu_part_does_not_block_the_demonstration(self):
        self.assertFalse(doctor.check_card(probe=lambda: None)["blocks_demo"])
        missing = doctor.check_gpu_packages(version_of=lambda name: (_ for _ in ()).throw(
            metadata.PackageNotFoundError(name)))
        self.assertEqual((missing["status"], missing["blocks_demo"]), (doctor.NOTE, False))
        lines, ready = doctor.render([doctor.check_disk(free=50.0), missing], windows=True)
        self.assertTrue(ready)
        self.assertEqual(lines[-1], "демонстрация запустится")
        lines, ready = doctor.render([doctor.check_disk(free=5.0)], windows=False)
        self.assertFalse(ready)
        self.assertTrue(lines[1].startswith("    posix: "))

    def test_python(self):
        self.assertEqual(doctor.check_python((3, 12, 1))["status"], doctor.OK)
        self.assertEqual(doctor.check_python((3, 12, 7))["status"], doctor.NOTE)
        self.assertEqual(doctor.check_python((3, 13, 0))["status"], doctor.PROBLEM)

    def test_the_download_checks_the_hash(self):
        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False
        data = b"model bytes"
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "a/b/model.udpipe"  # its directories are made
            with self.assertRaisesRegex(ValueError, "не совпадает"):
                doctor.download_udpipe(target, "https://x/y", "0" * 64, opener=lambda url, timeout: Response(data))
            self.assertFalse(target.exists())
            self.assertEqual(doctor.download_udpipe(target, "https://x/y", digest(data),
                                                    opener=lambda url, timeout: Response(data)), target)
            self.assertEqual(target.read_bytes(), data)
            refused = lambda url, timeout: (_ for _ in ()).throw(AssertionError("no second download"))  # noqa: E731
            self.assertEqual(doctor.download_udpipe(target, "https://x/y", digest(data), opener=refused), target)
            self.assertEqual([p.name for p in target.parent.iterdir()], ["model.udpipe"])

    def test_the_command(self):
        with mock.patch.object(doctor, "diagnose", lambda root=ROOT: [doctor.check_disk(free=5.0)]):
            code, out, _ = call(["doctor"])
        self.assertEqual(code, 1)
        self.assertIn("✗ disk", out)
        with mock.patch.object(doctor, "diagnose", lambda root=ROOT: [doctor.check_disk(free=50.0)]):
            self.assertEqual(call(["doctor"])[0], 0)
        with mock.patch.object(doctor, "download_udpipe", side_effect=OSError("нет сети")):
            code, out, err = call(["doctor", "--download-udpipe"])
        self.assertEqual((code, err.strip()), (1, "модель UDPipe не скачана: нет сети"))


class ErrorsTest(unittest.TestCase):
    def test_a_corpus_with_crlf(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as temp:
            copy = Path(temp) / "demo.jsonl"
            copy.write_bytes((ROOT / registry.CORPORA["demo"]["file"]).read_bytes().replace(b"\n", b"\r\n"))
            entry = {**registry.CORPORA["demo"], "file": copy.relative_to(ROOT).as_posix()}
            with mock.patch.dict(registry.CORPORA, {"demo": entry}):
                with self.assertRaisesRegex(registry.RegistryError, "с концами строк CRLF"):
                    registry.check_corpus("demo")
                copy.write_bytes(b"other\n")
                with self.assertRaisesRegex(registry.RegistryError, "изменён: SHA-256"):
                    registry.check_corpus("demo")

    def test_udpipe_before_the_first_stage(self):
        s = settings.normalize(DEMO)
        self.assertEqual(pipeline.udpipe_stages(s), {"search", "minimize"})
        self.assertEqual(pipeline.udpipe_stages(settings.normalize(SINGLE)), set())
        guarded = settings.normalize({**SINGLE, "generator": {**DEMO.get("generator", {}), "guards": ["focus"]}})
        self.assertEqual(pipeline.udpipe_stages(guarded), {"test"})
        with tempfile.TemporaryDirectory() as temp, \
                mock.patch("nir1.second_parser.DEFAULT_MODEL", Path(temp) / "absent.udpipe"):
            with self.assertRaisesRegex(pipeline.PipelineError, "этапам search, minimize нужна модель UDPipe"):
                pipeline.run_stages(s, "report", root=temp)
            self.assertFalse((Path(temp) / s["output"]).exists())  # refused before the first stage
            self.assertIsNone(pipeline.udpipe_problem(pipeline.Run(s, temp), "test"))
            path = Path(temp) / "settings.json"
            path.write_text(json.dumps(DEMO), encoding="utf-8")
            code, out, err = call(["run", str(path), "--root", temp], Path(temp))
            self.assertEqual(code, 1)
            self.assertIn("doctor --download-udpipe", err)
            self.assertNotIn("Traceback", err)

    def test_line_endings_before_udpipe(self):
        """A clone with CRLF and without the model of UDPipe: the run names the line endings first."""
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as temp:
            copy = Path(temp) / "demo.jsonl"
            copy.write_bytes((ROOT / registry.CORPORA["demo"]["file"]).read_bytes().replace(b"\n", b"\r\n"))
            entry = {**registry.CORPORA["demo"], "file": copy.relative_to(ROOT).as_posix()}
            with mock.patch.dict(registry.CORPORA, {"demo": entry}), \
                    mock.patch("nir1.second_parser.DEFAULT_MODEL", Path(temp) / "absent.udpipe"):
                with self.assertRaisesRegex(registry.RegistryError, "с концами строк CRLF"):
                    pipeline.run_stages(settings.normalize(DEMO), "report", root=temp)

    def test_the_readiness_in_the_form(self):
        from nir4.web import runs
        ready = runs.check(DEMO)["summary"]["environment"]
        self.assertEqual([e["what"] for e in ready], ["Корпус", "UDPipe"])
        from nir1.second_parser import DEFAULT_MODEL
        self.assertEqual(ready[1]["ok"], DEFAULT_MODEL.is_file())  # the model file, not its directory (a clone)
        with tempfile.TemporaryDirectory() as temp, \
                mock.patch("nir1.second_parser.DEFAULT_MODEL", Path(temp) / "absent.udpipe"):
            summary = runs.check(DEMO)["summary"]
        self.assertFalse(summary["environment"][1]["ok"])
        self.assertIn("doctor --download-udpipe", summary["environment"][1]["message"])
        self.assertEqual(summary["settings_sha256"], settings.settings_sha256(settings.normalize(DEMO)))

    def test_no_data_instead_of_data_changed(self):
        path = "outputs/nir2/extension/suites/sberquad_train_free_a/sources.jsonl"
        output = f"data changed: {path}\n"
        with mock.patch.object(checks, "ignored", lambda project, p: p == path), \
                mock.patch.object(Path, "exists", lambda self: not self.as_posix().endswith(path)):
            missing = checks.missing_data(output)
        self.assertEqual(missing, [{"path": path, "command": "python scripts/nir2_extension.py suites"}])
        self.assertEqual(checks.no_data_note(missing),
                         f"нет данных: {path} — python scripts/nir2_extension.py suites")
        self.assertEqual(checks.missing_data("data changed: research/nir3_manifest.json\n"), [])  # in git

        class Process:
            returncode, stdout, stderr = 1, output, ""
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(checks, "missing_data", lambda o, p: missing), \
                mock.patch.object(checks.subprocess, "run", lambda *a, **k: Process()):
            document = checks.run(["nir3_protocol"], root=temp, say=lambda text: None)
        entry = document["checks"][0]
        self.assertEqual((entry["status"], entry["missing"]), ("no_data", missing))


class FilesTest(unittest.TestCase):
    def test_requirements_demo(self):
        demo = doctor.pins("requirements-demo.txt")
        qa = doctor.pins("requirements-qa.txt")
        self.assertEqual((demo["Jinja2"], demo["MarkupSafe"]), (qa["Jinja2"], qa["MarkupSafe"]))
        self.assertLessEqual(set(doctor.pins("requirements-lock.txt")) | set(doctor.pins("requirements-web.txt")),
                             set(demo))
        self.assertNotIn("torch", demo)
        lines = (ROOT / "requirements-demo.txt").read_text(encoding="utf-8").splitlines()
        self.assertIn("-r requirements-lock.txt", lines)
        self.assertIn("-r requirements-web.txt", lines)

    def test_the_runs_are_ignored(self):
        done = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", "outputs/nir4/runs/demo/report.md"])
        self.assertEqual(done.returncode, 0)
        self.assertEqual(subprocess.run(["git", "-C", str(ROOT), "ls-files", "outputs/nir4/runs"], capture_output=True,
                                        text=True).stdout, "")

    def test_the_full_path_of_the_report_with_root(self):
        with tempfile.TemporaryDirectory() as temp:
            run = pipeline.Run(settings.normalize(SINGLE), Path(temp))
            path = run.dir / "report.md"
            self.assertEqual(cli.shown(run, path, absolute=True), str(path.resolve()))
            self.assertEqual(cli.shown(run, path, absolute=False), run.relative(path))


if __name__ == "__main__":
    unittest.main()
