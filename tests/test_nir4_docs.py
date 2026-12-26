"""The documentation of the complex (PLAN_NIR4.md, Задача 21; docs/; README.md; research/NIR4.md §25).

The documentation describes only what is in the code. Every command of docs/ — a line of a code block or an inline
code that runs the interpreter — exists: the script or the module, its subcommand and every option it gives (checked
against the help of argparse); the files of the project the documents name exist; the paths of pages are routes of the
application; docs/cli.md has a section for every command of scripts/nir4.py; the keys of the review in the guide are
the keys of the page; docs/README_full.md has the section of semester 4 and the footnote to Ц4; research/NIR3.md is not changed
since the tag nir3-frozen.
"""
import re
import subprocess
import sys
import unittest
from functools import lru_cache
from pathlib import Path

from nir4 import jobs

ROOT = jobs.ROOT
DOCS = ROOT / "docs"
FILES = ("architecture.md", "user_guide.md", "cli.md")
INTERPRETER = re.compile(r"^(python|\.venv[\\/]Scripts[\\/]python\.exe|\.venv/bin/python)$")  # POSIX: second review, Задача 18
PROJECT_PATH = re.compile(r"^(nir[1-4]|scripts|research|docs|tests|requirements)[\w./-]*$")


def text(name):
    return (DOCS / name).read_text(encoding="utf-8")


def code_lines(document):
    """The lines of the fenced code blocks and the inline code spans that run the interpreter."""
    lines = []
    for block in re.findall(r"```[a-z]*\n(.*?)```", document, re.S):
        lines += [line.split("#", 1)[0].strip() for line in block.splitlines()]
    lines += re.findall(r"`((?:python|\.venv\\Scripts\\python\.exe|\.venv/bin/python) [^`]+)`", document)
    return [line for line in lines if line and INTERPRETER.match(line.split()[0]) and "<" not in line]  # no templates


@lru_cache(maxsize=None)
def help_of(*arguments):
    done = subprocess.run([sys.executable, *arguments, "--help"], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env={**__import__("os").environ,
                                                                   "PYTHONIOENCODING": "utf-8"})
    return done.returncode, done.stdout + done.stderr


def subcommands(script):
    code, output = help_of(script)
    found = re.search(r"^positional arguments:\s*\n\s+\{([\w,-]+)\}", output, re.M)
    return code, (found.group(1).split(",") if found else [])


def parse(line):
    """(target, subcommand or None, options) of a command line; target is a script path or `-m module`."""
    tokens = line.split()[1:]
    while tokens and tokens[0] == "-X":
        tokens = tokens[2:]
    if tokens[0] == "-m":
        return ("-m", tokens[1]), None, [t for t in tokens[2:] if t.startswith("--")]
    script, rest = tokens[0], tokens[1:]
    return (script,), rest, [t for t in rest if t.startswith("--")]


class CommandsTest(unittest.TestCase):
    def test_every_command_of_the_documents_exists(self):
        checked = 0
        for name in FILES:
            for line in code_lines(text(name)):
                target, rest, options = parse(line)
                if target == ("-m", "pip"):
                    for flag, path in re.findall(r"(-r|-c) (\S+)", line):
                        self.assertTrue((ROOT / path).exists(), (name, line, path))
                    continue
                if target[0] != "-m":
                    self.assertTrue((ROOT / target[0]).exists(), (name, line))
                code, output = help_of(*target)
                self.assertEqual(code, 0, (name, line, output[-500:]))
                known = subcommands(target[0])[1] if target[0] != "-m" else []
                arguments = target
                if known:
                    sub = next((t for t in rest if not t.startswith("-")), None)
                    self.assertIn(sub, known, (name, line))
                    arguments = (*target, sub)
                    code, output = help_of(*arguments)
                    self.assertEqual(code, 0, (name, line))
                for option in options:
                    self.assertIn(option, output, (name, line, option))
                checked += 1
        self.assertGreater(checked, 20)

    def test_the_table_of_the_scripts_of_the_semester(self):
        rows = re.findall(r"^\| `(scripts/nir4_\w+\.py)` \| ([^|]+) \|", text("cli.md"), re.M)
        scripts = {p.relative_to(ROOT).as_posix() for p in ROOT.glob("scripts/nir4_*.py")}
        self.assertEqual(sorted(s for s, _ in rows), sorted(scripts - {"scripts/nir4_install_check.py"}))  # own section
        for script, commands in rows:
            code, known = subcommands(script)
            self.assertEqual(code, 0, script)
            self.assertEqual(sorted(re.findall(r"`([\w-]+)`", commands)), sorted(known), script)

    def test_cli_has_every_command_of_nir4(self):
        code, known = subcommands("scripts/nir4.py")
        self.assertEqual(code, 0)
        headings = re.findall(r"^### `([\w-]+)`", text("cli.md"), re.M)
        self.assertEqual(headings, known)


class ContentTest(unittest.TestCase):
    def test_named_files_exist(self):
        for name in FILES:
            for found in re.findall(r"`([^`\s]+)`", text(name)):
                path = found.split("::")[0].rstrip(",.;:")
                if PROJECT_PATH.match(path) and not re.search(r"[<>*…]", path) and "." in Path(path).name:
                    self.assertTrue((ROOT / path).exists(), (name, path))

    def test_pages_are_routes(self):
        import tempfile
        from fastapi.testclient import TestClient
        from nir4.web import create_app
        pages = sorted({page for name in FILES for page in re.findall(r"`(/[a-z][a-z/-]*)`", text(name))})
        self.assertTrue({"/runs", "/results", "/review", "/integrity"} <= set(pages))
        with tempfile.TemporaryDirectory() as temp:
            queue = jobs.Queue(root=temp, gpu_probe=lambda: None, disk_probe=lambda path: 50.0)
            with TestClient(create_app(queue, run_scheduler=False), base_url="http://127.0.0.1") as client:
                for page in pages:
                    self.assertEqual(client.get(page).status_code, 200, page)

    def test_keys_of_the_review(self):
        from nir4.web import review
        guide = text("user_guide.md")
        for value, label, key in review.RUBRIC:
            self.assertIn(f"| `{key}` | {label} |", guide)
        self.assertIn("| " + ", ".join(f"`{k}`" for k in review.MOVE_KEYS) + " |", guide)
        script = (ROOT / "nir4/web/static/review-keys.js").read_text(encoding="utf-8")
        for code in ("KeyS", "KeyN", "KeyP", "Enter"):
            self.assertIn(code, script)

    def test_the_links_of_the_documents(self):
        """Every relative link of README.md, docs/ and research/ leads to a file; README.md stays short (two pages)."""
        for path in [ROOT / "README.md", ROOT / "GENERATOR.md", ROOT / "TESTING.md", *DOCS.rglob("*.md"), *(ROOT / "research").glob("*.md")]:
            for link in re.findall(r"(?<!!)\[[^\]\n]*\]\(([^)\s]+)\)", path.read_text(encoding="utf-8")):
                if re.match(r"[a-z]+:|#", link) or link == "TYPE":  # a link of the page, not of a file; a formula of related_work_systematic.md
                    continue
                self.assertTrue((path.parent / link.split("#")[0]).exists(), (path.name, link))
        self.assertLess(len((ROOT / "README.md").read_text(encoding="utf-8")), 8000)

    def test_the_archive_lists_its_files(self):
        index = (DOCS / "archive/README.md").read_text(encoding="utf-8")
        for path in (DOCS / "archive").glob("*.md"):
            if path.name != "README.md":
                self.assertIn(f"]({path.name})", index)
                self.assertFalse((ROOT / path.name).exists(), path.name)

    def test_readme_and_the_footnote_to_c4(self):
        """The details of the stages moved from README.md to docs/README_full.md on 26.12.2026."""
        for name in FILES:
            self.assertIn(f"docs/{name}", (ROOT / "README.md").read_text(encoding="utf-8"))
        readme = (DOCS / "README_full.md").read_text(encoding="utf-8")
        self.assertIn("## Семестр 4: программный комплекс (PLAN_NIR4.md)", readme)
        self.assertIn("| подтверждено¹ | 170 у всех моделей |", readme)
        footnote = next(line for line in readme.splitlines() if line.startswith("¹ Уточнение семестра 4"))
        for part in ("§18", "27 размеченных «исправна»", "201", "420", "170", "не пересматривается"):
            self.assertIn(part, footnote)

    def test_layers(self):
        """docs/architecture.md: the engines do not import nir4, the program layer does not import the web layer."""
        for engine in ("nir1", "nir2", "nir3"):
            for path in (ROOT / engine).rglob("*.py"):
                self.assertNotRegex(path.read_text(encoding="utf-8"), r"(?m)^\s*(from|import) nir4\b", path)
        for path in list((ROOT / "nir4").glob("*.py")) + list((ROOT / "nir4/detectors").glob("*.py")):
            self.assertNotRegex(path.read_text(encoding="utf-8"), r"(?m)^\s*(from nir4\.web|import nir4\.web|"
                                                                  r"from nir4 import web)", path)

    def test_nir3_document_is_not_changed(self):
        try:
            frozen = subprocess.run(["git", "-C", str(ROOT), "show", "nir3-frozen:research/NIR3.md"],
                                    capture_output=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            self.skipTest("git недоступен")
        if frozen.returncode:
            self.skipTest("тега nir3-frozen нет")
        self.assertEqual((ROOT / "research/NIR3.md").read_bytes(), frozen.stdout)


if __name__ == "__main__":
    unittest.main()
