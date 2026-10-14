"""The checks of the integrity of NIR-1–3, the test of the snapshot and the check of the protocol of semester 4
(PLAN_NIR4.md, задачи 19 и 23; research/NIR4.md §23, §27).

The six checks of the frozen experiments (rule 6 of PLAN_NIR4.md), the test of the snapshot research/verification.json
and, since Задача 23 (decision of the user 07.10.2026), the check of the frozen protocol of semester 4
(scripts/nir4_protocol.py verify, research/nir4_manifest.json) run one after another as separate processes of the
interpreter of the project (lists of arguments, no shell), in the project itself whatever the root of the queue: they
check its frozen files. A check is intact when its process ends
with code 0 and its last line is the expected one («intact», «OK» for the test — without skipped tests since the
fixes of the review, Задача 12; the number of skipped tests is kept in the result). The result of a run is the JSON
<root>/outputs/nir4/logs/checks/<job>.json, rewritten after every check (it is the progress of the job of the queue):
when it started and ended, the commit, and for every check its command, exit code, status, seconds and the tail of
its output. Only the page «Целостность» and the job of the queue start them; nothing in a request becomes a command.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from nir4 import pipeline

ROOT = pipeline.ROOT
SCHEMA = "nir4_checks"
RESULTS = Path("outputs/nir4/logs/checks")
TAIL = 2000  # characters of the output kept for a check
CHECKS = {  # name -> (what is checked, arguments of the interpreter, the expected last line)
    "nir1_core": ("замороженное ядро НИР-1: тег nir1-frozen и документированные патчи",
                  ("scripts/main_experiment.py", "verify"), "intact"),
    "nir2_data": ("данные НИР-2", ("scripts/nir2_data.py", "verify"), "intact"),
    "nir2_protocol": ("заморозка главного эксперимента НИР-2", ("scripts/nir2_protocol.py", "verify"), "intact"),
    "nir2_extension_protocol": ("заморозка дополнения НИР-2", ("scripts/nir2_protocol.py", "verify", "--extension"),
                                "intact"),
    "nir2_extension_data": ("данные дополнения НИР-2", ("scripts/nir2_extension.py", "verify-data"), "intact"),
    "nir3_protocol": ("заморозка главного эксперимента НИР-3", ("scripts/nir3_protocol.py", "verify"), "intact"),
    # since Задача 25 the test of the snapshot is the two tests of research/verification.json: that of NIR-3 (kept in
    # its history) and that of semester 4 (scripts/nir4_snapshot.py)
    "snapshot": ("тест снимка research/verification.json (НИР-3 и семестр 4)",
                 ("-m", "unittest", "tests.test_nir3_snapshot", "tests.test_nir4_snapshot"), "OK"),
    "nir4_protocol": ("заморозка протокола проверки комплекса семестра 4", ("scripts/nir4_protocol.py", "verify"),
                      "intact"),
}


class ChecksError(ValueError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def names(chosen=None):
    """The checks to run in their fixed order: all by default, or a subset (unknown names are refused)."""
    if not chosen:
        return list(CHECKS)
    unknown = [n for n in chosen if n not in CHECKS]
    if unknown or len(set(chosen)) != len(chosen):
        raise ChecksError(f"неизвестные или повторённые проверки: {', '.join(map(str, unknown or chosen))}; "
                          f"есть: {', '.join(CHECKS)}")
    return [n for n in CHECKS if n in chosen]


def skipped_of(output):
    """The number of tests unittest skipped (its last line «OK (skipped=N)» or «FAILED (…, skipped=N)»), 0 without."""
    found = re.search(r"skipped=(\d+)", output.strip().splitlines()[-1] if output.strip() else "")
    return int(found.group(1)) if found else 0


def passed(code, output, expected):
    """Whether a check passed: exit code 0 and the expected last line. For the tests (expected «OK») a run with skipped
    tests does not pass: a skipped test checks nothing (REVIEW.md, finding 7; PLAN_REVIEW_FIXES.md, Задача 12)."""
    last = output.strip().splitlines()[-1].strip() if output.strip() else ""
    if code != 0:
        return False
    if expected == "OK":
        return (last == "OK" or last.startswith("OK (")) and skipped_of(output) == 0
    return last == expected


PATH = re.compile(r"[\w.-]+(?:/[\w.-]+)+")


def ignored(project, path):
    """Whether git ignores the path (a file left out of git: the heavy records, the downloads of .cache/)."""
    try:
        done = subprocess.run(["git", "-C", str(project), "check-ignore", "-q", path], capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0


def command_of(path):
    """The command that brings a file left out of git (tests/needs.py, COMMANDS), or None."""
    try:
        from tests import needs
        return needs.command_of(path)
    except (ImportError, KeyError):
        return None


def missing_data(output, project=ROOT):
    """[{path, command}] of the files a failed check names that are missing and left out of git: on a clone the check
    of the protocol of NIR-3 reports «data changed» about a file that is simply not there (THIRD_REVIEW.md, finding 2)."""
    found = []
    for path in dict.fromkeys(PATH.findall(output)):
        if not (Path(project) / path).exists() and ignored(project, path):
            found.append({"path": path, "command": command_of(path)})
    return found


def no_data_note(missing):
    return "нет данных: " + "; ".join(f"{m['path']} — {m['command'] or 'файл вне git'}" for m in missing)


def git_commit(project):
    try:
        done = subprocess.run(["git", "-C", str(project), "rev-parse", "HEAD"], capture_output=True, text=True,
                              encoding="utf-8", timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def result_path(root, job):
    return Path(root) / RESULTS / f"{job}.json"


def run(chosen=None, root=None, job=None, python=None, project=ROOT, say=print):
    """Run the checks; the document of the run (also written to result_path)."""
    selected = names(chosen)
    job = job or "manual-" + now().replace(":", "").replace("-", "").replace("+0000", "")
    path = result_path(root or project, job)
    document = {"schema": SCHEMA, "job": job, "started_utc": now(), "finished_utc": None, "commit": git_commit(project),
                "total": len(selected), "checks": []}
    pipeline.write_atomic(path, pipeline.dump(document))
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    for name in selected:
        title, arguments, expected = CHECKS[name]
        started = time.perf_counter()
        done = subprocess.run([str(python or sys.executable), *arguments], cwd=project, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", env=environment, shell=False)
        output = (done.stdout or "") + (done.stderr or "")
        entry = {"name": name, "title": title, "command": "python " + " ".join(arguments), "expected": expected,
                 "exit_code": done.returncode, "status": "intact" if passed(done.returncode, output, expected)
                 else "failed", "skipped": skipped_of(output) if expected == "OK" else None,
                 "seconds": round(time.perf_counter() - started, 1),
                 "output_tail": output.strip()[-TAIL:], "finished_utc": now()}
        if entry["status"] == "failed":
            missing = missing_data(output, project)
            if missing:  # a file left out of git is not there: no data, not a changed one (THIRD_REVIEW.md, finding 2)
                entry.update(status="no_data", missing=missing, note=no_data_note(missing))
        document["checks"].append(entry)
        pipeline.write_atomic(path, pipeline.dump(document))
        say(f"{name}: {entry.get('note') or entry['status']} ({entry['seconds']} с)")
    document["finished_utc"] = now()
    pipeline.write_atomic(path, pipeline.dump(document))
    return document


def results(root):
    """The documents of the runs of the checks under the root, the newest first."""
    directory = Path(root) / RESULTS
    if not directory.exists():
        return []
    found = []
    for path in directory.glob("*.json"):
        try:
            found.append(json.loads(path.read_text(encoding="utf8")))
        except (OSError, ValueError):
            continue
    return sorted(found, key=lambda d: (d.get("started_utc") or "", d.get("job") or ""), reverse=True)


def latest(root):
    """{check: its newest result} over all runs (a run of some checks does not hide the others)."""
    newest = {}
    for document in results(root):
        for entry in document["checks"]:
            newest.setdefault(entry["name"], {**entry, "job": document["job"]})
    return newest
