"""Verification snapshot of semester 4 (PLAN_NIR4.md, Задача 25) -> research/verification.json.

  python scripts/nir4_snapshot.py write

Runs the whole unittest suite and the checks of the frozen protocols with the weights of the models
(nir2_protocol.py verify --weights, with --extension, nir3_protocol.py verify --weights, nir4_protocol.py verify
--weights), hashes the documents, the code, the data and the result files of semester 4 (outputs/nir4/ as kept in the
repository) and the tests (tests/*.py, with the number unittest discovers), and writes the snapshot at the top of
research/verification.json with "checks": null; then it runs the eight
checks of the complex (nir4/checks.py: the six checks of NIR-1–3, the test of the snapshot — now of this snapshot, not
skipped — and the check of the protocol of semester 4) and writes the snapshot again with them ("checks_after_write";
the fixes of the review, Задача 12). The
snapshot of NIR-3 is archived once in "history_2026_10_04_nir3", where tests/test_nir3_snapshot.py goes on reading
it; "clean_install" and the older history entries are kept as they are. Running it again replaces the top snapshot.
Only counts and hashes are written; the texts of the corpora are not read.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir4 import checks as nir4_checks  # noqa: E402
from scripts import nir3_snapshot, nir4_protocol  # noqa: E402
from scripts.audit_sberquad import digest, write_atomic  # noqa: E402

VERIFICATION = ROOT / "research/verification.json"
PHASE = "Semester 4 completed (PLAN_NIR4.md, tasks 1–25)"
NIR3_PHASE = nir3_snapshot.PHASE
ARCHIVE = "history_2026_10_04_nir3"
RUNNING = "NIR4_SNAPSHOT_RUNNING"  # set for the test run: the stored snapshot is about to be replaced
CHECKING = "NIR4_SNAPSHOT_CHECKING"  # set for the eight checks: the snapshot is written, its checks are being run
DOCUMENTS = ["README.md", "TESTING.md", "PLAN_NIR4.md", "research/NIR4.md", "research/nir4_protocol.md",
             "research/nir4_manifest.json", "research/method.md", "docs/architecture.md", "docs/user_guide.md",
             "docs/cli.md", "requirements-lock.txt", "requirements-qa.txt", "requirements-web.txt",
             "requirements-llm.txt"]  # second review, Задача 14: the packages of the LLM reader
DATA = ["data/sberquad_val_dev.jsonl", "data/sberquad_val_eval.jsonl", "data/xquad_ru.jsonl",
        "data/sberquad_train_free.jsonl"]
WEIGHTS = (("nir2_protocol_verify_weights", ["scripts/nir2_protocol.py", "verify", "--weights"]),
           ("nir2_extension_verify_weights", ["scripts/nir2_protocol.py", "verify", "--extension", "--weights"]),
           ("nir3_protocol_verify_weights", ["scripts/nir3_protocol.py", "verify", "--weights"]),
           ("nir4_protocol_verify_weights", ["scripts/nir4_protocol.py", "verify", "--weights"]))
CORE_PATCH = "recase_2026_10_05"
MANIFEST = "research/nir4_manifest.json"


def git(*arguments):
    return subprocess.run(["git", "-C", str(ROOT), *arguments], capture_output=True, text=True,
                          encoding="utf-8", errors="replace").stdout


def kept(directory):
    """The files under `directory` kept in the repository (tracked or to be committed, not ignored)."""
    listed = git("ls-files", "--cached", "--others", "--exclude-standard", directory).splitlines()
    return sorted(p for p in listed if (ROOT / p).is_file())


def code_files():
    """The code of semester 4 and the code its protocol freezes (scripts/nir4_protocol.py::code_files: nir4/ with the
    detectors, the web layer, templates and static files, scripts/nir4*.py, the code list of NIR-3), the data of nir4/
    (the demonstration corpus, its settings and reference) and the files of the patch of the core."""
    manifest = json.loads((ROOT / "research/main_experiment_manifest.json").read_text(encoding="utf8"))
    patched = [patch["path"] for entry in manifest["addenda"] if entry.get("kind") == "post_freeze_patches"
               and entry.get("patch_id") == CORE_PATCH for patch in entry["patches"]]
    return sorted(set(nir4_protocol.code_files()) | set(kept("nir4/data")) | set(patched))


def result_files():
    return kept("outputs/nir4")


def test_files():
    """The test suite (tests/*.py): a test changed after the snapshot needs its entry (PLAN_REVIEW_FIXES.md, Задача 13)."""
    return sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").glob("*.py"))


def manifest_at(path, moment):
    """SHA-256 of a manifest with its addenda cut to the entries recorded until `moment`, written as the scripts write
    it (JSON, indent 1): the manifest as it was at a snapshot, whatever was appended later."""
    document = json.loads((ROOT / path).read_text(encoding="utf8"))
    limit = datetime.fromisoformat(moment)
    cut = {**document, "addenda": [e for e in document["addenda"]
                                   if datetime.fromisoformat(e["recorded_at_utc"]) <= limit]}
    return digest((json.dumps(cut, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))


def discovered():
    """The number of tests unittest discovers in tests/ (countTestCases, in a separate interpreter)."""
    code, out, err = run(["-c", "import unittest; print(unittest.defaultTestLoader.discover('tests').countTestCases())"])
    if code:
        raise SystemExit(f"the discovery of the tests failed: {err[-500:]}")
    return int(out.strip().splitlines()[-1])


def run(command, timeout=7200, env=None):
    # errors="replace": a test may print in the code page of the console (the log line of the test server); the output
    # is only searched for the counts of unittest and the last line of a check
    done = subprocess.run([sys.executable, *command], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", cwd=ROOT, timeout=timeout, env=env)
    return done.returncode, done.stdout, done.stderr


def unit_tests():
    code, _, err = run(["-m", "unittest", "discover", "-s", "tests"], env={**os.environ, RUNNING: "1"})
    ran = re.search(r"Ran (\d+) tests? in ([\d.]+)s", err)
    failures = re.search(r"failures=(\d+)", err)
    errors = re.search(r"errors=(\d+)", err)
    skipped = re.search(r"skipped=(\d+)", err)
    return {"run": int(ran.group(1)) if ran else None, "failed": int(failures.group(1)) if failures else 0,
            "errors": int(errors.group(1)) if errors else 0, "skipped": int(skipped.group(1)) if skipped else 0,
            "seconds": float(ran.group(2)) if ran else None, "ok": code == 0,
            "interpreter": ".venv/Scripts/python.exe (Python 3.12.1)"}


def eight_checks():
    """The eight checks as the page «Целостность» runs them (nir4/checks.py)."""
    document = nir4_checks.run(say=lambda _: None)
    return {entry["name"]: entry["status"] for entry in document["checks"]}


def weight_checks():
    result = {}
    for name, command in WEIGHTS:
        code, out, err = run(command)
        result[name] = out.strip().splitlines()[-1] if code == 0 and out.strip() else f"exit {code}: {err[-300:]}"
    return result


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf8"))


def results():
    """The key numbers of semester 4 (research/NIR4.md §28–30)."""
    manifest = load("research/nir4_manifest.json")
    kinds = [e["kind"] for e in manifest["addenda"]]
    reading = load("outputs/nir4/eval/reading.json")
    equivalence = load("outputs/nir4/eval/equivalence.json")
    regression = load("outputs/nir4/recase/regression.json")
    acceptance = load("outputs/nir4/detectors/acceptance/acceptance.json")
    interaction = load("outputs/nir4/minimize/interaction.json")["counts"]
    model = load("outputs/nir4/eval/model_choice.json")
    clean = {path.as_posix(): load(path)["ok"] for path in (Path("outputs/nir4/clean_install.json"),
                                                            Path("outputs/nir4/handover/clean_install.json"))
             if (ROOT / path).exists()}
    p1, p2, p3 = reading["p1"], reading["p2"], reading["p3"]["by_profile"]
    return {
        "protocol": "research/nir4_protocol.md", "frozen_sha256": manifest["frozen_sha256"],
        "addenda": len(kinds), "code_revisions": kinds.count("code_revision"),
        "protocol_deviations": [e["key"] for e in manifest["addenda"] if e["kind"] == "protocol_deviation"],
        "equivalence_nir2_nir3": load("outputs/nir4/equivalence.json")["equal"],
        "recase_patch": {"patch_id": regression["patch_id"], **regression["acceptance"]},
        "detectors": {name: {"accepted": d["accepted"], "p1": d["main"]["flagged"]["share"],
                             "p0": d["main"]["unflagged"]["share"]} for name, d in acceptance["detectors"].items()},
        "default_profile": acceptance["default_profile"],
        "r2_rederivation": {"comparable": interaction["nir3_rule"]["interaction"],
                            "fully_checked": [interaction["nir3_rule"]["fully_checked"],
                                              interaction["nir4_rule"]["fully_checked"]],
                            "sound_fully_checked": [interaction["nir3_rule"]["fully_checked_same_state_sound"],
                                                    interaction["nir4_rule"]["fully_checked_same_state_sound"]],
                            "class_changed": interaction["class_changed"]["items"]},
        "new_model": model.get("chosen"),
        "p1": {"verdict": p1["verdict"], "observations": p1["observations"][::-1],
               "shares": [p1["lower"]["b"]["value"], p1["lower"]["a"]["value"]],
               "difference": p1["lower"]["difference"], "order": "P-strict, P-base; difference P-strict - P-base"},
        "p2": {"removed": p2["removed"], "observations": p2["observations"]},
        "p3_per_100_questions": {p: v["both"]["lower"] for p, v in p3.items()},
        "p4": equivalence["verdict"], "machine_hours": equivalence["machine_time"]["total_hours"],
        "labels": {"observations": reading["observations"], "by_run": reading["labels_by_run"], "independent": False},
        "clean_install": clean, "summary": "research/NIR4.md §28–30; research/PROGRESS_REPORT.md, Семестр 4"}


def write(new, document):
    """The snapshot `new` at the top of research/verification.json, the history kept (`document` — the file before)."""
    top = {k: v for k, v in document.items() if not k.startswith("history_") and k != "clean_install"}
    history = {k: v for k, v in document.items() if k.startswith("history_")}
    if top.get("phase") == NIR3_PHASE:
        if ARCHIVE in history:
            raise SystemExit(f"{ARCHIVE} exists; the snapshot of NIR-3 is archived once")
        history = {ARCHIVE: top, **history}
    elif top.get("phase") != PHASE:
        raise SystemExit(f"unexpected top snapshot: {top.get('phase')}")
    output = {**new, "clean_install": document["clean_install"], **history}
    write_atomic(VERIFICATION, json.dumps(output, ensure_ascii=False, indent=1) + "\n")


def snapshot():
    """The order (REVIEW.md, finding 7; PLAN_REVIEW_FIXES.md, Задача 12): the tests, the checks with the weights and the
    hashes; the snapshot written with checks null; the eight checks — so the test of the snapshot checks this snapshot
    instead of skipping (the variable CHECKING tells it the checks are being run); the snapshot written again with them
    (checks_after_write)."""
    now = datetime.now(timezone.utc).isoformat()
    head = git("rev-parse", "HEAD").strip()
    document = json.loads(VERIFICATION.read_text(encoding="utf8"))
    tests = {**unit_tests(), "discovered": discovered()}
    files = DOCUMENTS + code_files() + DATA + result_files() + test_files()
    new = {"checked_at_utc": now, "phase": PHASE, "base_commit": head, "tests": tests, "checks": None,
           "checks_after_write": True, "weights": weight_checks(), "nir4_remaining_percent": 0, "nir4": results(),
           "files": {p: digest((ROOT / p).read_bytes()) for p in files},
           # the manifest of semester 4 grows by its addenda: the test compares it cut to the entries until the snapshot
           "manifest_sha256_at_snapshot": manifest_at(MANIFEST, now)}
    write(new, document)
    previous = os.environ.get(CHECKING)  # kept: a test of the snapshot may call this inside the checks themselves
    os.environ[CHECKING] = "1"
    try:
        new["checks"] = eight_checks()
    finally:
        if previous is None:
            os.environ.pop(CHECKING, None)
        else:
            os.environ[CHECKING] = previous
    write(new, json.loads(VERIFICATION.read_text(encoding="utf8")))
    return new


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("write", help="тесты, восемь проверок, проверки с весами и хеши -> research/verification.json "
                                      "(около 25 минут)")
    cli.parse_args(argv)
    new = snapshot()
    print(json.dumps({"tests": new["tests"], "checks": new["checks"], "weights": new["weights"],
                      "files": len(new["files"])}, ensure_ascii=False, indent=1))
    passed = new["tests"]["ok"] and all(v == "intact" for v in {**new["checks"], **new["weights"]}.values())
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
