"""Verification snapshot of NIR-2 (PLAN_NIR2.md, Задача 19) -> research/verification.json.

Runs the whole unittest suite and the three integrity checks (main_experiment.py verify, nir2_data.py verify,
nir2_protocol.py verify --weights), hashes the documents, code, data and result files of NIR-2 and writes the
snapshot at the top of research/verification.json. The previous top-level snapshot (NIR-1, phase A+) moves to
"history_2026_09_24_phase_a_plus"; "clean_install" and the older history entries are kept as they are. Running it
again replaces the NIR-2 snapshot and does not archive it twice.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.audit_sberquad import digest, write_atomic

VERIFICATION = ROOT / "research/verification.json"
PHASE = "NIR-2 completed (PLAN_NIR2.md, tasks 1–19)"
ARCHIVE = "history_2026_09_24_phase_a_plus"
DOCUMENTS = ["README.md", "TESTING.md", "GENERATOR.md", "PLAN_NIR2.md", "research/NIR2.md",
             "research/nir2_protocol.md", "research/nir2_manifest.json", "research/method.md",
             "requirements-qa.txt", "requirements-lock.txt"]
DATA = ["data/sberquad_val_eval.jsonl", "data/sberquad_val_dev.jsonl", "data/xquad_ru.jsonl",
        "outputs/nir2/data/manifest.json", "outputs/nir2/ner/input.jsonl"]
RESULTS = ["outputs/nir2/eval/suites/counts.json", "outputs/nir2/eval/sources.json", "outputs/nir2/eval/runs.json",
           "outputs/nir2/eval/summary.json", "outputs/nir2/eval/reading.json", "outputs/nir2/hard_tests.json",
           "outputs/nir2/eval/review/key.json", "outputs/nir2/eval/review/reviews.json",
           "outputs/nir2/eval/review/summary.json", "outputs/nir2/eval/false_alarms.json",
           "outputs/nir2/eval/conclusions.json", "outputs/nir2/ner/transfer.json",
           "outputs/nir2/ner/pilot/summary.json", "outputs/nir2/ner/pilot/review/summary.json"]


def code_files():
    patterns = ("nir2/*.py", "scripts/nir2_*.py", "nir1/ext/*.py")
    return sorted({p.relative_to(ROOT).as_posix() for pattern in patterns for p in ROOT.glob(pattern)} |
                  {"scripts/generate_ext.py", "scripts/generate_qa.py", "nir1/inputs.py", "scripts/main_experiment.py"})


def run(command, timeout=3600):
    done = subprocess.run([sys.executable, *command], capture_output=True, text=True, encoding="utf-8", cwd=ROOT,
                          timeout=timeout)
    return done.returncode, done.stdout, done.stderr


def unit_tests():
    code, _, err = run(["-m", "unittest", "discover", "-s", "tests"])
    ran = re.search(r"Ran (\d+) tests? in ([\d.]+)s", err)
    failures = re.search(r"failures=(\d+)", err)
    errors = re.search(r"errors=(\d+)", err)
    skipped = re.search(r"skipped=(\d+)", err)
    return {"run": int(ran.group(1)) if ran else None, "failed": int(failures.group(1)) if failures else 0,
            "errors": int(errors.group(1)) if errors else 0, "skipped": int(skipped.group(1)) if skipped else 0,
            "seconds": float(ran.group(2)) if ran else None, "ok": code == 0,
            "interpreter": ".venv/Scripts/python.exe (Python 3.12.1)"}


def checks():
    result = {}
    for name, command in (("main_experiment_verify", ["scripts/main_experiment.py", "verify"]),
                          ("nir2_data_verify", ["scripts/nir2_data.py", "verify"]),
                          ("nir2_protocol_verify_weights", ["scripts/nir2_protocol.py", "verify", "--weights"])):
        code, out, err = run(command)
        result[name] = out.strip().splitlines()[-1] if code == 0 and out.strip() else f"exit {code}: {err[-300:]}"
    return result


def results():
    conclusions = json.loads((ROOT / "outputs/nir2/eval/conclusions.json").read_text(encoding="utf8"))["questions"]
    runs = json.loads((ROOT / "outputs/nir2/eval/runs.json").read_text(encoding="utf8"))
    manifest = json.loads((ROOT / "research/nir2_manifest.json").read_text(encoding="utf8"))
    counts = json.loads((ROOT / "outputs/nir2/eval/suites/counts.json").read_text(encoding="utf8"))["corpora"]
    return {"protocol": "research/nir2_protocol.md",
            "frozen_sha256": manifest["frozen_sha256"], "addenda": len(manifest["addenda"]),
            "code_revisions": sum(e.get("kind") == "code_revision" for e in manifest["addenda"]),
            "suites": {c: {"B": v["S2"]["layers"]["B"]["tests"], "S2": v["S2"]["layers"]["ALLOW"]["tests"],
                           "D": v["S2"]["layers"]["DEFER"]["tests"], "S3": v["S3"]["layers"]["ALLOW"]["tests"],
                           "checker_failures": v["S2"]["checker"]["failures"] + v["S3"]["checker"]["failures"]}
                       for c, v in counts.items()},
            "gpu_hours": runs["gpu_budget"]["hours"],
            "verdicts": {q: conclusions[q]["verdict"] for q in ("B1", "B2", "B3", "B4", "B5", "B6")},
            "reviews_independent": False, "summary": "research/NIR2.md §25 (Итоги)"}


def snapshot():
    now = datetime.now(timezone.utc).isoformat()
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    document = json.loads(VERIFICATION.read_text(encoding="utf8"))
    tests = unit_tests()
    new = {"checked_at_utc": now, "phase": PHASE, "base_commit": head, "tests": tests, "checks": checks(),
           "nir2_remaining_percent": 0, "nir2": results(),
           "files": {p: digest((ROOT / p).read_bytes()) for p in DOCUMENTS + code_files() + DATA + RESULTS}}
    top = {k: v for k, v in document.items() if not k.startswith("history_") and k != "clean_install"}
    history = {k: v for k, v in document.items() if k.startswith("history_")}
    if not str(top.get("phase", "")).startswith("NIR-2"):
        if ARCHIVE in history:
            raise SystemExit(f"{ARCHIVE} exists; the NIR-1 snapshot is archived once")
        history = {ARCHIVE: top, **history}
    output = {**new, "clean_install": document["clean_install"], **history}
    write_atomic(VERIFICATION, json.dumps(output, ensure_ascii=False, indent=1) + "\n")
    return new


def main():
    new = snapshot()
    print(json.dumps({"tests": new["tests"], "checks": new["checks"], "files": len(new["files"])},
                     ensure_ascii=False, indent=1))
    sys.exit(0 if new["tests"]["ok"] and all(v == "intact" for v in new["checks"].values()) else 1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
