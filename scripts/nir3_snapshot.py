"""Verification snapshot of NIR-3 (PLAN_NIR3.md, Задача 23) -> research/verification.json.

Runs the whole unittest suite and the six integrity checks (main_experiment.py verify, nir2_data.py verify,
nir2_protocol.py verify --weights, nir2_protocol.py verify --extension --weights, nir2_extension.py verify-data,
nir3_protocol.py verify --weights), hashes the documents, code, data and result files of NIR-3 and writes the snapshot
at the top of research/verification.json. The snapshot of NIR-2 with its extension is archived once in
"history_2026_10_01_nir2_extension"; "clean_install" and the older history entries are kept as they are. Running it
again replaces the top snapshot.
"""
from __future__ import annotations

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
from scripts.audit_sberquad import digest, write_atomic

VERIFICATION = ROOT / "research/verification.json"
PHASE = "NIR-3 completed (PLAN_NIR3.md, tasks 1–23 with 14а–14г; Задача 22 as an ablation)"
NIR2_PHASE = "NIR-2 completed with the extension (PLAN_NIR2.md, tasks 1–24)"
ARCHIVE = "history_2026_10_01_nir2_extension"
RUNNING = "NIR3_SNAPSHOT_RUNNING"   # set for the test run: the stored snapshot is about to be replaced
DOCUMENTS = ["README.md", "TESTING.md", "PLAN_NIR3.md", "research/NIR3.md", "research/nir3_protocol.md",
             "research/nir3_manifest.json", "research/method.md", "research/related_work_chains.md",
             "requirements-qa.txt", "requirements-lock.txt"]
DATA = ["data/sberquad_val_dev.jsonl", "data/sberquad_val_eval.jsonl", "data/xquad_ru.jsonl",
        "data/sberquad_train_free.jsonl", "data/ctrl_train.jsonl", "data/ctrl_sanity.jsonl"]
CHECKS = (("main_experiment_verify", ["scripts/main_experiment.py", "verify"]),
          ("nir2_data_verify", ["scripts/nir2_data.py", "verify"]),
          ("nir2_protocol_verify_weights", ["scripts/nir2_protocol.py", "verify", "--weights"]),
          ("nir2_extension_verify_weights", ["scripts/nir2_protocol.py", "verify", "--extension", "--weights"]),
          ("nir2_extension_verify_data", ["scripts/nir2_extension.py", "verify-data"]),
          ("nir3_protocol_verify_weights", ["scripts/nir3_protocol.py", "verify", "--weights"]))


def code_files():
    patterns = ("nir3/*.py", "scripts/nir3_*.py")
    return sorted(p.relative_to(ROOT).as_posix() for pattern in patterns for p in ROOT.glob(pattern))


def result_files():
    """Every result file of outputs/nir3/ kept in the repository (tracked or to be committed, not ignored)."""
    listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard",
                             "outputs/nir3"], capture_output=True, text=True, encoding="utf-8").stdout.splitlines()
    return sorted(p for p in listed if (ROOT / p).is_file())


def run(command, timeout=7200, env=None):
    done = subprocess.run([sys.executable, *command], capture_output=True, text=True, encoding="utf-8", cwd=ROOT,
                          timeout=timeout, env=env)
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


def checks():
    result = {}
    for name, command in CHECKS:
        code, out, err = run(command)
        result[name] = out.strip().splitlines()[-1] if code == 0 and out.strip() else f"exit {code}: {err[-300:]}"
    return result


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf8"))


def results():
    """Verdicts and key numbers of NIR-3 (research/NIR3.md §30–§32)."""
    manifest = load("research/nir3_manifest.json")
    reading = load("outputs/nir3/reading.json")["verdicts"]
    review = load("outputs/nir3/eval/review/reading.json")
    summary = load("outputs/nir3/eval/review/summary.json")
    conclusions = load("outputs/nir3/conclusions.json")
    seeds = load("outputs/nir3/ctrl_seeds/reading.json")
    recase = load("outputs/nir3/recase_regression.json")["counts"]
    gpu = next(e for e in manifest["addenda"] if e["kind"] == "gpu_budget")
    return {"protocol": "research/nir3_protocol.md", "frozen_sha256": manifest["frozen_sha256"],
            "addenda": len(manifest["addenda"]),
            "code_revisions": sum(e.get("kind") == "code_revision" for e in manifest["addenda"]),
            "verdicts": {"c1": {"main": reading["c1"]["main"], "second": reading["c1"]["second"]},
                         "c2": reading["c2"], "c3_main": review["c3"]["main"], "c4": review["c4"]["verdict"],
                         "c5": reading["c5"], "c6": reading["c6"]},
            "main_experiment": {"questions": 14757, "physical_calls": gpu["physical_calls"],
                                "violating_states": gpu["violating_states"], "machine_hours": gpu["machine_hours"],
                                "logical_queries": conclusions["cost"]["logical_total"]},
            "review": {"labelled_states": summary["counts"]["labelled_states"],
                       "new_labels": summary["counts"]["new_labels"], "labels": summary["counts"]["labels"],
                       "independent": False},
            "confirmed_chains": {"sample": conclusions["confirmed"]["all"]["sound"],
                                 "estimated_of_2031": conclusions["confirmed"]["all"]["estimated_sound"]},
            "ctrl_seeds": {"main_copy_equals_task19": seeds["main_copy_equals_task19"],
                           "sanity_f1": {m: v["sanity_mean_f1"] for m, v in seeds["models"].items()},
                           "c1": {c: {m: p["verdict"] for m, p in v["per_model"].items()} for c, v in seeds["c1"].items()},
                           "status": seeds["status"]},
            "recase_regression": recase, "summary": "research/NIR3.md §30 (Итоги), §31, §32"}


def snapshot():
    now = datetime.now(timezone.utc).isoformat()
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    document = json.loads(VERIFICATION.read_text(encoding="utf8"))
    tests = unit_tests()
    new = {"checked_at_utc": now, "phase": PHASE, "base_commit": head, "tests": tests, "checks": checks(),
           "nir3_remaining_percent": 0, "nir3": results(),
           "files": {p: digest((ROOT / p).read_bytes()) for p in DOCUMENTS + code_files() + DATA + result_files()}}
    top = {k: v for k, v in document.items() if not k.startswith("history_") and k != "clean_install"}
    history = {k: v for k, v in document.items() if k.startswith("history_")}
    if top.get("phase") == NIR2_PHASE:
        if ARCHIVE in history:
            raise SystemExit(f"{ARCHIVE} exists; the snapshot of NIR-2 is archived once")
        history = {ARCHIVE: top, **history}
    elif top.get("phase") != PHASE:
        raise SystemExit(f"unexpected top snapshot: {top.get('phase')}")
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
