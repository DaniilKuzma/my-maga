"""End-to-end run of the NIR-2 system and resources (PLAN_NIR2.md, Задача 9; research/NIR2.md §17).

input  — all questions of the 100 contexts of SberQuAD train ranks 1-100 (the project order of NIR-1, already
         used and reviewed there) -> outputs/nir2/smoke/input.jsonl (once).
run    — the whole chain through the command-line tools, each step timed: generator S2 (generate_qa.py) and S3
         (generate_ext.py --attachment-guards tree) -> suites (nir2_suite.py) -> every experiment model on the
         sources and on both suites on the GPU (nir2_run.py) -> summary (nir2_summary.py) -> review packet
         (nir2_review.py packet). Steps with finished outputs are not repeated. Resources and the extrapolation
         to the eval corpora -> outputs/nir2/smoke/resources.json.
pilot  — check of the system against the QA pilot of NIR-1: suites from the NIR-1 M2 runs (train ranks 501-1500
         and XQuAD, corpora nir1_m2_*), mbert_squad1 on them, per-test comparison with outputs/qa_pilot/tests/
         -> outputs/nir2/smoke/pilot_check.json.
The train ranks and the NIR-1 runs are check data: nothing here enters the conclusions of NIR-2.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir2 import models, suite as suites
from scripts.audit_sberquad import canonical, digest, write_atomic

OUTPUT = ROOT / "outputs/nir2/smoke"
CORPUS = "smoke_train_1_100"
FIVE = "time_group_move,argument_group_move,source_group_move,place_group_move,adverbial_clause_swap"
S2 = ["--candidates", "all", "--positions", "clause", "--families", FIVE, "--parse-cache", ".cache/parses"]
PYTHON = sys.executable
# Eval corpora for the extrapolation (research/NIR2.md §8) and the generator runs that give tests per question:
# the dev part of validation (S2, Задача 8) for SberQuAD, the NIR-1 M2 run for XQuAD (same configuration).
EVAL = {"sberquad_val_eval": {"questions": 3139, "tests_from": "outputs/nir2/attachment/dev/S2/run.jsonl",
                              "questions_of_run": 773, "metric": "sberquad_metrics"},
        "xquad_ru": {"questions": 1190, "tests_from": "outputs/main_experiment/xquad/M2/run.jsonl",
                     "questions_of_run": 1190, "metric": "xquad_metrics"}}


def step(log, name, command, done):
    """Run one command-line step unless its output exists; the wall time goes to the log."""
    if done.exists() and name in log:
        return
    started = time.perf_counter()
    result = subprocess.run([PYTHON, *command], capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    if result.returncode:
        raise SystemExit(f"{name} failed:\n{result.stderr[-3000:]}")
    log[name] = {"seconds": round(time.perf_counter() - started, 2), "stdout_tail": result.stdout.strip()[-300:]}
    write_atomic(OUTPUT / "steps.json", json.dumps(log, ensure_ascii=False, indent=1) + "\n")


def build_input():
    from nir2 import data
    from scripts import main_experiment as nir1
    path = OUTPUT / "input.jsonl"
    if path.exists():
        return path
    train = data.load({"train": data.sources()["train"]})["train"]
    groups, order = nir1.sberquad_order(train)
    rows = [r for c in order[:100] for r in sorted(groups[c], key=lambda r: (int(r["id"]), canonical(r)))]
    write_atomic(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return path


def run_chain():
    path = build_input()
    log = json.loads((OUTPUT / "steps.json").read_text(encoding="utf8")) if (OUTPUT / "steps.json").exists() else {}
    generated = {"S2": OUTPUT / "gen/S2/run.jsonl", "S3": OUTPUT / "gen/S3/run.jsonl"}
    step(log, "generator S2", ["scripts/generate_qa.py", str(path), "--output", str(generated["S2"]), *S2],
         generated["S2"])
    step(log, "generator S3", ["scripts/generate_ext.py", str(path), "--output", str(generated["S3"]), *S2,
                               "--attachment-guards", "tree"], generated["S3"])
    for name, run in generated.items():
        step(log, f"suite {name}", ["scripts/nir2_suite.py", "--run", str(run), "--corpus", CORPUS, "--output",
                                    str(OUTPUT / f"suites/{name}")], OUTPUT / f"suites/{name}/suite.json")
    runs = []
    for model in models.MODELS:
        for kind, name, source in (("sources", "sources", path), ("suite", "S2", OUTPUT / "suites/S2/suite.jsonl"),
                                   ("suite", "S3", OUTPUT / "suites/S3/suite.jsonl")):
            out = OUTPUT / f"runs/{model}/{name}"
            step(log, f"run {model} {name}", ["scripts/nir2_run.py", "--model", model, "--kind", kind, "--corpus",
                                              CORPUS, "--input", str(source), "--output", str(out)], out / "run.json")
            if kind == "suite":
                runs.append(out)
    step(log, "summary", ["scripts/nir2_summary.py", *sum((["--run", str(r)] for r in runs), []), "--output",
                          str(OUTPUT / "summary.json")], OUTPUT / "summary.json")
    step(log, "review packet", ["scripts/nir2_review.py", "packet", *sum((["--run", str(r)] for r in runs), []),
                                "--output", str(OUTPUT / "review")], OUTPUT / "review/key.json")
    return resources(log, runs)


def tests_per_question(run_path, questions):
    tests, _ = suites.build(ROOT / run_path, "check", require_config=False)
    return round(len(tests) / questions, 4)


def resources(log, runs):
    per_model = {}
    for model in models.MODELS:
        calls = seconds = 0.0
        vram = ram = 0
        for name in ("sources", "S2", "S3"):
            run = json.loads((OUTPUT / f"runs/{model}/{name}/run.json").read_text(encoding="utf8"))
            first = run["invocations"][0]
            calls += first["model_calls"]
            seconds += first["seconds"]
            vram = max(vram, first["peak_vram_mb"] or 0)
            ram = max(ram, first["peak_ram_mb"] or 0)
        per_model[model] = {"model_calls": int(calls), "seconds": round(seconds, 2),
                            "seconds_per_call": round(seconds / calls, 5) if calls else None,
                            "peak_vram_mb": vram, "peak_ram_mb": ram,
                            "device": json.loads((OUTPUT / f"runs/{model}/S2/run.json").read_text(encoding="utf8"))
                            ["invocations"][0]["device"]}
    questions = sum(1 for _ in (OUTPUT / "input.jsonl").open(encoding="utf8"))
    generator_seconds = log["generator S2"]["seconds"] + log["generator S3"]["seconds"]
    extrapolation = {}
    for corpus, spec in EVAL.items():
        per_question = tests_per_question(spec["tests_from"], spec["questions_of_run"])
        calls = round(spec["questions"] * (1 + per_question))
        extrapolation[corpus] = {
            "questions": spec["questions"], "tests_per_question": per_question, "model_calls_per_model": calls,
            "generator_minutes_S2_and_S3": round(spec["questions"] * generator_seconds / questions / 60, 1),
            "models_minutes": {m: round(calls * v["seconds_per_call"] / 60, 1) for m, v in per_model.items()
                               if models.MODELS[m][spec["metric"]]}}
    total = sum(e["generator_minutes_S2_and_S3"] + sum(e["models_minutes"].values()) for e in extrapolation.values())
    suite_summaries = {name: json.loads((OUTPUT / f"suites/{name}/suite.json").read_text(encoding="utf8"))
                       for name in ("S2", "S3")}
    document = {
        "schema": "nir2_smoke_resources", "input": {"path": "outputs/nir2/smoke/input.jsonl", "questions": questions,
                                                    "contexts": 100, "sha256": digest((OUTPUT / "input.jsonl").read_bytes())},
        "steps_seconds": {k: v["seconds"] for k, v in log.items()},
        "suites": {n: {"tests": s["tests"], "layers": {k: v["tests"] for k, v in s["layers"].items()},
                       "build_errors": len(s["build_errors"]), "joined": s["joined_export_log"]}
                   for n, s in suite_summaries.items()},
        "models": per_model,
        "extrapolation": extrapolation, "total_hours_estimate": round(total / 60, 2),
        "limit_hours": 6, "sampling_needed": total / 60 > 6,
        "notes": ["seconds_per_call from the first invocation of each run on the smoke input (model load included)",
                  "tests per question: layer B of S2 built from the dev part (SberQuAD) and the NIR-1 M2 run (XQuAD);"
                  " S3 texts are a subset of S2 texts and come from the cache",
                  "the generator time scales with the questions of the smoke input"]}
    write_atomic(OUTPUT / "resources.json", json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return document


def pilot_check():
    """mbert_squad1 on the NIR-1 M2 suites against the saved pilot tests (З31), test by test."""
    from scripts.qa_pilot import OUTPUT as PILOT
    result = {"schema": "nir2_pilot_check", "note": "system check on NIR-1 data; pilot normalisation is SQuAD "
                                                    "v1.1 (ASCII punctuation), NIR-2 uses norm of §6.2", "corpora": {}}
    for corpus in ("sberquad", "xquad"):
        name = f"nir1_m2_{corpus}"
        directory = OUTPUT / "pilot_check" / corpus
        if not (directory / "suite.json").exists():
            tests, summary = suites.build(ROOT / f"outputs/main_experiment/{corpus}/M2/run.jsonl", name)
            suites.write(tests, summary, directory)
        run = directory / "run_mbert_squad1"
        if not (run / "run.json").exists() or json.loads((run / "run.json").read_text(encoding="utf8"))["status"] != "complete":
            done = subprocess.run([PYTHON, "scripts/nir2_run.py", "--model", "mbert_squad1", "--kind", "suite",
                                   "--corpus", name, "--input", str(directory / "suite.jsonl"), "--output", str(run)]
                                  + (["--resume"] if (run / "run.json").exists() else []),
                                  capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
            if done.returncode:
                raise SystemExit(done.stderr[-3000:])
        tests = {json.loads(l)["test_id"]: json.loads(l) for l in (directory / "suite.jsonl").open(encoding="utf8")}
        ours = {tests[r["test_id"]]["test_key"]: r for r in map(json.loads, (run / "predictions.jsonl").open(encoding="utf8"))}
        pilot = [json.loads(l) for l in (PILOT / f"tests/{corpus}.jsonl").open(encoding="utf8")]
        common = [p for p in pilot if p["key"] in ours]
        same_source = sum(p["source_prediction"]["text"] == ours[p["key"]]["source_prediction"]["text"]
                          and p["source_prediction"]["start"] == ours[p["key"]]["source_prediction"]["start"]
                          for p in common)
        same_test = sum(p["test_prediction"]["text"] == ours[p["key"]]["test_prediction"]["text"]
                        and p["test_prediction"]["start"] == ours[p["key"]]["test_prediction"]["start"] for p in common)
        flips = Counter((p["violation"], ours[p["key"]]["violation"]) for p in common)
        allow_pilot = [p for p in pilot if p["class"] == "ALLOW"]
        allow_ours = [r for r in ours.values() if "ALLOW" in r["layers"]]

        def rate(rows, flag="violation", base="source_correct"):
            den = sum(bool(r[base]) for r in rows)
            return round(sum(bool(r[flag]) for r in rows) / den, 4) if den else None
        result["corpora"][corpus] = {
            "pilot_tests": len(pilot), "our_tests": len(ours), "common_tests": len(common),
            "identical_source_prediction": same_source, "identical_test_prediction": same_test,
            "violation_pilot_vs_ours": {f"{a}->{b}": n for (a, b), n in sorted(flips.items())},
            "allow_violation_rate": {"pilot": rate(allow_pilot), "nir2": rate(allow_ours),
                                     "pilot_tests": len(allow_pilot), "nir2_tests": len(allow_ours)},
            "run": json.loads((run / "run.json").read_text(encoding="utf8"))["predictions_sha256"]}
    write_atomic(OUTPUT / "pilot_check.json", json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["input", "run", "pilot"])
    command = cli.parse_args().command
    if command == "input":
        print(build_input())
    elif command == "run":
        print(json.dumps({k: v for k, v in run_chain().items() if k in ("steps_seconds", "suites", "extrapolation",
                                                                       "total_hours_estimate")},
                         ensure_ascii=False, indent=1))
    else:
        print(json.dumps(pilot_check(), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
