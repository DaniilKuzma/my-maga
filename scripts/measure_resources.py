"""Measure wall time, peak memory and output size of generate_qa.py configurations (PLAN.md, З13).

Each configuration runs as a fresh process on the same input, so parser models load cold every time.
Peak memory is the child's peak working set (Windows: PeakWorkingSetSize via psapi; POSIX: ru_maxrss).
Startup cost is measured on a one-record input and subtracted to get the per-record cost.

    python scripts/measure_resources.py --output outputs/resources/ranks_1_100.json
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import audit_sberquad as audit

ALL_FAMILIES = "time_group_move,argument_group_move,source_group_move,place_group_move,adverbial_clause_swap"
# The methods planned for the main experiment (PLAN.md, З16).
CONFIGS = {
    "M0": [],
    "M1": ["--candidates", "all", "--positions", "clause"],
    "M2": ["--candidates", "all", "--positions", "clause", "--families", ALL_FAMILIES],
    "M2+S": ["--candidates", "all", "--positions", "clause", "--families", ALL_FAMILIES, "--parser-check", "subtree"],
    "M2+L": ["--candidates", "all", "--positions", "clause", "--families", ALL_FAMILIES, "--casing", "lexicon"],
}


# The measured interpreter reports its own peak: on Windows a venv python.exe is a launcher that
# starts the real interpreter as a child, so measuring the launched process would miss the models.
PEAK_WRAPPER = """
import ctypes, json, os, runpy, sys
def peak():
    if os.name == "nt":
        class C(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t)]
            _fields_ += [(n, ctypes.c_size_t) for n in ("WorkingSetSize", "a", "b", "c", "d", "PagefileUsage", "PeakPagefileUsage")]
        c = C(); c.cb = ctypes.sizeof(c)
        kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(C), ctypes.c_ulong]
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return None
        return c.PeakWorkingSetSize
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
script = sys.argv[1]
sys.argv = sys.argv[1:]
try:
    runpy.run_path(script, run_name="__main__")
finally:
    with open(os.environ["MEASURE_PEAK_FILE"], "w") as stream:
        json.dump({"peak_bytes": peak()}, stream)
"""


def run_measured(args, cwd, peak_file):
    """Run generate_qa.py through PEAK_WRAPPER; return (seconds, peak_bytes, returncode, stderr tail)."""
    env = dict(os.environ, MEASURE_PEAK_FILE=str(peak_file))
    start = time.perf_counter()
    completed = subprocess.run([sys.executable, "-c", PEAK_WRAPPER, *args], cwd=cwd, env=env,
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    seconds = time.perf_counter() - start
    peak = json.loads(Path(peak_file).read_text())["peak_bytes"] if Path(peak_file).exists() else None
    return seconds, peak, completed.returncode, completed.stderr.decode("utf8", "replace")[-500:]


def machine():
    info = {"platform": platform.platform(), "processor": platform.processor(), "logical_cpus": os.cpu_count(),
            "python": sys.version.split()[0]}
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        info["total_ram_bytes"] = status.ullTotalPhys
    return info


def sberquad_inputs(contexts, one_path, all_path):
    """First `contexts` contexts in the fixed SberQuAD order (already-used ranks only):
    one question per context (the minimal id, as in the historical corpora) and all questions."""
    import pyarrow.parquet as pq
    cache = ROOT / f".cache/sberquad-audit/train-{audit.REVISION}.parquet"
    if audit.digest(cache.read_bytes()) != cache.with_suffix(".sha256").read_text().strip():
        raise ValueError("Dataset checksum mismatch")
    groups = {}
    for row in pq.read_table(cache).to_pylist():
        groups.setdefault(row["context"], []).append(row)
    order = sorted(groups, key=lambda c: (audit.digest(audit.SEED + "\n" + c), c))[:contexts]
    rows = [sorted(groups[c], key=lambda r: (int(r["id"]), audit.canonical(r))) for c in order]
    one_path.write_text("".join(json.dumps(g[0], ensure_ascii=False) + "\n" for g in rows), encoding="utf8")
    all_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for g in rows for r in g), encoding="utf8")
    return len(rows), sum(len(g) for g in rows)


def median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def measure(input_path, configs, work, repeats):
    lines = [l for l in input_path.read_text(encoding="utf8").splitlines() if l.strip()]
    one = work / (input_path.stem + ".one.jsonl")
    one.write_text(lines[0] + "\n", encoding="utf8")
    results = {}
    for name, flags in configs.items():
        runs = {}
        for label, source in [("startup", one), ("full", input_path)]:
            timings, peaks = [], []
            for repeat in range(repeats):
                output = work / f"{input_path.stem}.{name.replace('+', '_')}.{label}.{repeat}" / "run.jsonl"
                args = [str(ROOT / "scripts/generate_qa.py"), str(source), "--output", str(output), *flags]
                seconds, peak, code, stderr = run_measured(args, ROOT, output.parent.with_suffix(".peak.json"))
                if code != 0:
                    raise RuntimeError(f"{name} {label} failed: {stderr}")
                timings.append(seconds)
                peaks.append(peak)
            summary = json.loads(output.with_suffix(".summary.json").read_text(encoding="utf8"))
            files = [output, output.with_suffix(".allowed.jsonl"), output.with_suffix(".review-template.jsonl")]
            if any(p is None for p in peaks):
                raise RuntimeError(f"{name} {label}: peak memory unavailable")
            seconds, peak = median(timings), max(peaks)
            runs[label] = {"seconds": round(seconds, 2), "seconds_all_repeats": [round(t, 2) for t in timings],
                           "peak_memory_mb": round(peak / 2**20, 1),
                           "records": summary["processed_records"], "candidates": sum(summary["candidate_states"].values()),
                           "candidate_states": summary["candidate_states"],
                           "output_mb": round(sum(f.stat().st_size for f in files) / 2**20, 3),
                           "checkpoints_mb": round(sum(p.stat().st_size for p in output.with_suffix(".checkpoints").glob("*")) / 2**20, 3)}
        full, start = runs["full"], runs["startup"]
        records = max(1, full["records"] - 1)
        results[name] = dict(runs, seconds_per_record=round((full["seconds"] - start["seconds"]) / records, 4),
                             output_mb_per_record=round(full["output_mb"] / max(1, full["records"]), 5), flags=flags)
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--contexts", type=int, default=100, help="First N contexts (already-used ranks)")
    cli.add_argument("--repeats", type=int, default=3, help="Runs per configuration; median time, max peak memory")
    cli.add_argument("--one-configs", default="M0,M1,M2,M2+S,M2+L", help="Configurations for one question per context")
    cli.add_argument("--all-configs", default="M0,M2,M2+S", help="Configurations for all questions of each context")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Measurement exists; use a new path")
    if args.contexts > 500:
        cli.error("Only already-used ranks 1-500 may be used for development measurements")
    plans = {}
    for label, names in [("one_question_per_context", args.one_configs), ("all_questions", args.all_configs)]:
        chosen = [n for n in names.split(",") if n]
        if any(n not in CONFIGS for n in chosen):
            cli.error(f"Unknown configuration in {names}")
        plans[label] = {n: CONFIGS[n] for n in chosen}
    (ROOT / ".cache").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as name:
        work = Path(name)
        inputs = {"one_question_per_context": work / "one_question_per_context.jsonl",
                  "all_questions": work / "all_questions.jsonl"}
        contexts, questions = sberquad_inputs(args.contexts, inputs["one_question_per_context"], inputs["all_questions"])
        if args.contexts <= 100:
            # Same first-question sources as the historical pilot and validation corpora (З13 comparability).
            historical = [json.loads(l)["source"] for f in ["sberquad_pilot.jsonl", "sberquad_validation.jsonl"]
                          for l in (ROOT / "data" / f).read_text(encoding="utf8").splitlines()][:args.contexts]
            fresh = [json.loads(l) for l in inputs["one_question_per_context"].read_text(encoding="utf8").splitlines()]
            if fresh != historical:
                raise ValueError("One-question input differs from the historical corpora")
        result = {"measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "machine": machine(),
                  "input": {"contexts": contexts, "ranks": [1, args.contexts],
                            "one_question_per_context_records": contexts, "all_questions_records": questions},
                  "note": "Fresh process per run (cold model load); median of repeats for time, max for peak memory; the interpreter reports its own peak working set; no QA model inference.", "repeats": args.repeats}
        for label, plan in plans.items():
            result[label] = measure(inputs[label], plan, work, args.repeats) if plan else {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps({k: {m: (v["full"]["seconds"], v["full"]["peak_memory_mb"], v["seconds_per_record"]) for m, v in result[k].items()}
                      for k in plans}, ensure_ascii=False))


if __name__ == "__main__":
    main()
