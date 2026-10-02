"""Signal of directed search on the dev part (PLAN_NIR3.md, Задача 11; nir3/signal.py, research/method.md §16.8).

dev [--device cuda] — every model of nir3.adapter.NAMES on the questions of data/sberquad_val_dev.jsonl whose
    annotation matches the context: the answers of predict_with_signal equal predict(); an incorrect answer never
    has a negative margin; the margin of correct answers; the time of the signal.
    -> outputs/nir3/oracle/dev.json (counts only; the dev part is development data).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir2 import models
from nir2 import oracle as nir2_oracle
from nir3 import adapter, oracle
from scripts.audit_sberquad import digest, write_atomic

OUTPUT = ROOT / "outputs/nir3/oracle"
DEV = "data/sberquad_val_dev.jsonl"


def rows_of(path):
    rows = [json.loads(line) for line in (ROOT / path).read_text(encoding="utf8").splitlines() if line.strip()]
    return [r for r in rows if all(r["context"][s:s + len(t)] == t
                                   for t, s in zip(r["answers"]["text"], r["answers"]["answer_start"]))]


def model_check(name, rows, device):
    reader = adapter.Reader(name, device)
    pairs = [(r["context"], r["question"]) for r in rows]
    golds = [oracle.references(r) for r in rows]
    started = time.time()
    plain = [a for b in range(0, len(pairs), oracle.PAIRS_PER_CALL) for a in reader.predict(pairs[b:b + oracle.PAIRS_PER_CALL])]
    plain_seconds = time.time() - started
    started = time.time()
    rich = [x for b in range(0, len(pairs), oracle.PAIRS_PER_CALL)
            for x in reader.predict_with_signal(pairs[b:b + oracle.PAIRS_PER_CALL], golds[b:b + oracle.PAIRS_PER_CALL])]
    signal_seconds = time.time() - started
    counts = Counter()
    for row, a, (b, sig) in zip(rows, plain, rich):
        counts["same_answer"] += (a["text"], a["start"], a["end"], a["empty"]) == (b["text"], b["start"], b["end"], b["empty"])
        correct = nir2_oracle.correct(*nir2_oracle.score(b["text"], row["answers"]["text"]))
        side = "correct" if correct else "incorrect"
        if sig["margin"] is None:
            counts[f"{side}_margin_none"] += 1
        else:
            counts[f"{side}_margin_{'negative' if sig['margin'] < 0 else 'nonnegative'}"] += 1
        counts["abstention_scored"] += sig["abstain"] is not None
    return {**dict(counts), "questions": len(rows), "device": device, "seconds_predict": round(plain_seconds, 1),
            "seconds_with_signal": round(signal_seconds, 1)}


def dev(device="cuda", path=OUTPUT / "dev.json"):
    rows = rows_of(DEV)
    result = {"schema": "nir3_oracle_dev", "input": DEV, "input_sha256": digest((ROOT / DEV).read_bytes()),
              "questions_with_matching_annotation": len(rows), "signal": oracle.SIGNAL,
              "code_sha256": {p: digest((ROOT / p).read_bytes()) for p in ("nir3/adapter.py", "nir3/signal.py",
                                                                         "nir3/oracle.py")},
              "models": {}}
    for name in adapter.NAMES:
        result["models"][name] = model_check(name, rows, device)
        print(name, result["models"][name], flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["dev"])
    cli.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = cli.parse_args(argv)
    dev(models.pick_device(args.device))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
