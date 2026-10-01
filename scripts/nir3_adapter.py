"""Adapter of NIR-3 (PLAN_NIR3.md, Задача 2): its own windows against the adapter of NIR-2.

compare [--device cuda|cpu] — every model of nir3.adapter.NAMES on all questions of the dev part
    (data/sberquad_val_dev.jsonl) with both adapters on one loaded model: windows and predicted spans of the pairs
    that fit in one window (no overflow), where both adapters must agree (user decision 01.10.2026); pairs with
    overflow are only counted here and go to the regression of Задача 3
    -> outputs/nir3/adapter/compare_dev.json. Only counts are written; the dev part is development data.
"""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir2 import models, oracle
from nir3 import adapter
from scripts.audit_sberquad import digest, write_atomic

OUTPUT = ROOT / "outputs/nir3/adapter"
DEV = "data/sberquad_val_dev.jsonl"
PAIRS_PER_CALL = 16  # as nir2/runner.py::BATCH


def rows_of(path):
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf8").splitlines() if line.strip()]


def nir2_windows(tokenizer, pairs):
    """The windows of the NIR-2 adapter (nir2/models.py::Reader.predict), grouped by pair."""
    s = models.SETTINGS
    encoded = tokenizer([q for _, q in pairs], [c for c, _ in pairs], truncation="only_second",
                        max_length=s["max_length"], stride=s["stride"], return_overflowing_tokens=True,
                        return_offsets_mapping=True, padding=s["padding"])
    keys = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in encoded]
    grouped = [[] for _ in pairs]
    for window, owner in enumerate(encoded["overflow_to_sample_mapping"]):
        item = {k: list(encoded[k][window]) for k in keys}
        item["sequence_ids"] = encoded.sequence_ids(window)
        item["offset_mapping"] = [tuple(o) for o in encoded["offset_mapping"][window]]
        grouped[owner].append(item)
    return grouped


def fits(windows):
    """The tokenizer puts the pair in one window: no overflow (user decision 01.10.2026, research/NIR3.md §10).
    Only such pairs enter the test of agreement with the NIR-2 adapter."""
    return len(windows) == 1


def same_windows(mine, theirs):
    keys = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in theirs[0]]
    return len(mine) == len(theirs) and all(
        all(a[k] == b[k] for k in keys) and a["sequence_ids"] == b["sequence_ids"]
        and a["offset_mapping"] == b["offset_mapping"] for a, b in zip(mine, theirs))


def span(answer):
    return answer["text"], answer["start"], answer["end"], answer["empty"]


def compare_model(name, rows, device):
    reader = adapter.Reader(name, device)
    pairs = [(r["context"], r["question"]) for r in rows]
    grouped = [[] for _ in pairs]
    for owner, window in reader.windows(pairs):
        grouped[owner].append(window)
    theirs = nir2_windows(reader.tokenizer, pairs)
    started = time.time()
    new, old = [], []
    for begin in range(0, len(pairs), PAIRS_PER_CALL):
        chunk = pairs[begin:begin + PAIRS_PER_CALL]
        new += reader.predict(chunk)
        old += models.Reader.predict(reader, chunk)
    seconds = round(time.time() - started, 1)
    counts = {"questions": len(rows), "single_window": 0, "single_identical_windows": 0, "overflow": 0,
              "max_windows": max(len(w) for w in grouped), "windows": sum(len(w) for w in grouped),
              "nir2_windows": sum(len(w) for w in theirs), "single_identical_answers": 0,
              "single_max_score_difference": 0.0, "overflow_changed_answers": 0,
              "source_correct": {"nir2": 0, "nir3": 0}, "overflow_source_correct": {"nir2": 0, "nir3": 0}}
    for row, mine, previous, a, b in zip(rows, grouped, theirs, new, old):
        golds = row["answers"]["text"]
        right = {key: oracle.correct(*oracle.score(answer["text"], golds)) for key, answer in (("nir3", a), ("nir2", b))}
        for key in right:
            counts["source_correct"][key] += right[key]
        if fits(mine):
            counts["single_window"] += 1
            counts["single_identical_windows"] += same_windows(mine, previous)
            counts["single_identical_answers"] += span(a) == span(b)
            if a["score"] is not None and b["score"] is not None:
                counts["single_max_score_difference"] = max(counts["single_max_score_difference"],
                                                            round(abs(a["score"] - b["score"]), 4))
        else:
            counts["overflow"] += 1
            counts["overflow_changed_answers"] += span(a) != span(b)
            for key in right:
                counts["overflow_source_correct"][key] += right[key]
    return {**counts, "device": models.device_info(device), "seconds": seconds}


def compare(device="cuda", path=OUTPUT / "compare_dev.json"):
    rows = rows_of(DEV)
    result = {"schema": "nir3_adapter_compare", "input": DEV, "input_sha256": digest((ROOT / DEV).read_bytes()),
              "code_sha256": {p: digest((ROOT / p).read_bytes()) for p in ("nir3/adapter.py", "nir2/models.py",
                                                                         "scripts/qa_pilot.py")},
              "settings": adapter.SETTINGS, "settings_sha256": adapter.settings_sha256(),
              "nir2_settings_sha256": models.settings_sha256(),
              "packages": {p: version(p) for p in ("torch", "transformers", "tokenizers")},
              "agreement_condition": "the tokenizer puts the pair in one window (no overflow); pairs with overflow "
                                     "are counted only and go to the regression of Задача 3 (user decision "
                                     "01.10.2026)",
              "pairs_per_call": PAIRS_PER_CALL, "models": {}}
    for name in adapter.NAMES:
        if not models.record_path(name).exists() or models.verify_files(name):
            raise SystemExit(f"{name}: model files missing or changed")
        result["models"][name] = compare_model(name, rows, device)
        print(name, {k: v for k, v in result["models"][name].items() if k != "device"}, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["compare"])
    cli.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = cli.parse_args(argv)
    compare(models.pick_device(args.device))


if __name__ == "__main__":
    main()
