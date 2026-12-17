"""Проверка компонентов переразметки на корпусах с человеческой разметкой (research/method.md §24.6).

  python scripts/relabel_external.py prepare          -> .cache/external/judge/ (предложения без меток для судей)
  python scripts/relabel_external.py lm [--limit N]   -> outputs/relabel/external/lm_*.json (ruGPT-3: RuBLiMP, RuCoLA)
  python scripts/relabel_external.py delta            -> outputs/relabel/lm_delta.jsonl (ΔLP ходов, §24.5 S1)
  python scripts/relabel_external.py score            -> outputs/relabel/external/scores.json (MCC, точность судей)

Корпуса лежат в .cache/external/ (вне git): RuCoLA (RussianNLP/RuCoLA, data/*.csv), RuBLiMP (RussianNLP/rublimp,
<парадигма>.parquet). В outputs идут только id, ответы и счётчики, не тексты корпусов.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXTERNAL = ROOT / ".cache/external"
JUDGE = EXTERNAL / "judge"
OUTPUT = ROOT / "outputs/relabel/external"
SEED = "20261217"
RUBLIMP_LM, RUBLIMP_JUDGE = 200, 10  # pairs per paradigm (§24.6)
CHUNK = 250
LM_PATH = ROOT / ".cache/hf/rugpt3large"


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rucola(split="in_domain_dev"):
    with open(EXTERNAL / "rucola" / f"{split}.csv", encoding="utf8") as stream:
        return [{"id": f"{split}:{r['id']}", "sentence": r["sentence"], "acceptable": int(r["acceptable"]),
                 "error_type": r["error_type"]} for r in csv.DictReader(stream)]


def rublimp(per_paradigm):
    """The first `per_paradigm` pairs of every paradigm by SHA-256 [SEED, id]; the grammatical one is `good`."""
    import pyarrow.parquet as pq
    pairs = []
    for path in sorted((EXTERNAL / "rublimp").glob("*.parquet")):
        rows = pq.read_table(path).to_pylist()
        rows.sort(key=lambda r: digest(f"{SEED}:{r['id']}"))
        for r in rows[:per_paradigm]:
            pairs.append({"id": f"{path.stem}:{r['id']}", "paradigm": path.stem, "good": r["source_sentence"],
                          "bad": r["target_sentence"]})
    return pairs


def judge_pair(pair):
    """The pair as a judge sees it: A and B in the order given by the parity of SHA-256 [SEED, id]."""
    good_first = int(digest(f"{SEED}:order:{pair['id']}"), 16) % 2 == 0
    a, b = (pair["good"], pair["bad"]) if good_first else (pair["bad"], pair["good"])
    return {"id": pair["id"], "A": a, "B": b}, ("A" if good_first else "B")


def prepare():
    JUDGE.mkdir(parents=True, exist_ok=True)
    rows = rucola()
    for n in range(0, len(rows), CHUNK):
        write_jsonl(JUDGE / f"rucola_in_dev_{n // CHUNK + 1}.jsonl", [{"id": r["id"], "sentence": r["sentence"]} for r in rows[n:n + CHUNK]])
    pairs = [judge_pair(p)[0] for p in rublimp(RUBLIMP_JUDGE)]
    write_jsonl(JUDGE / "rublimp_pairs.jsonl", pairs)
    return {"rucola_in_dev": len(rows), "rublimp_pairs": len(pairs)}


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def mcc(pairs):
    """Matthews correlation of [(truth 0/1, prediction 0/1)]; None when undefined."""
    tp = sum(t and p for t, p in pairs)
    tn = sum((not t) and (not p) for t, p in pairs)
    fp = sum((not t) and p for t, p in pairs)
    fn = sum(t and (not p) for t, p in pairs)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return round((tp * tn - fp * fn) / den, 4) if den else None


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    args = cli.parse_args()
    if args.command == "prepare":
        print(json.dumps(prepare(), ensure_ascii=False))


if __name__ == "__main__":
    main()
