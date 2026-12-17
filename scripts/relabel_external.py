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


class LM:
    """ruGPT-3 large in fp32 on CPU: the summed log-probability of a sentence after the BOS token."""

    def __init__(self, path=LM_PATH):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).eval()
        self.bos = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else self.tokenizer.eos_token_id

    def score(self, texts, batch=16):
        """[(sum log p, number of tokens)] of the texts."""
        torch = self.torch
        out = []
        for n in range(0, len(texts), batch):
            ids = [[self.bos] + self.tokenizer(t, add_special_tokens=False)["input_ids"][:254] for t in texts[n:n + batch]]
            width = max(map(len, ids))
            pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
            x = torch.tensor([i + [pad] * (width - len(i)) for i in ids])
            mask = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i in ids])
            with torch.inference_mode():
                logits = self.model(input_ids=x, attention_mask=mask).logits.float()
            logp = torch.log_softmax(logits[:, :-1], dim=-1).gather(2, x[:, 1:].unsqueeze(-1)).squeeze(-1)
            logp = logp * mask[:, 1:]
            for row, i in zip(logp, ids):
                out.append((float(row.sum()), len(i) - 1))
        return out


def lm_external(limit_train=2000):
    """RuBLiMP: accuracy of P(good) > P(bad) on 200 pairs per paradigm; RuCoLA: mean log-probability per token, the
    threshold with the best MCC on 2000 sentences of the train split (first by SHA-256), MCC on in-domain dev."""
    lm = LM()
    pairs = rublimp(RUBLIMP_LM)
    good = lm.score([p["good"] for p in pairs])
    bad = lm.score([p["bad"] for p in pairs])
    by = {}
    for p, g, b in zip(pairs, good, bad):
        by.setdefault(p["paradigm"], []).append(g[0] > b[0])
    rublimp_result = {"pairs": len(pairs), "accuracy": round(sum(sum(v) for v in by.values()) / len(pairs), 4),
                      "by_paradigm": {k: round(sum(v) / len(v), 3) for k, v in sorted(by.items())}}
    train = sorted(rucola("in_domain_train"), key=lambda r: digest(f"{SEED}:{r['id']}"))[:limit_train]
    dev = rucola()
    mean = lambda rows: [s / max(n, 1) for s, n in lm.score([r["sentence"] for r in rows])]
    tv, dv = mean(train), mean(dev)
    best = max(sorted(set(round(v, 3) for v in tv)),
               key=lambda t: mcc([(r["acceptable"], v >= t) for r, v in zip(train, tv)]) or -1)
    rucola_result = {"train_sentences": len(train), "threshold": best,
                     "train_mcc": mcc([(r["acceptable"], v >= best) for r, v in zip(train, tv)]),
                     "dev_mcc": mcc([(r["acceptable"], v >= best) for r, v in zip(dev, dv)]),
                     "dev_accuracy": round(sum((v >= best) == bool(r["acceptable"]) for r, v in zip(dev, dv)) / len(dev), 4)}
    document = {"model": "ai-forever/rugpt3large_based_on_gpt2", "rublimp": rublimp_result, "rucola": rucola_result}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "lm.json").write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return document


def lm_delta():
    """ΔLP of every step unit (§24.5 S1): (log P(after) − log P(before)) / tokens of before, the marks ⟦ ⟧ removed."""
    lm = LM()
    units = [u for u in read_jsonl(ROOT / "outputs/relabel/units.jsonl") if u["type"] != "source"]
    clean = lambda t: t.replace("⟦", "").replace("⟧", "")
    before = lm.score([clean(u["before"]) for u in units])
    after = lm.score([clean(u["after"]) for u in units])
    rows = [{"id": u["id"], "delta_lp": round((a[0] - b[0]) / max(b[1], 1), 4)} for u, b, a in zip(units, before, after)]
    write_jsonl(ROOT / "outputs/relabel/lm_delta.jsonl", rows)
    return {"units": len(rows)}


def score():
    """MCC and accuracy of every judge on RuCoLA in-domain dev, accuracy on the 450 pairs of RuBLiMP."""
    truth = {r["id"]: r for r in rucola()}
    keys = {judge_pair(p)[0]["id"]: judge_pair(p)[1] for p in rublimp(RUBLIMP_JUDGE)}
    result = {}
    for path in sorted(OUTPUT.glob("*_rucola.jsonl")):
        rows = [r for r in read_jsonl(path) if r.get("acceptable") in (0, 1) and r["id"] in truth]
        pairs = [(truth[r["id"]]["acceptable"], r["acceptable"]) for r in rows]
        by_type = {}
        for r in rows:
            t = truth[r["id"]]
            by_type.setdefault(t["error_type"] if not t["acceptable"] else "acceptable", []).append(
                r["acceptable"] == t["acceptable"])
        result[path.stem] = {"n": len(pairs), "missing": len(truth) - len(pairs), "mcc": mcc(pairs),
                             "accuracy": round(sum(a == b for a, b in pairs) / len(pairs), 4) if pairs else None,
                             "recall_by_type": {k: round(sum(v) / len(v), 3) for k, v in sorted(by_type.items())}}
    for path in sorted(OUTPUT.glob("*_rublimp.jsonl")):
        rows = [r for r in read_jsonl(path) if r.get("choice") in ("A", "B") and r["id"] in keys]
        result[path.stem] = {"n": len(rows), "missing": len(keys) - len(rows),
                             "accuracy": round(sum(r["choice"] == keys[r["id"]] for r in rows) / len(rows), 4) if rows else None}
    (OUTPUT / "scores.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="command", required=True)
    for name in ("prepare", "lm", "delta", "score"):
        sub.add_parser(name)
    args = cli.parse_args()
    action = {"prepare": prepare, "lm": lm_external, "delta": lm_delta, "score": score}[args.command]
    print(json.dumps(action(), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
