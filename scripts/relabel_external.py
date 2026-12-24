"""Проверка компонентов переразметки на корпусах с человеческой разметкой (research/method.md §24.6).

  python scripts/relabel_external.py prepare          -> .cache/external/judge/ (предложения без меток для судей)
  python scripts/relabel_external.py lm               -> outputs/relabel/external/lm.json, lm_rublimp_pairs.jsonl, lm_rucola_sentences.jsonl
                                                         (ruGPT-3: RuBLiMP, RuCoLA; по парам и предложениям — только id и числа)
  python scripts/relabel_external.py delta            -> outputs/relabel/lm_delta.jsonl (ΔLP ходов, §24.5 S1)
  python scripts/relabel_external.py score            -> outputs/relabel/external/scores.json (MCC, точность судей)
  python scripts/relabel_external.py auc              -> outputs/relabel/external/s1_auc.json (ROC AUC −ΔLP, §24.13)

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
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUTPUT / "lm_rublimp_pairs.jsonl", [{"id": p["id"], "paradigm": p["paradigm"], "good_lp": g[0], "good_tokens": g[1],
                                               "bad_lp": b[0], "bad_tokens": b[1]} for p, g, b in zip(pairs, good, bad)])
    train = sorted(rucola("in_domain_train"), key=lambda r: digest(f"{SEED}:{r['id']}"))[:limit_train]
    dev = rucola()
    mean = lambda rows: [s / max(n, 1) for s, n in lm.score([r["sentence"] for r in rows])]
    tv, dv = mean(train), mean(dev)
    write_jsonl(OUTPUT / "lm_rucola_sentences.jsonl", [{"id": r["id"], "mean_lp": v} for r, v in zip(train + dev, tv + dv)])
    best = max(sorted(set(round(v, 3) for v in tv)),
               key=lambda t: mcc([(r["acceptable"], v >= t) for r, v in zip(train, tv)]) or -1)
    rucola_result = {"train_sentences": len(train), "threshold": best,
                     "train_mcc": mcc([(r["acceptable"], v >= best) for r, v in zip(train, tv)]),
                     "dev_mcc": mcc([(r["acceptable"], v >= best) for r, v in zip(dev, dv)]),
                     "dev_accuracy": round(sum((v >= best) == bool(r["acceptable"]) for r, v in zip(dev, dv)) / len(dev), 4)}
    document = {"model": "ai-forever/rugpt3large_based_on_gpt2", "rublimp": rublimp_result, "rucola": rucola_result}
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


GRAMMAR_CLASS = {"MARKED": 1, "BROKEN": 1, "OK": 0}  # UNSURE is left out (§24.13)


def roc_auc(truth, scores):
    """Area under the ROC curve; None when one class is absent. The share of pairs (positive, negative) ordered by the
    score, a tie counts half: by the mean ranks (Mann-Whitney), the same number as sklearn.metrics.roc_auc_score —
    scikit-learn is in no requirements file, and without it the test of the signal failed on CI."""
    import numpy as np
    truth, scores = np.asarray(truth, dtype=bool), np.asarray(scores, dtype=float)
    positive, negative = int(truth.sum()), int((~truth).sum())
    if not positive or not negative:
        return None
    _, group, size = np.unique(scores, return_inverse=True, return_counts=True)
    last = np.cumsum(size)  # the greatest rank of each group of equal scores
    ranks = (last - (size - 1) / 2)[group.ravel()]
    return round(float((ranks[truth].sum() - positive * (positive + 1) / 2) / (positive * negative)), 4)


def s1_auc(annotators=("a1", "yandex"), relabel=ROOT / "outputs/relabel", output=OUTPUT / "s1_auc.json"):
    """§24.5 S1, §24.13: AUC of −ΔLP against «grammar negative» (MARKED or BROKEN against OK) of every annotator, over
    the moves, overall and by type; also MARKED against OK and BROKEN against OK. Descriptive only."""
    delta = {r["id"]: r["delta_lp"] for r in read_jsonl(relabel / "lm_delta.jsonl")}
    result = {"score": "-delta_lp", "positive": "grammar MARKED or BROKEN", "negative": "grammar OK",
              "left_out": "grammar UNSURE", "annotators": {}}
    for name in annotators:
        units = [u for u in read_jsonl(relabel / f"{name}_units.jsonl") if u["type"] != "source"]
        groups = {}
        for kind in ("all", "step", "swap", "ner"):
            rows = [u for u in units if kind == "all" or u["type"] == kind]
            kept = [u for u in rows if u.get("grammar") in GRAMMAR_CLASS]
            entry = {"n": len(kept), "positive": sum(GRAMMAR_CLASS[u["grammar"]] for u in kept),
                     "unsure_left_out": len(rows) - len(kept),
                     "auc": roc_auc([GRAMMAR_CLASS[u["grammar"]] for u in kept], [-delta[u["id"]] for u in kept])}
            for value in ("MARKED", "BROKEN"):
                pair = [u for u in kept if u["grammar"] in (value, "OK")]
                entry[f"auc_{value.lower()}_vs_ok"] = roc_auc([u["grammar"] == value for u in pair],
                                                              [-delta[u["id"]] for u in pair])
            groups[kind] = entry
        result["annotators"][name] = groups
    Path(output).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return result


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
    for name in ("prepare", "lm", "delta", "score", "auc"):
        sub.add_parser(name)
    args = cli.parse_args()
    action = {"prepare": prepare, "lm": lm_external, "delta": lm_delta, "score": score, "auc": s1_auc}[args.command]
    print(json.dumps(action(), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
