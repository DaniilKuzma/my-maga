"""Pilot with a ready extractive-QA model (PLAN.md, З30-З32; research/qa_pilot_protocol.md).

model     — download the pinned model files once and record their hashes -> outputs/qa_pilot/model.json.
timing    — time 100 source questions, extrapolate to the pilot -> outputs/qa_pilot/timing.json.
originals — predictions and EM/F1 on the source QA pairs of both corpora that have an M2 candidate
            -> outputs/qa_pilot/originals/.
tests     — З31: all ALLOW of M2, 300 DEFER and 300 REJECT tests per corpus by hash; the model on the new
            texts -> outputs/qa_pilot/tests/.
summary   — З31: violations, agreement, EM/F1 per class with context-bootstrap intervals, H1 -> summary.json.
review-packet  — З32: all violations; prior rubric reviews reused; the rest in a packet with the class
                 hidden -> outputs/qa_pilot/review/{packet.jsonl,key.json} (once).
review-summary — З32: false-alarm shares per class with context-bootstrap intervals, H2 -> review/summary.json.
CPU inference only; no training. Dependencies: requirements-qa.txt.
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
from scripts.audit_sberquad import canonical, digest, write_atomic
from scripts.baseline_answer_check import normalize_answer

MODEL_ID = "salti/bert-base-multilingual-cased-finetuned-squad"
REVISION = "67e1c66b2a369772eb14916a958f7094c8c00d06"
MODEL_FILES = ["config.json", "model.safetensors", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json"]
MODEL_DIR = ROOT / ".cache/qa_model" / f"{MODEL_ID.replace('/', '__')}@{REVISION[:12]}"
OUTPUT = ROOT / "outputs/qa_pilot"
PROTOCOL = ROOT / "research/qa_pilot_protocol.md"
SETTINGS = {"max_length": 384, "stride": 128, "n_best": 20, "max_answer_tokens": 64, "threads": 4, "batch_windows": 16}
CORPORA = {corpus: f"outputs/main_experiment/{corpus}/M2/run.jsonl" for corpus in ("sberquad", "xquad")}
CORRECT_F1 = 0.8


# ---- SQuAD v1.1 metrics ------------------------------------------------------------------------------

def exact(prediction, gold):
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1(prediction, gold):
    predicted, expected = normalize_answer(prediction).split(), normalize_answer(gold).split()
    common = sum((Counter(predicted) & Counter(expected)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(predicted), common / len(expected)
    return 2 * precision * recall / (precision + recall)


def score(prediction, golds):
    """(EM, F1, correct) — maximum over the gold answers; correct means EM = 1 or F1 >= 0.8 (protocol §5)."""
    em = max(exact(prediction, g) for g in golds)
    value = max(f1(prediction, g) for g in golds)
    return em, round(value, 6), bool(em == 1.0 or value >= CORRECT_F1)


# ---- model -------------------------------------------------------------------------------------------

def download_model():
    """Pinned files only; safetensors weights (no code runs on loading). Hashes are recorded once."""
    from huggingface_hub import hf_hub_download
    record = OUTPUT / "model.json"
    for name in MODEL_FILES:
        hf_hub_download(MODEL_ID, name, revision=REVISION, local_dir=MODEL_DIR)
    files = {name: {"sha256": digest((MODEL_DIR / name).read_bytes()), "bytes": (MODEL_DIR / name).stat().st_size}
             for name in MODEL_FILES}
    from importlib.metadata import version
    document = {"model": MODEL_ID, "revision": REVISION, "files": files, "settings": SETTINGS,
                "packages": {p: version(p) for p in ("torch", "transformers", "tokenizers", "safetensors")},
                "parameters": parameter_count()}
    if record.exists() and json.loads(record.read_text(encoding="utf8"))["files"] != files:
        raise SystemExit("model files differ from the recorded ones")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return document


def parameter_count():
    from safetensors import safe_open
    total = 0
    with safe_open(str(MODEL_DIR / "model.safetensors"), "pt") as weights:
        for name in weights.keys():
            shape = weights.get_slice(name).get_shape()
            count = 1
            for size in shape:
                count *= size
            total += count
    return total


class Reader:
    """Extractive QA by start/end logits over sliding windows (protocol §3)."""

    def __init__(self):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        recorded = json.loads((OUTPUT / "model.json").read_text(encoding="utf8"))["files"]
        for name, facts in recorded.items():
            if digest((MODEL_DIR / name).read_bytes()) != facts["sha256"]:
                raise SystemExit(f"model file changed: {name}")
        torch.set_num_threads(SETTINGS["threads"])
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.model = AutoModelForQuestionAnswering.from_pretrained(MODEL_DIR, use_safetensors=True).eval()

    def predict(self, pairs):
        """[(context, question)] -> [{"text", "start", "score"}]; the best span over all windows of a pair."""
        encoded = self.tokenizer([q for _, q in pairs], [c for c, _ in pairs], truncation="only_second",
                                 max_length=SETTINGS["max_length"], stride=SETTINGS["stride"],
                                 return_overflowing_tokens=True, return_offsets_mapping=True, padding=True)
        owners = encoded["overflow_to_sample_mapping"]
        best = [None] * len(pairs)
        size = SETTINGS["batch_windows"]
        for begin in range(0, len(owners), size):
            batch = {k: self.torch.tensor(encoded[k][begin:begin + size])
                     for k in ("input_ids", "attention_mask", "token_type_ids") if k in encoded}
            with self.torch.inference_mode():
                output = self.model(**batch)
            for row in range(len(batch["input_ids"])):
                window = begin + row
                owner = owners[window]
                span = best_span(output.start_logits[row].tolist(), output.end_logits[row].tolist(),
                                 encoded.sequence_ids(window), encoded["offset_mapping"][window])
                if span and (best[owner] is None or span[2] > best[owner][2]):
                    best[owner] = span
        result = []
        for (context, _), span in zip(pairs, best):
            if span is None:
                result.append({"text": "", "start": -1, "score": None})
            else:
                start, end, value = span
                result.append({"text": context[start:end], "start": start, "score": round(value, 4)})
        return result


def best_span(start_logits, end_logits, sequence_ids, offsets, n_best=SETTINGS["n_best"],
              max_tokens=SETTINGS["max_answer_tokens"]):
    """(char start, char end, score) of the best context span in one window, or None."""
    context = [i for i, s in enumerate(sequence_ids) if s == 1]
    if not context:
        return None
    allowed = set(context)
    starts = sorted(context, key=lambda i: -start_logits[i])[:n_best]
    ends = sorted(context, key=lambda i: -end_logits[i])[:n_best]
    best = None
    for s in starts:
        for e in ends:
            if e < s or e - s + 1 > max_tokens or s not in allowed or e not in allowed:
                continue
            value = start_logits[s] + end_logits[e]
            if best is None or value > best[2]:
                best = (offsets[s][0], offsets[e][1], value)
    return best


# ---- source questions --------------------------------------------------------------------------------

def source_questions():
    """Questions of both corpora with at least one M2 candidate, in input order (protocol §4)."""
    rows = []
    for corpus, path in CORPORA.items():
        with (ROOT / path).open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                if not record.get("candidates"):
                    continue
                source = record["source"]
                rows.append({"corpus": corpus, "input_index": record["input_index"], "source_id": source.get("id"),
                             "source_sha256": record["source_sha256"], "context_cluster": digest(source["context"]),
                             "context": source["context"], "question": source["question"],
                             "gold": source["answers"]["text"]})
    return rows


def pair_key(context, question):
    return digest(canonical({"context": context, "question": question}))


def run_predictions(reader, rows, chunk=8):
    predictions = []
    for begin in range(0, len(rows), chunk):
        part = rows[begin:begin + chunk]
        predictions.extend(reader.predict([(r["context"], r["question"]) for r in part]))
    return predictions


def timing():
    rows = sorted(source_questions(), key=lambda r: digest("timing\n" + r["source_sha256"]))[:100]
    started = time.perf_counter()
    reader = Reader()
    loaded = time.perf_counter()
    run_predictions(reader, rows)
    finished = time.perf_counter()
    per_question = (finished - loaded) / len(rows)
    total = len(source_questions())
    document = {"questions": len(rows), "load_seconds": round(loaded - started, 2),
                "seconds_per_question": round(per_question, 4), "threads": SETTINGS["threads"],
                "extrapolation": {"source_questions": total, "source_minutes": round(total * per_question / 60, 1),
                                  "note": "З31 test sets (all ALLOW M2 + 300 DEFER + 300 REJECT per corpus) are "
                                          "of the same order; texts of equal length cost the same"}}
    (OUTPUT / "timing.json").write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return document


def originals():
    """Predictions on the source pairs, EM/F1, hashes (protocol §4-5)."""
    from scripts import main_experiment as experiment
    rows = source_questions()
    reader = Reader()
    predictions = run_predictions(reader, rows)
    directory = OUTPUT / "originals"
    directory.mkdir(parents=True, exist_ok=True)
    summary = {"task": "З30", "protocol_sha256": digest(PROTOCOL.read_bytes()),
               "model": json.loads((OUTPUT / "model.json").read_text(encoding="utf8")), "corpora": {}}
    for corpus in CORPORA:
        lines, clusters = [], []
        for row, prediction in zip(rows, predictions):
            if row["corpus"] != corpus:
                continue
            em, value, correct = score(prediction["text"], row["gold"])
            lines.append({"key": pair_key(row["context"], row["question"]), "input_index": row["input_index"],
                          "source_id": row["source_id"], "source_sha256": row["source_sha256"],
                          "context_cluster": row["context_cluster"], "prediction": prediction,
                          "em": em, "f1": value, "correct": correct})
            clusters.append(row["context_cluster"])
        path = directory / f"{corpus}.jsonl"
        write_atomic(path, "".join(canonical(line) + "\n" for line in lines))
        contexts = sorted(set(clusters))
        position = {c: i for i, c in enumerate(contexts)}
        vectors = {k: [0.0] * len(contexts) for k in ("em", "f1", "correct", "n")}
        for line in lines:
            i = position[line["context_cluster"]]
            vectors["em"][i] += line["em"]
            vectors["f1"][i] += line["f1"]
            vectors["correct"][i] += line["correct"]
            vectors["n"][i] += 1
        weights = experiment.resamples(contexts)
        summary["corpora"][corpus] = {
            "questions": len(lines), "contexts": len(contexts), "predictions_sha256": digest(path.read_bytes()),
            "em": experiment.estimate(weights, vectors["em"], vectors["n"]),
            "f1": experiment.estimate(weights, vectors["f1"], vectors["n"]),
            "correct_share": experiment.estimate(weights, vectors["correct"], vectors["n"]),
            "empty_predictions": sum(line["prediction"]["start"] < 0 for line in lines)}
    (directory / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return summary


# ---- З31: tests of three classes ---------------------------------------------------------------------

SEED = "nir1-qa-pilot-2026-09-24"
SAMPLE = 300
METHODS = ("M0", "M1", "M2", "M2+S", "M2+L")
CLASSES = ("ALLOW", "DEFER", "REJECT")


def hash_order(purpose, key):
    return (digest(f"{SEED}/{purpose}\n{key}"), key)


def mapped(test):
    answers = test["item"]["new_answers"]
    return bool(answers) and all(isinstance(a["start"], int) and a["text"] for a in answers)


def run_path(corpus, method):
    return ROOT / "outputs/main_experiment" / corpus / method.replace("+", "_") / "run.jsonl"


def test_classes(corpus):
    """{class: [(key, test)]}: all M2 ALLOW; DEFER and REJECT pools of never-allowed tests, 300 each by hash."""
    from scripts import review_selection as selection
    runs = {m: selection.read_run(run_path(corpus, m)) for m in METHODS}
    info = {}
    for method in METHODS:
        for key, test in runs[method].items():
            info.setdefault(key, test)
    allowed = {k for m in METHODS for k, t in runs[m].items() if t["status"] == "ALLOW"}
    never = [k for k in info if k not in allowed]
    deferred = {k for k in never if any(runs[m].get(k, {}).get("status") == "DEFER" for m in METHODS)}
    pools = {"DEFER": [k for k in never if k in deferred], "REJECT": [k for k in never if k not in deferred]}
    result = {"ALLOW": sorted((k, t) for k, t in runs["M2"].items() if t["status"] == "ALLOW")}
    sizes = {"ALLOW": len(result["ALLOW"])}
    for name, pool in pools.items():
        usable = [k for k in pool if mapped(info[k])]
        chosen = sorted(usable, key=lambda k: hash_order(name, k))[:SAMPLE]
        result[name] = [(k, info[k]) for k in chosen]
        sizes.update({f"{name}_pool": len(pool), f"{name}_pool_mapped": len(usable), name: len(chosen)})
    return result, sizes


def run_tests():
    """Model predictions on the test texts; source predictions come from originals (protocol §4-5)."""
    predictions = {}
    for corpus in CORPORA:
        for line in (OUTPUT / f"originals/{corpus}.jsonl").read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            predictions[row["key"]] = row["prediction"]
    reader = None
    directory = OUTPUT / "tests"
    directory.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for corpus in CORPORA:
        classes, sizes[corpus] = test_classes(corpus)
        rows = [(name, key, test) for name in CLASSES for key, test in classes[name]]
        pairs = {}
        for _, _, test in rows:
            item = test["item"]
            for context in (item["context"], item["new_context"]):
                pairs.setdefault(pair_key(context, item["question"]), (context, item["question"]))
        pending = [k for k in pairs if k not in predictions]
        if pending:
            reader = reader or Reader()
            for begin in range(0, len(pending), 8):
                part = pending[begin:begin + 8]
                for key, prediction in zip(part, reader.predict([pairs[k] for k in part])):
                    predictions[key] = prediction
        lines = []
        for name, key, test in rows:
            item = test["item"]
            source = predictions[pair_key(item["context"], item["question"])]
            target = predictions[pair_key(item["new_context"], item["question"])]
            source_em, source_f1, source_correct = score(source["text"], [a["text"] for a in item["answers"]])
            em, value, correct = score(target["text"], [a["text"] for a in item["new_answers"]])
            lines.append({"class": name, "key": key, "family": test["family"], "position": test["position"],
                          "context_cluster": test["context_cluster"], "input_index": test["input_index"],
                          "source_prediction": source, "test_prediction": target,
                          "source_em": source_em, "source_f1": source_f1, "source_correct": source_correct,
                          "test_em": em, "test_f1": value, "test_correct": correct,
                          "violation": source_correct and not correct,
                          "agreement": normalize_answer(source["text"]) == normalize_answer(target["text"])})
        write_atomic(directory / f"{corpus}.jsonl", "".join(canonical(line) + "\n" for line in lines))
    document = {"seed": SEED, "sample": SAMPLE, "sizes": sizes,
                "files": {c: digest((directory / f"{c}.jsonl").read_bytes()) for c in CORPORA}}
    (directory / "selection.json").write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n",
                                              encoding="utf-8")
    return document


def interval(values):
    import numpy as np
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def group_metrics(lines, weights, position):
    """Shares with context-bootstrap intervals for one group of tests; the draws are kept for differences."""
    import numpy as np
    n = len(position)
    vectors = {k: np.zeros(n) for k in ("tests", "source_correct", "violation", "agreement", "em", "f1")}
    for line in lines:
        i = position[line["context_cluster"]]
        vectors["tests"][i] += 1
        vectors["source_correct"][i] += line["source_correct"]
        vectors["violation"][i] += line["violation"]
        vectors["agreement"][i] += line["agreement"]
        vectors["em"][i] += line["test_em"]
        vectors["f1"][i] += line["test_f1"]
    result = {"tests": len(lines), "contexts": len({line["context_cluster"] for line in lines}),
              "source_correct": int(vectors["source_correct"].sum()), "violations": int(vectors["violation"].sum())}
    draws = {}
    for name, (num, den) in {"violation_rate": ("violation", "source_correct"), "agreement": ("agreement", "tests"),
                             "test_em": ("em", "tests"), "test_f1": ("f1", "tests")}.items():
        with np.errstate(invalid="ignore", divide="ignore"):
            draws[name] = (weights @ vectors[num]) / (weights @ vectors[den])
        total = vectors[den].sum()
        result[name] = ({"value": round(float(vectors[num].sum() / total), 4), "ci95": interval(draws[name])}
                        if total else None)
    return result, draws


def read_h1(metrics, difference):
    """Protocol §8: ordered point estimates and the REJECT - ALLOW interval above 0."""
    order = [metrics[c]["violation_rate"]["value"] for c in CLASSES]
    low, high = difference["ci95"]
    if order[0] < order[1] < order[2] and low > 0:
        return "confirmed"
    if high < 0:
        return "refuted"
    return "insufficient data / partial order: " + " < ".join(c for _, c in sorted(zip(order, CLASSES)))


def summarize_tests():
    from scripts import main_experiment as experiment
    summary = {"task": "З31", "protocol_sha256": digest(PROTOCOL.read_bytes()),
               "selection": json.loads((OUTPUT / "tests/selection.json").read_text(encoding="utf8")), "corpora": {}}
    for corpus in CORPORA:
        path = OUTPUT / f"tests/{corpus}.jsonl"
        lines = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
        contexts = sorted({line["context_cluster"] for line in lines})
        position = {c: i for i, c in enumerate(contexts)}
        weights = experiment.resamples(contexts)
        metrics, draws = {}, {}
        for name in CLASSES:
            metrics[name], draws[name] = group_metrics([l for l in lines if l["class"] == name], weights, position)
        differences = {}
        for a, b in (("ALLOW", "DEFER"), ("ALLOW", "REJECT"), ("DEFER", "REJECT")):
            differences[f"{b} - {a}"] = {
                measure: {"value": round(metrics[b][measure]["value"] - metrics[a][measure]["value"], 4),
                          "ci95": interval(draws[b][measure] - draws[a][measure])}
                for measure in ("violation_rate", "agreement")}
        allow = [line for line in lines if line["class"] == "ALLOW"]
        by = {field: {value: group_metrics([l for l in allow if str(l[field]) == value], weights, position)[0]
                      for value in sorted({str(l[field]) for l in allow})}
              for field in ("family", "position")}
        summary["corpora"][corpus] = {
            "tests_sha256": digest(path.read_bytes()), "classes": metrics, "differences": differences,
            "allow_by": by, "H1": read_h1(metrics, differences["REJECT - ALLOW"]["violation_rate"])}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return summary


# ---- З32: review of violations -----------------------------------------------------------------------

REVIEW = OUTPUT / "review"
VIOLATION_CAP = 150
LABELS = ("model_error", "transformation_defect", "ambiguous", "source_defect")
PRIOR_REVIEWS = {"sberquad": "outputs/main_experiment/sberquad", "xquad": "outputs/main_experiment/xquad",
                 "locality_fresh": "outputs/locality/fresh"}


def prior_label(review):
    """Protocol §7: an existing rubric review of the same test, mapped without re-review."""
    if review["source"] == "DEFECT":
        return "source_defect"
    return {"REJECT": "transformation_defect", "REVIEW": "ambiguous", "PLAUSIBLE": "model_error"}[review["overall_status"]]


def prior_reviews():
    labels = {}
    for name, base in PRIOR_REVIEWS.items():
        selection = json.loads((ROOT / base / "selection.json").read_text(encoding="utf8"))
        reviews = json.loads((ROOT / base / "reviews.json").read_text(encoding="utf8"))["reviews"]
        for item in selection["items"]:
            labels[item["key"]] = {"label": prior_label(reviews[item["item"]]), "from": f"{base}#{item['item']}",
                                   "overall_status": reviews[item["item"]]["overall_status"]}
    return labels


def changed_sentence(before, after):
    """The sentence around the first difference of two texts, before and after."""
    start = 0
    while start < min(len(before), len(after)) and before[start] == after[start]:
        start += 1
    tail = 0
    while tail < min(len(before), len(after)) - start and before[-1 - tail] == after[-1 - tail]:
        tail += 1

    def sentence(text, begin, end):
        left = text.rfind(". ", 0, begin)
        right = text.find(". ", end)
        return text[0 if left < 0 else left + 2:len(text) if right < 0 else right + 1]
    return sentence(before, start, len(before) - tail), sentence(after, start, len(after) - tail)


def review_items():
    """All violations (at most 150 per class and corpus by hash) with prior reviews; the packet hides the class."""
    prior = prior_reviews()
    items, texts = [], {}
    for corpus in CORPORA:
        classes, _ = test_classes(corpus)
        tests = {key: test["item"] for rows in classes.values() for key, test in rows}
        lines = [json.loads(l) for l in (OUTPUT / f"tests/{corpus}.jsonl").read_text(encoding="utf8").splitlines()]
        for name in CLASSES:
            violations = [l for l in lines if l["class"] == name and l["violation"]]
            for line in sorted(violations, key=lambda l: hash_order("violations", l["key"]))[:VIOLATION_CAP]:
                items.append({"corpus": corpus, "class": name, "key": line["key"], "family": line["family"],
                              "position": line["position"], "context_cluster": line["context_cluster"],
                              "prior": prior.get(line["key"])})
                texts[(corpus, line["key"])] = (tests[line["key"]], line)
    items.sort(key=lambda it: hash_order("packet", f"{it['corpus']}:{it['key']}"))
    packet = []
    for item in items:
        item["review_item"] = None
        if item["prior"] is not None:
            continue
        item["review_item"] = f"V{len(packet) + 1:03d}"
        test, line = texts[(item["corpus"], item["key"])]
        before, after = changed_sentence(test["context"], test["new_context"])
        packet.append({"item": item["review_item"], "question": test["question"],
                       "gold": [a["text"] for a in test["answers"]], "gold_after": [a["text"] for a in test["new_answers"]],
                       "sentence_before": before, "sentence_after": after,
                       "answer_before": line["source_prediction"]["text"], "answer_after": line["test_prediction"]["text"],
                       "context": test["context"], "new_context": test["new_context"]})
    return items, packet


def build_review_packet():
    if (REVIEW / "key.json").exists():
        raise SystemExit("review packet exists; it is made once")
    items, packet = review_items()
    REVIEW.mkdir(parents=True, exist_ok=True)
    write_atomic(REVIEW / "packet.jsonl", "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in packet))
    key = {"seed": SEED, "cap": VIOLATION_CAP, "packet_sha256": digest((REVIEW / "packet.jsonl").read_bytes()),
           "items": items}
    (REVIEW / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return {"violations": len(items), "with_prior_review": sum(i["prior"] is not None for i in items),
            "to_review": len(packet)}


def labelled_violations():
    key = json.loads((REVIEW / "key.json").read_text(encoding="utf8"))
    reviews = json.loads((REVIEW / "reviews.json").read_text(encoding="utf8"))
    if reviews["packet_sha256"] != key["packet_sha256"] or reviews["packet_sha256"] != digest((REVIEW / "packet.jsonl").read_bytes()):
        raise SystemExit("reviews do not belong to the packet")
    result = []
    for item in key["items"]:
        if item["prior"] is not None:
            label, origin = item["prior"]["label"], "prior"
        else:
            review = reviews["reviews"][item["review_item"]]
            if review["label"] not in LABELS:
                raise SystemExit(f"{item['review_item']}: unknown label")
            label, origin = review["label"], "new"
        result.append({**item, "label": label, "origin": origin})
    return result, reviews


def false_alarm_metrics(rows, weights, position):
    import numpy as np
    n = len(position)
    den, num, model = np.zeros(n), np.zeros(n), np.zeros(n)
    for row in rows:
        i = position[row["context_cluster"]]
        den[i] += 1
        num[i] += row["label"] == "transformation_defect"
        model[i] += row["label"] == "model_error"
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = (weights @ num) / (weights @ den)
    result = {"violations": len(rows), "labels": dict(Counter(r["label"] for r in rows)),
              "from_prior_reviews": sum(r["origin"] == "prior" for r in rows)}
    if len(rows):
        result["false_alarm_share"] = {"value": round(float(num.sum() / den.sum()), 4), "ci95": interval(draws),
                                       "resamples_without_items": int(np.isnan(draws).sum())}
        result["model_error_share"] = round(float(model.sum() / den.sum()), 4)
    return result, draws


def read_h2(difference):
    low, high = difference["ci95"]
    return "confirmed" if low > 0 else "refuted" if high < 0 else "insufficient data"


def summarize_review():
    from scripts import main_experiment as experiment
    rows, reviews = labelled_violations()
    summary = {"task": "З32", "protocol_sha256": digest(PROTOCOL.read_bytes()), "reviewer": reviews["reviewer"],
               "independent": reviews["independent"], "groups": {}}
    for scope in (*CORPORA, "both"):
        part = [r for r in rows if scope == "both" or r["corpus"] == scope]
        contexts = sorted({f"{r['corpus']}:{r['context_cluster']}" for r in part})
        position = {c: i for i, c in enumerate(contexts)}
        keyed = [{**r, "context_cluster": f"{r['corpus']}:{r['context_cluster']}"} for r in part]
        weights = experiment.resamples(contexts)
        metrics, draws = {}, {}
        for name in CLASSES:
            metrics[name], draws[name] = false_alarm_metrics([r for r in keyed if r["class"] == name], weights, position)
        differences = {}
        for a, b in (("ALLOW", "DEFER"), ("ALLOW", "REJECT"), ("DEFER", "REJECT")):
            if metrics[a].get("false_alarm_share") and metrics[b].get("false_alarm_share"):
                differences[f"{b} - {a}"] = {
                    "value": round(metrics[b]["false_alarm_share"]["value"] - metrics[a]["false_alarm_share"]["value"], 4),
                    "ci95": interval(draws[b] - draws[a])}
        summary["groups"][scope] = {"classes": metrics, "differences": differences,
                                    "H2": read_h2(differences["DEFER - ALLOW"]) if "DEFER - ALLOW" in differences
                                    else "insufficient data"}
    summary["abstention_reduces_false_alarms"] = summary["groups"]["both"]["H2"] == "confirmed"
    # Descriptive, added after the results were seen (not a protocol criterion): false alarms per test with a
    # correct source answer, and how many model errors are only a changed answer boundary (reviewer's notes).
    tests = json.loads((OUTPUT / "summary.json").read_text(encoding="utf8"))["corpora"]
    notes = reviews["reviews"]
    summary["descriptive_after_results"] = {
        name: {"false_alarms": sum(r["class"] == name and r["label"] == "transformation_defect" for r in rows),
               "tests_with_correct_source": sum(tests[c]["classes"][name]["source_correct"] for c in CORPORA),
               "model_errors_new_reviews": sum(r["class"] == name and r["label"] == "model_error" and r["origin"] == "new"
                                               for r in rows),
               "of_them_answer_boundary": sum(r["class"] == name and r["label"] == "model_error" and r["origin"] == "new"
                                              and "граница ответа" in notes[r["review_item"]]["note"] for r in rows)}
        for name in CLASSES}
    for entry in summary["descriptive_after_results"].values():
        entry["false_alarms_per_100_tests"] = round(100 * entry["false_alarms"] / entry["tests_with_correct_source"], 2)
    (REVIEW / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return summary


COMMANDS = {"model": download_model, "timing": timing, "originals": originals, "tests": run_tests,
            "summary": summarize_tests, "review-packet": build_review_packet, "review-summary": summarize_review}


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=sorted(COMMANDS))
    result = COMMANDS[cli.parse_args().command]()
    if "corpora" in result:
        result = {c: {k: v for k, v in s.items() if k in ("questions", "em", "f1", "correct_share", "H1")}
                  for c, s in result["corpora"].items()}
    elif "groups" in result:
        result = {g: v["H2"] for g, v in result["groups"].items()}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
