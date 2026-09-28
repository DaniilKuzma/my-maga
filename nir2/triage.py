"""Review of violations (PLAN_NIR2.md, Задача 7; research/NIR2.md §6.6, §6.9 p. 2, §15).

packet  — violations of complete suite runs, selected in hash order with a cap per (corpus, suite, layer, model);
          the review unit is the test (a label says whether the test itself is sound, so it holds for every model
          that violated it). Tests with a label from NIR-1 (main experiment, locality check, QA pilot) take it by
          test key and are not reviewed again. The packet hides model, layer, corpus, suite, status, family and
          position; the answers of the violating models are shown anonymised (A, B, ...). Written once.
ingest  — labels of the packet (reviews.json) + prior labels -> false-alarm shares per (corpus, suite, layer, model)
          with context-bootstrap intervals, bounds and the rate per 100 tests (nir2/metrics.false_alarms); paired
          differences DEFER - ALLOW, B - ALLOW and S3 - S2 (ALLOW); model error types (automatic, and as corrected
          by the reviewer). Every label of the assistant is independent: false.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path

from nir2 import metrics, oracle
from scripts.audit_sberquad import canonical, digest, write_atomic

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("model_error", "transformation_defect", "source_defect", "ambiguous")
ERROR_TYPES = oracle.DIVERGENCES[2:]
SEED = "nir2-review-2026-09-28"
CAP = 150
RUBRIC = {
    "model_error": "тест корректен (смысл, ответ, грамматика сохранены), ответ модели изменился",
    "transformation_defect": "преобразование испортило смысл, ответ или грамматику: прежний ответ не следует из "
                             "текста или текст некорректен — ложная тревога",
    "source_defect": "исходная пара вопрос–ответ ошибочна — ложная тревога",
    "ambiguous": "нельзя решить",
    "model_error_types": "для model_error можно уточнить тип ошибки каждого ответа: " + ", ".join(ERROR_TYPES)}


class ReviewError(Exception):
    pass


def order(purpose, key, seed=SEED):
    return digest(f"{seed}/{purpose}\n{key}")


# ---- prior labels ------------------------------------------------------------------------------------------

def prior_labels():
    """{test_key: {label, from}}: NIR-1 reviews mapped as in the QA pilot (qa_pilot_protocol.md §7), then the
    pilot's own new labels (З32). Both describe the test itself, not a model."""
    from scripts import qa_pilot
    labels = {key: {"label": v["label"], "from": v["from"]} for key, v in qa_pilot.prior_reviews().items()}
    review = qa_pilot.OUTPUT / "review"
    key = json.loads((review / "key.json").read_text(encoding="utf8"))
    reviews = json.loads((review / "reviews.json").read_text(encoding="utf8"))["reviews"]
    for item in key["items"]:
        if item["review_item"] and item["key"] not in labels:
            labels[item["key"]] = {"label": reviews[item["review_item"]]["label"],
                                   "from": f"outputs/qa_pilot/review#{item['review_item']}"}
    return labels


# ---- packet ------------------------------------------------------------------------------------------------

def violations(run_dirs):
    """{(corpus, suite, layer, model): {violations: [record], source_correct: n}} over admitted records."""
    groups, runs = defaultdict(lambda: {"violations": [], "source_correct": 0}), []
    for directory in run_dirs:
        run = metrics.read_run(directory)
        kept, _ = metrics.admitted(run["records"], run["model"], run["corpus"])
        runs.append({k: run[k] for k in ("path", "model", "corpus", "suite", "predictions_sha256", "input_sha256")})
        for record in kept:
            for layer in record["layers"]:
                group = groups[(run["corpus"], run["suite"], layer, run["model"])]
                group["source_correct"] += record["source_correct"]
                if record["violation"]:
                    group["violations"].append(record)
    return groups, runs


def suite_tests(run_dirs):
    """{test_id: nir2_test record} of the suites the runs were made on."""
    tests = {}
    for directory in run_dirs:
        manifest = json.loads((Path(directory) / "run.json").read_text(encoding="utf8"))
        path = Path(manifest["input_path"])
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    test = json.loads(line)
                    tests[test["test_id"]] = test
    return tests


def build_packet(run_dirs, output, cap=CAP, seed=SEED):
    output = Path(output)
    if (output / "key.json").exists():
        raise ReviewError("the review packet exists; it is made once")
    groups, runs = violations(run_dirs)
    tests = suite_tests(run_dirs)
    prior = prior_labels()
    selected_groups, chosen = {}, defaultdict(dict)  # test_id -> {model: record}
    for key in sorted(groups):
        group = groups[key]
        ranked = sorted(group["violations"], key=lambda r: (order("violations", f"{r['test_id']}\n{r['model']}", seed),
                                                            r["test_id"], r["model"]))
        picked = ranked[:cap]
        for record in picked:
            chosen[record["test_id"]][record["model"]] = record
        total = len(group["violations"])
        selected_groups["/".join(key)] = {
            "corpus": key[0], "suite": key[1], "layer": key[2], "model": key[3], "violations": total,
            "selected": len(picked), "inclusion_probability": round(len(picked) / total, 6) if total else None,
            "source_correct": group["source_correct"],
            "items": [{"test_id": r["test_id"], "context_cluster": r["context_cluster"], "divergence": r["divergence"]}
                      for r in picked]}
    units = sorted(chosen, key=lambda t: (order("packet", t, seed), t))
    packet, items = [], {}
    for test_id in units:
        test = tests[test_id]
        label = prior.get(test["test_key"])
        answers = sorted(chosen[test_id], key=lambda m: (order("answers", f"{test_id}\n{m}", seed), m))
        entry = {"test_id": test_id, "test_key": test["test_key"], "prior": label, "review_item": None,
                 "answers": {chr(65 + i): m for i, m in enumerate(answers)}}
        if label is None:
            entry["review_item"] = f"R{len(packet) + 1:04d}"
            packet.append(packet_item(entry["review_item"], test, [chosen[test_id][m] for m in answers]))
        items[test_id] = entry
    output.mkdir(parents=True, exist_ok=True)
    write_atomic(output / "packet.jsonl", "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in packet))
    key = {"schema": "nir2_review_key", "seed": seed, "cap": cap, "packet_sha256": digest((output / "packet.jsonl").read_bytes()),
           "runs": runs, "rubric": RUBRIC, "groups": selected_groups, "tests": items,
           "counts": {"violations_selected": sum(g["selected"] for g in selected_groups.values()),
                      "tests": len(items), "with_prior_label": sum(i["prior"] is not None for i in items.values()),
                      "to_review": len(packet)}}
    write_atomic(output / "key.json", json.dumps(key, ensure_ascii=False, indent=1) + "\n")
    template = {"packet_sha256": key["packet_sha256"], "reviewer": None, "independent": False, "procedure": None,
                "reviews": {p["item"]: {"label": None, "model_error_types": {}, "note": ""} for p in packet}}
    write_atomic(output / "reviews.template.json", json.dumps(template, ensure_ascii=False, indent=1) + "\n")
    return key["counts"]


def packet_item(item, test, records):
    """What the reviewer sees: texts and anonymised answers; no model, layer, corpus, suite, status or family."""
    from scripts.qa_pilot import changed_sentence
    before, after = changed_sentence(test["source"]["context"], test["new_context"])
    return {"item": item, "question": test["question"], "gold_before": test["source"]["answers"]["text"],
            "gold_after": [a["text"] for a in test["mapped_answers"]], "sentence_before": before,
            "sentence_after": after,
            "answers": [{"answer": chr(65 + i), "before": r["source_prediction"]["text"],
                         "after": r["test_prediction"]["text"]} for i, r in enumerate(records)],
            "context": test["source"]["context"], "new_context": test["new_context"]}


# ---- ingest ------------------------------------------------------------------------------------------------

def read_reviews(directory):
    directory = Path(directory)
    key = json.loads((directory / "key.json").read_text(encoding="utf8"))
    reviews = json.loads((directory / "reviews.json").read_text(encoding="utf8"))
    if reviews.get("packet_sha256") != key["packet_sha256"] or \
            digest((directory / "packet.jsonl").read_bytes()) != key["packet_sha256"]:
        raise ReviewError("the reviews do not belong to the packet")
    if reviews.get("reviewer") in (None, "assistant") and reviews.get("independent") is not False:
        raise ReviewError("labels of the assistant must be marked independent: false")
    labels = {}
    for test_id, entry in key["tests"].items():
        if entry["prior"] is not None:
            labels[test_id] = {"label": entry["prior"]["label"], "origin": "prior", "types": {}}
            continue
        review = reviews["reviews"].get(entry["review_item"])
        if review is None or review.get("label") not in LABELS:
            raise ReviewError(f"{entry['review_item']}: missing or unknown label")
        types = review.get("model_error_types") or {}
        if types and review["label"] != "model_error":
            raise ReviewError(f"{entry['review_item']}: error types are given only for model_error")
        for answer, kind in types.items():
            if answer not in entry["answers"] or kind not in ERROR_TYPES:
                raise ReviewError(f"{entry['review_item']}: bad error type {answer}={kind}")
        labels[test_id] = {"label": review["label"], "origin": "new",
                           "types": {entry["answers"][a]: k for a, k in types.items()}}
    return key, reviews, labels


def ingest(directory, seed=metrics.SEED, count=metrics.RESAMPLES):
    key, reviews, labels = read_reviews(directory)
    summary = {"schema": "nir2_review_summary", "packet_sha256": key["packet_sha256"],
               "reviewer": reviews.get("reviewer"), "independent": reviews.get("independent"),
               "definitions": "research/NIR2.md §6.6, §6.9 p. 2", "bootstrap": {"resamples": count, "seed": seed},
               "corpora": {}}
    by_corpus = defaultdict(dict)
    for name, group in key["groups"].items():
        by_corpus[group["corpus"]][name] = group
    for corpus_name, groups in sorted(by_corpus.items()):
        corpus = metrics.Corpus({i["context_cluster"] for g in groups.values() for i in g["items"]} or {"-"}, seed,
                                count)
        out, draws = {}, {}
        for name, group in sorted(groups.items()):
            rows = [{"context_cluster": i["context_cluster"], "label": labels[i["test_id"]]["label"]}
                    for i in group["items"]]
            draws[name] = {}
            result = metrics.false_alarms(rows, corpus, group["violations"], group["source_correct"], draws[name])
            model_errors = [i for i in group["items"] if labels[i["test_id"]]["label"] == "model_error"]
            result["origin"] = dict(Counter(labels[i["test_id"]]["origin"] for i in group["items"]))
            result["model_error_types_automatic"] = {k: sum(i["divergence"] == k for i in model_errors)
                                                     for k in ERROR_TYPES}
            result["model_error_types_reviewed"] = {k: sum(labels[i["test_id"]]["types"].get(group["model"],
                                                                                            i["divergence"]) == k
                                                           for i in model_errors) for k in ERROR_TYPES}
            out[name] = result
        summary["corpora"][corpus_name] = {"groups": out, "differences": comparisons(groups, out, draws)}
    return summary


def comparisons(groups, results, draws):
    """Paired differences of the false-alarm share (lower and upper bound) for В3 and В5."""
    pairs = []
    for name, group in groups.items():
        corpus, suite, layer, model = name.split("/")
        if layer in ("DEFER", "B"):
            pairs.append((f"{corpus}/{suite}/ALLOW/{model}", name, f"{suite} {layer} - ALLOW / {model}"))
        if suite == "S3" and layer == "ALLOW":
            pairs.append((f"{corpus}/S2/ALLOW/{model}", name, f"S3 - S2 ALLOW / {model}"))
    result = {}
    for a, b, label in sorted(pairs, key=lambda p: p[2]):
        if a not in results or "false_alarm" not in results.get(a, {}) or "false_alarm" not in results.get(b, {}):
            result[label] = None
            continue
        entry = {}
        for measure, key in (("false_alarm", "false_alarm"), ("false_alarm_upper", "false_alarm_upper")):
            value_a = results[a]["false_alarm_bounds"]["upper" if key.endswith("upper") else "lower"]["value"]
            value_b = results[b]["false_alarm_bounds"]["upper" if key.endswith("upper") else "lower"]["value"]
            entry[measure] = {"value": round(value_b - value_a, metrics.DIGITS),
                              "ci95": metrics.interval(draws[b][key] - draws[a][key])}
        result[label] = entry
    return result


def write_summary(directory, seed=metrics.SEED, count=metrics.RESAMPLES):
    summary = ingest(directory, seed, count)
    write_atomic(Path(directory) / "summary.json", metrics.dumps(summary))
    return summary
