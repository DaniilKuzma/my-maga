"""Fitness of the method for NER (PLAN_NIR2.md, Задача 17; research/NIR2.md §26).

input  — FactRuEval-2016 (MIT) cloned into .cache/ner/factRuEval-2016 at the pinned commit; every sentence with
         at least two entity mentions is a candidate; the first COUNT in the hash order of nir2/ner.py
         -> outputs/nir2/ner/input.jsonl (generator rows with the entity types aside) and manifest.json.
run    — the generator in the NIR-2 configuration S2 on the input -> outputs/nir2/ner/gen/run.jsonl (a stopped run
         is continued with --resume); the whole ALLOW export through scripts/check_qa_export.py; the entity
         invariant (nir2/ner.transfer_check) on every ALLOW test; ALLOW shares, candidates with an entity cut by
         the move, families and reason codes -> outputs/nir2/ner/transfer.json.
pilot  — Задача 18: the Natasha news NER tagger on the 300 source sentences and on every ALLOW test (definitions
         in nir2/ner.py): model quality on the sources against the gold (mapped types), the share of tests whose
         prediction diverges from the source with a bootstrap interval over the documents, the kinds of the
         divergences, violations (gold entities found on the source and lost on the test); up to 50 divergent
         tests in hash order -> outputs/nir2/ner/pilot/ (predictions.jsonl, summary.json, review/packet.jsonl).
pilot-review — the labels of the assistant (review/reviews.json, independent: false) -> review/summary.json.
The generator core is not changed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir2 import ner
from scripts import check_qa_export
from scripts.audit_sberquad import digest, write_atomic

CORPUS = ROOT / ".cache/ner/factRuEval-2016"
REPOSITORY = "https://github.com/dialogue-evaluation/factRuEval-2016"
COMMIT = "dfe96237fce79fde13b2021d1938587e4ea3042e"
LICENSE = "MIT (LICENSE of the repository, Copyright (c) 2015 dialogue-evaluation)"
COUNT = 300
OUTPUT = ROOT / "outputs/nir2/ner"
FIVE = "time_group_move,argument_group_move,source_group_move,place_group_move,adverbial_clause_swap"
GENERATOR = ["--candidates", "all", "--positions", "clause", "--families", FIVE, "--parse-cache", ".cache/parses"]


def corpus_commit():
    if not (CORPUS / ".git").exists():
        raise SystemExit(f"clone {REPOSITORY} into {CORPUS.relative_to(ROOT)} and check out {COMMIT}")
    head = subprocess.run(["git", "-C", str(CORPUS), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != COMMIT:
        raise SystemExit(f"{CORPUS} is at {head}, expected {COMMIT}")
    return head


def build_input():
    path = OUTPUT / "input.jsonl"
    if path.exists():
        return path
    commit = corpus_commit()
    rows = list(ner.sentence_rows(CORPUS))
    chosen = ner.select(rows, COUNT)
    write_atomic(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen))
    types = Counter(e["type"] for r in chosen for e in r["entities"])
    documents = sorted({r["id"].split("#")[0] for r in chosen})
    manifest = {"schema": "nir2_ner_input", "corpus": "FactRuEval-2016", "repository": REPOSITORY, "commit": commit,
                "license": LICENSE, "texts": "news and analytical texts of the evaluation (see the repository)",
                "offsets": "character offsets of *.spans on the text with CRLF read as one character",
                "mention": "an object of *.objects covers its spans from the first to the last character",
                "selection": {"seed": ner.SEED, "count": COUNT, "minimum_mentions": 2,
                              "order": "SHA-256(seed + '\\n' + sentence id)"},
                "sentences_in_corpus": len(rows),
                "sentences_with_2_mentions": sum(len(r["entities"]) >= 2 for r in rows),
                "selected": len(chosen), "documents": len(documents),
                "entities": sum(types.values()), "entities_by_type": dict(sorted(types.items())),
                "entities_per_sentence": dict(sorted(Counter(len(r["entities"]) for r in chosen).items())),
                "question_placeholder": ner.QUESTION,
                "input_sha256": digest(path.read_bytes()),
                "corpus_files_sha256": {d: digest((CORPUS / f"{d}.objects").read_bytes()) for d in documents}}
    write_atomic(OUTPUT / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    return path


def generate(path):
    run = OUTPUT / "gen/run.jsonl"
    summary = run.with_suffix(".summary.json")
    if summary.exists() and json.loads(summary.read_text(encoding="utf8"))["complete"]:
        return run
    resume = ["--resume"] if run.with_suffix(".manifest.json").exists() else []
    done = subprocess.run([sys.executable, "scripts/generate_qa.py", str(path.relative_to(ROOT)), "--output",
                           str(run.relative_to(ROOT)), *GENERATOR, *resume], capture_output=True, text=True,
                          encoding="utf-8", cwd=ROOT)
    if done.returncode or not json.loads(summary.read_text(encoding="utf8"))["complete"]:
        raise SystemExit(f"generator stopped: {done.stderr[-2000:]}")
    return run


def check(path, run):
    rows = {r["id"]: r for r in ner.load_jsonl(path)}
    exported = run.with_suffix(".allowed.jsonl")
    checker = check_qa_export.consume(exported)
    records = ner.load_jsonl(run)
    candidates = [(r, c) for r in records for c in r.get("candidates") or []]
    statuses = Counter(c["decision"]["status"] for _, c in candidates)
    unmappable = sum(any(a["status"] != "MAPPED" for a in c.get("mapped_answers") or []) for _, c in candidates)
    reasons = Counter(code for _, c in candidates if c["decision"]["status"] != "ALLOW"
                      for code in c["decision"].get("reason_codes", []))
    families = {}
    for _, c in candidates:
        families.setdefault(c["family"], Counter())[c["decision"]["status"]] += 1
    tests, invariant, changed = ner.load_jsonl(exported), Counter(), []
    for test in tests:
        row = rows[test["source"]["id"]]
        answers = [{"text": t, "start": s} for t, s in zip(test["answers"]["text"], test["answers"]["answer_start"])]
        result = ner.transfer_check(row, answers)
        invariant[result["status"]] += 1
        if result["status"] != "kept":
            changed.append({"id": test["id"], **result})
    allowed_records = {t["source"]["id"] for t in tests}
    record_status = Counter(r["decision"]["status"] for r in records)
    entities = Counter(len(rows[t["source"]["id"]]["entities"]) for t in tests)
    document = {
        "schema": "nir2_ner_transfer", "input": {"path": "outputs/nir2/ner/input.jsonl",
                                                 "sha256": digest(path.read_bytes()), "sentences": len(rows)},
        "generator": {"configuration": "S2 (research/NIR2.md §12)", "log_sha256": digest(run.read_bytes()),
                      "export_sha256": digest(exported.read_bytes())},
        "records": len(records), "records_by_decision": dict(sorted(record_status.items())),
        "candidates": len(candidates), "candidates_by_status": dict(sorted(statuses.items())),
        "candidates_with_an_entity_not_mapped": unmappable,
        "allow_share_of_candidates": round(statuses["ALLOW"] / len(candidates), 4) if candidates else None,
        "sentences_with_allow": len(allowed_records),
        "allow_share_of_sentences": round(len(allowed_records) / len(rows), 4),
        "checker": checker, "allow_tests": len(tests),
        "entity_invariant": dict(sorted(invariant.items())), "invariant_exceptions": changed,
        "entities_per_allow_test": dict(sorted(entities.items())),
        "by_family": {f: dict(sorted(c.items())) for f, c in sorted(families.items())},
        "non_allow_reasons_top": dict(reasons.most_common(12))}
    write_atomic(OUTPUT / "transfer.json", json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return document


PILOT = OUTPUT / "pilot"
REVIEW_CAP = 50
REVIEW_SEED = "nir2-ner-review-2026-09-29"
LABELS = ("model_error", "transformation_defect", "source_defect", "ambiguous")


def quality(rows, predictions):
    """Exact (type, span) precision, recall and F1 of the model on the source sentences (gold types mapped)."""
    tp = fp = fn = 0
    for sid, row in rows.items():
        gold = set(ner.gold_spans(row["entities"]))
        predicted = {(p["type"], p["start"], p["stop"]) for p in predictions[sid]}
        tp, fp, fn = tp + len(gold & predicted), fp + len(predicted - gold), fn + len(gold - predicted)
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    return {"true_positive": tp, "false_positive": fp, "false_negative": fn, "precision": round(precision, 4),
            "recall": round(recall, 4), "f1": round(2 * precision * recall / (precision + recall), 4)}


def recall_by_position(rows, predictions):
    """Recall of the gold entities at the start of a sentence and inside it, per type (descriptive; the pattern
    was noticed in the review of the divergences)."""
    counts = {}
    for sid, row in rows.items():
        gold = ner.gold_spans(row["entities"])
        for (kind, start, _), hit in zip(gold, ner.found(gold, predictions[sid])):
            cell = counts.setdefault(kind, {}).setdefault("sentence_start" if start == 0 else "inside", [0, 0])
            cell[0], cell[1] = cell[0] + hit, cell[1] + 1
    return {kind: {pos: {"found": f, "of": n, "recall": round(f / n, 4)} for pos, (f, n) in sorted(cells.items())}
            for kind, cells in sorted(counts.items())}


def share(records, field):
    from nir2 import metrics
    corpus = metrics.Corpus({r["context_cluster"] for r in records})
    numerator, denominator = corpus.vector(records, field), corpus.vector(records, "tests")
    draws = (corpus.weights @ numerator) / (corpus.weights @ denominator)
    return {"count": int(numerator.sum()), "of": len(records),
            "value": round(float(numerator.sum() / denominator.sum()), 4), "ci95": metrics.interval(draws)}


def pilot():
    rows = {r["id"]: r for r in ner.load_jsonl(OUTPUT / "input.jsonl")}
    tests = ner.load_jsonl(OUTPUT / "gen/run.allowed.jsonl")
    model = ner.NatashaNER()
    sources = {sid: model(row["context"]) for sid, row in rows.items()}
    records = []
    for test in tests:
        sid, row = test["source"]["id"], rows[test["source"]["id"]]
        predicted = model(test["context"])
        moved = [{"type": e["type"], "start": s, "text": t}
                 for e, t, s in zip(row["entities"], test["answers"]["text"], test["answers"]["answer_start"])]
        on_source = ner.found(ner.gold_spans(row["entities"]), sources[sid])
        on_test = ner.found(ner.gold_spans(moved), predicted)
        kind = ner.divergence(sources[sid], predicted)
        records.append({"test_id": test["id"], "source_id": sid, "context_cluster": sid.split("#")[0],
                        "family": test["family"], "source_prediction": sources[sid], "test_prediction": predicted,
                        "divergence": kind, "diverged": float(kind is not None), "gold": len(on_source),
                        "found_on_source": sum(on_source), "found_on_test": sum(on_test),
                        "violations": sum(a and not b for a, b in zip(on_source, on_test))})
    PILOT.mkdir(parents=True, exist_ok=True)
    write_atomic(PILOT / "predictions.jsonl", "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                                                      for r in records))
    found = sum(r["found_on_source"] for r in records)
    violations = sum(r["violations"] for r in records)
    for r in records:
        r["with_violation"] = float(r["violations"] > 0)
    from importlib.metadata import version
    summary = {
        "schema": "nir2_ner_pilot", "model": {"name": "Natasha NewsNERTagger", "natasha": version("natasha"),
                                              "slovnet": version("slovnet"), "navec": version("navec"),
                                              "weights": ["slovnet_ner_news_v1.tar", "navec_news_v1_1B_250K_300d_100q.tar"],
                                              "device": "cpu"},
        "definitions": "nir2/ner.py (pilot block)", "sources": len(rows), "tests": len(records),
        "quality_on_sources": quality(rows, sources),
        "recall_by_position_on_sources": recall_by_position(rows, sources),
        "diverged": share(records, "diverged"),
        "divergence_kinds": dict(sorted(Counter(r["divergence"] for r in records if r["divergence"]).items())),
        "diverged_by_family": {f: {"tests": sum(r["family"] == f for r in records),
                                   "diverged": sum(r["family"] == f and r["divergence"] is not None for r in records)}
                               for f in sorted({r["family"] for r in records})},
        "gold_found_on_source": found, "violations": violations,
        "violation_rate": round(violations / found, 4) if found else None,
        "tests_with_violation": share(records, "with_violation"),
        "predictions_sha256": digest((PILOT / "predictions.jsonl").read_bytes())}
    write_atomic(PILOT / "summary.json", json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    divergent = sorted((r for r in records if r["divergence"]),
                       key=lambda r: (digest(f"{REVIEW_SEED}\n{r['test_id']}"), r["test_id"]))[:REVIEW_CAP]
    tests_by_id = {t["id"]: t for t in tests}
    packet = [{"item": f"N{i + 1:03d}", "test_id": r["test_id"], "before": rows[r["source_id"]]["context"],
               "after": tests_by_id[r["test_id"]]["context"],
               "entities": [e["text"] for e in rows[r["source_id"]]["entities"]],
               "model_before": sorted(f"{p['type']}: {p['text']}" for p in r["source_prediction"]),
               "model_after": sorted(f"{p['type']}: {p['text']}" for p in r["test_prediction"])}
              for i, r in enumerate(divergent)]
    (PILOT / "review").mkdir(exist_ok=True)
    write_atomic(PILOT / "review/packet.jsonl", "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in packet))
    return summary


def pilot_review():
    packet = ner.load_jsonl(PILOT / "review/packet.jsonl")
    reviews = json.loads((PILOT / "review/reviews.json").read_text(encoding="utf8"))
    if reviews.get("independent") is not False or reviews.get("reviewer") != "assistant":
        raise SystemExit("labels of the assistant must be marked independent: false")
    if reviews.get("packet_sha256") != digest((PILOT / "review/packet.jsonl").read_bytes()):
        raise SystemExit("the reviews do not belong to the packet")
    labels = {item: entry["label"] for item, entry in reviews["reviews"].items()}
    if set(labels) != {p["item"] for p in packet} or set(labels.values()) - set(LABELS):
        raise SystemExit("missing or unknown labels")
    records = {r["test_id"]: r for r in ner.load_jsonl(PILOT / "predictions.jsonl")}
    by_kind = {}
    for p in packet:
        by_kind.setdefault(records[p["test_id"]]["divergence"], Counter())[labels[p["item"]]] += 1
    counts = Counter(labels.values())
    summary = {"schema": "nir2_ner_pilot_review", "reviewer": "assistant", "independent": False,
               "reviewed": len(labels), "labels": dict(sorted(counts.items())),
               "false_alarm_share": round((counts["transformation_defect"] + counts["source_defect"]) / len(labels), 4),
               "false_alarm_upper": round((counts["transformation_defect"] + counts["source_defect"] +
                                           counts["ambiguous"]) / len(labels), 4),
               "by_divergence_kind": {k: dict(sorted(v.items())) for k, v in sorted(by_kind.items())},
               "reviews_sha256": digest((PILOT / "review/reviews.json").read_bytes())}
    write_atomic(PILOT / "review/summary.json", json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["input", "run", "pilot", "pilot-review"])
    command = cli.parse_args().command
    if command in ("pilot", "pilot-review"):
        summary = pilot() if command == "pilot" else pilot_review()
        print(json.dumps(summary, ensure_ascii=False, indent=1)[:3000])
        return
    path = build_input()
    if command == "input":
        print(json.loads((OUTPUT / "manifest.json").read_text(encoding="utf8"))["entities_by_type"])
        return
    document = check(path, generate(path))
    print(json.dumps({k: document[k] for k in ("records", "candidates", "candidates_by_status",
                                               "candidates_with_an_entity_not_mapped", "allow_share_of_candidates",
                                               "allow_share_of_sentences", "allow_tests", "entity_invariant")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
