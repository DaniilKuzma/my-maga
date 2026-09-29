"""Fitness of the method for NER (PLAN_NIR2.md, Задача 17; research/NIR2.md §26).

input  — FactRuEval-2016 (MIT) cloned into .cache/ner/factRuEval-2016 at the pinned commit; every sentence with
         at least two entity mentions is a candidate; the first COUNT in the hash order of nir2/ner.py
         -> outputs/nir2/ner/input.jsonl (generator rows with the entity types aside) and manifest.json.
run    — the generator in the NIR-2 configuration S2 on the input -> outputs/nir2/ner/gen/run.jsonl (a stopped run
         is continued with --resume); the whole ALLOW export through scripts/check_qa_export.py; the entity
         invariant (nir2/ner.transfer_check) on every ALLOW test; ALLOW shares, candidates with an entity cut by
         the move, families and reason codes -> outputs/nir2/ner/transfer.json.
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


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["input", "run"])
    command = cli.parse_args().command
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
