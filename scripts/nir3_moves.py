"""Moves of NIR-3 on the dev part (PLAN_NIR3.md, Задача 8; nir3/moves.py, research/method.md §16.1).

dev — every question of data/sberquad_val_dev.jsonl:
    * equivalence: on the sentence of the first annotation the moves equal the candidates of the generator in
      the configuration S2 (nir1.generator.Generator, full records compared as canonical JSON);
    * the independent checker (scripts/check_qa_export.py::validate) on the qa_handoff form of every move with
      mapped answers, by decision (moves without mapped answers are counted as not exportable); in sentences
      without an answer the answers keep their text (a shift);
    * counts: moves and ALLOW per question and per context, in the answer sentence and in the other sentences,
      by family and position.
    -> outputs/nir3/moves/dev.json (counts only; the dev part is development data).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir1.generator import Generator
from nir3 import moves as mv
from scripts import check_qa_export
from scripts.audit_sberquad import canonical, digest, write_atomic

OUTPUT = ROOT / "outputs/nir3/moves"
DEV = "data/sberquad_val_dev.jsonl"
STATUSES = ("ALLOW", "DEFER", "REJECT")


def rows_of(path):
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf8").splitlines() if line.strip()]


def stripped(move):
    return {k: v for k, v in move.items() if k not in mv.NIR3_FIELDS}


def checker(row, move, index):
    """None if the export passes the checker, else the error message."""
    if move["answers"] is None:
        return "no mapped answers"
    try:
        check_qa_export.validate(mv.export(row, move, index))
        return None
    except (ValueError, KeyError, TypeError, IndexError) as error:
        return str(error)


def mean(values):
    return round(sum(values) / len(values), 3) if values else None


def dev(path=OUTPUT / "dev.json", limit=None):
    rows = rows_of(DEV)[:limit]
    parse = mv.parser()
    generator = Generator(parser=parse, candidates=mv.CONFIG["candidates"], positions=mv.CONFIG["positions"],
                          families=mv.CONFIG["families"], casing=mv.CONFIG["casing"])
    started = time.time()
    equivalence = Counter()
    different = []
    checks = {status: Counter() for status in STATUSES}
    check_errors = Counter()
    shift = Counter()
    per_question, per_context = [], {}
    by_family = {"answer_sentence": Counter(), "other": Counter()}
    by_position = {"answer_sentence": Counter(), "other": Counter()}
    for index, row in enumerate(rows):
        record = generator.generate(row)
        result = mv.enumerate_moves(row, parse)
        if not result["eligible"]:
            equivalence["identical" if not record["candidates"] else "different"] += 1
            equivalence["ineligible_sources"] += 1
            continue
        anchor = record["input_check"]["sentence_index"]
        ours = [stripped(m) for m in result["moves"] if m["sentence_index"] == anchor]
        same = canonical(ours) == canonical(record["candidates"])
        equivalence["identical" if same else "different"] += 1
        if not same:
            different.append(str(row["id"]))
        stats = {"sentences": result["sentences"], "answer_sentences": len(result["answer_sentences"]),
                 "moves": Counter(), "allow": Counter()}
        for move in result["moves"]:
            where = "answer_sentence" if move["answer_sentence"] else "other"
            status = move["decision"]["status"]
            stats["moves"][where] += 1
            stats["allow"][where] += status == "ALLOW"
            if status == "ALLOW":
                by_family[where][move["family"]] += 1
                by_position[where][move["position"]] += 1
            if move["answers"] is None:
                checks[status]["not_exportable"] += 1  # an annotation is not mapped: nothing to check
            else:
                error = checker(row, move, index)
                checks[status]["passed" if error is None else "failed"] += 1
                if error is not None:
                    check_errors[f"{status}/{where}: {error}"] += 1
            if not move["answer_sentence"] and move["answers"] is not None:
                kept = move["answers"]["text"] == row["answers"]["text"]
                shift["kept" if kept else "changed"] += 1
        per_question.append(stats)
        per_context.setdefault(digest(row["context"]), stats)
    seconds = round(time.time() - started, 1)

    def summary(items):
        def part(key, where):
            return [s[key][where] for s in items]
        allow_total = [s["allow"]["answer_sentence"] + s["allow"]["other"] for s in items]
        return {"count": len(items), "sentences": mean([s["sentences"] for s in items]),
                "moves": mean([s["moves"]["answer_sentence"] + s["moves"]["other"] for s in items]),
                "allow": mean(allow_total), "with_allow": sum(a > 0 for a in allow_total),
                "answer_sentence": {"moves": mean(part("moves", "answer_sentence")),
                                    "allow": mean(part("allow", "answer_sentence")),
                                    "with_allow": sum(a > 0 for a in part("allow", "answer_sentence"))},
                "other_sentences": {"moves": mean(part("moves", "other")), "allow": mean(part("allow", "other")),
                                    "with_allow": sum(a > 0 for a in part("allow", "other"))}}

    sentences_other = sum(s["sentences"] - s["answer_sentences"] for s in per_question)
    sentences_answer = sum(s["answer_sentences"] for s in per_question)
    totals = {where: {"moves": sum(s["moves"][where] for s in per_question),
                      "allow": sum(s["allow"][where] for s in per_question)} for where in ("answer_sentence", "other")}
    result = {
        "schema": "nir3_moves_dev", "input": DEV, "input_sha256": digest((ROOT / DEV).read_bytes()),
        "config": mv.CONFIG,
        "code_sha256": {p: digest((ROOT / p).read_bytes()) for p in ("nir3/moves.py", "nir1/generator.py",
                                                                    "nir1/candidates.py", "nir1/families.py",
                                                                    "nir1/quality.py", "scripts/audit_sberquad.py")},
        "questions": len(rows), "eligible_questions": len(per_question), "contexts": len(per_context),
        "equivalence": {**dict(equivalence), "different_ids": different,
                        "rule": "moves of the sentence of the first annotation equal Generator.generate candidates "
                                "(canonical JSON of full records)"},
        "checker": {s: dict(c) for s, c in checks.items()}, "checker_errors": dict(check_errors),
        "answers_in_other_sentences": dict(shift),
        "totals": totals,
        "per_question": summary(per_question), "per_context_first_question": summary(list(per_context.values())),
        "per_sentence": {"answer_sentence": {"sentences": sentences_answer,
                                             "moves": round(totals["answer_sentence"]["moves"] / sentences_answer, 3),
                                             "allow": round(totals["answer_sentence"]["allow"] / sentences_answer, 3)},
                         "other": {"sentences": sentences_other,
                                   "moves": round(totals["other"]["moves"] / sentences_other, 3),
                                   "allow": round(totals["other"]["allow"] / sentences_other, 3)}},
        "allow_by_family": {k: dict(sorted(v.items())) for k, v in by_family.items()},
        "allow_by_position": {k: dict(sorted(v.items())) for k, v in by_position.items()},
        "seconds": seconds}
    if limit is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(path, json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["dev"])
    args = cli.parse_args(argv)
    result = dev()
    print(json.dumps({k: result[k] for k in ("questions", "eligible_questions", "contexts", "equivalence", "checker",
                                             "answers_in_other_sentences", "totals", "seconds")}, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
