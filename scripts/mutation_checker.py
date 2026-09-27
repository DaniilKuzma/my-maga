"""Mutation experiment for the certificate checker (PLAN.md, З27; research/mutation_protocol.md).

Every mutant models a defect of a generator implementation and turns one qa_handoff record into another,
externally consistent one. Each mutant is applied to every ALLOW export of method M2 of the main experiment
(and, separately, to the development exports); the certificate checker and two answer-text baselines are
run on the result. Writes outputs/mutation/summary.json, reproducible byte for byte.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import baseline_answer_check as baseline
from scripts import check_qa_export as checker

PROTOCOL = ROOT / "research/mutation_protocol.md"
OUTPUT = ROOT / "outputs/mutation/summary.json"
CHECKER_SHA256 = "b22efcaa8f80e1bfd50c0357f6af44de1dd6e6533f966076b008dee15bbcd083"
MAIN = {
    "sberquad": ("outputs/main_experiment/sberquad/M2/run.allowed.jsonl",
                 "ca898336917a5114116e3df01124c1c7ebdb7c72708db5e7c8a533c67c283f94"),
    "xquad": ("outputs/main_experiment/xquad/M2/run.allowed.jsonl",
              "9acbc4d4003617cff24d6dfd315ce92b1bc707d41b44b3af56e6786bf74f32f6"),
}
SUPPLEMENTARY = {
    "annotations_demo": ("outputs/generator/annotations_demo.allowed.jsonl",
                         "489df0b24af8e0db1db708b186041d2e32534c8e628c86d2c62f0672a20aba16"),
    "checked_demo": ("outputs/generator/checked_demo.allowed.jsonl",
                     "e2cd815bd0529f119b79283009a315675c82870fcb5ead37856b1f2c798aef62"),
    "demo": ("outputs/generator/demo.allowed.jsonl",
             "7ff4fc604fc749ffdb883cc429ea5ff1c17b9c3a925c753d6aab1865a16de43e"),
    "extended_demo": ("outputs/generator/extended_demo.allowed.jsonl",
                      "1d4bdc27a35d8e76cea2d0d345a475a1b89f999eadbefaf97eb93c70db10698e"),
}
CHECKER_ERRORS = (ValueError, KeyError, TypeError, IndexError)
INAPPLICABLE = None


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(record):
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


# ---- consistent edits of the output text -------------------------------------------------------------

def spans(record):
    return [(start, start + len(text)) for start, text in
            zip(record["answers"]["answer_start"], record["answers"]["text"])]


def set_answer(record, index, start, text):
    record["answers"]["answer_start"][index] = start
    record["answers"]["text"][index] = text
    annotation = record["mapped_answers"][index]
    annotation.update(start=start, end=start + len(text), text=text)


def reread_answers(record, lengths=None):
    """Answer texts read again at their coordinates, as a generator re-reading its own output would."""
    context = record["context"]
    for index, start in enumerate(record["answers"]["answer_start"]):
        length = len(record["answers"]["text"][index]) if lengths is None else lengths[index]
        set_answer(record, index, start, context[start:start + length])


def targets(record):
    result = set()
    for run in record["character_map"]["runs"]:
        result.update(range(run["target_start"], run["target_start"] + run["source_end"] - run["source_start"]))
    return result


def preimage(record, position):
    for run in record["character_map"]["runs"]:
        offset = position - run["target_start"]
        if 0 <= offset < run["source_end"] - run["source_start"]:
            return run["source_start"] + offset
    return None


def delete_target(record, position):
    """Delete x'[position]; its preimage (if any) becomes a deleted source character."""
    context = record["context"]
    record["context"] = context[:position] + context[position + 1:]
    runs = []
    for run in record["character_map"]["runs"]:
        begin, end, at = run["source_start"], run["source_end"], run["target_start"]
        length = end - begin
        if at + length <= position:
            runs.append(dict(run))
        elif at > position:
            runs.append({**run, "target_start": at - 1})
        else:
            offset = position - at
            if offset > 0:
                runs.append({**run, "source_end": begin + offset})
            if offset + 1 < length:
                runs.append({**run, "source_start": begin + offset + 1, "target_start": at + offset})
    record["character_map"]["runs"] = runs
    lengths = [len(text) for text in record["answers"]["text"]]
    for index, start in enumerate(record["answers"]["answer_start"]):
        new = start - 1 if start > position else start
        set_answer(record, index, new, record["context"][new:new + lengths[index]])
    for edit in record.get("punctuation_changes", []):
        if edit.get("change") == "inserted" and edit["target_index"] > position:
            edit["target_index"] -= 1


def insert_target(record, position, char):
    """Insert char before x'[position] without a preimage; answers inside keep their length unless re-read."""
    context = record["context"]
    record["context"] = context[:position] + char + context[position:]
    runs = []
    for run in record["character_map"]["runs"]:
        begin, end, at = run["source_start"], run["source_end"], run["target_start"]
        if at >= position:
            runs.append({**run, "target_start": at + 1})
        elif at + end - begin <= position:
            runs.append(dict(run))
        else:
            cut = begin + position - at
            runs.append({**run, "source_end": cut})
            runs.append({**run, "source_start": cut, "target_start": position + 1})
    record["character_map"]["runs"] = runs
    lengths = [len(text) for text in record["answers"]["text"]]
    for index, start in enumerate(record["answers"]["answer_start"]):
        new = start + 1 if start >= position else start
        set_answer(record, index, new, record["context"][new:new + lengths[index]])
    for edit in record.get("punctuation_changes", []):
        if edit.get("change") == "inserted" and edit["target_index"] >= position:
            edit["target_index"] += 1


# ---- mutants (protocol §4) ----------------------------------------------------------------------------

def m01_start_plus_1(record, _):
    return shift_starts(record, +1)


def m02_start_minus_1(record, _):
    return shift_starts(record, -1)


def shift_starts(record, delta):
    if any(start + delta < 0 or end + delta > len(record["context"]) for start, end in spans(record)):
        return INAPPLICABLE
    for index, (start, end) in enumerate(spans(record)):
        set_answer(record, index, start + delta, record["context"][start + delta:end + delta])
    return record


def m03_first_occurrence(record, _):
    for index, text in enumerate(list(record["answers"]["text"])):
        set_answer(record, index, record["context"].find(text), text)
    return record


def m04_drop_annotation(record, _):
    if len(record["mapped_answers"]) < 2:
        return INAPPLICABLE
    for values in (record["answers"]["text"], record["answers"]["answer_start"], record["mapped_answers"]):
        values.pop()
    return record


def m05_duplicate_annotation(record, _):
    record["answers"]["text"].append(record["answers"]["text"][0])
    record["answers"]["answer_start"].append(record["answers"]["answer_start"][0])
    record["mapped_answers"].append(copy.deepcopy(record["mapped_answers"][0]))
    return record


def m06_glued_answer(record, _):
    context = record["context"]
    start, end = spans(record)[0]
    if end + 1 < len(context) and context[end] == " " and context[end - 1].isalnum() and context[end + 1].isalnum():
        delete_target(record, end)
    elif start >= 2 and context[start - 1] == " " and context[start].isalnum() and context[start - 2].isalnum():
        delete_target(record, start - 1)
    else:
        return INAPPLICABLE
    return record


def m07_unlisted_case_change(record, _):
    context = record["context"]
    start, end = spans(record)[0]
    listed = {change["source_index"] for change in record["capitalization_changes"]}
    for position in range(start, end):
        char = context[position]
        swapped = char.swapcase()
        if len(swapped) == 1 and swapped != char and swapped in {char.lower(), char.upper()} \
                and preimage(record, position) not in listed:
            record["context"] = context[:position] + swapped + context[position + 1:]
            reread_answers(record)
            return record
    return INAPPLICABLE


def m08_stray_char_outside(record, _):
    inserted = sorted(set(range(len(record["context"]))) - targets(record))
    insert_target(record, inserted[0] if inserted else 0, ".")
    return record


def m09_stray_punct_in_answer(record, _):
    old = spans(record)
    start, end = old[0]
    if end - start < 2:
        return INAPPLICABLE
    position = start + 1
    insert_target(record, position, ".")
    lengths = [e - s + (1 if s < position < e else 0) for s, e in old]
    reread_answers(record, lengths)
    return record


def m10_map_run_overlap(record, _):
    runs = record["character_map"]["runs"]
    starts = {run["source_start"] for run in runs}
    for run in runs:
        if run["source_end"] in starts:
            run["source_end"] += 1
            return record
    return INAPPLICABLE


def m11_map_run_out_of_bounds(record, _):
    runs = record["character_map"]["runs"]
    last = max(runs, key=lambda run: run["target_start"] + run["source_end"] - run["source_start"])
    last["source_end"] += 1
    return record


def m12_source_hash_ascii(record, _):
    text = json.dumps(record["source"], ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    record["source_sha256"] = hashlib.sha256(text.encode("utf8")).hexdigest()
    return record


def m13_question_swapped(record, neighbours):
    if neighbours is None:
        return INAPPLICABLE
    record["question"] = neighbours
    return record


def m14_comma_deleted_unlisted(record, _):
    answer = set().union(*(range(start, end) for start, end in spans(record)))
    context = record["context"]
    for position, char in enumerate(context):
        if char == "," and position not in answer and preimage(record, position) is not None:
            delete_target(record, position)
            return record
    return INAPPLICABLE


def m15_annotations_reversed(record, _):
    if len(record["mapped_answers"]) < 2:
        return INAPPLICABLE
    for values in (record["answers"]["text"], record["answers"]["answer_start"], record["mapped_answers"]):
        values.reverse()
    return record


def m16_word_dropped(record, _):
    context = record["context"]
    start, end = spans(record)[0]
    if end + 1 < len(context) and context[end] == " " and context[end + 1].isalnum():
        stop = end + 1
        while stop < len(context) and context[stop].isalnum():
            stop += 1
        begin = end
    elif start >= 2 and context[start - 1] == " " and context[start - 2].isalnum():
        begin = start - 2
        while begin > 0 and context[begin - 1].isalnum():
            begin -= 1
        stop = start
    else:
        return INAPPLICABLE
    if any(begin < e and s < stop for s, e in spans(record)):
        return INAPPLICABLE
    for _ in range(stop - begin):
        delete_target(record, begin)
    return record


MUTANTS = {
    "M01_start_plus_1": (m01_start_plus_1, "answer"),
    "M02_start_minus_1": (m02_start_minus_1, "answer"),
    "M03_first_occurrence": (m03_first_occurrence, "answer"),
    "M04_drop_annotation": (m04_drop_annotation, "answer"),
    "M05_duplicate_annotation": (m05_duplicate_annotation, "answer"),
    "M06_glued_answer": (m06_glued_answer, "answer"),
    "M07_unlisted_case_change": (m07_unlisted_case_change, "answer"),
    "M08_stray_char_outside": (m08_stray_char_outside, "outside"),
    "M09_stray_punct_in_answer": (m09_stray_punct_in_answer, "answer"),
    "M10_map_run_overlap": (m10_map_run_overlap, "outside"),
    "M11_map_run_out_of_bounds": (m11_map_run_out_of_bounds, "outside"),
    "M12_source_hash_ascii": (m12_source_hash_ascii, "outside"),
    "M13_question_swapped": (m13_question_swapped, "outside"),
    "M14_comma_deleted_unlisted": (m14_comma_deleted_unlisted, "outside"),
    "M15_annotations_reversed": (m15_annotations_reversed, "answer"),
    "M16_word_dropped": (m16_word_dropped, "outside"),
}


def swapped_questions(records):
    """For M13: the question of the next record (cyclically, in file order) with the same source context."""
    groups = {}
    for index, record in enumerate(records):
        groups.setdefault(record["source"]["context"], []).append(index)
    result = [None] * len(records)
    for members in groups.values():
        for position, index in enumerate(members):
            for step in range(1, len(members)):
                other = records[members[(position + step) % len(members)]]["question"]
                if other != records[index]["question"]:
                    result[index] = other
                    break
    return result


# ---- checkers -----------------------------------------------------------------------------------------

def detected(check, record):
    """(detected, error class) for one checker; any exception means the checker rejects the record."""
    try:
        check(record)
    except CHECKER_ERRORS as error:
        return True, str(error)
    except Exception as error:  # a crash also stops the consumer, reported separately
        return True, "crash:" + type(error).__name__
    return False, None


CHECKERS = {
    "C": checker.validate,
    "B1": lambda record: baseline.validate(record, strict=False),
    "B2": lambda record: baseline.validate(record, strict=True),
}


def mutate(name, record, neighbour):
    function = MUTANTS[name][0]
    result = function(copy.deepcopy(record), neighbour)
    if result is INAPPLICABLE:
        return "inapplicable", None
    if canonical(result) == canonical(record):
        return "equivalent", None
    return "mutated", result


def run_corpus(records):
    neighbours = swapped_questions(records)
    false_alarms = {name: [r["id"] for r in records if detected(check, r)[0]] for name, check in CHECKERS.items()}
    excluded = {name: set(ids) for name, ids in false_alarms.items()}
    mutants = {}
    for name, (_, zone) in MUTANTS.items():
        row = {"zone": zone, "inapplicable": 0, "equivalent": 0, "mutated": 0,
               "detected": {c: 0 for c in CHECKERS}, "denominator": {c: 0 for c in CHECKERS},
               "missed_ids": {c: [] for c in CHECKERS}, "crashes": {c: 0 for c in CHECKERS},
               "reasons": {c: {} for c in CHECKERS}}
        for record, neighbour in zip(records, neighbours):
            kind, mutated = mutate(name, record, neighbour)
            row[kind] += 1
            if kind != "mutated":
                continue
            for checker_name, check in CHECKERS.items():
                if record["id"] in excluded[checker_name]:
                    continue
                row["denominator"][checker_name] += 1
                hit, error = detected(check, mutated)
                if hit:
                    row["detected"][checker_name] += 1
                    row["crashes"][checker_name] += error.startswith("crash:")
                    reasons = row["reasons"][checker_name]
                    reasons[error] = reasons.get(error, 0) + 1
                else:
                    row["missed_ids"][checker_name].append(record["id"])
        row["rate"] = {c: (round(row["detected"][c] / row["denominator"][c], 4) if row["denominator"][c] else None)
                       for c in CHECKERS}
        row["missed"] = {c: len(ids) for c, ids in row["missed_ids"].items()}
        # Only the certificate checker's misses are listed in full; baselines keep the first five as examples.
        row["missed_ids"] = {c: (ids if c == "C" else ids[:5]) for c, ids in row["missed_ids"].items()}
        mutants[name] = row
    zones = {}
    for zone in ("answer", "outside", "all"):
        rows = [row for row in mutants.values() if zone in ("all", row["zone"])]
        zones[zone] = {"mutated": sum(r["mutated"] for r in rows),
                       "detected": {c: sum(r["detected"][c] for r in rows) for c in CHECKERS},
                       "denominator": {c: sum(r["denominator"][c] for r in rows) for c in CHECKERS}}
        zones[zone]["rate"] = {c: (round(zones[zone]["detected"][c] / zones[zone]["denominator"][c], 4)
                                   if zones[zone]["denominator"][c] else None) for c in CHECKERS}
    return {"records": len(records), "annotations": sum(len(r["mapped_answers"]) for r in records),
            "false_alarms_on_originals": {c: len(ids) for c, ids in false_alarms.items()},
            "false_alarm_ids": false_alarms, "mutants": mutants, "zones": zones}


def hypotheses(corpora):
    main = {name: corpora[name] for name in MAIN}
    hm1_misses = {name: {m: row["missed"]["C"] for m, row in corpus["mutants"].items() if row["missed"]["C"]}
                  for name, corpus in main.items()}
    hm2 = {}
    for name, corpus in main.items():
        hm2[name] = sorted(m for m, row in corpus["mutants"].items()
                           if row["zone"] == "answer" and row["denominator"]["C"] >= 10
                           and row["rate"]["C"] == 1 and row["rate"]["B2"] is not None and row["rate"]["B2"] <= 0.5)
    alarms = {name: corpus["false_alarms_on_originals"] for name, corpus in corpora.items()}
    return {
        "HM1": {"statement": "certificate checker detects 100% of mutated records of every mutant on main data",
                "missed_by_corpus": hm1_misses,
                "result": "confirmed" if not any(hm1_misses.values()) else "refuted"},
        "HM2": {"statement": ">= 3 answer-zone mutants with >= 10 mutated records, C = 100%, B2 <= 50%, per corpus",
                "qualifying_mutants": hm2,
                "result": {name: ("confirmed" if len(ms) >= 3 else "not confirmed") for name, ms in hm2.items()}},
        "HM3": {"statement": "no checker fires on unmutated records", "false_alarms": alarms,
                "result": "confirmed" if all(v == 0 for a in alarms.values() for v in a.values()) else "refuted"},
    }


def load(files):
    records = []
    for path, expected in files:
        actual = sha256_file(ROOT / path)
        if actual != expected:
            raise SystemExit(f"input hash mismatch: {path}: {actual}")
        with (ROOT / path).open(encoding="utf-8") as stream:
            records.extend(json.loads(line) for line in stream if line.strip())
    return records


def build_summary(include_main=True):
    if sha256_file(ROOT / "scripts/check_qa_export.py") != CHECKER_SHA256:
        raise SystemExit("certificate checker differs from the frozen one")
    corpora = {}
    if include_main:
        for name, entry in MAIN.items():
            corpora[name] = run_corpus(load([entry]))
    corpora["supplementary"] = run_corpus(load(SUPPLEMENTARY.values()))
    summary = {
        "task": "З27",
        "protocol": {"path": "research/mutation_protocol.md", "sha256": sha256_file(PROTOCOL)},
        "code_sha256": {path: sha256_file(ROOT / path) for path in
                        ("scripts/mutation_checker.py", "scripts/check_qa_export.py", "scripts/baseline_answer_check.py")},
        "inputs": {name: {"path": path, "sha256": sha} for name, (path, sha) in
                   ({**(MAIN if include_main else {}), **SUPPLEMENTARY}).items()},
        "checkers": {"C": "scripts/check_qa_export.py validate (frozen)",
                     "B1": "answer text at coordinates equals some gold answer after SQuAD normalisation (is_legal analogue)",
                     "B2": "B1 + same answer count, compared by index"},
        "corpora": corpora,
    }
    if include_main:
        summary["hypotheses"] = hypotheses(corpora)
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUTPUT)
    args = cli.parse_args()
    summary = build_summary()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for name, corpus in summary["corpora"].items():
        print(name, {z: v["rate"] for z, v in corpus["zones"].items()})
    print(json.dumps({k: v["result"] for k, v in summary["hypotheses"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
