"""Standalone stdlib consumer of qa_handoff JSONL. Checks provenance, not meaning.

Copy this file outside the project and run: python check_qa_export.py run.allowed.jsonl
"""
import argparse
import hashlib
import json
from pathlib import Path


# Punctuation a transformation may delete or insert, each edit listed explicitly (method.md, I6).
PUNCTUATION_EDITS = {","}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_answers(context, answers):
    require(isinstance(answers, dict), "answers must be an object")
    texts, starts = answers.get("text"), answers.get("answer_start")
    require(isinstance(texts, list) and isinstance(starts, list) and len(texts) == len(starts) > 0,
            "answer arrays must have the same positive length")
    for text, start in zip(texts, starts):
        require(isinstance(text, str) and bool(text.strip()) and type(start) is int, "invalid answer types")
        require(0 <= start < start + len(text) <= len(context), "answer outside context")
        require(context[start:start + len(text)] == text, "answer substring mismatch")


def glued_edges(text, start, end):
    """Whether each answer edge touches a letter/digit across the boundary."""
    left = start > 0 and text[start - 1].isalnum() and text[start].isalnum()
    right = end < len(text) and text[end - 1].isalnum() and text[end].isalnum()
    return left, right


def validate(record):
    require(isinstance(record, dict) and record.get("schema") == "qa_handoff", "unsupported export schema")
    require(record.get("status") == "AUTOMATIC_ALLOW_NOT_SEMANTICALLY_VERIFIED", "export status missing")
    require(isinstance(record.get("id"), str) and bool(record["id"]), "missing export ID")
    require(type(record.get("input_index")) is int and record["input_index"] >= 0, "invalid input index")
    source = record["source"]
    original, transformed = source["context"], record["context"]
    require(isinstance(original, str) and isinstance(transformed, str), "contexts must be strings")
    canonical = json.dumps(source, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    require(hashlib.sha256(canonical.encode("utf8")).hexdigest() == record["source_sha256"], "source checksum mismatch")
    require(isinstance(source["question"], str) and bool(source["question"].strip())
            and record["question"] == source["question"], "question changed")
    check_answers(original, source["answers"])
    check_answers(transformed, record["answers"])
    provenance = record["character_map"]
    require(provenance.get("unit") == "python_unicode_codepoint" and provenance.get("end_exclusive") is True,
            "unsupported offset units")
    mapping, targets = {}, set()
    for run in provenance["runs"]:
        begin, end, at = (run[k] for k in ("source_start", "source_end", "target_start"))
        require(all(type(n) is int for n in (begin, end, at)), "invalid map indices")
        require(0 <= begin < end <= len(original) and 0 <= at < at + end - begin <= len(transformed),
                "map outside context")
        for old in range(begin, end):
            new = at + old - begin
            require(old not in mapping and new not in targets, "overlapping map runs")
            mapping[old] = new
            targets.add(new)
    changes = {}
    for change in record["capitalization_changes"]:
        old = change["source_index"]
        require(type(old) is int and old in mapping and old not in changes, "invalid case-change origin")
        before, after = change["from"], change["to"]
        require(before == original[old] and isinstance(after, str) and len(after) == 1
                and before != after and after in {before.lower(), before.upper()}, "invalid case change")
        changes[old] = after
    for old, new in mapping.items():
        require(transformed[new] == changes.get(old, original[old]), "mapped character changed")
    deleted, inserted = set(), set()
    for edit in record.get("punctuation_changes", []):
        char = edit.get("char")
        require(char in PUNCTUATION_EDITS, "unsupported punctuation edit")
        if edit.get("change") == "deleted":
            i = edit.get("source_index")
            require(type(i) is int and 0 <= i < len(original) and i not in mapping and i not in deleted
                    and original[i] == char, "invalid deleted punctuation")
            deleted.add(i)
        else:
            j = edit.get("target_index")
            require(edit.get("change") == "inserted" and type(j) is int and 0 <= j < len(transformed)
                    and j not in targets and j not in inserted and transformed[j] == char, "invalid inserted punctuation")
            inserted.add(j)
    require(all(ch == " " or i in deleted for i, ch in enumerate(original) if i not in mapping), "deleted non-join character")
    require(all(ch == " " or j in inserted for j, ch in enumerate(transformed) if j not in targets), "inserted non-join character")
    annotations = record["mapped_answers"]
    require(len(annotations) == len(source["answers"]["text"]) == len(record["answers"]["text"]),
            "lost or added annotation")
    for index, annotation in enumerate(annotations):
        old = source["answers"]["answer_start"][index]
        text = source["answers"]["text"][index]
        new = record["answers"]["answer_start"][index]
        require(type(annotation.get("source_answer_index")) is int and annotation["source_answer_index"] == index,
                "annotation identity changed")
        require(annotation.get("status") == "MAPPED" and annotation.get("source_text") == text
                and annotation.get("source_start") == old, "annotation source mismatch")
        require([mapping.get(i) for i in range(old, old + len(text))] == list(range(new, new + len(text))),
                "annotation occurrence changed or fragmented")
        require(annotation.get("text") == record["answers"]["text"][index]
                and annotation.get("start") == new and annotation.get("end") == new + len(text),
                "annotation target mismatch")
        # Deleting join whitespace must not glue the answer to a neighbouring word.
        before = glued_edges(original, old, old + len(text))
        after = glued_edges(transformed, new, new + len(text))
        require(all(was or not now for was, now in zip(before, after)), "answer glued to adjacent word")
    return len(annotations)


def consume(path):
    ids, count, answers = set(), 0, 0
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                answers += validate(record)
                require(record["id"] not in ids, "duplicate export ID")
                ids.add(record["id"])
                count += 1
            except (ValueError, KeyError, TypeError, IndexError) as error:
                raise ValueError(f"Line {number}: {error}") from error
    return {"records": count, "annotations": answers, "formal_checks_passed": True,
            "independent_semantic_validation": False}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    args = cli.parse_args()
    try:
        print(json.dumps(consume(args.input)))
    except (ValueError, OSError) as error:
        cli.error(str(error))
