"""Baseline checker of qa_handoff JSONL: the answer text found at its coordinates (PLAN.md, З27).

Analogue of TextFlint `MRCSample.is_legal`: every output answer, read at its new coordinates, must equal
a gold answer of the source after the official SQuAD v1.1 normalisation. It reads only the output context,
the answers and the source gold answers; question, source hash and character map are out of its scope.
Mode `strict` also requires the same number of answers and compares them by index.
Standalone stdlib, like check_qa_export.py:  python baseline_answer_check.py run.allowed.jsonl [--strict]
"""
import argparse
import json
import re
import string
from pathlib import Path


def normalize_answer(text):
    """Official SQuAD v1.1 normalisation: lower case, no ASCII punctuation, no English articles, single spaces."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def validate(record, strict=False):
    """Raise ValueError when an answer of the output does not read as a gold answer at its coordinates."""
    context = record["context"]
    texts, starts = record["answers"]["text"], record["answers"]["answer_start"]
    gold = record["source"]["answers"]["text"]
    if not isinstance(context, str) or not texts or len(texts) != len(starts):
        raise ValueError("no answers")
    if strict and len(texts) != len(gold):
        raise ValueError("answer count changed")
    normalized_gold = [normalize_answer(g) for g in gold]
    for index, (text, start) in enumerate(zip(texts, starts)):
        if type(start) is not int or not isinstance(text, str) or start < 0 or start + len(text) > len(context):
            raise ValueError("answer outside context")
        found = normalize_answer(context[start:start + len(text)])
        expected = normalized_gold[index:index + 1] if strict else normalized_gold
        if found not in expected:
            raise ValueError("answer text at coordinates differs from gold")
    return len(texts)


def consume(path, strict=False):
    count = 0
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    validate(json.loads(line), strict)
                except (ValueError, KeyError, TypeError, IndexError) as error:
                    raise ValueError(f"Line {number}: {error}") from error
                count += 1
    return {"records": count, "answer_text_checks_passed": True, "strict": strict}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("--strict", action="store_true")
    args = cli.parse_args()
    try:
        print(json.dumps(consume(args.input, args.strict)))
    except (ValueError, OSError) as error:
        cli.error(str(error))
