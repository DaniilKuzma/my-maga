"""Lossless QA expansion: every question and annotation keeps its input position."""
import json


def expand_paragraph(paragraph, origin, title=None):
    if not isinstance(paragraph, dict) or not isinstance(paragraph.get("context"), str) or not isinstance(paragraph.get("qas"), list):
        raise ValueError(f"Invalid paragraph at {origin}")
    if not paragraph["qas"]:
        raise ValueError(f"Paragraph has no questions at {origin}")
    result = []
    for index, qa in enumerate(paragraph["qas"]):
        if not isinstance(qa, dict):
            raise ValueError(f"Invalid question at {origin}, question {index}")
        answers = qa.get("answers")
        source = dict(qa, context=paragraph["context"],
                      input_origin=dict(origin, question_index=index), input_answers=answers)
        if "title" not in source and title is not None:
            source["title"] = title
        # Malformed annotations remain visible to the generator; never drop them.
        if isinstance(answers, list) and all(isinstance(a, dict) for a in answers):
            source["answers"] = {"text": [a.get("text") for a in answers],
                                 "answer_start": [a.get("answer_start") for a in answers]}
        result.append(source)
    return result


def read_sources(path, input_format="auto"):
    return list(iter_sources(path, input_format))


def jsonl_lines(path):
    """Yield (number, line) for the lines of a JSONL file, split at \\n (a preceding \\r is dropped), without
    loading the file. Post-freeze patch (NIR-2, Задача 9а): the other str.splitlines() boundaries no longer split
    a record. U+2028, U+2029 and U+0085 are legal raw inside JSON strings and are now read; \\x0b, \\x0c and
    \\x1c-\\x1e are control characters that JSON allows only escaped. Numbers are 1-based line numbers; for files
    without such characters they are the numbers of the frozen version."""
    number = 0
    with path.open(encoding="utf-8-sig", newline="\n") as stream:
        for physical in stream:
            number += 1
            line = physical[:-1] if physical.endswith("\n") else physical
            yield number, line[:-1] if line.endswith("\r") else line


def iter_sources(path, input_format="auto"):
    """Stream sources; a SQuAD JSON document is one object and is parsed whole, its questions lazily."""
    if input_format == "auto":
        input_format = "squad" if path.suffix.lower() == ".json" else "jsonl"
    if input_format == "squad":
        document = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(document, dict) or not isinstance(document.get("data"), list):
            raise ValueError("SQuAD input must contain a data array")
        for ai, article in enumerate(document["data"]):
            if not isinstance(article, dict) or not isinstance(article.get("paragraphs"), list):
                raise ValueError(f"Invalid SQuAD article {ai}")
            for pi, paragraph in enumerate(article["paragraphs"]):
                yield from expand_paragraph(paragraph, {"format": "squad", "article_index": ai,
                                                        "paragraph_index": pi}, article.get("title"))
        return
    if input_format != "jsonl":
        raise ValueError("input_format must be auto, jsonl or squad")
    for number, line in jsonl_lines(path):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON at line {number}: {error.msg}") from error
        if isinstance(record, dict) and "qas" in record:
            yield from expand_paragraph(record, {"format": "jsonl", "line": number}, record.get("title"))
        elif isinstance(record, dict) and record.get("schema") == "qa_handoff":
            # An exported QA is the transformed input, not its provenance source.
            yield record
        else:
            yield record.get("source", record) if isinstance(record, dict) else record
