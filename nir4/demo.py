"""Demonstration corpus of the complex (PLAN_NIR4.md, Задача 2) -> nir4/data/demo.jsonl.

Built only from the demonstrations of NIR-1, never from the evaluation corpora: the nine rows of
data/generator_demo.jsonl in file order, then the answerable questions of data/qa_annotations_demo.json with valid
offsets ("person" with four annotations, "year"). Left out of the annotations demo: "unanswerable" (no answers; the
corpora of NIR-2 and NIR-3 have none) and "invalid-offset" (answer_start -1; generator_demo already holds such a row,
as the dev part does). Rows have the fields of the corpora of NIR-2: id, title, context, question, answers.

python -m nir4.demo — writes the file; the registry pins its SHA-256 (nir4/registry.py) and a test rebuilds it.
"""
from __future__ import annotations

import json
from pathlib import Path

from scripts.audit_sberquad import canonical, write_atomic

ROOT = Path(__file__).resolve().parents[1]
GENERATOR_DEMO = ROOT / "data/generator_demo.jsonl"
ANNOTATIONS_DEMO = ROOT / "data/qa_annotations_demo.json"
OUTPUT = ROOT / "nir4/data/demo.jsonl"
ANNOTATION_IDS = ("person", "year")


def rows():
    result = []
    for line in GENERATOR_DEMO.read_text(encoding="utf8").splitlines():
        if line.strip():
            row = json.loads(line)
            result.append({k: row[k] for k in ("id", "title", "context", "question", "answers")})
    document = json.loads(ANNOTATIONS_DEMO.read_text(encoding="utf8"))
    for article in document["data"]:
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                if qa["id"] in ANNOTATION_IDS:
                    result.append({"id": qa["id"], "title": article["title"], "context": paragraph["context"],
                                   "question": qa["question"],
                                   "answers": {"text": [a["text"] for a in qa["answers"]],
                                               "answer_start": [a["answer_start"] for a in qa["answers"]]}})
    return result


def text():
    return "".join(canonical(row) + "\n" for row in rows())


def write(path=OUTPUT):
    write_atomic(Path(path), text())
    return Path(path)


if __name__ == "__main__":
    print(write().relative_to(ROOT).as_posix())
