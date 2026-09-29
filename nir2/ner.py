"""NER adapter for the NIR-1 generator (PLAN_NIR2.md, задачи 17–18; research/NIR2.md §26).

The generator core is not changed. A sentence of a NER corpus becomes a generator input row: the sentence is the
context, a constant placeholder is the question (the generator only requires a non-empty question), and every
entity mention is an answer span; the entity types are kept aside, aligned with the answers. The generator
protects every answer span, so an ALLOW candidate must carry every entity to the new text. The invariant checked
here is the multiset of (type, text) of the entities.

Corpus: FactRuEval-2016 (github.com/dialogue-evaluation/factRuEval-2016, MIT license): *.txt texts with CRLF line
ends (offsets count a line end as one character), *.tokens (token offsets, sentences separated by an empty line),
*.spans (first layer), *.objects (entity mentions made of spans; types Person, Org, Location, LocOrg, ...).
A mention covers its spans from the first character of the first span to the last character of the last one.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from scripts.audit_sberquad import digest

QUESTION = "Какие именованные сущности упомянуты в тексте?"
SEED = "nir2-ner-2026-09-29"
PARTS = ("devset", "testset")


def read_text(path):
    return Path(path).read_bytes().decode("utf-8-sig").replace("\r\n", "\n")


def lines(path):
    return [line for line in read_text(path).split("\n")]


def sentences(tokens_path):
    """[(start, end)] of the sentences of a document from its *.tokens file."""
    result, current = [], []
    for line in lines(tokens_path) + [""]:
        if not line.strip():
            if current:
                result.append((current[0][0], current[-1][1]))
                current = []
            continue
        _, start, length, _ = line.split(" ", 3)
        current.append((int(start), int(start) + int(length)))
    return result


def spans(spans_path):
    """{span id: (type, start, end)}."""
    result = {}
    for line in lines(spans_path):
        if not line.strip():
            continue
        fields = line.partition("#")[0].split()
        start = int(fields[2])
        result[fields[0]] = (fields[1], start, start + int(fields[3]))
    return result


def mentions(objects_path, span_table):
    """[(type, start, end)] of the entity mentions; a mention covers all its spans."""
    result = []
    for line in lines(objects_path):
        if not line.strip():
            continue
        fields = line.partition("#")[0].split()
        members = [span_table[s] for s in fields[2:] if s in span_table]
        if not members or len(members) != len(fields) - 2:
            continue
        result.append((fields[1], min(m[1] for m in members), max(m[2] for m in members)))
    return result


def documents(root):
    """Documents of both parts that have the text and all annotation layers: (name, text, sentences, mentions)."""
    root = Path(root)
    for part in PARTS:
        for txt in sorted((root / part).glob("*.txt")):
            layers = [txt.with_suffix(s) for s in (".tokens", ".spans", ".objects")]
            if not all(p.exists() for p in layers):
                continue
            text = read_text(txt)
            yield f"{part}/{txt.stem}", text, sentences(layers[0]), mentions(layers[2], spans(layers[1]))


def sentence_rows(root):
    """Every sentence with its mentions (offsets relative to the sentence) as a generator input row."""
    for name, text, bounds, found in documents(root):
        for index, (start, end) in enumerate(bounds):
            context = text[start:end]
            if "\n" in context:
                continue
            inside = sorted({(t, s - start, e - start) for t, s, e in found if start <= s < e <= end},
                            key=lambda m: (m[1], m[2], m[0]))
            entities = [{"type": t, "start": s, "text": context[s:e]} for t, s, e in inside]
            yield {"id": f"{name}#{index}", "context": context, "question": QUESTION,
                   "answers": {"text": [e["text"] for e in entities], "answer_start": [e["start"] for e in entities]},
                   "entities": entities}


def select(rows, count, minimum=2, seed=SEED):
    """The first `count` sentences with at least `minimum` mentions in the order SHA-256(seed, id)."""
    eligible = [r for r in rows if len(r["entities"]) >= minimum and r["context"].strip()]
    eligible.sort(key=lambda r: (digest(f"{seed}\n{r['id']}"), r["id"]))
    return eligible[:count]


def entity_multiset(entities, fold_case=False):
    return Counter((e["type"], e["text"].lower() if fold_case else e["text"]) for e in entities)


def transfer_check(row, answers):
    """The invariant for one test: `answers` are the mapped answers of the test (text, start) in answer order and
    `row` the input row. Returns {status, ...}: "kept" when every entity is carried with its exact text, "case"
    when some text differs only by letter case, otherwise "lost" with the reason."""
    source = row["entities"]
    if len(answers) != len(source):
        return {"status": "lost", "reason": f"{len(answers)} mapped answers for {len(source)} entities"}
    mapped = [{"type": e["type"], "text": a["text"]} for e, a in zip(source, answers)]
    if entity_multiset(mapped) == entity_multiset(source):
        return {"status": "kept"}
    if entity_multiset(mapped, fold_case=True) == entity_multiset(source, fold_case=True):
        changed = [(e["text"], a["text"]) for e, a in zip(source, answers) if e["text"] != a["text"]]
        return {"status": "case", "changed": changed}
    return {"status": "lost", "reason": "entity texts changed"}


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]
