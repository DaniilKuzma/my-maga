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


# ---- pilot of a NER model (Задача 18) --------------------------------------------------------------------------
#
# Definitions, fixed before the run:
# - the model is the Natasha NewsNERTagger (slovnet_ner_news_v1, navec_news_v1 embeddings; types PER, LOC, ORG);
# - a prediction is a multiset of (type, key(text)), key = lower case with collapsed spaces, so a capital letter
#   that only follows the position of a moved entity is not a change;
# - a test diverges when the prediction on the test differs from the prediction on its source;
# - gold types map Person -> PER, Org -> ORG, Location -> LOC, LocOrg -> LOC; Project is left out;
# - a gold entity is found when a prediction has its type and exact character span; a violation is a gold entity
#   found on the source and not found on the test (the analogue of §6.3 for entities).

GOLD_TYPES = {"Person": "PER", "Org": "ORG", "Location": "LOC", "LocOrg": "LOC"}


class NatashaNER:
    """The Natasha news NER tagger on raw texts (CPU)."""

    def __init__(self):
        from natasha import Doc, NewsEmbedding, NewsNERTagger, Segmenter
        self.doc, self.segmenter = Doc, Segmenter()
        self.tagger = NewsNERTagger(NewsEmbedding())

    def __call__(self, text):
        doc = self.doc(text)
        doc.segment(self.segmenter)
        doc.tag_ner(self.tagger)
        return [{"type": s.type, "start": s.start, "stop": s.stop, "text": text[s.start:s.stop]} for s in doc.spans]


def key(text):
    return " ".join(text.lower().split())


def prediction_set(predicted):
    return Counter((p["type"], key(p["text"])) for p in predicted)


def gold_spans(entities):
    """Gold entities of a sentence or a test as (type, start, stop) with the mapped types; Project is dropped."""
    return [(GOLD_TYPES[e["type"]], e["start"], e["start"] + len(e["text"])) for e in entities
            if e["type"] in GOLD_TYPES]


def found(gold, predicted):
    spans = {(p["type"], p["start"], p["stop"]) for p in predicted}
    return [g in spans for g in gold]


def divergence(source_predicted, test_predicted):
    """None when the predictions agree, otherwise the kind: lost / gained / type_change / boundary_change / mixed."""
    before, after = prediction_set(source_predicted), prediction_set(test_predicted)
    if before == after:
        return None
    lost, gained = before - after, after - before
    lost_texts, gained_texts = {t for _, t in lost}, {t for _, t in gained}
    if lost and gained and lost_texts == gained_texts:
        return "type_change"
    if lost and gained and all(any(a in b or b in a for b in gained_texts) for a in lost_texts):
        return "boundary_change"
    if lost and not gained:
        return "lost"
    if gained and not lost:
        return "gained"
    return "mixed"
