"""Data of the NER experiment (PLAN_NER.md, Задача 2; research/NER.md §2).

FactRuEval-2016 (MIT) at the commit of the pilot is read as in the pilot (nir2/ner.py): texts with CRLF read as one
character, sentences from *.tokens, a mention is an object of *.objects from the first character of its first span to
the last character of its last span. Every token of *.tokens is checked against the text at its offset.

A window is up to WINDOW consecutive sentences of one paragraph of one document (clarification of 15.10.2026: a
paragraph break "\\n\\n" between two sentences ends a window, so the text of a window is a piece of the document
without line breaks, as the contexts of the pilot). Windows do not overlap, a document is cut in the order of its
sentences; an excluded sentence (a sentence of the pilot in the evaluation part) is not taken and ends the window
before it. A window is kept when it holds at least one gold mention of the types PER, ORG, LOC.

The parser of the generator must split a window into the sentences of FactRuEval, otherwise moves and positions refer
to different sentences (clarifications of 15.10.2026). A sentence of FactRuEval that is not a sentence of the parse of
its window is excluded like a sentence of the pilot — it is not taken and ends the window — and the windows are cut
and checked again until no sentence disagrees (agreeing_windows). The excluded sentences are mostly direct speech
split from the words of the author and items of lists.

A window is a generator input row as in the pilot — the text of the window is the context, the question is the
placeholder, every mention (all types of FactRuEval, as in the pilot) is an answer, the types are kept aside — with
the document, the indices of its sentences in the document and their bounds in characters of the window.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from nir2 import ner
from nir_ner import definitions
from scripts.audit_sberquad import canonical, digest

PARTS = {"dev": "devset", "eval": "testset"}
LAYERS = (".txt", ".tokens", ".spans", ".objects")
PARAGRAPH = "\n"


def tokens(path):
    """[(start, length, word)] of a *.tokens file (empty lines separate the sentences)."""
    result = []
    for line in ner.lines(path):
        if line.strip():
            _, start, length, word = line.split(" ", 3)
            result.append((int(start), int(length), word))
    return result


def documents(root, part):
    """Documents of one part of the corpus: {name, text, sentences, mentions, files_sha256, tokens, token_mismatches}
    for every text with all its layers; the names of the texts without a layer are returned aside."""
    folder = Path(root) / part
    complete, incomplete = [], []
    for txt in sorted(folder.glob("*.txt")):
        paths = [txt.with_suffix(s) for s in LAYERS]
        name = f"{part}/{txt.stem}"
        if not all(p.exists() for p in paths):
            incomplete.append(name)
            continue
        text = ner.read_text(txt)
        words = tokens(paths[1])
        complete.append({"name": name, "text": text, "sentences": ner.sentences(paths[1]),
                         "mentions": sorted(set(ner.mentions(paths[3], ner.spans(paths[2]))), key=lambda m: (m[1], m[2], m[0])),
                         "files_sha256": digest(canonical([digest(p.read_bytes()) for p in paths])),
                         "tokens": len(words), "token_mismatches": sum(text[s:s + n] != w for s, n, w in words)})
    return complete, incomplete


def sentence_id(name, index):
    """The id of a sentence as in the pilot (nir2/ner.py::sentence_rows): document name and index of the sentence."""
    return f"{name}#{index}"


def cut(document, excluded=frozenset(), size=definitions.WINDOW):
    """Groups of sentence indices of a document: consecutive sentences of one paragraph, at most `size`; an excluded
    sentence and a paragraph break end a group."""
    text, bounds = document["text"], document["sentences"]
    groups, current = [], []
    for index, (start, _) in enumerate(bounds):
        if sentence_id(document["name"], index) in excluded:
            if current:
                groups.append(current)
            current = []
            continue
        if current and (len(current) == size or PARAGRAPH in text[bounds[current[-1]][1]:start]):
            groups.append(current)
            current = []
        current.append(index)
    if current:
        groups.append(current)
    return groups


def window_row(document, group):
    """The input row of a window: its text, sentence bounds and mentions in characters of the window."""
    text, bounds = document["text"], document["sentences"]
    begin, end = bounds[group[0]][0], bounds[group[-1]][1]
    context = text[begin:end]
    if PARAGRAPH in context:
        raise ValueError(f"{document['name']}: a window across a line break")
    inside = [(t, s - begin, e - begin) for t, s, e in document["mentions"] if begin <= s < e <= end]
    entities = [{"type": t, "start": s, "text": context[s:e]} for t, s, e in inside]
    return {"id": f"{document['name']}#{group[0]}-{group[-1]}", "document": document["name"],
            "sentence_ids": list(group), "sentences": [[bounds[i][0] - begin, bounds[i][1] - begin] for i in group],
            "context": context, "question": ner.QUESTION,
            "answers": {"text": [e["text"] for e in entities], "answer_start": [e["start"] for e in entities]},
            "entities": entities}


def windows(docs, excluded=frozenset()):
    """(rows, counts) of the windows of the documents."""
    rows, counts = [], Counter()
    for document in docs:
        bounds = document["sentences"]
        counts["sentences"] += len(bounds)
        counts["paragraph_breaks"] += sum(PARAGRAPH in document["text"][bounds[i - 1][1]:bounds[i][0]]
                                          for i in range(1, len(bounds)))
        counts["sentences_excluded"] += sum(sentence_id(document["name"], i) in excluded for i in range(len(bounds)))
        counts["mentions_across_sentences"] += sum(not any(s <= a and b <= e for s, e in bounds)
                                                   for _, a, b in document["mentions"])
        for group in cut(document, excluded):
            row = window_row(document, group)
            if definitions.gold(row["entities"]):
                rows.append(row)
            else:
                counts["windows_without_gold"] += 1
    return rows, counts


def position_counts(rows):
    """Gold mentions by type and position (research/NER.md §4.4); sentences with a person at the start."""
    by_type, initial, with_person = Counter(), Counter(), 0
    for row in rows:
        mentions = definitions.gold(row["entities"])
        starts = set()
        for kind, start, end in mentions:
            by_type[kind] += 1
            if definitions.position(row["context"], row["sentences"], start, end) == definitions.INITIAL:
                initial[kind] += 1
                if kind == "PER":
                    starts.add(tuple(definitions.sentence_of(row["sentences"], start, end)))
        with_person += len(starts)
    return {"gold_by_type": dict(sorted(by_type.items())), "initial_by_type": dict(sorted(initial.items())),
            "sentences_with_person_at_start": with_person}


def counts_of(rows, docs, incomplete, counts):
    sizes = Counter(len(r["sentence_ids"]) for r in rows)
    return {"documents": len(docs), "documents_incomplete": incomplete,
            "documents_with_windows": len({r["document"] for r in rows}),
            "tokens": sum(d["tokens"] for d in docs), "token_mismatches": sum(d["token_mismatches"] for d in docs),
            "sentences": counts["sentences"], "sentences_excluded": counts["sentences_excluded"],
            "sentences_in_windows": sum(sizes[k] * k for k in sizes), "paragraph_breaks": counts["paragraph_breaks"],
            "mentions_across_sentences": counts["mentions_across_sentences"],
            "windows": len(rows), "windows_by_sentences": {str(k): sizes[k] for k in range(1, definitions.WINDOW + 1)},
            "windows_without_gold_dropped": counts["windows_without_gold"],
            "mentions_by_corpus_type": dict(sorted(Counter(e["type"] for r in rows for e in r["entities"]).items())),
            **position_counts(rows)}


def key(text):
    return ner.key(text)


def overlap(a_docs, b_docs, a_rows, b_rows):
    """Overlap of two parts: document names (without the part), normalized texts of the windows, of the sentences and
    of the documents."""
    def stems(docs):
        return {d["name"].split("/", 1)[1] for d in docs}

    def sentence_texts(docs):
        return {key(d["text"][s:e]) for d in docs for s, e in d["sentences"]}
    return {"documents_by_name": len(stems(a_docs) & stems(b_docs)),
            "documents_by_text": len({key(d["text"]) for d in a_docs} & {key(d["text"]) for d in b_docs}),
            "windows_by_text": len({key(r["context"]) for r in a_rows} & {key(r["context"]) for r in b_rows}),
            "sentences_by_text": len(sentence_texts(a_docs) & sentence_texts(b_docs))}


def parser_split(parsed):
    """[(start, stop)] of the sentences of the parse of the generator."""
    return [(s["start"], s["stop"]) for s in parsed["sentences"]]


def split_agrees(row, parsed):
    """Whether the sentence split of the parser of the generator equals the split of FactRuEval in a window."""
    return parser_split(parsed) == [tuple(b) for b in row["sentences"]]


# counts recorded for the variants of the exclusion of another parser split (clarifications of 15.10.2026)
EXCLUSION_FIELDS = ("windows", "windows_by_sentences", "sentences_in_windows", "gold_by_type", "initial_by_type",
                    "sentences_with_person_at_start", "mentions_by_corpus_type")
PASSES = 5


def disagreeing(row, parsed):
    """Ids of the sentences of a window that are not sentences of the parse of the window."""
    split = set(parser_split(parsed))
    return [sentence_id(row["document"], i) for i, b in zip(row["sentence_ids"], row["sentences"]) if tuple(b) not in split]


def agreeing_windows(docs, excluded, parse, passes=PASSES):
    """(rows, counts, split_excluded, history): the windows cut again without the disagreeing sentences until every
    window agrees with its parse; history — [(windows, disagreeing sentences)] of every pass."""
    split, history = set(), []
    for _ in range(passes):
        rows, counts = windows(docs, frozenset(excluded) | split)
        bad = [s for r in rows for s in disagreeing(r, parse.parse(r["context"]))]
        history.append([len(rows), len(bad)])
        if not bad:
            return rows, counts, sorted(split), history
        split.update(bad)
    raise ValueError(f"the splits still disagree after {passes} passes: {history}")


def without(rows, ids):
    """The rows without the windows of `ids` (the variant that excludes whole windows, recorded for comparison)."""
    ids = set(ids)
    return [r for r in rows if r["id"] not in ids]


def pilot_ids(path):
    return [json.loads(line)["id"] for line in Path(path).read_text(encoding="utf8").splitlines() if line.strip()]


def jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
