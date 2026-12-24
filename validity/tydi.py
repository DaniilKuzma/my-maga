"""The deciding corpus: the Russian part of TyDi QA GoldP (research/validity.md §11). Texts are read, no model is run.

An answer whose recorded start does not hold its text gets the only place of the text in the passage; a question with an answer
that has none is left out. Passages that repeat a passage of the corpora of the project leave with all their questions, the 150
questions of the probe too. The unit of independence is the article; articles that share a repeated passage are one unit.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import re
import unicodedata

import validity
from scripts.audit_sberquad import digest

SOURCE = {"dataset": "google-research-datasets/tydiqa", "configuration": "secondary_task", "license": "Apache-2.0",
          "revision": "da78f23f9119363459acbaf46bf89426ff26c259"}
PARTS = ("train", "validation")
PROBE = ("probe", 150)  # PLAN_VALIDITY.md §1.4: the first questions of train by SHA-256("probe" + id)
SHINGLE, SHARED = 8, .25  # §11.2
PROJECT = ("sberquad_main", "sberquad_locality", "sberquad_holdout", "sberquad_pilot", "sberquad_validation", "sberquad_val",
           "sberquad_train_free", "ctrl_train", "ctrl_sanity", "xquad_ru")


def parquet(part):
    return validity.ROOT / f".cache/tydiqa/secondary_task-{part}-{SOURCE['revision'][:12]}.parquet"


def source_rows():
    """The Russian questions of both parts in the order of the files, as the rows of the project with the part."""
    import pyarrow.parquet as pq
    for part in PARTS:
        for r in pq.read_table(parquet(part)).to_pylist():
            if str(r["id"]).startswith("russian"):
                yield part, {"id": r["id"], "title": r["title"], "context": r["context"], "question": r["question"],
                             "answers": {"text": list(r["answers"]["text"]), "answer_start": list(r["answers"]["answer_start"])}}


def places(text, answer):
    """Every start of the answer in the text, overlapping ones too."""
    out, i = [], text.find(answer)
    while i >= 0:
        out.append(i)
        i = text.find(answer, i + 1)
    return out


def restore(row):
    """(row with true starts | None, [shift of every answer | None]): 0 — the recorded start is right, None — no single place.
    Equal annotations are kept once."""
    context, seen, shifts = row["context"], [], []
    for text, start in zip(row["answers"]["text"], row["answers"]["answer_start"]):
        if text and context[start:start + len(text)] == text:
            place = start
        else:
            found = places(context, text) if text else []
            place = found[0] if len(found) == 1 else None
        shifts.append(None if place is None else place - start)
        if place is not None and (text, place) not in seen:
            seen.append((text, place))
    if None in shifts:
        return None, shifts
    return {**row, "answers": {"text": [t for t, _ in seen], "answer_start": [s for _, s in seen]}}, shifts


def probe_ids(rows):
    word, n = PROBE
    return set(sorted((r["id"] for part, r in rows if part == "train"), key=lambda i: digest(word + i))[:n])


def words(text):
    """Lower-case words without stress marks: the passages of TyDi QA keep them, those of SberQuAD may not."""
    text = "".join(c for c in unicodedata.normalize("NFD", text) if c != "\u0301")
    return re.findall(r"\w+", unicodedata.normalize("NFC", text).lower())


def shingles(text):
    w = words(text)
    return {" ".join(w[i:i + SHINGLE]) for i in range(max(1, len(w) - SHINGLE + 1))}


def shared(contexts, others):
    """{context: (share, other)} — the largest part of the shingles of the shorter text found in one other text, if not 0."""
    index, sizes = defaultdict(list), []
    for i, other in enumerate(others):
        s = shingles(other)
        sizes.append(len(s))
        for x in s:
            index[x].append(i)
    out = {}
    for c in contexts:
        s = shingles(c)
        hits = Counter(i for x in s for i in index.get(x, ()))
        if hits:
            share, i = max((n / min(len(s), sizes[i]), i) for i, n in hits.items())
            out[c] = share, others[i]
    return out


def units(rows):
    """{context: unit}: the article, joined with the articles whose passages repeat each other (the rule of `shared`)."""
    contexts = {r["context"]: r["title"] for r in rows}
    parent = {}

    def root(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    title = defaultdict(set)
    for r in rows:
        title[r["context"]].add(r["title"])
    for names in title.values():
        first, *rest = sorted(names)
        for name in rest:
            parent[root(name)] = root(first)
    index = defaultdict(list)
    size = {}
    for c in contexts:
        s = shingles(c)
        size[c] = len(s)
        for x in s:
            index[x].append(c)
    hits = Counter()
    for cs in index.values():
        for c in cs[1:]:
            hits[cs[0], c] += 1  # enough for a union: every copy meets the first holder of the shingle
    joined = 0
    for (a, b), n in hits.items():
        if n / min(size[a], size[b]) >= SHARED and root(contexts[a]) != root(contexts[b]):
            parent[root(contexts[b])] = root(contexts[a])
            joined += 1
    return {c: root(t) for c, t in contexts.items()}, joined


def dump(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf8")
