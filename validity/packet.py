"""The blind packet of Задача 4 (research/validity.md §3, §12): which pairs are labelled, the units the annotator sees, the repeats
and the key. The units are those of the relabelling (scripts/relabel.py), the rubric is R2 (research/method.md §24.3)."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import random

import validity

LABELS = {"ALLOW": 225, "DEFER": 225, "REJECT": 1050}  # §12.1: pairs of every layer in each of the two samples
SAMPLES = ("violations", "random")
MODEL = "claude-opus-5-6"  # §12.3: the one annotator of the reference labels
BATCH = 60
REPEATS = .04
FIELDS = {"q": ("source",), "s": ("grammar", "meaning", "answer"), "n": ("grammar", "meaning")}  # the order in which the labels are written; n — NER (§14.2)


def digest(*parts):
    return hashlib.sha256("".join(parts).encode("utf-8")).hexdigest()


def select(rows):
    """{sample: [(model, test)]}: the first pairs of every layer by the hash of §3; rows — predictions."""
    cells = defaultdict(list)
    for r in rows:
        if r["source_correct"]:
            cells[SAMPLES[not r["violation"]], r["status"]].append((r["model"], r["test_id"]))
    order = lambda sample: lambda pair: digest("\n".join((validity.SEEDS[sample], *pair)))
    return {s: [p for g in validity.LAYERS for p in sorted(cells[s, g], key=order(s))[:LABELS[g]]] for s in SAMPLES}


def units_of(test):
    """(source unit, step unit) of a row of the suite; the first answer is shown."""
    from scripts import relabel
    a = test["mapped_answers"][0]
    source, steps = relabel.qa_full_context(test["source"]["context"], test["new_context"], test["question"], a["source_start"],
                                            a["source_text"], a["start"], a["text"])
    if len(steps) != 1:
        raise ValueError(f"{test['test_id']}: {len(steps)} steps")
    return source, steps[0]


def batches(units, seed=validity.SEEDS["packet"]):
    """({name: rows}, {id of a repeat: id of its unit}): the units of a kind by the hash of the packet; a repeat looks like any
    other unit and stands half of the packet away from its unit."""
    out, repeats = {}, {}
    for kind in FIELDS:
        rows = sorted((u for u in units if u["id"][0] == kind), key=lambda u: digest(seed, u["id"]))
        place = {u["id"]: n for n, u in enumerate(rows)}
        again = [u for u in rows if int(digest(seed, "-repeat", u["id"]), 16) < REPEATS * 2 ** 256]
        total = len(rows)
        keyed = [((n, 0), u) for n, u in enumerate(rows)]
        for u in again:
            name = kind + digest(seed, "-repeat-id", u["id"])[:16]
            repeats[name] = u["id"]
            keyed.append((((place[u["id"]] + total // 2) % total, 1), dict(u, id=name)))
        rows = [u for _, u in sorted(keyed, key=lambda x: x[0])]
        for n in range(0, len(rows), BATCH):
            out[f"{kind}{n // BATCH + 1:03d}"] = rows[n:n + BATCH]
    return out, repeats


def build(rows, suite):
    """(units, batches, key) of the packet; suite — {test_id: row}."""
    samples, layer = select(rows), {}
    for r in rows:
        layer[r["test_id"]] = r["status"]
    units, tests = {}, {}
    for t in sorted({t for pairs in samples.values() for _, t in pairs}):
        source, step = units_of(suite[t])
        units[source["id"]], units[step["id"]] = source, step
        tests[t] = {"source": source["id"], "step": step["id"], "layer": layer[t], "question": suite[t]["input_index"]}
    units = [units[i] for i in sorted(units)]
    packet, repeats = batches(units)
    return units, packet, {"samples": {s: [list(p) for p in pairs] for s, pairs in samples.items()}, "tests": tests, "repeats": repeats}


def show(rows):
    """The text of a batch for the annotator, numbered from 1."""
    out = []
    for n, u in enumerate(rows, 1):
        lines = [f"{n}. В: {u['question']}" if "question" in u else f"{n}. У: {'; '.join(u['mentions'])}" if u.get("mentions") else f"{n}."]
        lines += [f"О: {u['answer']}", f"Т: {u['sentence']}"] if u["type"] == "source" else [f"Б: {u['before']}", f"С: {u['after']}"]
        out.append("\n".join(lines))
    return "\n".join(out)


def parse(kind, rows, text):
    """Rows of labels from the lines «number values… [note]»; every unit exactly once, the values of the rubric only."""
    from scripts.relabel import FIELD_VALUES
    fields, got = FIELDS[kind], {}
    for line in filter(None, map(str.strip, text.splitlines())):
        number, *rest = line.split(maxsplit=len(fields) + 1)
        n, values, note = int(number), rest[:len(fields)], "".join(rest[len(fields):])
        if not 1 <= n <= len(rows) or n in got:
            raise ValueError(f"unit {n}: unknown or twice")
        if len(values) != len(fields) or any(v not in FIELD_VALUES[f] for f, v in zip(fields, values)):
            raise ValueError(f"unit {n}: {rest}")
        got[n] = {"id": rows[n - 1]["id"], **dict(zip(fields, values)), "note": note}
    return got


def negative(row):
    from scripts.relabel import NEGATIVE
    return any(v in NEGATIVE for k, v in row.items() if k not in ("id", "note"))


def positive(row):
    from scripts.relabel import POSITIVE
    return all(v in POSITIVE for k, v in row.items() if k not in ("id", "note"))


def to_reread(labelled):
    """[(batch, number)] of the check after five batches (§12.5): all negative labels and 10 random positive ones."""
    places = [(b, n, row) for b, rows in labelled.items() for n, row in enumerate(rows, 1)]
    good = [(b, n) for b, n, row in places if positive(row)]
    some = random.Random(digest(validity.SEEDS["packet"], "-reread", *labelled)).sample(good, min(10, len(good)))
    return [(b, n) for b, n, row in places if negative(row)], sorted(some)
