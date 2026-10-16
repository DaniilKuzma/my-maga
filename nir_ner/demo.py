"""The demonstration corpus of NER in the complex (PLAN_NER.md, Задача 13; decision of the user 16.10.2026).

demo_ner — a few windows of dev chosen deterministically among the windows where an ALLOW single-step test carries a
person from inside a sentence to its start and Natasha loses the name there (soft match; the records of Задача 4):
the first COUNT of them in the order SHA-256(SEED + "\\n" + window id). The windows are the rows of outputs/ner/data/
dev.jsonl as they are (texts of FactRuEval-2016, MIT). It is a demonstration of the complex on the real Natasha, not a
measurement: the windows are chosen because Natasha fails there.
"""
from __future__ import annotations

from scripts.audit_sberquad import digest

SEED = "nir4-demo-ner"
COUNT = 3
FILE = "nir4/data/demo_ner.jsonl"


def qualifying(records):
    """Windows with an ALLOW test whose PER mention moves inside -> initial and is violated (soft)."""
    return sorted({r["window"] for r in records if r["status"] == "ALLOW" and any(
        e["type"] == "PER" and e["transition"] == "internal->initial" and e["soft"] == "violation"
        for e in r["entities"])})


def select(records, count=COUNT, seed=SEED):
    return sorted(qualifying(records), key=lambda w: (digest(f"{seed}\n{w}"), w))[:count]
