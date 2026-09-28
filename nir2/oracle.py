"""Answer comparison of NIR-2 (research/NIR2.md §6.2-6.3; definitions fixed by the user on 27.09.2026).

norm(s): lower case; every character of a Unicode P* category removed; whitespace collapsed; ё and е are NOT
identified (a decision recorded in §6.2); no articles are removed. EM and F1 are maxima over the gold answers,
F1 is the token F1 over whitespace tokens after norm. Empty prediction and non-empty gold -> 0; both empty -> 1.
The divergence types (§6.5) and the metrics are added in Задача 6.
"""
from __future__ import annotations

from collections import Counter
import unicodedata

CORRECT_F1 = 0.8


def norm(text):
    kept = "".join(ch for ch in text.lower() if not unicodedata.category(ch).startswith("P"))
    return " ".join(kept.split())


def token_f1(prediction, gold):
    predicted, expected = norm(prediction).split(), norm(gold).split()
    if not predicted or not expected:
        return float(predicted == expected)
    common = sum((Counter(predicted) & Counter(expected)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(predicted), common / len(expected)
    return 2 * precision * recall / (precision + recall)


def score(prediction, golds):
    """(EM, F1) of one prediction against a non-empty list of gold texts, rounded to 6 digits."""
    if not golds:
        raise ValueError("no gold answer")
    em = max(float(norm(prediction) == norm(gold)) for gold in golds)
    return em, round(max(token_f1(prediction, gold) for gold in golds), 6)


def correct(em, f1):
    return em == 1.0 or f1 >= CORRECT_F1


def pair_events(source_text, source_golds, test_text, test_golds):
    """§6.3 for one (test, model): scores on the source and the test, violation, consistency, degradation."""
    source_em, source_f1 = score(source_text, source_golds)
    test_em, test_f1 = score(test_text, test_golds)
    source_ok, test_ok = correct(source_em, source_f1), correct(test_em, test_f1)
    return {"source_em": source_em, "source_f1": source_f1, "source_correct": source_ok,
            "test_em": test_em, "test_f1": test_f1, "test_correct": test_ok,
            "violation": source_ok and not test_ok, "consistent": norm(source_text) == norm(test_text),
            "degradation": round(test_f1 - source_f1, 6)}
