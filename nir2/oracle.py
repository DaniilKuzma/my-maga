"""Answer comparison of NIR-2 (research/NIR2.md §6.2-6.3; definitions fixed by the user on 27.09.2026).

norm(s): lower case; every character of a Unicode P* category removed; whitespace collapsed; ё and е are NOT
identified (a decision recorded in §6.2); no articles are removed. EM and F1 are maxima over the gold answers,
F1 is the token F1 over whitespace tokens after norm. Empty prediction and non-empty gold -> 0; both empty -> 1.
divergence() gives the type of a violation or inconsistency (§6.5, Задача 6); the metrics are nir2/metrics.py.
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


def mapped_span(character_map, start, end):
    """[min, max + 1) of the images of source characters [start, end) under the certificate's character map;
    None when no character of the span is mapped."""
    targets = [run["target_start"] + i - run["source_start"] for run in character_map["runs"]
               for i in range(max(start, run["source_start"]), min(end, run["source_end"]))]
    return (min(targets), max(targets) + 1) if targets else None


def overlaps(a_start, a_end, b_start, b_end):
    return a_start < b_end and b_start < a_end


DIVERGENCES = ("both_correct", "improved", "empty", "boundary_shift", "inside_moved_group", "wrong_span")


def divergence(test, prediction, events):
    """§6.5 (revised 28.09.2026, before the protocol): the type of an inconsistent pair, None for a consistent one.
    1) both_correct — source and test correct, the predictions differ; 2) improved — source incorrect, test correct;
    then, the test being incorrect, by the character bounds of the test prediction: 3) empty; 4) boundary_shift —
    overlaps a transferred gold span, norm text differs; 5) inside_moved_group — no overlap with the gold, overlaps
    the target span of the moved group of the primary derivation; 6) wrong_span — the rest.
    Every violation is inconsistent and gets one of types 3-6."""
    if events["consistent"]:
        if events["violation"]:
            raise ValueError("a violation with equal predictions: the golds of source and test disagree")
        return None
    if events["test_correct"]:
        return "both_correct" if events["source_correct"] else "improved"
    if prediction["empty"] or prediction["start"] < 0:
        return "empty"
    start, end = prediction["start"], prediction["end"]
    if any(overlaps(start, end, a["start"], a["end"]) for a in test["mapped_answers"]):
        if all(norm(prediction["text"]) != norm(a["text"]) for a in test["mapped_answers"]):
            return "boundary_shift"
    group = test["primary"]["group"]
    span = mapped_span(test["certificate"]["character_map"], group["start"], group["end"])
    if span and overlaps(start, end, *span) and not any(overlaps(start, end, a["start"], a["end"])
                                                          for a in test["mapped_answers"]):
        return "inside_moved_group"
    return "wrong_span"


def pair_events(source_text, source_golds, test_text, test_golds):
    """§6.3 for one (test, model): scores on the source and the test, violation, consistency, degradation."""
    source_em, source_f1 = score(source_text, source_golds)
    test_em, test_f1 = score(test_text, test_golds)
    source_ok, test_ok = correct(source_em, source_f1), correct(test_em, test_f1)
    return {"source_em": source_em, "source_f1": source_f1, "source_correct": source_ok,
            "test_em": test_em, "test_f1": test_f1, "test_correct": test_ok,
            "violation": source_ok and not test_ok, "consistent": norm(source_text) == norm(test_text),
            "degradation": round(test_f1 - source_f1, 6)}
