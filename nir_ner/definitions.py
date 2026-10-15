"""Definitions of the NER experiment (PLAN_NER.md, Задача 1; research/NER.md §4), fixed before any run of a model.

- The unit of data is a window: up to WINDOW consecutive sentences of one document of FactRuEval-2016. The model reads
  the text of the whole window (clarification of 15.10.2026, research/NER.md §4); its predictions and the gold mentions
  are triples (type, start, end) in characters of the window, the end excluded. The position of a mention is taken
  inside its own sentence.
- Gold mentions: objects of FactRuEval from the first character of their first span to the last character of their
  last span (as in the pilot, nir2/ner.py); types Person -> PER, Org -> ORG, Location and LocOrg -> LOC; Project and
  other types are left out.
- A prediction keeps the types of the model mapped by the type map of its record; other types are left out.
- Match: soft (the main one) — the same type and at least one common character; strict — the same type and the same
  bounds (as in the pilot), a check of sensitivity.
- A gold mention is found when some prediction matches it; one prediction may match several mentions.
- Events of a gold mention on a pair (source, test): violation — found on the source and not on the test; reverse —
  not found on the source and found on the test; a test is violated when at least one of its mentions is.
- Position: a mention is initial when it holds the first alphanumeric character of its sentence (leading quotes,
  dashes and spaces of the sentence do not count), otherwise internal. The transition of a pair is one of
  TRANSITIONS.
- Intervals: cluster bootstrap over the documents, RESAMPLES resamples, seed SEED, one resampling matrix for the
  compared values; a group below LOW_DATA is "low data" (nir2/metrics.py).
"""
from __future__ import annotations

from nir2.ner import GOLD_TYPES

WINDOW = 4
TYPES = ("PER", "ORG", "LOC")
SOFT, STRICT = "soft", "strict"
MATCHES = (SOFT, STRICT)
INITIAL, INTERNAL = "initial", "internal"
POSITIONS = (INITIAL, INTERNAL)
# the transition of a pair (source position, test position)
TRANSITIONS = {(INTERNAL, INITIAL): "internal->initial", (INITIAL, INTERNAL): "initial->internal",
               (INTERNAL, INTERNAL): "internal", (INITIAL, INITIAL): "initial"}
VIOLATION, REVERSE, FOUND_BOTH, MISSED_BOTH = "violation", "reverse", "found_both", "missed_both"
EVENTS = (VIOLATION, REVERSE, FOUND_BOTH, MISSED_BOTH)
# intervals (as nir2/metrics.py: SEED, RESAMPLES, LOW_DATA; tests/test_ner_definitions.py checks the equality)
SEED = 20260924
RESAMPLES = 10000
LOW_DATA = 20


def gold(entities):
    """Gold triples (type, start, end) of mentions {type, start, text} with the types of FactRuEval; Project and other
    types are left out."""
    return [(GOLD_TYPES[e["type"]], e["start"], e["start"] + len(e["text"])) for e in entities if e["type"] in GOLD_TYPES]


def predictions(spans, type_map, length):
    """Prediction triples of a model: spans {type, start, end} in characters of a text of `length` characters, the
    types mapped by `type_map` (type of the model -> PER / ORG / LOC); spans of other types are left out. Sorted,
    without repeats; a span outside the text or empty is an error of the adapter."""
    result = set()
    for span in spans:
        start, end = span["start"], span["end"]
        if not 0 <= start < end <= length:
            raise ValueError(f"span {start}:{end} outside a text of {length} characters")
        kind = type_map.get(span["type"])
        if kind is not None:
            if kind not in TYPES:
                raise ValueError(f"type map gives {kind!r}, not one of {TYPES}")
            result.add((kind, start, end))
    return sorted(result)


def matches(mention, prediction, mode=SOFT):
    """Whether a prediction matches a gold mention: both (type, start, end)."""
    if mode not in MATCHES:
        raise ValueError(f"unknown match {mode!r}")
    if mention[0] != prediction[0]:
        return False
    if mode == STRICT:
        return mention[1:] == prediction[1:]
    return max(mention[1], prediction[1]) < min(mention[2], prediction[2])


def found(mentions, predicted, mode=SOFT):
    """[bool] for the gold mentions: found by some prediction."""
    return [any(matches(m, p, mode) for p in predicted) for m in mentions]


def event(on_source, on_test):
    """The event of a gold mention on a pair (source, test) from found on the source and found on the test."""
    if on_source:
        return FOUND_BOTH if on_test else VIOLATION
    return REVERSE if on_test else MISSED_BOTH


def violated(events):
    """A test is violated when at least one of its mentions is."""
    return any(e == VIOLATION for e in events)


def first_alnum(text, start, end):
    """Index of the first alphanumeric character of text[start:end], None if there is none."""
    for index in range(start, end):
        if text[index].isalnum():
            return index
    return None


def sentence_of(sentences, start, end):
    """The (start, end) of the sentence that holds the span; a span across sentence bounds is an error."""
    for bounds in sentences:
        if bounds[0] <= start and end <= bounds[1]:
            return bounds
    raise ValueError(f"span {start}:{end} is not inside one sentence")


def position(text, sentences, start, end):
    """INITIAL when the span holds the first alphanumeric character of its sentence, otherwise INTERNAL. `sentences` —
    (start, end) of the sentences of the text (of the window) in its characters."""
    s, e = sentence_of(sentences, start, end)
    first = first_alnum(text, s, e)
    return INITIAL if first is not None and start <= first < end else INTERNAL


def transition(source_position, test_position):
    return TRANSITIONS[(source_position, test_position)]
