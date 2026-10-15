"""Reading rules of the NER experiment (PLAN_NER.md, задачи 5 и 7; research/ner_protocol.md).

Н1, the main paired form (decision of the user 15.10.2026, research/ner_protocol.md §3.1). A pair is a mention of
type PER in a test whose position class changes between the window and the test (internal->initial or
initial->internal), with its events under the soft match (research/NER.md §4.3):
- «for» Н1 — found inside and missed at the start: a violation at internal->initial, a reverse transition at
  initial->internal;
- «against» — found at the start and missed inside: a reverse transition at internal->initial, a violation at
  initial->internal;
- other events (found on both, missed on both) are concordant and do not enter the test.
Per model: the exact two-sided sign test over the discordant pairs (binomial, p = 1/2); «shown» when p < ALPHA and
«for» exceeds «against»; «low data» when the discordant pairs are fewer than LOW_PAIRS; otherwise «not shown».
Verdict over the admitted models by the majority (at least 3 of 4 or 2 of 3): «confirmed» when that many are shown;
«insufficient data» when the shown and the low-data models together reach the majority; otherwise «not confirmed».

Layers: "ALLOW+DEFER" (the main one: tests not rejected by the generator), "ALLOW", "B" (sensitivity checks).
"""
from __future__ import annotations

from math import comb

from nir_ner import definitions as d

FOR, AGAINST = "for", "against"
ALPHA = 0.05
LOW_PAIRS = 6
MAIN_LAYER = "ALLOW+DEFER"
LAYERS = (MAIN_LAYER, "ALLOW", "B")
SHOWN, NOT_SHOWN, LOW_DATA = "shown", "not_shown", "low_data"
CONFIRMED, NOT_CONFIRMED, INSUFFICIENT = "confirmed", "not_confirmed", "insufficient_data"


def in_layer(record, layer):
    if layer == MAIN_LAYER:
        return record["status"] in ("ALLOW", "DEFER")
    if layer in ("ALLOW", "DEFER", "B"):
        return layer in record["layers"]
    raise ValueError(f"unknown layer {layer!r}")


def side(entity, mode=d.SOFT):
    """FOR / AGAINST / None of a mention of a record (its transition and its event under `mode`)."""
    transition, event = entity["transition"], entity[mode]
    if transition == "internal->initial":
        return {d.VIOLATION: FOR, d.REVERSE: AGAINST}.get(event)
    if transition == "initial->internal":
        return {d.REVERSE: FOR, d.VIOLATION: AGAINST}.get(event)
    return None


def sign_test(wins, losses):
    """Exact two-sided sign test: p of a split at least as uneven as (wins, losses) under p = 1/2; 1.0 without pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(records, layer=MAIN_LAYER, mode=d.SOFT, kind="PER"):
    """Н1 in the paired form for the records of one model: counts by direction, the sign test and the reading."""
    counts = {FOR: 0, AGAINST: 0}
    by_direction = {t: {FOR: 0, AGAINST: 0, "concordant": 0} for t in ("internal->initial", "initial->internal")}
    distinct = {FOR: set(), AGAINST: set()}
    for record in records:
        if not in_layer(record, layer):
            continue
        for index, entity in enumerate(record["entities"]):
            if entity["type"] != kind or entity["transition"] not in by_direction:
                continue
            found = side(entity, mode)
            by_direction[entity["transition"]][found or "concordant"] += 1
            if found:
                counts[found] += 1
                distinct[found].add((record["window"], index, entity["transition"]))
    discordant = counts[FOR] + counts[AGAINST]
    p = sign_test(counts[FOR], counts[AGAINST])
    if discordant < LOW_PAIRS:
        reading = LOW_DATA
    elif p < ALPHA and counts[FOR] > counts[AGAINST]:
        reading = SHOWN
    else:
        reading = NOT_SHOWN
    return {"layer": layer, "match": mode, "type": kind, FOR: counts[FOR], AGAINST: counts[AGAINST],
            "discordant": discordant, "p": round(p, 6), "reading": reading, "by_direction": by_direction,
            "distinct_mentions": {FOR: len(distinct[FOR]), AGAINST: len(distinct[AGAINST])}}


def majority(count):
    """At least 3 of 4, 2 of 3 (and in general more than half) of the admitted models."""
    return count // 2 + 1


def verdict(readings):
    """The verdict over the readings {model: reading} of the admitted models."""
    need = majority(len(readings))
    shown = sum(r == SHOWN for r in readings.values())
    low = sum(r == LOW_DATA for r in readings.values())
    if shown >= need:
        return CONFIRMED
    if shown + low >= need:
        return INSUFFICIENT
    return NOT_CONFIRMED
