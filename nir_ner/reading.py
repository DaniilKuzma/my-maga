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


# ---- descriptive parts of the protocol (research/ner_protocol.md §3.2–3.5; Задача 7) ------------------------------

LAYERS_H3 = ("ALLOW", "DEFER", MAIN_LAYER, "B")
DELTA_MIN_VIOLATIONS = 5  # the low-data rule of the former form (protocol §3.3)


class Bootstrap:
    """Cluster bootstrap over the documents of a part: one resampling matrix (nir2/metrics.py::Corpus; 10 000
    resamples, seed 20260924) shared by every compared value."""

    def __init__(self, documents, seed=d.SEED, count=d.RESAMPLES):
        from nir2 import metrics
        self.corpus = metrics.Corpus(documents, seed, count)

    def draws(self, rows, field, denominator="units"):
        """Resampled ratios sum(field) / sum(denominator) of rows {document, field, denominator}."""
        import numpy as np
        index = np.array([self.corpus.position[r["document"]] for r in rows], dtype=np.int64)
        size = len(self.corpus.contexts)
        num = np.bincount(index, weights=[float(r[field]) for r in rows], minlength=size) if rows else np.zeros(size)
        den = np.bincount(index, weights=[float(r[denominator]) for r in rows], minlength=size) if rows else \
            np.zeros(size)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.corpus.weights @ num) / (self.corpus.weights @ den)

    @staticmethod
    def interval(values):
        from nir2 import metrics
        return metrics.interval(values)

    def rate(self, rows, field):
        """{count, of, value, ci95[, low_data]} of the share of rows with field (one row per unit)."""
        count, of = sum(r[field] for r in rows), len(rows)
        entry = {"count": count, "of": of, "value": round(count / of, 4) if of else None,
                 "ci95": self.interval(self.draws(rows, field)) if of else None}
        if of < d.LOW_DATA:
            entry["low_data"] = True
        return entry


def mention_rows(records, layer, mode=d.SOFT, kind=None, transition=None):
    """One row per mention found on the window: {document, violation, units} (filters by type and transition)."""
    rows = []
    for record in records:
        if not in_layer(record, layer):
            continue
        for entity in record["entities"]:
            if (kind and entity["type"] != kind) or (transition and entity["transition"] != transition):
                continue
            if entity[mode] in (d.VIOLATION, d.FOUND_BOTH):
                rows.append({"document": record["document"], "violation": entity[mode] == d.VIOLATION, "units": 1})
    return rows


def former_form(records, boot, layer=MAIN_LAYER, mode=d.SOFT):
    """Δ = violation share (PER, internal->initial) - violation share (PER, internal), one resampling for both;
    low data — fewer than LOW_DATA mentions in the first group or fewer than 5 violations in both together."""
    moved = mention_rows(records, layer, mode, "PER", "internal->initial")
    kept = mention_rows(records, layer, mode, "PER", "internal")
    a, b = boot.rate(moved, "violation"), boot.rate(kept, "violation")
    entry = {"layer": layer, "match": mode, "internal->initial": a, "internal": b, "delta": None}
    if moved and kept:
        entry["delta"] = {"value": round(a["count"] / a["of"] - b["count"] / b["of"], 4),
                          "ci95": boot.interval(boot.draws(moved, "violation") - boot.draws(kept, "violation"))}
    entry["low_data"] = len(moved) < d.LOW_DATA or (a["count"] + b["count"]) < DELTA_MIN_VIOLATIONS
    return entry


def reverse_share(records, layer=MAIN_LAYER, mode=d.SOFT, kind="PER"):
    """initial->internal: the share of the mentions found only on the test (reverse transitions)."""
    total = reverse = 0
    for record in records:
        if not in_layer(record, layer):
            continue
        for entity in record["entities"]:
            if entity["type"] == kind and entity["transition"] == "initial->internal":
                total += 1
                reverse += entity[mode] == d.REVERSE
    return {"reverse": reverse, "of": total, "share": round(reverse / total, 4) if total else None}


def h3(records, boot, mode=d.SOFT):
    """Н3 (descriptive): the share of violated tests (among the tests with a mention found on the window) and of
    violated mentions (among the found ones) by layer, family and type, with intervals."""
    result = {}
    for layer in LAYERS_H3:
        members = [r for r in records if in_layer(r, layer)]
        tests = [{"document": r["document"], "violated": r[mode]["violated"], "units": 1, "family": r["family"]}
                 for r in members if r[mode]["found_source"] > 0]
        families = sorted({t["family"] for t in tests})
        result[layer] = {
            "tests": boot.rate(tests, "violated"),
            "tests_by_family": {f: boot.rate([t for t in tests if t["family"] == f], "violated") for f in families},
            "mentions": boot.rate(mention_rows(members, layer, mode), "violation"),
            "mentions_by_type": {k: boot.rate(mention_rows(members, layer, mode, k), "violation") for k in d.TYPES}}
    return result
