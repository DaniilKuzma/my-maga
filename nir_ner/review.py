"""Review of the NER experiment (PLAN_NER.md, Задача 8; research/ner_protocol.md §3.4, §4).

packet — the strata of research/ner_protocol.md §4 over the tests of a part, a test in the first stratum it fits:
  R1 — a test of ALLOW ∪ DEFER with at least one pair «for» Н1 (PER, soft) of some model;
  R2 — a test of status REJECT with such a pair;
  R3 / R4 / R5 — a violated test (some model, soft) of status ALLOW / DEFER / REJECT not taken by R1 or R2.
  Inside a stratum the order is SHA-256(SEED + "\\n" + test id), at most CAPS[stratum] tests; a shortfall is not
  redistributed; the inclusion probability of a stratum is taken / all. The items of the packet are shown mixed across
  the strata in the order SHA-256(test id) (decision of the user 15.10.2026), so the position tells nothing. An item
  shows the text of the window, the text of the test, the sentence that changed before and after, and the gold
  mentions; the model, the layer, the status, the family, the event, the side of a pair and the predictions are in the
  key only, which is read after every label.
ingest — the labels of the assistant (reviews.json, independent: false): «sound», «defective» (a false alarm),
  «ambiguous». Н2: the share of false alarms among the violated tests of a layer, weighted by 1 / inclusion probability
  of the stratum of each reviewed test, bounds [defective; defective + ambiguous], by tests (main) and by pairs (test,
  model); B − ALLOW (Н2), DEFER − ALLOW and ALLOW ∪ DEFER − ALLOW (descriptive) on one resampling of documents; false
  alarms per 100 tests of a layer; and the labels of the tests with pairs «for» (R1, R2) as the refinement of Н1.
"""
from __future__ import annotations

from collections import Counter

from nir_ner import definitions as d, reading
from scripts.audit_sberquad import canonical, digest

SEED = "ner-review-2026-10-15"
CAPS = {"R1": 40, "R2": 40, "R3": 25, "R4": 25, "R5": 20}
LABELS = ("sound", "defective", "ambiguous")
LAYERS = ("ALLOW", "DEFER", reading.MAIN_LAYER, "B")


class ReviewError(Exception):
    pass


def test_flags(records_by_model):
    """{test id: {status, layers, document, models violated, models with a pair «for» / «against»}}."""
    flags = {}
    for model, records in sorted(records_by_model.items()):
        for r in records:
            entry = flags.setdefault(r["test_id"], {"test_id": r["test_id"], "status": r["status"], "layers": r["layers"],
                                                    "document": r["document"], "window": r["window"],
                                                    "family": r["family"], "violated": [], "for": [], "against": []})
            if r["soft"]["violated"]:
                entry["violated"].append(model)
            sides = {reading.side(e) for e in r["entities"] if e["type"] == "PER"}
            if reading.FOR in sides:
                entry["for"].append(model)
            if reading.AGAINST in sides:
                entry["against"].append(model)
    return flags


def stratum(entry):
    main = entry["status"] in ("ALLOW", "DEFER")
    if entry["for"] and main:
        return "R1"
    if entry["for"] and entry["status"] == "REJECT":
        return "R2"
    if entry["violated"]:
        return {"ALLOW": "R3", "DEFER": "R4", "REJECT": "R5"}[entry["status"]]
    return None


def order(test_id, seed=SEED):
    return digest(f"{seed}\n{test_id}")


def select(flags, caps=CAPS):
    """({stratum: {size, taken, inclusion_probability}}, [test ids taken])."""
    members = {s: [] for s in caps}
    for test_id, entry in flags.items():
        s = stratum(entry)
        if s:
            members[s].append(test_id)
    strata, taken = {}, []
    for s, ids in members.items():
        chosen = sorted(ids, key=lambda t: (order(t), t))[:caps[s]]
        strata[s] = {"size": len(ids), "cap": caps[s], "taken": len(chosen),
                     "inclusion_probability": round(len(chosen) / len(ids), 6) if ids else None}
        taken += chosen
    return strata, taken


def build_packet(windows, tests, records_by_model):
    """(packet items, key) of the review; items in the order SHA-256(test id)."""
    flags = test_flags(records_by_model)
    strata, taken = select(flags)
    by_window, by_test = {w["id"]: w for w in windows}, {t["test_id"]: t for t in tests}
    items, key = [], {"schema": "ner_review_key", "seed": SEED, "caps": CAPS, "strata": strata, "items": {}}
    for number, test_id in enumerate(sorted(taken, key=lambda t: (digest(t), t)), 1):
        test, entry = by_test[test_id], flags[test_id]
        window = by_window[test["window"]]
        index = test["primary"]["sentence_index"]
        before, after = window["sentences"][index], test["sentences"][index]
        item = f"N{number:03d}"
        items.append({"item": item, "window_text": window["context"], "test_text": test["context"],
                      "changed_sentence": {"before": window["context"][before[0]:before[1]],
                                           "after": test["context"][after[0]:after[1]]},
                      "mentions": [e["text"] for e in test["entities"]]})
        key["items"][item] = {"test_id": test_id, "stratum": stratum(entry), "document": entry["document"],
                              **{k: entry[k] for k in ("status", "layers", "family", "violated", "for", "against")}}
    return items, key


def read_reviews(reviews, packet_sha256, items):
    """{item: label} of reviews.json; refused unless the labels of the assistant, independent: false, of this packet,
    every item with a known label and a note."""
    if reviews.get("reviewer") != "assistant" or reviews.get("independent") is not False:
        raise ReviewError("the labels of the assistant must be marked independent: false")
    if reviews.get("packet_sha256") != packet_sha256:
        raise ReviewError("the labels do not belong to this packet")
    labels = reviews.get("reviews", {})
    if set(labels) != set(items):
        raise ReviewError(f"labels missing or extra: {sorted(set(items) ^ set(labels))[:5]}")
    for item, entry in labels.items():
        if entry.get("label") not in LABELS or not entry.get("note"):
            raise ReviewError(f"{item}: a label of {LABELS} with a note is required")
    return {item: entry["label"] for item, entry in labels.items()}


def weighted_rows(units, weight_of, label_of):
    return [{"document": u["document"], "units": weight_of(u), "false": weight_of(u) * (label_of(u) == "defective"),
             "upper": weight_of(u) * (label_of(u) in ("defective", "ambiguous"))} for u in units]


def share(boot, rows):
    """Weighted false-alarm shares [lower, upper] with intervals; reviewed units and their total weight."""
    total = sum(r["units"] for r in rows)
    if not rows:
        return {"reviewed": 0}
    entry = {"reviewed": len(rows), "weight": round(total, 4),
             "false_alarm": {"value": round(sum(r["false"] for r in rows) / total, 4),
                             "ci95": boot.interval(boot.draws(rows, "false"))},
             "false_alarm_upper": {"value": round(sum(r["upper"] for r in rows) / total, 4),
                                   "ci95": boot.interval(boot.draws(rows, "upper"))}}
    if len(rows) < d.LOW_DATA:
        entry["low_data"] = True
    return entry


def ingest(key, labels, records_by_model, tests, boot):
    """Н2 and the refinement of Н1 from the labels and the key (read after the labels)."""
    probability = {s: v["inclusion_probability"] for s, v in key["strata"].items()}
    reviewed = {}
    for item, info in key["items"].items():
        reviewed[info["test_id"]] = {**info, "label": labels[item], "weight": 1 / probability[info["stratum"]]}
    flags = test_flags(records_by_model)
    layer_tests = {layer: [t for t in tests if reading.in_layer(t, layer)] for layer in LAYERS}
    result = {"labels": dict(sorted(Counter(labels.values()).items())),
              "labels_by_stratum": {s: dict(sorted(Counter(v["label"] for v in reviewed.values()
                                                           if v["stratum"] == s).items())) for s in key["strata"]},
              "by_tests": {}, "by_pairs": {}, "per_100_tests": {}, "differences": {}, "h1_refinement": {}}
    rows_by_layer = {}
    for layer in LAYERS:
        violated = [flags[t["test_id"]] for t in layer_tests[layer] if flags[t["test_id"]]["violated"]]
        units = [v for v in violated if v["test_id"] in reviewed]
        rows = weighted_rows(units, lambda u: reviewed[u["test_id"]]["weight"], lambda u: reviewed[u["test_id"]]["label"])
        rows_by_layer[layer] = rows
        result["by_tests"][layer] = {"violated_tests": len(violated), **share(boot, rows)}
        pairs = [{**u, "model": m} for u in units for m in u["violated"]]
        result["by_pairs"][layer] = {"violated_pairs": sum(len(v["violated"]) for v in violated),
                                     **share(boot, weighted_rows(pairs, lambda u: reviewed[u["test_id"]]["weight"],
                                                                 lambda u: reviewed[u["test_id"]]["label"]))}
        tests_count = len(layer_tests[layer])
        result["per_100_tests"][layer] = {"tests": tests_count, **({
            "lower": round(100 * sum(r["false"] for r in rows) / tests_count, 2),
            "upper": round(100 * sum(r["upper"] for r in rows) / tests_count, 2)} if tests_count else {})}
    for a, b in (("ALLOW", "B"), ("ALLOW", "DEFER"), ("ALLOW", reading.MAIN_LAYER)):
        name = f"{b} - {a}"
        entry = {}
        for field in ("false", "upper"):
            ra, rb = rows_by_layer[a], rows_by_layer[b]
            if not ra or not rb:
                continue
            value = sum(r[field] for r in rb) / sum(r["units"] for r in rb) - \
                sum(r[field] for r in ra) / sum(r["units"] for r in ra)
            entry[field] = {"value": round(value, 4), "ci95": boot.interval(boot.draws(rb, field) - boot.draws(ra, field))}
        if entry:
            entry["reading"] = ("shown" if entry["false"]["ci95"] and entry["false"]["ci95"][0] > 0 else "not_shown")
            if len(rows_by_layer[a]) < d.LOW_DATA or len(rows_by_layer[b]) < d.LOW_DATA:
                entry["low_data"] = True
        result["differences"][name] = entry
    result["h2"] = result["differences"].get("B - ALLOW", {}).get("reading")
    for s, layer in (("R1", reading.MAIN_LAYER), ("R2", "B (REJECT)")):
        members = [v for v in reviewed.values() if v["stratum"] == s]
        models = sorted({m for v in members for m in v["for"]})
        result["h1_refinement"][s] = {
            "layer": layer, "stratum": key["strata"][s],
            "labels": dict(sorted(Counter(v["label"] for v in members).items())),
            "tests_with_for_by_model": {m: dict(sorted(Counter(v["label"] for v in members if m in v["for"]).items()))
                                        for m in models}}
    return result


def jsonl(items):
    return "".join(canonical(i) + "\n" for i in items)
