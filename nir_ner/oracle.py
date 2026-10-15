"""Oracle of the NER experiment (PLAN_NER.md, Задача 4; research/NER.md §4).

For one test and one model: the gold mentions of the window and of the test (carried by the character map, the types
of the window; Project and other types left out), the predictions of the model on the text of the window and on the
text of the test, and for every mention its transition of position (initial / internal in its sentence, §4.4) and its
event under the soft and the strict match (§4.3): violation, reverse, found on both, missed on both. A record holds ids,
types, positions and events — no text.
"""
from __future__ import annotations

from nir_ner import definitions as d


def mentions(row):
    """Gold triples of a window or a test and their positions."""
    gold = d.gold(row["entities"])
    return gold, [d.position(row["context"], row["sentences"], s, e) for _, s, e in gold]


def pair(window, test, source_predicted, test_predicted, model):
    """The record of one test and one model."""
    gold_source, where_source = mentions(window)
    gold_test, where_test = mentions(test)
    if [g[0] for g in gold_source] != [g[0] for g in gold_test]:
        raise ValueError(f"{test['test_id']}: the mentions of the test are not those of the window")
    entities, totals = [], {}
    found = {mode: (d.found(gold_source, source_predicted, mode), d.found(gold_test, test_predicted, mode))
             for mode in d.MATCHES}
    for i, (kind, _, _) in enumerate(gold_source):
        entities.append({"type": kind, "transition": d.transition(where_source[i], where_test[i]),
                         **{mode: d.event(found[mode][0][i], found[mode][1][i]) for mode in d.MATCHES}})
    for mode in d.MATCHES:
        events = [e[mode] for e in entities]
        totals[mode] = {"found_source": sum(e in (d.VIOLATION, d.FOUND_BOTH) for e in events),
                        "violations": events.count(d.VIOLATION), "reverse": events.count(d.REVERSE),
                        "violated": d.violated(events)}
    primary = test["primary"]
    return {"schema": "ner_record", "test_id": test["test_id"], "window": test["window"], "document": test["document"],
            "model": model, "status": test["status"], "layers": test["layers"], "family": primary["family"],
            "position": primary["position"], "sentence_index": primary["sentence_index"], "entities": entities,
            **totals}


def tally(records):
    """Counts of the records of one model and part by layer, type and transition (§5): tests, tests with a mention
    found on the window, violated tests; for every (type, transition) the mentions found on the window, violated and
    reverse — under both matches."""
    result = {}
    for layer in ("ALLOW", "DEFER", "B"):
        members = [r for r in records if layer in r["layers"]]
        cell = {"tests": len(members), "documents": len({r["document"] for r in members}),
                **{mode: {"tests_with_found_source": sum(r[mode]["found_source"] > 0 for r in members),
                          "tests_violated": sum(r[mode]["violated"] for r in members),
                          "found_source": sum(r[mode]["found_source"] for r in members),
                          "violations": sum(r[mode]["violations"] for r in members),
                          "reverse": sum(r[mode]["reverse"] for r in members)} for mode in d.MATCHES},
                "entities": {}}
        for r in members:
            for e in r["entities"]:
                slot = cell["entities"].setdefault(e["type"], {}).setdefault(e["transition"], {
                    "mentions": 0, **{mode: {"found_source": 0, "violations": 0, "reverse": 0} for mode in d.MATCHES}})
                slot["mentions"] += 1
                for mode in d.MATCHES:
                    slot[mode]["found_source"] += e[mode] in (d.VIOLATION, d.FOUND_BOTH)
                    slot[mode]["violations"] += e[mode] == d.VIOLATION
                    slot[mode]["reverse"] += e[mode] == d.REVERSE
        cell["entities"] = {k: dict(sorted(v.items())) for k, v in sorted(cell["entities"].items())}
        result[layer] = cell
    return result
