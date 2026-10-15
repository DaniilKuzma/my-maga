"""Single-step tests of the NER experiment (PLAN_NER.md, задачи 4 и 6; research/NER.md §4.5, §5).

A test is a move of depth 1 in one sentence of a window: the moves of nir3/moves.py (the generator of NIR-1 in the
configuration S2 of NIR-2 — the current core with the case patch — applied to every sentence of the window) on the
generator row of the window (id, context, question, answers). Every move with all its mentions mapped gets the export of
nir3/moves.py::export and both checkers (scripts/check_qa_export.py, scripts/check_word_integrity.py W1–W5). A failure
of a move ALLOW or DEFER stops the build (CheckerFailure: stop and ask, PLAN_NER.md Задача 4); a failing move REJECT is
counted and left out of every layer.

Tests and layers as nir2/suite.py (research/NIR2.md §6.1): the key of a test is (window, new text, mapped starts);
moves with one key are one test; its status is the best one (ALLOW > DEFER > REJECT); the primary derivation is the
best status, then the family order, the position order and the hash of the move; a test with a failing derivation is
left out. Layers: ALLOW, DEFER, B (every test).

The transfer invariant (as Задача 17 of NIR-2, nir2/ner.py::transfer_check): the multiset (type, text) of the mentions of
a test is that of the window, except a capital first letter by position. The sentences of the test are the sentences
of FactRuEval of the window carried by the character map; the split of the parser of the generator on the test text
is compared with them (counted, descriptive).
"""
from __future__ import annotations

from collections import Counter
import json

from nir2 import ner
from nir2.suite import FAMILY_ORDER, POSITION_ORDER, STATUS_ORDER
from nir3 import moves as moves_
from nir_ner import data
from scripts import check_qa_export, check_word_integrity
from scripts.audit_sberquad import canonical, digest

CHECKER_ERRORS = (ValueError, KeyError, TypeError, IndexError)
LAYERS = ("ALLOW", "DEFER", "B")
GENERATOR_FIELDS = ("id", "context", "question", "answers")


class CheckerFailure(Exception):
    """A move ALLOW or DEFER fails a checker: stop and ask (PLAN_NER.md, Задача 4)."""


class TransferFailure(Exception):
    """A test does not carry its mentions (the invariant of Задача 17 of NIR-2)."""


def generator_row(row):
    return {k: row[k] for k in GENERATOR_FIELDS}


def positions(character_map):
    """{source index: test index} of a character map."""
    return check_word_integrity.mapping_of(character_map)


def mapped_sentences(sentences, character_map):
    """The sentences of the window carried to the test text: (min, max + 1) of the images of their characters."""
    mapping, result = positions(character_map), []
    for start, end in sentences:
        images = [mapping[i] for i in range(start, end) if i in mapping]
        result.append([min(images), max(images) + 1])
    if any(b[0] < a[1] for a, b in zip(result, result[1:])):
        raise TransferFailure(f"the carried sentences overlap: {result}")
    return result


def checked(row, move, index):
    """None when the export of the move passes both checkers, otherwise the error."""
    record = moves_.export(row, move, index)
    for checker in (check_qa_export, check_word_integrity):
        try:
            checker.validate(record)
        except CHECKER_ERRORS as error:
            return f"{checker.__name__.rsplit('.', 1)[-1]}: {error}"
    return None


def order_key(derivation):
    return (STATUS_ORDER.index(derivation["status"]), FAMILY_ORDER.index(derivation["family"]),
            POSITION_ORDER.index(derivation["position"]), derivation["move_id"])


def window_tests(row, parse):
    """(tests, counts) of one window: the tests with their derivations, and the counts of the moves."""
    generator = generator_row(row)
    result = moves_.enumerate_moves(generator, parse)
    counts = Counter()
    if not result["eligible"]:
        counts["windows_ineligible"] += 1
        for reason in result["reasons"]:
            counts[f"ineligible:{reason}"] += 1
        return [], counts
    groups = {}
    for index, move in enumerate(result["moves"]):
        status = move["decision"]["status"]
        counts[f"moves_{status}"] += 1
        if move["answers"] is None:
            counts[f"moves_{status}_not_mapped"] += 1
            continue
        error = checked(generator, move, index)
        if error and status in ("ALLOW", "DEFER"):
            raise CheckerFailure(f"{row['id']}: move {move['move_id']} ({status}) fails a checker: {error}")
        starts = tuple(move["answers"]["answer_start"])
        groups.setdefault((move["context"], starts), []).append({
            "move_id": move["move_id"], "family": move["family"], "position": move["position"],
            "sentence_index": move["sentence_index"], "status": status,
            "reason_codes": list(move["decision"]["reason_codes"]), "checker": error, "_move": move})
        if error:
            counts["moves_REJECT_checker_failed"] += 1
    tests = []
    for (context, starts), derivations in groups.items():
        if any(d["checker"] for d in derivations):
            counts["tests_dropped_failed_derivation"] += 1
            continue
        derivations.sort(key=order_key)
        primary = derivations[0]
        move = primary.pop("_move")
        for d in derivations[1:]:
            d.pop("_move")
        answers = [{"text": t, "start": s} for t, s in zip(move["answers"]["text"], move["answers"]["answer_start"])]
        invariant = ner.transfer_check(generator_row(row) | {"entities": row["entities"]}, answers)
        if invariant["status"] == "lost" or any(a[1:] != b[1:] for a, b in invariant.get("changed", [])):
            raise TransferFailure(f"{row['id']}: a test does not carry its mentions: {invariant}")
        counts[f"invariant_{invariant['status']}"] += 1
        sentences = mapped_sentences(row["sentences"], move["character_map"])
        status = primary["status"]
        layers = [layer for layer, member in (("ALLOW", status == "ALLOW"), ("DEFER", status == "DEFER"),
                                              ("B", True)) if member]
        tests.append({
            "schema": "ner_test", "test_id": digest(canonical([row["id"], context, list(starts)])),
            "window": row["id"], "document": row["document"], "status": status, "layers": layers,
            "primary": {k: primary[k] for k in ("move_id", "family", "position", "sentence_index", "status")},
            "derivations": [{k: d[k] for k in ("move_id", "family", "position", "sentence_index", "status",
                                               "reason_codes")} for d in derivations],
            "context": context, "context_sha256": digest(context), "sentences": sentences,
            "entities": [{"type": e["type"], "start": a["start"], "text": a["text"]}
                         for e, a in zip(row["entities"], answers)],
            "invariant": invariant["status"],
            "capitalization_changes": move["capitalization_changes"],
            "certificate_sha256": digest(canonical({k: move.get(k) for k in (
                "character_map", "capitalization_changes", "punctuation_changes")}))})
    tests.sort(key=lambda t: (order_key(t["primary"]), t["test_id"]))
    counts["tests"] += len(tests)
    return tests, counts


def build(rows, parse):
    """(tests, summary) of the windows `rows`; the split of the parser on every test is compared with its sentences."""
    tests, counts = [], Counter()
    for row in rows:
        found, c = window_tests(row, parse)
        counts.update(c)
        for test in found:
            if data.parser_split(parse.parse(test["context"])) != [tuple(s) for s in test["sentences"]]:
                counts["tests_parser_split_differs"] += 1
                test["parser_split_differs"] = True
        tests.extend(found)
    by_layer = {}
    for layer in LAYERS:
        members = [t for t in tests if layer in t["layers"]]
        by_layer[layer] = {"tests": len(members), "windows": len({t["window"] for t in members}),
                           "documents": len({t["document"] for t in members}),
                           "by_family": dict(sorted(Counter(t["primary"]["family"] for t in members).items())),
                           "by_position": dict(sorted(Counter(t["primary"]["position"] for t in members).items())),
                           "invariant": dict(sorted(Counter(t["invariant"] for t in members).items()))}
    summary = {"windows": len(rows), "counts": dict(sorted(counts.items())), "layers": by_layer,
               "tests_with_merged_derivations": sum(len(t["derivations"]) > 1 for t in tests)}
    return tests, summary


def jsonl(tests):
    return "".join(canonical(t) + "\n" for t in tests)


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf8") if line.strip()]
