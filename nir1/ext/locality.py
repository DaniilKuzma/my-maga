"""Locality of the insertion position by constituent boundaries: --locality boundary (PLAN.md, З28; method.md §13).

Condition. Let T be the tokens of the sentence, G the moved group (a subtree), p its predicate (the group's
head) and t the insertion offset in the source text. Remove G; R are the remaining tokens in order. The
insertion must not fall strictly inside a foreign constituent [b, e), b < t < e, where constituents are
(a) subtrees: for every u in R whose remaining subtree is a contiguous stretch of R, unless the subtree of
    u contains p (u is p or an ancestor of p);
(b) agreement chains: adjacent tokens of R, one or more ADJ/DET/NUM modifiers followed by a NOUN/PROPN, each
    modifier agreeing with the noun in Case (and Number; Gender in the singular). They do not depend on the
    tree and cover modifiers the parser attached elsewhere; no exemption applies to them.
A violation is the hard code inside_foreign_subtree (REJECT). Default mode `none` keeps the old behaviour.

The check reads only the source parse and the candidate's group and destination, so it gives the same
result when applied to a stored run record (used for the experiments of З28-З29).
"""
from __future__ import annotations

from nir1.generator import MESSAGES, Generator, decision
from nir1.quality import lexical_readings

CODE = "inside_foreign_subtree"
MESSAGE = ("Позиция вставки лежит внутри непрерывного поддерева чужой группы (не сказуемого группы и не его "
           "предка); вставка разорвала бы эту группу")
MODES = ("none", "boundary")
MESSAGES.setdefault(CODE, MESSAGE)  # explanation lookup of decision(); frozen messages are not changed
# Whole clauses change places in adverbial_clause_swap; there is no single insertion offset to check.
NOT_APPLICABLE = {"adverbial_clause_swap"}


def descendants(token_id, children):
    found, stack = set(), [token_id]
    while stack:
        current = stack.pop()
        if current in found:  # a cyclic parse must not loop
            continue
        found.add(current)
        stack.extend(children.get(current, ()))
    return found


def predicate_ancestors(predicate_id, lookup):
    chain, current = set(), predicate_id
    while current in lookup and current not in chain:
        chain.add(current)
        current = lookup[current]["head_id"]
    return chain


MODIFIERS = {"ADJ", "DET", "NUM", "VERB"}  # VERB: participles, and adjectives the tagger read as verbs
NOUNS = {"NOUN", "PROPN"}
CASES = {"nomn": "Nom", "gent": "Gen", "gen2": "Gen", "datv": "Dat", "accs": "Acc", "acc2": "Acc",
         "ablt": "Ins", "loct": "Loc", "loc2": "Loc"}
NUMBERS = {"sing": "Sing", "plur": "Plur"}
GENDERS = {"masc": "Masc", "femn": "Fem", "neut": "Neut"}


def feature_agrees(case, number, gender, noun):
    b = noun["feats"]
    if not case or case != b.get("Case"):
        return False
    if number and b.get("Number") and number != b["Number"]:
        return False
    return not (number == "Sing" and gender and b.get("Gender") and gender != b["Gender"])


def agrees(modifier, noun):
    """Modifier agrees with the noun by the tagger's features or by a pymorphy3 ADJF/PRTF reading.

    The dictionary reading is independent of the parser and covers words the tagger left without Case or
    misread ("фуникулёрную" tagged as a converb).
    """
    a = modifier["feats"]
    if modifier["pos"] != "VERB" and feature_agrees(a.get("Case"), a.get("Number"), a.get("Gender"), noun):
        return True
    for reading in lexical_readings(modifier["text"]):
        tag = reading.tag
        if reading.is_known and tag.POS in {"ADJF", "PRTF"} and feature_agrees(
                CASES.get(tag.case), NUMBERS.get(tag.number), GENDERS.get(tag.gender), noun):
            return True
    return False


def agreement_chains(tokens):
    """(first, last) indices of modifier...noun chains; from each start the longest agreeing run is taken."""
    chains, i = [], 0
    while i < len(tokens):
        j = i
        while j < len(tokens) and tokens[j]["pos"] in MODIFIERS:
            j += 1
        if i < j < len(tokens) and tokens[j]["pos"] in NOUNS and all(agrees(tokens[k], tokens[j]) for k in range(i, j)):
            chains.append((i, j))
            i = j + 1
        else:
            i += 1
    return chains


def locality_check(tokens, group_ids, predicate_id, destination):
    """Foreign constituents of one sentence (tokens in order) that strictly contain the destination."""
    lookup = {t["id"]: t for t in tokens}
    children = {}
    for token in tokens:
        if token["head_id"] in lookup and token["head_id"] != token["id"]:
            children.setdefault(token["head_id"], []).append(token["id"])
    group = set(group_ids)
    exempt = predicate_ancestors(predicate_id, lookup)
    remaining = [t for t in tokens if t["id"] not in group]
    order = {t["id"]: i for i, t in enumerate(remaining)}
    violations, noncontiguous = [], 0
    for token in remaining:
        if token["id"] in exempt:
            continue
        indices = sorted(order[i] for i in descendants(token["id"], children) if i in order)
        if indices[-1] - indices[0] + 1 != len(indices):
            noncontiguous += 1
            continue
        begin, end = remaining[indices[0]]["start"], remaining[indices[-1]]["stop"]
        if begin < destination < end:
            violations.append({"constituent": "subtree", "token_id": token["id"], "text": token["text"],
                               "rel": token["rel"], "span": [begin, end]})
    for first, last in agreement_chains(remaining):
        begin, end = remaining[first]["start"], remaining[last]["stop"]
        if begin < destination < end:
            violations.append({"constituent": "agreement", "token_id": remaining[last]["id"],
                               "text": " ".join(t["text"] for t in remaining[first:last + 1]), "span": [begin, end]})
    return {"mode": "boundary", "destination": destination, "predicate_id": predicate_id,
            "exempt_token_ids": sorted(exempt, key=lambda i: order.get(i, -1)),
            "noncontiguous_subtrees": noncontiguous, "violations": violations,
            "hard_reasons": [CODE] if violations else []}


def candidate_locality(parsed, sentence_index, candidate):
    """The check for one generated candidate; None for families without a single insertion offset."""
    if candidate["family"] in NOT_APPLICABLE:
        return None
    sentence = parsed["sentences"][sentence_index]
    ids = set(sentence["token_ids"])
    tokens = [t for t in parsed["tokens"] if t["id"] in ids]
    group = candidate["group"]
    return locality_check(tokens, group["token_ids"], group["parent_id"], candidate["destination_original_offset"])


def overall(candidates):
    """Record decision by the rule of Generator.generate."""
    statuses = {c["decision"]["status"] for c in candidates}
    status = ("ALLOW" if "ALLOW" in statuses else "DEFER" if "DEFER" in statuses
              else "REJECT" if candidates else "NO_CANDIDATE")
    reasons = [r for c in candidates for r in c["decision"]["reason_codes"]] if status in {"DEFER", "REJECT"} else []
    return decision(status, reasons)


def apply_locality(record, parsed):
    """Add the hard code to every candidate that violates the condition; the record decision is recomputed."""
    candidates = record.get("candidates") or []
    if not candidates:
        return record
    for candidate in candidates:
        check = candidate_locality(parsed, record["input_check"]["sentence_index"], candidate)
        candidate["pre_locality_decision"] = candidate["decision"]
        candidate["locality_check"] = check or {"mode": "boundary", "applicable": False}
        if check and check["violations"]:
            candidate["decision"] = decision("REJECT", candidate["decision"]["reason_codes"] + [CODE])
    record["pre_locality_decision"] = record["decision"]
    record["decision"] = overall(candidates)
    return record


class LocalityGenerator(Generator):
    """Generator with the optional locality condition; locality='none' is exactly the frozen Generator."""

    def __init__(self, *args, locality="none", **kwargs):
        if locality not in MODES:
            raise ValueError(f"locality must be one of {MODES}")
        super().__init__(*args, **kwargs)
        self.locality = locality

    def generate(self, source):
        record = super().generate(source)
        if self.locality == "boundary" and record.get("candidates"):
            apply_locality(record, self.parser.parse(source["context"]))
        return record
