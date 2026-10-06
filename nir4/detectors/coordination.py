"""Detector V — coordination: coordination (PLAN_NIR4.md, Задача 12; research/method.md §18.5).

The move inside a coordinate construction changes the set of its conjuncts: a shared dependent of coordinated
predicates becomes the dependent of one of them (or the other way round), one of the homogeneous members (nominal
or adverbial) leaves the series, the permutation breaks a series with an omitted verb.

C(p) — the coordination of predicates: from p up while the relation is conj and the head is VERB, AUX or ADJ, to the
first conjunct c0; C is c0 and every token with the relation conj whose head is in C and whose part of speech is VERB,
AUX or ADJ (the first parse). With fewer than two conjuncts coordination_scope and coordination_crossing are not
checked. The place of an offset x relative to C: "left" — before the end of the first conjunct; "inside" — from the
end of the first conjunct to the start of the last one inclusive; "right" — after the start of the last one (the
conjuncts are their head tokens).

coordination_scope    — the place of G (by the start of first(G)) and the place of t differ, and one of them is
                        "inside";
coordination_crossing — G and t are on different sides of C ("left" and "right"), and a conjunct of C other than p has
                        a dependent of its own with the relation of h;
conjunct_group        — by the first or the second parse: the relation of h is conj; or a token outside G has the
                        relation conj with its head in G; or a token of G has the relation conj with its head outside G;
                        or first(G), last(G), prev(first(G)) or next(last(G)) is a coordinating conjunction (CCONJ);
gapping               — sigma has a token with the relation orphan by the first or the second parse.
Not applicable to adverbial_clause_swap.
"""
from __future__ import annotations

from nir4.detectors import CLAUSE_SWAP

NAME = "coordination"
CODES = ("coordination_scope", "coordination_crossing", "conjunct_group", "gapping")
PREDICATES = {"VERB", "AUX", "ADJ"}
LEFT, INSIDE, RIGHT = "left", "inside", "right"


def conjuncts(ctx):
    """C(p): the head tokens of the coordination of predicates containing p, in order (method.md §18.5)."""
    first, seen = ctx.parent, set()
    while first["rel"] == "conj" and first["id"] not in seen:
        head = ctx.lookup.get(first["head_id"])
        if head is None or head["pos"] not in PREDICATES:
            break
        seen.add(first["id"])
        first = head
    members, changed = {first["id"]}, True
    while changed:
        changed = False
        for token in ctx.sigma:
            if (token["rel"] == "conj" and token["head_id"] in members and token["pos"] in PREDICATES
                    and token["id"] not in members):
                members.add(token["id"])
                changed = True
    return [t for t in ctx.sigma if t["id"] in members]


def place(members, offset):
    first, last = members[0], members[-1]
    if offset < first["stop"]:
        return LEFT
    return INSIDE if offset <= last["start"] else RIGHT


def coordination_scope(ctx, members):
    group, destination = place(members, ctx.first["start"]), place(members, ctx.destination)
    return group != destination and INSIDE in (group, destination)


def coordination_crossing(ctx, members):
    if {place(members, ctx.first["start"]), place(members, ctx.destination)} != {LEFT, RIGHT}:
        return False
    relation = ctx.head["rel"]
    return any(t["rel"] == relation and t["head_id"] == member["id"]
               for member in members if member["id"] != ctx.parent["id"] for t in ctx.sigma)


def conjunct_group(ctx):
    for lookup in (ctx.lookup, ctx.second):
        if lookup.get(ctx.head["id"], {}).get("rel") == "conj":
            return True
        for token in lookup.values():
            if token["rel"] != "conj":
                continue
            inside_head = token["head_id"] in ctx.ids
            if (token["id"] not in ctx.ids and inside_head) or (token["id"] in ctx.ids and not inside_head):
                return True
    neighbours = [ctx.first, ctx.last, ctx.previous(ctx.first), ctx.following(ctx.last)]
    for token in neighbours:
        if token is None:
            continue
        if token["pos"] == "CCONJ" or ctx.second.get(token["id"], {}).get("pos") == "CCONJ":
            return True
    return False


def gapping(ctx):
    return any(t["rel"] == "orphan" for t in ctx.sigma) or any(t["rel"] == "orphan" for t in ctx.second.values())


def check(ctx):
    """The codes of detector V that hold for the move of the context (method.md §18.5), in the order of CODES."""
    if ctx.family == CLAUSE_SWAP or not ctx.group or ctx.parent is None or ctx.head is None:
        return []
    found = set()
    members = conjuncts(ctx)
    if len(members) >= 2:
        if coordination_scope(ctx, members):
            found.add("coordination_scope")
        if coordination_crossing(ctx, members):
            found.add("coordination_crossing")
    if conjunct_group(ctx):
        found.add("conjunct_group")
    if gapping(ctx):
        found.add("gapping")
    return [c for c in CODES if c in found]
