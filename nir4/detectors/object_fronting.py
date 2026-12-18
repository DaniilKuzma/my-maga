"""Guard O — object fronting: object_fronting (the relabelling, 18.12.2026; research/method.md §24.18).

The classes of the defects among the admitted moves of the archive (research/method.md §24.17,
outputs/relabel/classes.json) found that argument_group_move moves which carry the direct object left over its verb
are unfit for the strict labelling in 256 of 260: the object fronted without a context that makes it the theme (R2,
М2) or the verb left last (М1). The core of NIR-1 does not change: the guard defers such a move, it does not repair it.
object_before_verb — all of (method.md §24.18):
  1. the family of the move is argument_group_move;
  2. the relation of h (the head of G) to p (its head) by the first parser is obj;
  3. h and p are in sigma;
  4. G stands after p: the start of the first token of G is greater than the start of p;
  5. G lands before p: the destination t is not greater than the start of p.
Unlike verb_final (method.md §23.2) there is no condition on the end of the part, and the subject is not covered.
"""
from __future__ import annotations

NAME = "object_fronting"
CODES = ("object_before_verb",)
FAMILY = "argument_group_move"
RELATION = "obj"


def check(ctx):
    """The codes of guard O that hold for the move of the context (method.md §24.18)."""
    if ctx.family != FAMILY or ctx.head is None or ctx.parent is None or not ctx.group:
        return []
    if ctx.head["rel"] != RELATION:
        return []
    verb = ctx.parent
    if not ctx.group[0]["start"] > verb["start"]:
        return []
    if not ctx.destination <= verb["start"]:
        return []
    return ["object_before_verb"]
