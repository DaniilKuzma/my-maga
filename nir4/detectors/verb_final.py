"""Guard F — verb final: verb_final (the blind review by the author, 17.12.2026; research/method.md §23).

The author's blind review of 50 items of the packet of NIR-1 found that argument_group_move tests where the subject
or the object moves left over its verb and the verb ends its part of the sentence («…которая верхние части растений
избытком солей сжигает») read as broken, while the assistant's review had kept them as a marked but acceptable word
order. The core of NIR-1 does not change: the guard defers such a move, it does not repair it.

verb_final_argument — all of (method.md §23.2):
  1. the family of the move is argument_group_move;
  2. h (the head of G) and p (its head, the verb) are in sigma;
  3. G stands after p: the start of the first token of G is greater than the start of p;
  4. G lands before p: the destination t is not greater than the start of p;
  5. p ends its part after the move: the last character of p has an image by the character map of the move, and the
     first non-space character of the text after the move after that image is one of CLAUSE_END or there is none.
"""
from __future__ import annotations

NAME = "verb_final"
CODES = ("verb_final_argument",)
FAMILY = "argument_group_move"
CLAUSE_END = frozenset(",;:.!?)»—–\"…")


def image(move, index):
    """The position of the source character `index` in the text after the move by its character map, or None."""
    for run in move["character_map"]["runs"]:
        if run["source_start"] <= index < run["source_end"]:
            return run["target_start"] + index - run["source_start"]
    return None


def ends_part(move, verb):
    """Condition 5 of method.md §23.2: the verb is followed in the text after the move by a mark of the end of its part
    (or by the end of the text); None when the last character of the verb has no image."""
    at = image(move, verb["stop"] - 1)
    if at is None:
        return None
    text = move["context"]
    rest = text[at + 1:].lstrip()
    return not rest or rest[0] in CLAUSE_END


def check(ctx):
    """The codes of guard F that hold for the move of the context (method.md §23.3)."""
    if ctx.family != FAMILY or ctx.head is None or ctx.parent is None or not ctx.group:
        return []
    verb = ctx.parent
    if not ctx.group[0]["start"] > verb["start"]:
        return []
    if not ctx.destination <= verb["start"]:
        return []
    return ["verb_final_argument"] if ends_part(ctx.move, verb) else []
