"""Detector B — a group or a name is split: group_integrity (PLAN_NIR4.md, Задача 11; research/method.md §18.4).

After the move the words of one fixed group or name are separated: a multi-word name or title, a term or a noun phrase
with an agreeing modifier, a genitive modifier or a preposition, a numeric expression (a date, a range, «до н. э.»).
Two kinds: (a) the insertion position lies inside the group; (b) the boundary of the moved group cuts the group — a
part goes with G, a part stays, because the parse did not put it into G.

A tight pair (a, b) — adjacent tokens of sigma with at least one of:
1 agreement   — a is ADJ, DET, NUM or a participle (VerbForm = Part); b is NOUN, PROPN or ADJ; both have a case and it
                is the same; the number is the same if both have it;
2 name        — b starts with a capital letter and is not the first word of sigma; a starts with a capital letter and is
                not the first word of sigma (refinement of 06.10.2026, §18.6) or a is a full stop after a one-letter
                capital token (an initial); the cases do not differ;
3 genitive    — a is NOUN or PROPN; b is NOUN, PROPN, ADJ, DET, NUM or a participle in the genitive, not a time word;
4 preposition — a is ADP;
5 number      — a and b are numeric: a digit in the text, NUM, a Roman numeral, a time word, «%», «н» or «э»;
6 range       — a is numeric, b is «по», «до», «—», «–» or «-», and the token after b is numeric.

insertion_inside_phrase — b is the token of sigma starting at t, a = prev(b); a and b are not in G, a is not
                          punctuation, (a, b) is a tight pair;
boundary_inside_phrase  — (prev(first(G)), first(G)) or (last(G), next(last(G))) is a tight pair; the neighbour is not in
                          G and not punctuation;
complement_left_behind  — last(G) is a non-finite verb form; next(last(G)) is not in G and is NOUN, PROPN, PRON, ADJ or
                          DET in the accusative or the genitive.
Not applicable to adverbial_clause_swap (whole clauses change places).
"""
from __future__ import annotations

from nir1.ext.attachment import ROMAN, time_word
from nir4.detectors import CLAUSE_SWAP, nonfinite, punctuation

NAME = "group_integrity"
CODES = ("insertion_inside_phrase", "boundary_inside_phrase", "complement_left_behind")
MODIFIERS = {"ADJ", "DET", "NUM"}
AGREEING = {"NOUN", "PROPN", "ADJ"}
NOUNS = {"NOUN", "PROPN"}
GENITIVE_WORDS = {"NOUN", "PROPN", "ADJ", "DET", "NUM"}
ERA = {"н", "э"}
RANGE_WORDS = {"по", "до", "—", "–", "-"}
OBJECT_WORDS = {"NOUN", "PROPN", "PRON", "ADJ", "DET"}
OBJECT_CASES = {"Acc", "Gen"}


def participle(token):
    return token["feats"].get("VerbForm") == "Part"


def capital(token):
    return token["text"][:1].isupper()


def numeric(token):
    text = token["text"]
    return (any(c.isdigit() for c in text) or token["pos"] == "NUM" or ROMAN.fullmatch(text) is not None
            or time_word(text) or text == "%" or text.lower() in ERA)


def agreement(a, b):
    if not ((a["pos"] in MODIFIERS or participle(a)) and b["pos"] in AGREEING):
        return False
    case_a, case_b = a["feats"].get("Case"), b["feats"].get("Case")
    if case_a is None or case_a != case_b:
        return False
    number_a, number_b = a["feats"].get("Number"), b["feats"].get("Number")
    return number_a is None or number_b is None or number_a == number_b


def first_word(ctx):
    return next((t for t in ctx.sigma if not punctuation(t)), None)


def name(ctx, a, b):
    """Point 2; the capital of the first word of sigma is positional for b and for a alike (method.md §18.6,
    decision of the user 06.10.2026)."""
    word = first_word(ctx)
    first = lambda token: word is not None and word["id"] == token["id"]  # noqa: E731
    if not capital(b) or first(b):
        return False
    if not ((capital(a) and not first(a)) or initial_dot(ctx, a)):
        return False
    case_a, case_b = a["feats"].get("Case"), b["feats"].get("Case")
    return case_a is None or case_b is None or case_a == case_b


def genitive(a, b):
    return (a["pos"] in NOUNS and (b["pos"] in GENITIVE_WORDS or participle(b)) and b["feats"].get("Case") == "Gen"
            and not time_word(b["text"]))


def range_pair(ctx, a, b):
    if not numeric(a) or b["text"].lower() not in RANGE_WORDS:
        return False
    after = ctx.following(b)
    return after is not None and numeric(after)


def tight(ctx, a, b):
    """The tight pair of method.md §18.4 (points 1–6)."""
    return (agreement(a, b) or name(ctx, a, b) or genitive(a, b) or a["pos"] == "ADP"
            or (numeric(a) and numeric(b)) or range_pair(ctx, a, b))


def initial_dot(ctx, token):
    """The full stop of an initial («У.»): a one-letter capital token before it. Point 2 names it as a; it is not
    the punctuation the conditions exclude (method.md §18.6, 06.10.2026)."""
    before = ctx.previous(token)
    return token["text"] == "." and before is not None and len(before["text"]) == 1 and before["text"].isupper()


def outside(ctx, token):
    """A neighbour of the pair: not in G and not punctuation (the full stop of an initial counts as a word)."""
    return (token is not None and token["id"] not in ctx.ids
            and (not punctuation(token) or initial_dot(ctx, token)))


def insertion_inside_phrase(ctx):
    b = next((t for t in ctx.sigma if t["start"] == ctx.destination), None)
    if b is None or b["id"] in ctx.ids:
        return False
    a = ctx.previous(b)
    return outside(ctx, a) and tight(ctx, a, b)


def boundary_inside_phrase(ctx):
    before, after = ctx.previous(ctx.first), ctx.following(ctx.last)
    return ((outside(ctx, before) and tight(ctx, before, ctx.first))
            or (outside(ctx, after) and tight(ctx, ctx.last, after)))


def complement_left_behind(ctx):
    after = ctx.following(ctx.last)
    return (nonfinite(ctx.last) and after is not None and after["id"] not in ctx.ids and after["pos"] in OBJECT_WORDS
            and after["feats"].get("Case") in OBJECT_CASES)


def check(ctx):
    """The codes of detector B that hold for the move of the context (method.md §18.4), in the order of CODES."""
    if ctx.family == CLAUSE_SWAP or not ctx.group:
        return []
    found = {"insertion_inside_phrase": insertion_inside_phrase(ctx),
             "boundary_inside_phrase": boundary_inside_phrase(ctx),
             "complement_left_behind": complement_left_behind(ctx)}
    return [c for c in CODES if found[c]]
