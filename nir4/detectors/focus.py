"""Guard G — focus: focus (second review, PLAN_SECOND_REVIEW.md, Задача 11; research/method.md §21.2).

The move changes the scope of a focus particle, of a negation or of a quantifier, or the reading of two actants that
are the same in the nominative and the accusative, or turns an initial conjunction into a particle (SECOND_REVIEW.md
§6). The generator checks a focus particle only on the crossed span (scripts/audit_sberquad.py::focus_scope); the
guard looks at the neighbours of the place of insertion and of the group.

L(t) — the last token of sigma outside G that ends at t or before it; R(t) — the first token of sigma outside G that
starts at t or after it; the position of a token after the move — the tokens of G stand at t in their order, the
tokens outside G before t stay before them, the others after them.

focus_neighbor               — L(t) or prev(first(G)) is a particle of PARTICLES («хотя бы»: «бы» after «хотя»);
negation_scope               — «не» or «ни» is L(t) or R(t); for adverbial_clause_swap also a token of G or of M;
quantifier_order             — argument_group_move of an obj or iobj group with a quantifier word or a numeral, put
                               from after the subtree of the subject of p, which has a quantifier word, to before it;
case_ambiguity               — p has a subject (nsubj, nsubj:pass) and an object (obj), both words ambiguous between
                               the nominative and the accusative (pymorphy3), and the move changes the order of the
                               three: subject, object, p (decision of the user 12.10.2026);
initial_conjunction_particle — the first word of sigma is «и», «а» or «но», outside G, G after it, t not after its
                               start: the conjunction ends up after the group.
"""
from __future__ import annotations

from functools import lru_cache

from nir4.detectors import CLAUSE_SWAP

NAME = "focus"
CODES = ("focus_neighbor", "negation_scope", "quantifier_order", "case_ambiguity", "initial_conjunction_particle")
PARTICLES = {"только", "лишь", "даже", "именно", "не", "ни", "ещё", "еще", "уже", "почти", "впервые", "тоже", "также",
             "всего", "снова", "вновь", "опять"}
NEGATIONS = {"не", "ни"}
QUANTIFIERS = {"каждый", "всякий", "любой", "весь", "никакой", "некоторый", "многий", "несколько"}
SUBJECTS = {"nsubj", "nsubj:pass"}
OBJECTS = {"obj", "iobj"}
CONJUNCTIONS = {"и", "а", "но"}
ARGUMENT = "argument_group_move"


def word(token):
    return token["text"].lower()


@lru_cache(maxsize=65536)
def normal_forms(text):
    from nir1.quality import analyzer
    return frozenset(p.normal_form for p in analyzer().parse(text))


@lru_cache(maxsize=65536)
def nominative_accusative(text):
    """Among the pymorphy3 parses of the word there are both the nominative and the accusative."""
    from nir1.quality import analyzer
    return {"nomn", "accs"} <= {p.tag.case for p in analyzer().parse(text) if p.tag.case}


def quantifier(token):
    return bool(normal_forms(token["text"].lower()) & QUANTIFIERS)


def numeral(token):
    return token["pos"] == "NUM"


def left_of_insertion(ctx):
    """L(t): the last token of sigma outside G that ends at t or before it, or None."""
    found = [x for x in ctx.sigma if x["id"] not in ctx.ids and x["stop"] <= ctx.destination]
    return found[-1] if found else None


def right_of_insertion(ctx):
    """R(t): the first token of sigma outside G that starts at t or after it, or None."""
    return next((x for x in ctx.sigma if x["id"] not in ctx.ids and x["start"] >= ctx.destination), None)


def after(ctx, token):
    """The sort key of a token in the text after the move (method.md §21.1)."""
    if token["id"] in ctx.ids:
        return 1, token["start"]
    return (0 if token["start"] < ctx.destination else 2), token["start"]


def particle(ctx, token):
    if token is None:
        return False
    if word(token) in PARTICLES:
        return True
    before = ctx.previous(token)
    return word(token) == "бы" and before is not None and word(before) == "хотя"


def dependent(ctx, relations):
    return next((x for x in ctx.sigma if x["head_id"] == ctx.parent["id"] and x["rel"] in relations), None)


def focus_neighbor(ctx):
    return particle(ctx, left_of_insertion(ctx)) or particle(ctx, ctx.previous(ctx.first))


def negation_scope(ctx):
    near = [x for x in (left_of_insertion(ctx), right_of_insertion(ctx)) if x is not None]
    if any(word(x) in NEGATIONS for x in near):
        return True
    return ctx.family == CLAUSE_SWAP and any(word(x) in NEGATIONS for x in ctx.group + ctx.main())


def quantifier_order(ctx):
    if ctx.family != ARGUMENT or ctx.head["rel"] not in OBJECTS:
        return False
    if not any(quantifier(x) or numeral(x) for x in ctx.group):
        return False
    subject = dependent(ctx, SUBJECTS)
    if subject is None or subject["id"] in ctx.ids:
        return False
    span = ctx.subtree(subject)
    if not any(quantifier(x) for x in span):
        return False
    was_after = ctx.first["start"] > span[-1]["start"]
    now_before = after(ctx, ctx.first) < after(ctx, span[0])
    return was_after and now_before


def case_ambiguity(ctx):
    subject, obj = dependent(ctx, SUBJECTS), dependent(ctx, {"obj"})
    if subject is None or obj is None:
        return False
    if not (nominative_accusative(word(subject)) and nominative_accusative(word(obj))):
        return False
    three = (subject, obj, ctx.parent)
    before = sorted(three, key=lambda x: x["start"])
    now = sorted(three, key=lambda x: after(ctx, x))
    return [x["id"] for x in before] != [x["id"] for x in now]


def initial_conjunction_particle(ctx):
    first = next((x for x in ctx.sigma if x["pos"] != "PUNCT"), None)
    if first is None or word(first) not in CONJUNCTIONS or first["id"] in ctx.ids:
        return False
    return ctx.first["start"] > first["start"] and ctx.destination <= first["start"]


def check(ctx):
    """The codes of guard G that hold for the move of the context (method.md §21.2), in the order of CODES."""
    if not ctx.group or ctx.parent is None or ctx.head is None:
        return []
    found = set()
    if focus_neighbor(ctx):
        found.add("focus_neighbor")
    if negation_scope(ctx):
        found.add("negation_scope")
    if quantifier_order(ctx):
        found.add("quantifier_order")
    if case_ambiguity(ctx):
        found.add("case_ambiguity")
    if initial_conjunction_particle(ctx):
        found.add("initial_conjunction_particle")
    return [c for c in CODES if c in found]
