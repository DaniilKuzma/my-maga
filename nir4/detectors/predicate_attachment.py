"""Detector A — an adverbial at a foreign word: predicate_attachment (PLAN_NIR4.md, Задача 10; research/method.md
§18.3).

The move carries an adverbial (an obl or advmod group or an adverbial clause) so that it starts to belong to another
word than in the source: it leaves the word it belongs to by sense (a verbal noun, a participle, a converb, an
infinitive, another predicate) and goes to the predicate of another clause, to the whole sentence or over the end
of a sentence. The parser attaches such an adverbial to the predicate, so the generator admits the move.

X is the adverbial: G itself for the time, place and source families and for adverbial_clause_swap; for
argument_group_move — the obl/advmod dependent of p that stays in place and whose subtree starts right after last(G)
(none: the host_* conditions are not checked); no X when a punctuation sign stands right after last(G), and a particle
or a member of B(p) is not X (method.md §18.6, second review Задача 12). L is prev(first(G)) for X = G and last(G) for
argument_group_move.

host_second_parser   — U-head(head of X) is a token of sigma outside X, not p and not in B(p); for
                       argument_group_move — U-head(head of X) lies in G;
host_event_noun      — L is not punctuation, not in X and not in B(p), and the chain up from L has a verbal noun:
                       NOUN whose normal form of the first pymorphy3 NOUN parse ends in «ние» or «тие», not a time word;
host_nonfinite       — L as above, and the chain up from L has a non-finite verb form outside B(p); for
                       adverbial_clause_swap — M has a non-finite verb form outside B(p);
crosses_sentence_end — the crossed tokens (M for adverbial_clause_swap) have «!», «?», «…» or a full stop with a token
                       longer than three characters before it and a token with a capital letter after it.
"""
from __future__ import annotations

from nir1.ext.attachment import time_word
from nir4.detectors import CLAUSE_SWAP, nonfinite, noun_normal_form, punctuation

NAME = "predicate_attachment"
CODES = ("host_second_parser", "host_event_noun", "host_nonfinite", "crosses_sentence_end")
ADVERBIAL_FAMILIES = {"time_group_move", "place_group_move", "source_group_move"}
ARGUMENT = "argument_group_move"
FAMILIES = ADVERBIAL_FAMILIES | {ARGUMENT, CLAUSE_SWAP}
ADVERBIAL_RELS = {"obl", "advmod"}
VERBAL_NOUN_ENDINGS = ("ние", "тие")
SENTENCE_END = {"!", "?", "…"}


def verbal_noun(token):
    """NOUN whose normal form (the first pymorphy3 NOUN parse) ends in «ние» or «тие» and which is not a time word."""
    if token["pos"] != "NOUN" or time_word(token["text"]):
        return False
    form = noun_normal_form(token["text"])
    return form is not None and form.endswith(VERBAL_NOUN_ENDINGS)


def adverbial(ctx):
    """(X tokens, head of X, L) of method.md §18.3, or None if the move has no adverbial X."""
    if ctx.family in ADVERBIAL_FAMILIES or ctx.family == CLAUSE_SWAP:
        return ctx.group, ctx.head, ctx.previous(ctx.first)
    following = ctx.following(ctx.last)
    if following is None or ctx.parent is None or punctuation(following):  # a sign after last(G): no X (§18.6)
        return None
    for token in ctx.sigma:
        if (token["head_id"] == ctx.parent["id"] and token["rel"] in ADVERBIAL_RELS and token["id"] not in ctx.ids
                and token["pos"] != "PART" and token["id"] not in ctx.block):  # not a particle, not B(p) (§18.6)
            subtree = ctx.subtree(token)
            if subtree[0]["id"] == following["id"]:
                return subtree, token, ctx.last
    return None


def host_second_parser(ctx, x_ids, x_head):
    host = ctx.second_head(x_head)
    if host is None:
        return False
    if ctx.family == ARGUMENT:
        return host["id"] in ctx.ids
    return host["id"] not in x_ids and host["id"] != ctx.parent["id"] and host["id"] not in ctx.block


def left_word(ctx, x_ids, word):
    """L may be a host: it exists, is not punctuation, not in X and not in B(p)."""
    return word is not None and not punctuation(word) and word["id"] not in x_ids and word["id"] not in ctx.block


def sentence_end(ctx, tokens):
    for token in tokens:
        if token["text"] in SENTENCE_END:
            return True
        if token["text"] == ".":
            before, after = ctx.previous(token), ctx.following(token)
            if before is not None and len(before["text"]) > 3 and after is not None and after["text"][:1].isupper():
                return True
    return False


def check(ctx):
    """The codes of detector A that hold for the move of the context (method.md §18.3), in the order of CODES."""
    if ctx.family not in FAMILIES or not ctx.group or ctx.parent is None:
        return []
    codes = []
    found = adverbial(ctx)
    if found is not None:
        x_tokens, x_head, word = found
        x_ids = {t["id"] for t in x_tokens}
        if host_second_parser(ctx, x_ids, x_head):
            codes.append("host_second_parser")
        if ctx.family != CLAUSE_SWAP and left_word(ctx, x_ids, word):
            chain = ctx.chain_up(word)
            if any(verbal_noun(t) for t in chain):
                codes.append("host_event_noun")
            if any(nonfinite(t) and t["id"] not in ctx.block for t in chain):
                codes.append("host_nonfinite")
        elif ctx.family == CLAUSE_SWAP and left_word(ctx, x_ids, word):
            if any(verbal_noun(t) for t in ctx.chain_up(word)):
                codes.append("host_event_noun")
    if ctx.family == CLAUSE_SWAP and any(nonfinite(t) and t["id"] not in ctx.block for t in ctx.main()):
        codes.append("host_nonfinite")
    if sentence_end(ctx, ctx.main() if ctx.family == CLAUSE_SWAP else ctx.crossed()):
        codes.append("crosses_sentence_end")
    return [c for c in CODES if c in codes]
