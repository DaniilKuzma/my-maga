"""Guard E — case: case (PLAN_NIR4_FINISH.md, Задача 1; research/method.md §22).

The casing rule of the core (research/method.md §17, the patch recase_2026_10_05) decides the case of the formerly
initial word w — the first token of sigma — when a move takes it off the start of the sentence. In 18 of the 41 casing
errors of the review of NIR-3 it keeps the behaviour before the patch (research/NIR4.md §12): the word is unknown to the
pymorphy3 dictionary or has readings of both kinds. The core does not change a second time, so the guard defers the
move whose casing the rule decides unreliably; it does not repair the case.

w leaves the start: the image of its first character by the character map of the move is not the first non-space
character of the text after the move from the start of sigma (as nir1/generator.py::moved_off_start); every code
requires it. Outside the dictionary: no pymorphy3 reading of the word is known to the dictionary; a word with a hyphen
inside (at least two parts with a letter) — at least one part is. A name reading: any pymorphy3 reading with Name,
Surn, Patr, Geox or Orgn.

case_propn_unknown  — w tagged PROPN, outside the dictionary: §17 keeps its capital without a code;
case_name_unknown   — w not tagged PROPN, starts with a capital, outside the dictionary, and §17 lowers it
                      (initial_word_case: an acronym, which §17 keeps, is not flagged);
case_name_ambiguous — w not tagged PROPN, with a name reading among its pymorphy3 readings («Роза», «Вера»); not for
                      a word the first parser tags ADP, ADV, CCONJ, SCONJ or PART (method.md §22.6, the decision of
                      the user 13.10.2026: every single letter has a reading of an initial with Name, «По» one with
                      Surn, «Из» one with Name);
case_single_letter  — w of one letter («А», «И») whose image in the text after the move is a capital.
"""
from __future__ import annotations

from functools import lru_cache

NAME = "case"
CODES = ("case_propn_unknown", "case_name_unknown", "case_name_ambiguous", "case_single_letter")
NAME_TAGS = frozenset({"Name", "Surn", "Patr", "Geox", "Orgn"})  # method.md §22.2: without Trad, as the plan names them
SERVICE = frozenset({"ADP", "ADV", "CCONJ", "SCONJ", "PART"})  # = nir1/generator.py::SAFE_LOWERCASE_POS (tested); §22.6


@lru_cache(maxsize=65536)
def known(text):
    """Some pymorphy3 reading of the text is known to the dictionary."""
    from nir1.quality import analyzer
    return any(p.is_known for p in analyzer().parse(text))


def outside_dictionary(text):
    """method.md §22.2: no reading known to the dictionary; a word with a hyphen inside and at least two parts with a
    letter — at least one part without one."""
    parts = [part for part in text.split("-") if any(ch.isalpha() for ch in part)]
    if "-" in text[1:-1] and len(parts) >= 2:
        return any(not known(part) for part in parts)
    return not known(text)


@lru_cache(maxsize=65536)
def name_reading(text):
    """Some pymorphy3 reading of the text (known to the dictionary or not) has a grammeme of NAME_TAGS."""
    from nir1.quality import analyzer
    return any(p.tag.grammemes & NAME_TAGS for p in analyzer().parse(text))


def capital(text):
    """The first letter of the text is a capital."""
    return next((ch for ch in text if ch.isalpha()), "").isupper()


def image(move, index):
    """The position of the source character `index` in the text after the move by its character map, or None."""
    for run in move["character_map"]["runs"]:
        if run["source_start"] <= index < run["source_end"]:
            return run["target_start"] + index - run["source_start"]
    return None


def leaves_start(ctx, word):
    """The image of the first character of the word when it is not the first non-space character of the text after the
    move from the start of sigma, else None (method.md §22.2)."""
    at = image(ctx.move, word["start"])
    if at is None:
        return None
    text = ctx.move["context"]
    first = next((i for i in range(ctx.sentence["start"], len(text)) if not text[i].isspace()), None)
    return at if at != first else None


def check(ctx):
    """The codes of guard E that hold for the move of the context (method.md §22.3), in the order of CODES."""
    from scripts.audit_sberquad import initial_word_case
    if not ctx.sigma or ctx.sigma[0]["pos"] == "PUNCT":
        return []
    word = ctx.sigma[0]
    at = leaves_start(ctx, word)
    if at is None:
        return []
    text, propn = word["text"], word["pos"] == "PROPN"
    found = []
    if propn and outside_dictionary(text):
        found.append("case_propn_unknown")
    if not propn and capital(text) and outside_dictionary(text) and initial_word_case(word)[0]:
        found.append("case_name_unknown")
    if not propn and word["pos"] not in SERVICE and name_reading(text):
        found.append("case_name_ambiguous")
    if len(text) == 1 and text.isalpha() and ctx.move["context"][at].isupper():
        found.append("case_single_letter")
    return found
