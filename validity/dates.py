"""Dates and periods in a Russian sentence and whether a permutation tore one (research/validity.md §16.5)."""
from __future__ import annotations

import re

_MONTH = r"(?:январ[ьяе]|феврал[ьяе]|март[ае]?|апрел[ьяе]|ма[йяе]|июн[ьяе]|июл[ьяе]|август[ае]?|сентябр[ьяе]|октябр[ьяе]|ноябр[ьяе]|декабр[ьяе])(?!\w)"
_DASH = r"\s*[-–—]\s*"
_DAY = rf"\d{{1,2}}(?:{_DASH}\d{{1,2}})?(?:-?го)?(?!\d)"
_YEAR = rf"\d{{3,4}}(?:{_DASH}\d{{2,4}})?(?:-?(?:й|го|м|х|е|му))?(?!\w)"
_WORD = r"(?:год\w{0,3}|гг\.?|г\.?)(?!\w)"
_ERA = r"(?:\s+(?:до\s+)?н\.\s*э\.)?"
_NOTE = r"(?:\s*\([^()]{1,60}\))?"  # «1 июня (по старому стилю) 1892 года»
_DATE = rf"{_DAY}\s+{_MONTH}(?:{_NOTE}\s*{_YEAR}(?:\s+{_WORD})?)?"
_MONTH_YEAR = rf"{_MONTH}\s+{_YEAR}(?:\s+{_WORD})?"
_CENTURY = rf"[IVXХ]+(?:{_DASH}[IVXХ]+)?(?:-?(?:й|го|м|х|е|му))?\s+(?:век\w{{0,3}}|вв?\.)"
_ATOM = rf"(?:{_DATE}|{_MONTH_YEAR}|{_CENTURY}|{_YEAR}\s+{_WORD}){_ERA}"
_END = rf"(?:{_ATOM}|{_YEAR}{_ERA}|{_DAY})"
_PERIOD = rf"(?:(?:со?|от)\s+{_END}\s+(?:по|до)\s+|между\s+{_END}\s+и\s+|{_END}{_DASH}){_ATOM}"
EXPRESSION = re.compile(rf"(?<![\w.,-])(?:{_PERIOD}|{_ATOM})", re.IGNORECASE)


def expressions(sentence):
    """[(start, end)] of the dates and periods, from left to right, a period before its parts."""
    return [m.span() for m in EXPRESSION.finditer(sentence)]


def positions(character_map):
    """{source index: target index} of a character map of the generator."""
    return {r["source_start"] + i: r["target_start"] + i for r in character_map["runs"] for i in range(r["source_end"] - r["source_start"])}


def torn(source, target, mapping, start, end):
    """The characters source[start:end] do not follow each other in the target; spaces do not count."""
    images = [mapping.get(i) for i in range(start, end) if not source[i].isspace()]
    return None in images or any(b <= a or target[a + 1:b].strip() for a, b in zip(images, images[1:]))


def torn_dates(source, target, character_map, sentence):
    """The dates and periods of the sentence (start, end) of the source that the target tears."""
    mapping, (first, last) = positions(character_map), sentence
    return [source[first + a:first + b] for a, b in expressions(source[first:last]) if torn(source, target, mapping, first + a, first + b)]
