"""Lexicon casing check (PLAN.md, З12а; option --casing lexicon, default strict).

Under the strict rule every lowercasing of a formerly initial word that is not ADP/ADV/CCONJ/SCONJ/PART
gives DEFER uncertain_lowercase, because the capital letter may belong to a name. The lexicon rule
lets that lowercasing pass only when ALL of the following hold for the lowered word:

1. the pymorphy3 dictionary knows the word;
2. none of its readings is a name, surname, patronymic, toponym, organisation or trade mark;
3. the parser did not tag it PROPN;
4. the next token of the sentence does not start with a capital letter
   (a guard for multiword names such as "Государственная Дума", "Российская Федерация").

Known residual risk: names whose later words are lowercase ("Мёртвое море") and common words used
as names ("Земля" as a planet) pass. The rule is fixed before the main experiment (З16) and is
evaluated there as a separate method; it is not tuned afterwards.
"""
from nir1.quality import PROPER_TAGS, analyzer


def lowered_tokens(candidate, parsed, check):
    """Lowered initial words that the strict rule flags (token unknown or POS outside the safe set)."""
    from nir1.generator import SAFE_LOWERCASE_POS
    sentence = parsed["sentences"][check["sentence_index"]]
    tokens = [t for t in parsed["tokens"] if t["id"] in sentence["token_ids"]]
    lowered = []
    for change in candidate["capitalization_changes"]:
        if change["from"].isupper() and change["to"].islower():
            token = next((t for t in tokens if t["start"] == change["source_index"]), None)
            if token is not None and token["pos"] in SAFE_LOWERCASE_POS:
                continue
            following = next((t for t in tokens if token and t["start"] >= token["stop"]), None)
            lowered.append((token, following))
    return lowered


def word_evidence(token, following):
    if token is None:
        return {"token": None, "lexicon_safe": False, "reason": ["not_a_token_start"]}
    parses = analyzer().parse(token["text"])
    known = any(p.is_known for p in parses)
    proper = sorted({g for p in parses for g in p.tag.grammemes & PROPER_TAGS})
    next_capital = bool(following and following["text"][:1].isupper())
    reasons = []
    if not known:
        reasons.append("unknown_word")
    if proper:
        reasons.append("proper_reading")
    if token["pos"] == "PROPN":
        reasons.append("parser_propn")
    if next_capital:
        reasons.append("next_word_capitalized")
    return {"token": token["text"], "source_start": token["start"], "known": known, "proper_readings": proper,
            "parser_pos": token["pos"], "next_token": following["text"] if following else None,
            "lexicon_safe": not reasons, "reason": reasons or ["all_conditions_hold"]}


def lexicon_check(candidate, parsed, check):
    words = [word_evidence(token, following) for token, following in lowered_tokens(candidate, parsed, check)]
    return {"mode": "lexicon", "words": words, "lexicon_safe": bool(words) and all(w["lexicon_safe"] for w in words),
            "strict_reason": "uncertain_lowercase", "semantic_guarantee": False}
