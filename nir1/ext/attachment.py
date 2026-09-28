"""Attachment guards: --attachment-guards tree (PLAN_NIR2.md, Задача 8; research/method.md §15).

The main defect of ALLOW tests in NIR-1 (CONTEXT.md, «Где ошибаются допущенные тесты») is a wrong attachment of
the moved group: it is taken out of a subordinate clause, a participial or adverbial phrase or a series of
homogeneous members, or it is inserted in front of a relative word. Each guard below is a hard condition on the
dependency tree of the source sentence (REJECT with its own reason code); a candidate is rejected when at least
one guard fires. The guards read only the source parse and the candidate's group and destination, so they give
the same result on a stored run record (used for development on the labelled data of NIR-1 and the dev part).
Mode `none` keeps the frozen generator unchanged.

Selection (method.md §15.2): a guard enters mode `tree` if on the reviewed ALLOW tests of NIR-1 it removes more
unsuitable than suitable tests; `embedded_parent` (the condition first planned) and `noun_before_group` failed
the rule and are kept in EVALUATED only to reproduce the development table.
"""
from __future__ import annotations

import re

from nir1.candidates import relative_word
from nir1.generator import MESSAGES, Generator, decision

MODES = ("none", "tree")
EMBEDDING_RELS = {"acl", "acl:relcl", "advcl", "conj"}
NOMINAL_RELS = {"amod", "nmod", "appos", "nummod", "det"}
CONJUNCTIONS = {"но", "а", "и", "да", "или", "либо", "зато"}
MONTHS = {"января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября",
          "ноября", "декабря"}
YEAR_WORDS = {"год", "года", "году", "годом", "годах", "годы", "годов", "гг", "г"}
TIME_NOUNS = YEAR_WORDS | {"век", "века", "веке", "веков", "веку", "лет", "месяца", "месяцев", "дня", "дней",
                           "времени", "время", "эпохи", "периода", "середины", "начала", "конца"} | MONTHS
PREPOSITIONS = {"из", "о", "об", "для", "по", "с", "со"}
ROMAN = re.compile(r"[IVXLCХ]+")  # Latin letters and the Cyrillic Х
FIXED_RELS = {"fixed", "flat", "flat:name", "flat:foreign", "compound"}
CODES = {
    "nominal_parent": "Группа зависит от слова внутри именной группы (amod, nmod, appos, nummod, det); перенос "
                      "выносит её из этой именной группы",
    "coordination_split": "Группа входит в ряд однородных членов или оставляет своих однородных членов на месте",
    "relative_word_after_insertion": "Позиция вставки стоит перед относительным словом своего относительного "
                                     "придаточного или причастного оборота",
    "initial_conjunction": "Перенос в начало предложения ставит группу перед начальным союзом",
    "date_split": "Перенос разрывает дату: часть даты остаётся на месте",
    "genitive_noun_before_group": "Сразу перед группой обстоятельства стоит несогласованное определение в "
                                  "родительном падеже: группа, вероятно, продолжает ту же именную группу",
    "modifier_left_behind": "Сразу после группы стоит определение в родительном падеже или предложная группа "
                            "(из, о, об, для, по, с), не входящие в группу: вероятно, их оторвали от группы",
    "inside_fixed_expression": "Позиция вставки лежит внутри устойчивого сочетания (fixed, flat, compound)",
    # evaluated on the development data and NOT included in mode `tree` (research/method.md §15.3)
    "embedded_parent": "Группа зависит от сказуемого придаточного, причастного или деепричастного оборота или "
                       "однородного ряда (acl, acl:relcl, advcl, conj)",
    "noun_before_group": "Группа обстоятельства стоит сразу после существительного, не зависящего от её сказуемого",
}
for code, message in CODES.items():
    MESSAGES.setdefault(code, message)  # explanation lookup of decision(); frozen messages are not changed
NOT_APPLICABLE = {"adverbial_clause_swap"}  # whole clauses change places; no group attachment to check


def children_of(tokens):
    children = {}
    for token in tokens:
        children.setdefault(token["head_id"], []).append(token)
    return children


def embedded_parent(ctx):
    parent = ctx["lookup"].get(ctx["group"]["parent_id"])
    return parent is not None and parent["rel"] in EMBEDDING_RELS


def nominal_parent(ctx):
    parent = ctx["lookup"].get(ctx["group"]["parent_id"])
    return parent is not None and parent["rel"] in NOMINAL_RELS


def coordination_split(ctx):
    head, ids = ctx["lookup"].get(ctx["group"]["head_id"]), ctx["ids"]
    if head is None:
        return False
    if head["rel"] == "conj" or ctx["group_tokens"][0]["pos"] == "CCONJ":
        return True
    # a conjunct of the group (or of its head's series) stays behind
    return any(t["rel"] == "conj" and t["head_id"] in ids and t["id"] not in ids for t in ctx["tokens"])


def relative_word_after_insertion(ctx):
    """A relative word of the destination's clause follows the insertion point, before the clause predicate."""
    parent = ctx["lookup"].get(ctx["group"]["parent_id"])
    if parent is None or parent["rel"] not in {"acl:relcl", "acl"}:
        return False
    destination = ctx["destination"]
    return any(relative_word(t) and destination <= t["start"] < parent["start"] and t["id"] not in ctx["ids"]
               for t in ctx["tokens"])


def initial_conjunction(ctx):
    first = next((t for t in ctx["tokens"] if t["pos"] != "PUNCT"), None)
    return (first is not None and first["id"] not in ctx["ids"] and ctx["destination"] <= first["start"]
            and first["text"].lower() in CONJUNCTIONS and first["rel"] == "cc")


def date_split(ctx):
    group, outside = ctx["group_tokens"], [t for t in ctx["tokens"] if t["id"] not in ctx["ids"]]
    after = next((t for t in outside if t["start"] >= group[-1]["stop"]), None)
    before = next((t for t in reversed(outside) if t["stop"] <= group[0]["start"]), None)
    last, first = group[-1]["text"].lower(), group[0]["text"].lower()
    year_after = after is not None and (after["text"].isdigit() and len(after["text"]) == 4
                                        or after["text"].lower() in YEAR_WORDS)
    month_before = before is not None and before["text"].lower() in MONTHS
    return (last in MONTHS or last.isdigit()) and year_after or (first.isdigit() and month_before)


def noun_before_group(ctx):
    """For obl/advmod groups: the word right before the group is a noun inside another phrase."""
    head = ctx["lookup"].get(ctx["group"]["head_id"])
    if head is None or head["rel"] not in {"obl", "advmod"}:
        return False
    first = ctx["group_tokens"][0]
    before = next((t for t in reversed(ctx["tokens"]) if t["stop"] <= first["start"]), None)
    if before is None or before["pos"] not in {"NOUN", "PROPN", "NUM"} or before["id"] in ctx["ids"]:
        return False
    parent_id = ctx["group"]["parent_id"]
    return before["id"] != parent_id and not (before["head_id"] == parent_id and before["rel"] in
                                               {"nsubj", "nsubj:pass", "obj", "iobj", "obl", "obl:agent"})


def genitive_noun_before_group(ctx):
    """For obl/advmod groups: the word right before the group is a genitive noun modifier (nmod, Case=Gen) of
    another word and not a time noun ("года", "века"): "соединения планет | в 1345 году"."""
    head = ctx["lookup"].get(ctx["group"]["head_id"])
    if head is None or head["rel"] not in {"obl", "advmod"}:
        return False
    first = ctx["group_tokens"][0]
    before = next((t for t in reversed(ctx["tokens"]) if t["stop"] <= first["start"]), None)
    return (before is not None and before["id"] not in ctx["ids"] and before["pos"] in {"NOUN", "PROPN"}
            and before["rel"] == "nmod" and before["feats"].get("Case") == "Gen"
            and before["text"].lower() not in TIME_NOUNS)


def modifier_left_behind(ctx):
    """For argument groups: the word right after the group starts a genitive attribute or a PP (из, о, об, для,
    по, с) that the parser attached outside the group; PPs of time ("с XIX века") are not counted."""
    head = ctx["lookup"].get(ctx["group"]["head_id"])
    if head is None or head["rel"] not in {"nsubj", "nsubj:pass", "obj", "iobj"}:
        return False
    last = ctx["group_tokens"][-1]
    after = next((t for t in ctx["tokens"] if t["start"] >= last["stop"]), None)
    if after is None or after["id"] in ctx["ids"] or after["head_id"] in ctx["ids"]:
        return False
    if after["pos"] in {"NOUN", "PROPN", "ADJ", "DET"} and after["feats"].get("Case") == "Gen":
        return True
    if after["pos"] == "ADP" and after["text"].lower() in PREPOSITIONS:
        following = [t for t in ctx["tokens"] if t["start"] > after["start"]][:4]
        return not any(time_word(t["text"]) for t in following)
    return False


def time_word(text):
    """A time noun, a year or a Roman numeral (also split by the tokenizer, "Х VII")."""
    word = text.lower()
    return word in TIME_NOUNS or (word.isdigit() and len(word) in (3, 4)) or ROMAN.fullmatch(text) is not None


def inside_fixed_expression(ctx):
    """The destination falls between the words of a fixed, flat or compound expression ("в … случае если")."""
    destination = ctx["destination"]
    for token in ctx["tokens"]:
        head = ctx["lookup"].get(token["head_id"])
        if token["rel"] in FIXED_RELS and head is not None and token["id"] not in ctx["ids"]                 and head["id"] not in ctx["ids"]:
            left, right = sorted((head, token), key=lambda t: t["start"])
            if left["stop"] <= destination <= right["start"]:
                return True
    return False


GUARDS = {"nominal_parent": nominal_parent, "coordination_split": coordination_split,
          "relative_word_after_insertion": relative_word_after_insertion, "initial_conjunction": initial_conjunction,
          "date_split": date_split, "genitive_noun_before_group": genitive_noun_before_group,
          "modifier_left_behind": modifier_left_behind, "inside_fixed_expression": inside_fixed_expression}
# Evaluated on the development data, not part of mode `tree`: they removed at least as many suitable tests as
# unsuitable ones (research/method.md §15.3). Kept to reproduce that table.
EVALUATED = {"embedded_parent": embedded_parent, "noun_before_group": noun_before_group}
ALL_GUARDS = {**GUARDS, **EVALUATED}


def attachment_check(tokens, group, destination, guards=tuple(GUARDS)):
    """Codes of the guards that fire for one moved group of one sentence (tokens in order)."""
    ids = set(group["token_ids"])
    ctx = {"tokens": tokens, "lookup": {t["id"]: t for t in tokens}, "group": group, "ids": ids,
           "group_tokens": [t for t in tokens if t["id"] in ids], "destination": destination}
    if not ctx["group_tokens"]:
        return {"mode": "tree", "applicable": False, "hard_reasons": []}
    fired = [code for code in guards if ALL_GUARDS[code](ctx)]
    return {"mode": "tree", "applicable": True, "destination": destination, "hard_reasons": fired}


def candidate_attachment(parsed, sentence_index, candidate, guards=tuple(GUARDS)):
    if candidate["family"] in NOT_APPLICABLE:
        return None
    sentence = parsed["sentences"][sentence_index]
    ids = set(sentence["token_ids"])
    tokens = [t for t in parsed["tokens"] if t["id"] in ids]
    return attachment_check(tokens, candidate["group"], candidate["destination_original_offset"], guards)


def overall(candidates):
    """Record decision by the rule of Generator.generate (as in nir1/ext/locality.py)."""
    statuses = {c["decision"]["status"] for c in candidates}
    status = ("ALLOW" if "ALLOW" in statuses else "DEFER" if "DEFER" in statuses
              else "REJECT" if candidates else "NO_CANDIDATE")
    reasons = [r for c in candidates for r in c["decision"]["reason_codes"]] if status in {"DEFER", "REJECT"} else []
    return decision(status, reasons)


def apply_attachment(record, parsed, guards=tuple(GUARDS)):
    """Add the hard codes of the guards to every candidate; the record decision is recomputed."""
    candidates = record.get("candidates") or []
    if not candidates:
        return record
    for candidate in candidates:
        check = candidate_attachment(parsed, record["input_check"]["sentence_index"], candidate, guards)
        candidate["pre_attachment_decision"] = candidate["decision"]
        candidate["attachment_check"] = check or {"mode": "tree", "applicable": False, "hard_reasons": []}
        if check and check["hard_reasons"]:
            reasons = candidate["decision"]["reason_codes"] + [c for c in check["hard_reasons"]
                                                               if c not in candidate["decision"]["reason_codes"]]
            candidate["decision"] = decision("REJECT", reasons)
    record["pre_attachment_decision"] = record["decision"]
    record["decision"] = overall(candidates)
    return record


class AttachmentGenerator(Generator):
    """Generator with the optional attachment guards; attachment_guards='none' is exactly the frozen Generator."""

    def __init__(self, *args, attachment_guards="none", **kwargs):
        if attachment_guards not in MODES:
            raise ValueError(f"attachment_guards must be one of {MODES}")
        super().__init__(*args, **kwargs)
        self.attachment_guards = attachment_guards

    def generate(self, source):
        record = super().generate(source)
        if self.attachment_guards == "tree" and record.get("candidates"):
            apply_attachment(record, self.parser.parse(source["context"]))
        return record
