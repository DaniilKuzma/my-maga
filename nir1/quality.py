"""Conservative checks independent of the parser's selected dependency links."""
from functools import lru_cache

EXPLANATIONS = {
    "capitalization_conflict": "Словарь допускает обычное слово, оставшееся с прописной буквы внутри предложения",
    "adjacent_modifier_left_behind": "За перемещаемой группой остаётся возможный связанный относительный или причастный оборот",
}
PROPER_TAGS = {"Name", "Surn", "Patr", "Geox", "Orgn", "Trad"}
CASE = {"Nom": "nomn", "Gen": "gent", "Dat": "datv", "Acc": "accs", "Ins": "ablt", "Loc": "loct"}
NUMBER = {"Sing": "sing", "Plur": "plur"}
GENDER = {"Masc": "masc", "Fem": "femn", "Neut": "neut"}


@lru_cache(maxsize=1)
def analyzer():
    from pymorphy3 import MorphAnalyzer
    return MorphAnalyzer()


@lru_cache(maxsize=4096)
def lexical_readings(word):
    return analyzer().parse(word)


def common_readings(token):
    result = []
    for p in lexical_readings(token["text"]):
        if not p.is_known or p.tag.POS not in {"NOUN", "ADJF", "ADJS", "PRTF", "PRTS"}:
            continue
        if p.tag.grammemes & PROPER_TAGS:
            continue
        compatible = True
        for feature, attribute, mapping in [("Case", "case", CASE), ("Number", "number", NUMBER), ("Gender", "gender", GENDER)]:
            expected = mapping.get(token["feats"].get(feature))
            actual = getattr(p.tag, attribute)
            if expected is not None and actual is not None and expected != actual:
                compatible = False
        if compatible:
            result.append(str(p.tag))
    return result


def mapped_position(candidate, original):
    for run in candidate["character_map"]["runs"]:
        if run["source_start"] <= original < run["source_end"]:
            return run["target_start"] + original - run["source_start"]
    return None


def inspect_candidate(parsed, check, candidate):
    sentence = parsed["sentences"][check["sentence_index"]]
    tokens = [t for t in parsed["tokens"] if t["id"] in sentence["token_ids"]]
    first = tokens[0]
    reasons, evidence = [], {}
    new_start = mapped_position(candidate, first["start"])
    if (new_start is not None and new_start > sentence["start"] and first["pos"] == "PROPN"
            and first["text"][0].isupper() and not first["text"].isupper()
            and candidate["context"][new_start].isupper()):
        readings = common_readings(first)
        evidence["capitalization"] = {"token": first["text"], "source_start": first["start"],
                                      "target_start": new_start, "common_readings": readings,
                                      "unknown_words_not_certified": True}
        if readings:
            reasons.append("capitalization_conflict")
    following = [t for t in tokens if t["start"] >= candidate["group"]["end"]]
    if following and following[0]["text"] == ",":
        prefix = []
        for token in following[1:4]:
            word = token["text"].lower()
            prefix.append(token["text"])
            if (word.startswith(("котор", "чь")) or word in {"чей", "чья", "чьё", "чье", "где", "куда", "откуда"}
                    or token["feats"].get("VerbForm") == "Part"):
                reasons.append("adjacent_modifier_left_behind")
                evidence["modifier"] = {"group_end": candidate["group"]["end"], "prefix": prefix,
                                        "marker_start": token["start"], "attachment_not_assumed_correct": True}
                break
            if token["pos"] != "ADP":
                break
    return {"reason_codes": reasons, "evidence": evidence, "semantic_guarantee": False}


def apply_checks(candidate, parsed, check):
    inspection = inspect_candidate(parsed, check, candidate)
    candidate["pre_quality_decision"] = {k: list(v) if isinstance(v, list) else v for k, v in candidate["decision"].items()}
    candidate["quality_check"] = inspection
    if inspection["reason_codes"]:
        d = candidate["decision"]
        if d["status"] == "ALLOW":
            d["status"] = "DEFER"
            # Drop the default "constraints passed" text of the former ALLOW.
            d["explanations"] = []
        for reason in inspection["reason_codes"]:
            if reason not in d["reason_codes"]:
                d["reason_codes"].append(reason)
                d["explanations"].append(EXPLANATIONS[reason])
    return candidate
