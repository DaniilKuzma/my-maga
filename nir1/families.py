"""Additional rule families, enabled only through --families (PLAN.md, З9-З11).

source_group_move: an introductory source phrase ("по данным ...", "по словам ...",
"согласно ...") moves to the start of its sentence and is closed by a comma. Unlike the
historical families, T may delete or insert exactly one comma; every such edit is listed
in punctuation_changes and verified by scripts/check_qa_export.py (research/method.md §4, I6).
"""
from scripts import audit_sberquad as engine

SOURCE_NOUNS = {"данным", "словам", "мнению", "оценкам", "оценке", "сведениям", "сообщению", "сообщениям",
                "информации", "подсчётам", "подсчетам", "утверждению", "версии"}
QUOTES = {"«", "»", '"', "„", "“", "”"}
SENTENCE_END = {".", "!", "?", "…"}


def source_marker(token, lookup):
    """Head noun of a source phrase if this token is its marker preposition."""
    word = token["text"].lower()
    head = lookup.get(token["head_id"])
    if head is None or token["rel"] != "case":
        return None
    if word == "по" and head["text"].lower() in SOURCE_NOUNS:
        return head
    if word == "согласно" and head["pos"] in {"NOUN", "PROPN"}:
        return head
    return None


def rebuild(text, pieces):
    """pieces: list of (start, end) source ranges or (char, None) insertions -> text and origin list."""
    result = []
    for piece in pieces:
        if isinstance(piece[0], str):
            result.append((piece[0], None))
        else:
            result.extend((text[i], i) for i in range(*piece))
    return result


def move_source(text, begin, end, sent_start, sentence_tokens):
    """T for source_group_move. Returns (text, positions, capitalization, punctuation, layout) or a reason code."""
    first_char = next(i for i in range(sent_start, len(text)) if not text[i].isspace())
    if begin == first_char:
        return "already_initial"
    after = text[end] if end < len(text) else ""
    comma_before = begin >= sent_start + 2 and text[begin - 2:begin] == ", "
    if comma_before and after == "," and text[end + 1:end + 2] == " ":
        # "A, G, B" -> "G, A B": the comma after G moves with it, the comma before G is deleted.
        pieces = [(0, sent_start), (begin, end), (end, end + 2), (sent_start, begin - 2), (begin - 1, begin), (end + 2, len(text))]
        punctuation = [{"change": "deleted", "source_index": begin - 2, "char": ","}]
        layout = "comma_both_sides"
    elif comma_before and after in SENTENCE_END:
        # "A, G." -> "G, A.": the comma before G moves after it, no punctuation edit.
        pieces = [(0, sent_start), (begin, end), (begin - 2, begin), (sent_start, begin - 2), (end, len(text))]
        punctuation = []
        layout = "comma_before_final"
    elif begin > sent_start and text[begin - 1] == " " and text[begin - 2:begin - 1] not in {",", ""} and after in SENTENCE_END:
        # "A G." -> "G, A.": one comma is inserted after G.
        pieces = [(0, sent_start), (begin, end), (",", None), (begin - 1, begin), (sent_start, begin - 1), (end, len(text))]
        punctuation = None  # target index known after rebuild
        layout = "final_without_comma"
    else:
        return "source_context"
    result = rebuild(text, pieces)
    if punctuation is None:
        punctuation = [{"change": "inserted", "target_index": sent_start + (end - begin), "char": ","}]
    changed, positions, capitalization = recase(result, sent_start, sentence_tokens[0])
    return changed, positions, capitalization, punctuation, layout


def recase(result, sent_start, old_first):
    """Same case rule as move_with_map: lowercase a formerly initial common word, capitalize the new start."""
    capitalization = []
    for j, (ch, origin) in enumerate(result):
        if origin == old_first["start"]:
            acronym = len(old_first["text"]) > 1 and old_first["text"].isupper()
            lower = ch.lower()
            if old_first["pos"] != "PROPN" and not acronym and len(lower) == 1 and lower != ch:
                result[j] = (lower, origin)
                capitalization.append({"source_index": origin, "from": ch, "to": lower})
    ch, origin = result[sent_start]
    upper = ch.upper()
    if len(upper) == 1 and upper != ch:
        result[sent_start] = (upper, origin)
        capitalization.append({"source_index": origin, "from": ch, "to": upper})
    changed = "".join(ch for ch, _ in result)
    positions = {origin: i for i, (_, origin) in enumerate(result) if origin is not None}
    return changed, positions, capitalization


def propose_source(row, parsed, check, parser, select="first"):
    sent = parsed["sentences"][check["sentence_index"]]
    tokens = [t for t in parsed["tokens"] if t["id"] in sent["token_ids"]]
    lookup = {t["id"]: t for t in tokens}
    root = next((t for t in tokens if t["rel"] == "root"), None)
    opportunities = {"movable_groups": 0, "not_selected": 0, "already_initial": 0, "blocked_groups": []}
    if root is None:
        return [], opportunities
    complex_sentence = any(t["rel"] in engine.CLAUSE_RELS for t in tokens)
    pool = []
    for marker in tokens:
        head = source_marker(marker, lookup)
        if head is None or head["head_id"] not in lookup:
            continue
        parent = lookup[head["head_id"]]
        group = engine.subtree(tokens, head["id"])
        # Parsers attach the framing commas/brackets to the source noun; they are context, not group.
        while group and group[0]["pos"] == "PUNCT":
            group = group[1:]
        while group and group[-1]["pos"] == "PUNCT" and group[-1]["text"] not in QUOTES:
            group = group[:-1]
        if not group:
            continue
        begin, end = group[0]["start"], group[-1]["stop"]
        inside = [t for t in tokens if begin <= t["start"] < end]
        if group[0]["id"] != marker["id"] or [t["id"] for t in inside] != [t["id"] for t in group]:
            opportunities["blocked_groups"].append({"head": head["id"], "reason": "noncontiguous_group"})
            continue
        moved = move_source(row["context"], begin, end, sent["start"], tokens)
        if moved == "already_initial":
            opportunities["already_initial"] += 1
            continue
        if moved == "source_context":
            opportunities["blocked_groups"].append({"head": head["id"], "reason": "source_context"})
            continue
        pool.append((begin, head, parent, group, moved))
    pool.sort(key=lambda item: item[0])
    opportunities["movable_groups"] = len(pool)
    if select == "first":
        opportunities["not_selected"] = max(0, len(pool) - 1)
        pool = pool[:1]
    proposals = []
    for rank, (begin, head, parent, group, (text, positions, capitalization, punctuation, layout)) in enumerate(pool):
        end = group[-1]["stop"]
        common, family_hard = [], []
        # Quotation marks inside a title are allowed; any other punctuation is not.
        if any(t["pos"] == "PUNCT" and t["text"] not in QUOTES for t in group):
            common.append("group_punctuation")
        if parent["id"] != root["id"]:
            common.append("different_clause")
        # Crossed: everything between the sentence start and the group, except the comma handled by T.
        crossed = [t for t in tokens if t["start"] < begin and not (layout != "final_without_comma"
                                                                    and t["stop"] == begin - 1 and t["text"] == ",")]
        if any(t["text"] in {",", ";", ":", "—", "(", ")", "«", "»", '"'} for t in crossed):
            common.append("crossed_boundary")
        if any(t["text"].lower() in engine.FOCUS for t in crossed):
            common.append("focus_scope")
        if tokens[0]["pos"] in {"CCONJ", "SCONJ"} or tokens[0]["rel"] in {"cc", "mark"}:
            family_hard.append("sentence_initial_conjunction")
        answer = engine.transfer_answer(text, positions, int(row["answers"]["answer_start"][0]), row["answers"]["text"][0])
        if answer["status"] != "MAPPED":
            common.append("answer_transfer")
        reparsed = parser.parse(text)
        by_start = {t["start"]: t for t in reparsed["tokens"]}
        new_head = by_start.get(positions.get(head["start"]))
        new_parent = by_start.get(positions.get(parent["start"]))
        # The relation of a parenthetical source varies (obl/parataxis); only the attachment is compared.
        agrees = bool(new_head and new_parent and new_head["head_id"] == new_parent["id"])
        proposal = {"family": "source_group_move", "origin": "automatic_exploratory_proposal_not_validated_test",
                    "group": {"head_id": head["id"], "text": row["context"][begin:end], "start": begin, "end": end,
                              "token_ids": [t["id"] for t in group], "relation": head["rel"], "parent_id": parent["id"]},
                    "destination_original_offset": sent["start"], "context": text, "context_sha256": engine.digest(text),
                    "answer": answer, "capitalization_changes": capitalization, "punctuation_changes": punctuation,
                    "group_token_mapping": [{"id": t["id"], "original_start": t["start"], "new_start": positions.get(t["start"])}
                                            for t in group],
                    "reparse": {"group_attachment_agrees": agrees, "group_head": new_head, "expected_parent": new_parent},
                    "decisions": engine.decisions(common, complex_sentence, agrees),
                    "family_check": {"hard_reasons": family_hard, "risk_reasons": [], "layout": layout},
                    "_positions": positions}
        if select == "all":
            proposal["family_rank"] = rank
        proposals.append(proposal)
    return proposals, opportunities


# ---------------------------------------------------------------------------
# place_group_move (PLAN.md, З10): a locative adverbial moves to the sentence start,
# or before the predicate if it already opens the sentence. T is the historical
# move_with_map (no punctuation edits); P reuses build_proposal and adds a risk check
# for motion verbs, whose locative may be a direction/source argument, not a setting.

PLACE_PREPOSITIONS = {"в": "Loc", "во": "Loc", "на": "Loc", "у": "Gen", "около": "Gen", "возле": "Gen",
                      "из": "Gen", "под": "Ins", "над": "Ins"}
PLACE_NOUNS = {"город", "столица", "страна", "деревня", "село", "посёлок", "поселок", "станица", "провинция",
               "штат", "губерния", "республика", "королевство", "остров", "полуостров", "архипелаг", "берег",
               "побережье", "территория", "окрестность", "пригород", "север", "юг", "восток", "запад",
               "музей", "храм", "собор", "церковь", "монастырь", "дворец", "замок", "крепость", "здание", "дом",
               "улица", "площадь", "парк", "сад", "театр", "порт", "гавань", "море", "океан", "река", "озеро",
               "гора", "горы", "долина", "пустыня", "лес", "степь", "континент", "материк", "залив", "пролив"}
# Also abstract ("в области физики"): a place only with a capitalized modifier ("в Московской области").
AMBIGUOUS_PLACE_NOUNS = {"область", "край", "округ", "район", "регион", "центр"}
PROPER_PLACE = {"Geox"}
MOTION_VERBS = {"идти", "ходить", "ехать", "ездить", "приехать", "уехать", "переехать", "поехать", "пойти",
                "прийти", "уйти", "вернуться", "возвратиться", "прибыть", "отправиться", "отправить", "двинуться",
                "бежать", "сбежать", "эмигрировать", "иммигрировать", "лететь", "прилететь", "улететь", "плыть",
                "приплыть", "войти", "въехать", "выехать", "выйти", "перебраться", "переселиться", "перевезти",
                "перенести", "доставить", "привезти", "вывезти", "пройти", "прибывать", "возвращаться",
                "переезжать", "приезжать", "уезжать", "перемещаться", "переместиться", "направиться", "выслать",
                "сослать", "бросить", "поместить", "положить", "поставить"}


def normal_form(word):
    from nir1.quality import analyzer
    return analyzer().parse(word.lower())[0].normal_form


def geographic(token):
    """A capitalised word with a geographic-name reading (lowercase «мае», «сланцев» are not names)."""
    from nir1.quality import analyzer
    if not token["text"][:1].isupper():
        return False
    return any(p.tag.grammemes & PROPER_PLACE for p in analyzer().parse(token["text"]))


def place_group(group, head, tokens):
    """Locative adverbial: preposition + case + a place noun or a geographic name."""
    if head["rel"] != "obl" or head["pos"] not in {"NOUN", "PROPN"} or engine.temporal_group(group, head):
        return False
    if head["feats"].get("Animacy") == "Anim":  # a place is inanimate: «у Отцов Церкви» is not a location
        return False
    case = [t for t in group if t["head_id"] == head["id"] and t["rel"] == "case"]
    if len(case) != 1 or group[0]["id"] != case[0]["id"]:
        return False
    if PLACE_PREPOSITIONS.get(case[0]["text"].lower()) != head["feats"].get("Case"):
        return False
    lemma = normal_form(head["text"])
    if lemma in PLACE_NOUNS or geographic(head):
        return True
    modifiers = [t for t in group if t["head_id"] == head["id"] and t["rel"] in {"amod", "nmod", "flat:name"}]
    return lemma in AMBIGUOUS_PLACE_NOUNS and any(t["text"][:1].isupper() or geographic(t) for t in modifiers)


def propose_place(row, parsed, check, parser, select="first"):
    from nir1.candidates import build_proposal, sentence_structure, sentence_tokens
    sent, tokens = sentence_tokens(parsed, check)
    lookup = {t["id"]: t for t in tokens}
    root, _, complex_sentence = sentence_structure(tokens)
    opportunities = {"movable_groups": 0, "not_selected": 0, "blocked_groups": []}
    if root is None:
        return [], opportunities
    pool = []
    for token in tokens:
        if token["head_id"] not in lookup or token["pos"] == "PRON":
            continue
        parent = lookup[token["head_id"]]
        if parent["pos"] not in {"VERB", "AUX", "ADJ"}:
            continue
        group = engine.subtree(tokens, token["id"])
        if not place_group(group, token, tokens):
            continue
        begin, end = group[0]["start"], group[-1]["stop"]
        inside = [t for t in tokens if begin <= t["start"] < end]
        if {t["id"] for t in inside} != {t["id"] for t in group}:
            opportunities["blocked_groups"].append({"head": token["id"], "reason": "noncontiguous_group"})
            continue
        for dest in [sent["start"], parent["start"]]:
            moved = engine.move_with_map(row["context"], begin, end, dest, sent["start"], tokens)
            if moved is not None:
                pool.append((begin, token["start"], end, dest, token, parent, group, moved))
                break
    pool.sort(key=lambda item: (item[0], item[1]))
    opportunities["movable_groups"] = len(pool)
    if select == "first":
        opportunities["not_selected"] = max(0, len(pool) - 1)
        pool = pool[:1]
    proposals = []
    for rank, item in enumerate(pool):
        proposal = build_proposal(row, tokens, root, complex_sentence, parser, "place_group_move", item)
        risks = ["motion_verb_argument"] if normal_form(item[5]["text"]) in MOTION_VERBS else []
        # "в Южной Швеции, в провинции Смоланд": a clarifying place phrase stays behind (ranks 1-500, З10).
        following = [t for t in tokens if t["start"] >= item[2]]
        if len(following) > 1 and following[0]["text"] == "," and following[1]["text"].lower() in PLACE_PREPOSITIONS:
            risks.append("place_apposition_left_behind")
        proposal["family_check"] = {"hard_reasons": [], "risk_reasons": risks}
        if select == "all":
            proposal["family_rank"] = rank
        proposals.append(proposal)
    return proposals, opportunities



# ---------------------------------------------------------------------------
# adverbial_clause_swap (PLAN.md, З11): an adverbial clause and its main clause change
# places. Only "M, S." <-> "S, M." sentences are supported; the boundary comma moves,
# so there are no punctuation edits. Any doubt gives DEFER.

CLAUSE_MARKS = {"когда", "если", "пока", "хотя", "поскольку", "чтобы"}
CORRELATIVES = {"то", "тогда", "так", "поэтому", "потому"}


def clause_mark(head, tokens):
    """The subordinating conjunction of a clause headed by head, if it is supported."""
    marks = [t for t in tokens if t["head_id"] == head["id"] and t["rel"] == "mark"]
    if len(marks) != 1:
        return None
    word = marks[0]["text"].lower()
    if word in CLAUSE_MARKS:
        return word
    following = next((t for t in tokens if t["start"] > marks[0]["start"]), None)
    if word == "так" and following is not None and following["text"].lower() == "как":
        return "так как"
    return None


def clause_heads(tokens, root):
    """(head, mark, attachment) for adverbial clauses; relative-looking readings are kept with a risk."""
    found = []
    for token in tokens:
        if token["rel"] == "advcl" and token["head_id"] == root["id"]:
            mark = clause_mark(token, tokens)
            if mark:
                found.append((token, mark, "advcl"))
        elif token["rel"] in {"acl", "acl:relcl"}:
            # "договор, когда вернулся": the parser may read a postposed adverbial clause as relative.
            mark = clause_mark(token, tokens)
            if mark:
                found.append((token, mark, "relative_reading"))
        elif token["rel"] == "obl" and token["head_id"] == root["id"] and token["text"].lower() == "того":
            # "После того как X, Y": parsed as obl "того" with a clause child marked "как".
            children = [t for t in tokens if t["head_id"] == token["id"]]
            introduced = any(t["rel"] == "case" and t["text"].lower() == "после" for t in children)
            clause = [t for t in children if t["rel"] in {"acl", "advcl"}
                      and any(m["head_id"] == t["id"] and m["rel"] == "mark" and m["text"].lower() == "как" for m in tokens)]
            if introduced and clause:
                found.append((token, "после того как", "advcl"))
    return found


def propose_clause(row, parsed, check, parser, select="first"):
    from nir1.candidates import sentence_structure, sentence_tokens
    from nir1.generator import REFERENCE_WORDS
    sent, tokens = sentence_tokens(parsed, check)
    lookup = {t["id"]: t for t in tokens}
    root, _, complex_sentence = sentence_structure(tokens)
    opportunities = {"movable_groups": 0, "not_selected": 0, "blocked_groups": []}
    if root is None or not tokens or tokens[-1]["text"] not in SENTENCE_END:
        return [], opportunities
    text = row["context"]
    ss, fe = sent["start"], tokens[-1]["start"]
    heads = clause_heads(tokens, root)
    pool = []
    for head, mark, attachment in heads:
        clause = engine.subtree(tokens, head["id"])
        while clause and clause[0]["pos"] == "PUNCT":
            clause = clause[1:]
        while clause and clause[-1]["pos"] == "PUNCT":
            clause = clause[:-1]
        begin, end = clause[0]["start"], clause[-1]["stop"]
        inside = [t for t in tokens if begin <= t["start"] < end]
        if [t["id"] for t in inside] != [t["id"] for t in clause] or not clause[0]["text"].lower().startswith(mark.split()[0]):
            opportunities["blocked_groups"].append({"head": head["id"], "reason": "noncontiguous_group"})
            continue
        if begin == ss and text[end:end + 2] == ", " and end + 2 < fe:
            layout, dest = "clause_first", fe
            main = [t for t in tokens if end + 2 <= t["start"] < fe]
            pieces = [(0, ss), (end + 2, fe), (end, end + 2), (ss, end), (fe, len(text))]
        elif end == fe and begin - 2 > ss and text[begin - 2:begin] == ", ":
            layout, dest = "clause_last", ss
            main = [t for t in tokens if ss <= t["start"] < begin - 2]
            pieces = [(0, ss), (begin, end), (begin - 2, begin), (ss, begin - 2), (fe, len(text))]
        else:
            opportunities["blocked_groups"].append({"head": head["id"], "reason": "clause_layout"})
            continue
        moved = recase(rebuild(text, pieces), ss, tokens[0])
        pool.append((begin, head, mark, attachment, clause, main, layout, dest, moved))
    pool.sort(key=lambda item: item[0])
    opportunities["movable_groups"] = len(pool)
    if select == "first":
        opportunities["not_selected"] = max(0, len(pool) - 1)
        pool = pool[:1]
    proposals = []
    for rank, (begin, head, mark, attachment, clause, main, layout, dest, (new_text, positions, capitalization)) in enumerate(pool):
        end = clause[-1]["stop"]
        common, hard, risks = [], [], []
        answer = engine.transfer_answer(new_text, positions, int(row["answers"]["answer_start"][0]), row["answers"]["text"][0])
        if answer["status"] != "MAPPED":
            common.append("answer_transfer")
        first_main = main[0]
        if first_main["text"].lower() in CORRELATIVES:
            hard.append("correlative_word")
        if first_main["pos"] == "CCONJ" or first_main["rel"] == "cc":
            hard.append("sentence_initial_conjunction")
        boundary = {t["id"] for t in tokens if t["text"] == "," and t["stop"] in {begin - 1, end + 1}}
        if any(t["pos"] == "PUNCT" and t["id"] not in boundary for t in clause + main):
            risks.append("clause_internal_punctuation")
        # Swapping clauses turns anaphora into cataphora and back: "Когда он вернулся, Иван ...".
        if any(t["text"].lower() in REFERENCE_WORDS or (t["pos"] == "PRON" and t["feats"].get("Person") == "3")
               for t in clause + main):
            risks.append("clause_pronoun")
        if attachment == "relative_reading":
            risks.append("clause_attachment")
        if len(heads) > 1:
            risks.append("multiple_adverbial_clauses")
        reparsed = parser.parse(new_text)
        by_start = {t["start"]: t for t in reparsed["tokens"]}
        new_head = by_start.get(positions.get(head["start"]))
        parent = lookup[head["head_id"]]
        new_parent = by_start.get(positions.get(parent["start"]))
        agrees = bool(new_head and new_parent and new_head["head_id"] == new_parent["id"] and new_head["rel"] == head["rel"])
        proposal = {"family": "adverbial_clause_swap", "origin": "automatic_exploratory_proposal_not_validated_test",
                    "group": {"head_id": head["id"], "text": text[begin:end], "start": begin, "end": end,
                              "token_ids": [t["id"] for t in clause], "relation": head["rel"], "parent_id": root["id"]},
                    "destination_original_offset": dest, "context": new_text, "context_sha256": engine.digest(new_text),
                    "answer": answer, "capitalization_changes": capitalization,
                    "group_token_mapping": [{"id": t["id"], "original_start": t["start"], "new_start": positions.get(t["start"])}
                                            for t in clause],
                    "reparse": {"group_attachment_agrees": agrees, "group_head": new_head, "expected_parent": new_parent},
                    "decisions": engine.decisions(common, complex_sentence, agrees),
                    "family_check": {"hard_reasons": hard, "risk_reasons": risks, "layout": layout, "mark": mark},
                    "_positions": positions}
        if select == "all":
            proposal["family_rank"] = rank
        proposals.append(proposal)
    return proposals, opportunities
