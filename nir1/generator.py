"""Conservative single-step generator. ALLOW is not a semantic guarantee."""
from functools import lru_cache

from scripts import audit_sberquad as engine
from nir1.quality import apply_checks, EXPLANATIONS

DISCOURSE = {"однако", "впрочем", "следовательно", "итак", "значит", "напротив",
             "например", "безусловно", "вероятно", "пожалуй", "конечно"}
REFERENCE_WORDS = {"он", "она", "оно", "они", "его", "её", "ее", "их", "себя",
                   "свой", "своя", "своё", "свои", "этот", "эта", "это", "эти",
                   "который", "которая", "которые"}
SAFE_LOWERCASE_POS = {"ADP", "ADV", "CCONJ", "SCONJ", "PART"}
HISTORICAL_FAMILIES = ("time_group_move", "argument_group_move")
KNOWN_FAMILIES = HISTORICAL_FAMILIES + ("source_group_move", "place_group_move", "adverbial_clause_swap")
MESSAGES = dict(engine.REASONS, **{
    "invalid_schema": "Нужны context/question и непустые согласованные списки ответов с целочисленными началами",
    "unsupported_unanswerable": "Вопрос без ответа не поддерживается текущими преобразованиями",
    "alternative_answer_unmappable": "Хотя бы одно эталонное вхождение разорвано или удалено преобразованием",
    "source_semantics_deferred": "Исходная QA-пара ранее отмечена как смыслово сомнительная",
    "unsupported_time_from": "Временная группа с «от» не поддержана: возможна дата документа",
    "multiple_direct_subjects": "У предиката несколько прямых подлежащих: разбор ненадёжен",
    "reference_group": "Перенос местоименной группы требует проверки отсылки",
    "discourse_marker": "Перенос затрагивает вводное слово или дискурсивный маркер",
    "uncertain_lowercase": "Нельзя надёжно отличить позиционную прописную букву от названия",
    "uncertain_capital": "Метка разбора и словарь расходятся в том, имя ли бывшее первое слово; регистр требует проверки",
    "unusual_spacing": "Соединение группы требует изменения неподдерживаемых пробелов",
    "output_annotation": "После переноса ответ не прошёл повторную проверку границ",
    "subtree_disagreement": "Парсеры по-разному определяют состав переносимой группы; требуется проверка",
    "clause_membership": "Перенос выходит за пределы клаузы, которой принадлежит группа",
    "predicate_block": "Позиция вставки разрывает сказуемое и его вспомогательные части или отрицание",
    "nonfinite_clause": "Перенос дополнения внутри причастного, деепричастного или инфинитивного оборота; порядок может стать неестественным",
    "relative_clause_left_behind": "За группой остаётся относительное придаточное, которое может потерять связь с ней",
    "numeral_adjacency": "После переноса числовая группа стоит вплотную к другому числу; чтение может стать неоднозначным",
    "sentence_initial_conjunction": "Предложение начинается с союза; вводная группа не может встать перед ним",
    "motion_verb_argument": "Группа места при глаголе движения может быть направлением или источником, а не обстоятельством",
    "place_apposition_left_behind": "За группой места остаётся уточняющая группа места через запятую; она может потерять связь",
    "correlative_word": "Главная часть начинается с соотносительного слова («то», «тогда»); перестановка потребовала бы его удалить",
    "clause_internal_punctuation": "Внутри переставляемых частей есть другая пунктуация; границы частей не подтверждены",
    "clause_pronoun": "В переставляемых частях есть местоимение; после перестановки может измениться, к чему оно относится",
    "clause_attachment": "Парсер отнёс придаточное к существительному, а не к сказуемому; обстоятельственное прочтение не подтверждено",
    "multiple_adverbial_clauses": "В предложении несколько придаточных; какое из них относится к главной части, не подтверждено",
})
MESSAGES.update(EXPLANATIONS)


class CachedParser:
    """In-process LRU cache; with disk (nir1.parse_cache.DiskParseCache) parses persist across runs."""

    def __init__(self, disk=None):
        parser = engine.Parser()
        self.disk = disk

        def parse(text):
            cached = disk.get(text) if disk is not None else None
            if cached is not None:
                return cached
            result = parser.parse(text)
            if disk is not None:
                disk.put(text, result)
            return result

        self.parse = lru_cache(maxsize=64)(parse)


def input_schema_ok(source):
    if not isinstance(source, dict):
        return False
    answers = source.get("answers")
    return (isinstance(source.get("context"), str) and bool(source["context"].strip())
            and isinstance(source.get("question"), str) and bool(source["question"].strip())
            and isinstance(answers, dict) and isinstance(answers.get("text"), list)
            and isinstance(answers.get("answer_start"), list)
            and len(answers["text"]) == len(answers["answer_start"]) > 0
            and all(isinstance(t, str) for t in answers["text"])
            and all(type(s) is int for s in answers["answer_start"]))


def decision(status, reasons):
    reasons = list(dict.fromkeys(reasons))
    defaults = {"ALLOW": ["Ограничения пройдены; сохранение смысла независимо не подтверждено"],
                "NO_CANDIDATE": ["Нет перемещаемой группы в пределах поддержанных правил"]}
    return {"status": status, "reason_codes": reasons,
            "explanations": [MESSAGES[r] for r in reasons] or defaults.get(status, [])}


def moved_off_start(source, sent, tokens, candidate):
    """Whether the first word of the sentence stops being first in the candidate (research/method.md §17.3), by its
    character map: _positions of the families with their own T, else the map of move_with_map."""
    positions = candidate.get("_positions")
    if positions is None:
        g = candidate["group"]
        moved = engine.move_with_map(source["context"], g["start"], g["end"], candidate["destination_original_offset"],
                                     sent["start"], tokens)
        if moved is None:
            return False
        positions = moved[1]
    text = candidate["context"]
    first = next((i for i in range(sent["start"], len(text)) if not text[i].isspace()), None)
    return positions.get(tokens[0]["start"]) != first


def additional_conditions(source, parsed, check, candidate):
    """Hard exclusion and abstention reasons; no automatic text repair."""
    g = candidate["group"]
    lookup = {t["id"]: t for t in parsed["tokens"]}
    sent = parsed["sentences"][check["sentence_index"]]
    tokens = [lookup[i] for i in sent["token_ids"]]
    group = [lookup[i] for i in g["token_ids"]]
    hard, uncertain = [], []
    if candidate["family"] == "time_group_move" and g["text"].split()[0].lower() == "от":
        hard.append("unsupported_time_from")
    subjects = [t for t in tokens if t["head_id"] == g["parent_id"] and t["rel"] in {"nsubj", "nsubj:pass"}]
    if len(subjects) > 1:
        uncertain.append("multiple_direct_subjects")
    # A whole clause (adverbial_clause_swap) is checked by its own clause_pronoun rule instead:
    # its group legitimately contains pronouns such as "того" in "после того как".
    if candidate["family"] != "adverbial_clause_swap" and any(
            t["pos"] == "PRON" or t["text"].lower() in REFERENCE_WORDS for t in group):
        uncertain.append("reference_group")
    dest = candidate["destination_original_offset"]
    crossed = [t for t in tokens if min(g["start"], dest) <= t["start"] < max(g["end"], dest)]
    if any(t["text"].lower() in DISCOURSE for t in crossed):
        uncertain.append("discourse_marker")
    for change in candidate["capitalization_changes"]:
        if change["from"].isupper() and change["to"].islower():
            token = next((t for t in tokens if t["start"] == change["source_index"]), None)
            if not token or token["pos"] not in SAFE_LOWERCASE_POS:
                uncertain.append("uncertain_lowercase")
    # research/method.md §17: the parser tag and the dictionary disagree on the formerly initial word.
    if tokens and engine.initial_word_case(tokens[0])[1] and moved_off_start(source, sent, tokens, candidate):
        uncertain.append("uncertain_capital")
    text = source["context"]
    # The inherited mover handles one ASCII space. Defer unusual boundaries.
    for offset in {g["start"], g["end"], dest}:
        left = offset
        while left > sent["start"] and text[left - 1].isspace():
            left -= 1
        right = offset
        while right < sent["stop"] and text[right].isspace():
            right += 1
        if text[left:right] and text[left:right] != " ":
            uncertain.append("unusual_spacing")
    return hard, uncertain


class Generator:
    def __init__(self, source_reviews=None, parser=None, parser_check="none", second_parser=None, candidates="first",
                 positions="start", families=HISTORICAL_FAMILIES, casing="strict"):
        if parser_check not in {"none", "subtree"}:
            raise ValueError("parser_check must be none or subtree")
        if candidates not in {"first", "all"}:
            raise ValueError("candidates must be first or all")
        self.candidates = candidates
        if positions not in {"start", "clause"}:
            raise ValueError("positions must be start or clause")
        self.positions = positions
        families = tuple(families)
        if not families or any(f not in KNOWN_FAMILIES for f in families) or len(set(families)) != len(families):
            raise ValueError(f"families must be distinct names from {KNOWN_FAMILIES}")
        self.families = families
        if casing not in {"strict", "lexicon"}:
            raise ValueError("casing must be strict or lexicon")
        self.casing = casing
        self.source_reviews = source_reviews or {}
        self._parser = parser
        self.parser_check = parser_check
        self._second_parser = second_parser

    def check_subtrees(self, source, parsed, check, candidates):
        """Apply the studied membership filter without changing proposed texts."""
        if self.parser_check == "none" or not candidates:
            return
        from nir1.second_parser import compare_group
        if self._second_parser is None:
            from nir1.udpipe_adapter import UDPipeParser
            self._second_parser = UDPipeParser()
        secondary = self._second_parser.parse(source["context"])
        fields = ("id", "start", "stop", "text")
        if ([tuple(t[f] for f in fields) for t in parsed["tokens"]]
                != [tuple(t[f] for f in fields) for t in secondary["tokens"]]):
            raise ValueError("Shared segmentation differs; subtree check aborted")
        ids = set(parsed["sentences"][check["sentence_index"]]["token_ids"])
        primary_tokens = [t for t in parsed["tokens"] if t["id"] in ids]
        secondary_tokens = [t for t in secondary["tokens"] if t["id"] in ids]
        for candidate in candidates:
            comparison = compare_group(candidate, primary_tokens, secondary_tokens)
            candidate["pre_parser_decision"] = candidate["decision"]
            candidate["parser_check"] = {"mode": "subtree", **comparison}
            if not comparison["subtree_agrees"] and candidate["decision"]["status"] == "ALLOW":
                candidate["decision"] = decision("DEFER", ["subtree_disagreement"])

    @property
    def parser(self):
        if self._parser is None:
            self._parser = CachedParser()
        return self._parser

    def generate(self, source):
        record = {"schema": "qa_transform",
                  "source": source, "source_sha256": engine.digest(engine.canonical(source)),
                  "semantic_validation": "NOT_INDEPENDENTLY_VALIDATED", "candidates": []}
        if isinstance(source, dict) and source.get("is_impossible") is True:
            record["decision"] = decision("DEFER", ["unsupported_unanswerable"])
            return record
        if not input_schema_ok(source):
            record["decision"] = decision("DEFER", ["invalid_schema"])
            return record
        review = self.source_reviews.get(record["source_sha256"])
        record["source_semantic_review"] = review or {"source_status": "UNREVIEWED", "independent": False}
        parsed = self.parser.parse(source["context"])
        checks = [engine.validate_answer(source["context"], text, start, parsed["tokens"], parsed["sentences"])
                  for text, start in zip(source["answers"]["text"], source["answers"]["answer_start"])]
        record["annotation_checks"] = [{"source_answer_index": i, **c} for i, c in enumerate(checks)]
        # Retain the historical first-answer anchoring; all other spans are protected.
        check = checks[0]
        record["input_check"] = check
        record["anchor_answer_index"] = 0
        if any(c["status"] != "ELIGIBLE" for c in checks):
            reasons = list(dict.fromkeys(r for c in checks for r in c["reasons"]))
            record["input_check"] = dict(check, status="DEFER", reasons=reasons)
            record["decision"] = decision("DEFER", reasons)
            return record
        if review and review.get("source_status") in {"REVIEW", "REJECT", "DEFER"}:
            record["decision"] = decision("DEFER", ["source_semantics_deferred"])
            return record
        if self.candidates == "all":
            from nir1.candidates import propose_all
            candidates, opportunities = propose_all(source, parsed, check, self.parser)
        else:
            candidates, opportunities = engine.propose(source, parsed, check, self.parser)
        if set(self.families) != set(HISTORICAL_FAMILIES):
            candidates = [c for c in candidates if c["family"] in self.families]
        for family in self.families:
            if family in HISTORICAL_FAMILIES:
                continue
            from nir1 import families as extra_families
            propose = {"source_group_move": extra_families.propose_source,
                       "place_group_move": extra_families.propose_place,
                       "adverbial_clause_swap": extra_families.propose_clause}[family]
            extra, opportunities[family] = propose(source, parsed, check, self.parser, self.candidates)
            known = {c["context_sha256"] for c in candidates}
            opportunities[family]["duplicates"] = sum(c["context_sha256"] in known for c in extra)
            candidates = candidates + [c for c in extra if c["context_sha256"] not in known]
        if self.positions == "clause":
            from nir1.candidates import add_positions
            candidates, opportunities["positions"] = add_positions(source, parsed, check, self.parser, candidates)
        record["opportunities"] = opportunities
        for candidate in candidates:
            base = candidate["decisions"]["local"]
            hard, uncertain = additional_conditions(source, parsed, check, candidate)
            # Extra insertion positions (--positions clause) carry their own locality checks.
            hard = list(candidate.get("position_check", {}).get("hard_reasons", [])) + hard
            uncertain = uncertain + list(candidate.get("position_check", {}).get("risk_reasons", []))
            # Families beyond the historical two (--families) carry their own checks.
            hard = hard + list(candidate.get("family_check", {}).get("hard_reasons", []))
            uncertain = uncertain + list(candidate.get("family_check", {}).get("risk_reasons", []))
            if self.casing == "lexicon" and "uncertain_lowercase" in uncertain:
                # --casing lexicon (З12а): a dictionary check may lift the strict casing deferral.
                from nir1.casing import lexicon_check
                candidate["casing_check"] = lexicon_check(candidate, parsed, check)
                if candidate["casing_check"]["lexicon_safe"]:
                    uncertain = [r for r in uncertain if r != "uncertain_lowercase"]
            reasons = list(base["reasons"]) + hard + uncertain
            output_check = None
            if candidate["answer"]["status"] == "MAPPED":
                new = self.parser.parse(candidate["context"])
                a = candidate["answer"]
                output_check = engine.validate_answer(candidate["context"], a["text"], a["start"], new["tokens"], new["sentences"])
                if output_check["status"] != "ELIGIBLE":
                    hard.append("output_annotation")
                    reasons.append("output_annotation")
            status = "REJECT" if base["status"] == "REJECT" or hard else "DEFER" if base["status"] == "REVIEW" or uncertain else "ALLOW"
            candidate["origin"] = "restricted_generator"
            candidate["decision"] = decision(status, reasons)
            candidate["output_check"] = output_check
            candidate["semantic_validation"] = "NOT_INDEPENDENTLY_VALIDATED"
            # Persist character provenance as contiguous runs, not guessed string matches.
            sent = parsed["sentences"][check["sentence_index"]]
            tokens = [t for t in parsed["tokens"] if t["id"] in sent["token_ids"]]
            g = candidate["group"]
            positions = candidate.pop("_positions", None)  # families with their own T supply the map
            if positions is None:
                moved = engine.move_with_map(source["context"], g["start"], g["end"], candidate["destination_original_offset"], sent["start"], tokens)
                positions = moved[1]
            candidate["character_map"] = compact_mapping(positions)
            candidate["mapped_answers"] = []
            for i, (text, start) in enumerate(zip(source["answers"]["text"], source["answers"]["answer_start"])):
                mapped = engine.transfer_answer(candidate["context"], positions, start, text)
                item = dict(mapped, source_answer_index=i, source_text=text, source_start=start)
                if mapped["status"] == "MAPPED":
                    transformed = self.parser.parse(candidate["context"])
                    item["output_check"] = engine.validate_answer(candidate["context"], mapped["text"], mapped["start"],
                                                                  transformed["tokens"], transformed["sentences"])
                candidate["mapped_answers"].append(item)
            annotation_reasons = []
            if any(a["status"] != "MAPPED" for a in candidate["mapped_answers"]):
                annotation_reasons.append("alternative_answer_unmappable")
            if any(a.get("output_check", {}).get("status") == "DEFER" for a in candidate["mapped_answers"]):
                annotation_reasons.append("output_annotation")
            # Preserve historical single-answer decisions/reasons.
            if len(checks) > 1 and annotation_reasons:
                candidate["decision"] = decision("REJECT", candidate["decision"]["reason_codes"] + annotation_reasons)
            candidate["answers"] = ({"text": [a["text"] for a in candidate["mapped_answers"]],
                                      "answer_start": [a["start"] for a in candidate["mapped_answers"]]}
                                     if all(a["status"] == "MAPPED" for a in candidate["mapped_answers"]) else None)
            candidate["source_sentence"] = sent
            apply_checks(candidate, parsed, check)
            record["candidates"].append(candidate)
        self.check_subtrees(source, parsed, check, candidates)
        statuses = {c["decision"]["status"] for c in candidates}
        status = "ALLOW" if "ALLOW" in statuses else "DEFER" if "DEFER" in statuses else "REJECT" if candidates else "NO_CANDIDATE"
        reasons = [r for c in candidates for r in c["decision"]["reason_codes"]] if status in {"DEFER", "REJECT"} else []
        record["decision"] = decision(status, reasons)
        return record


def compact_mapping(mapping):
    runs = []
    for old, new in sorted(mapping.items()):
        if runs and old == runs[-1]["source_end"] and new == runs[-1]["target_start"] + old - runs[-1]["source_start"]:
            runs[-1]["source_end"] += 1
        else:
            runs.append({"source_start": old, "source_end": old + 1, "target_start": new})
    return {"unit": "python_unicode_codepoint", "end_exclusive": True, "runs": runs,
            "unmapped_source": "deleted_join_whitespace", "unmapped_target": "inserted_join_whitespace"}
