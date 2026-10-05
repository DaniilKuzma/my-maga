"""Reproducible corpus audit; candidate proposals are NOT validated QA tests.

Run: python scripts/audit_sberquad.py
All original source fields are retained. Semantic reviews live separately and
are bound to source/candidate hashes. No training or QA inference is performed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from functools import lru_cache
import re
import sys

REVISION = "deb870ee29b280657470f2c3851e9b23899fdbc3"
DATASET = "kuznetsoffandrey/sberquad"
SEED = "nir1-pilot-2026-09-20"
ROOT = Path(__file__).resolve().parents[1]
URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/sberquad/train-00000-of-00001.parquet"
CLAUSE_RELS = {"acl", "acl:relcl", "advcl", "ccomp", "xcomp", "parataxis"}
FOCUS = {"только", "лишь", "даже", "именно", "не", "ни"}
MONTHS = {"января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября", "декабря"}
TIME_WORDS = {"год", "года", "году", "годах", "годы", "годов", "век", "века", "веке", "веков", "вчера", "сегодня", "завтра", "ранее", "позднее"}
REASONS = {
    "invalid_bounds": "Координаты вне допустимых границ",
    "text_mismatch": "Ответ не совпадает с исходной подстрокой",
    "inside_token": "Граница ответа находится внутри токена",
    "not_single_sentence": "Ответ не расположен целиком в одном предложении",
    "empty_answer": "Пустой ответ",
    "noncontiguous_group": "Поддерево группы не образует непрерывного фрагмента",
    "group_punctuation": "Перенос сложной группы с пунктуацией не поддержан",
    "complex_sentence": "Консервативный запрет на сложное предложение",
    "different_clause": "Предикат группы не является корнем предложения; локальность переноса не подтверждена",
    "crossed_boundary": "Перенос пересекает пунктуационную границу",
    "focus_scope": "Перенос затрагивает частицу или её область действия",
    "answer_transfer": "Исходный ответ невозможно перенести непрерывно без изменения состава",
    "morphology": "Недостаточно надёжные падежные признаки для перестановки аргумента",
    "parser_disagreement": "Повторный разбор изменил привязку или тип связи группы",
}


def digest(value):
    if isinstance(value, str):
        value = value.encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(text, encoding="utf-8", newline="\n")
    pending.replace(path)


def select_rows(rows, count=50):
    groups = defaultdict(list)
    for row in rows:
        groups[row["context"]].append(row)
    contexts = sorted(groups, key=lambda x: (digest(SEED + "\n" + x), x))[:count]
    selected = [min(groups[c], key=lambda r: (int(r["id"]), canonical(r))) for c in contexts]
    return selected, len(groups)


def validate_answer(context, answer, start, tokens, sentences):
    end = start + len(answer)
    bounds = 0 <= start <= end <= len(context)
    exact = bounds and context[start:end] == answer
    left = start + len(answer) - len(answer.lstrip())
    right = end - (len(answer) - len(answer.rstrip()))
    token_aligned = exact and left in {t["start"] for t in tokens} and right in {t["stop"] for t in tokens}
    containing = [i for i, s in enumerate(sentences) if s["start"] <= left < right <= s["stop"]] if exact else []
    reasons = []
    if not answer.strip():
        reasons.append("empty_answer")
    if not bounds:
        reasons.append("invalid_bounds")
    if not exact:
        reasons.append("text_mismatch")
    if exact and not token_aligned:
        reasons.append("inside_token")
    if exact and len(containing) != 1:
        reasons.append("not_single_sentence")
    return {"bounds_valid": bounds, "exact_match": exact,
            "token_boundaries_valid": bool(token_aligned), "single_sentence": len(containing) == 1,
            "sentence_index": containing[0] if len(containing) == 1 else None,
            "exact_occurrences": len(list(re.finditer(f"(?={re.escape(answer)})", context))) if answer else 0,
            "surrounding_whitespace": answer != answer.strip(),
            "status": "ELIGIBLE" if not reasons else "DEFER", "reasons": reasons}


class Parser:
    def __init__(self):
        from natasha import Segmenter, NewsEmbedding, NewsMorphTagger, NewsSyntaxParser
        self.segmenter = Segmenter()
        emb = NewsEmbedding()
        self.morph = NewsMorphTagger(emb)
        self.syntax = NewsSyntaxParser(emb)

    def parse(self, text):
        from natasha import Doc
        doc = Doc(text)
        doc.segment(self.segmenter)
        doc.tag_morph(self.morph)
        doc.parse_syntax(self.syntax)
        return {"tokens": [{"id": t.id, "text": t.text, "start": t.start, "stop": t.stop,
                            "pos": t.pos, "feats": t.feats, "head_id": t.head_id, "rel": t.rel} for t in doc.tokens],
                "sentences": [{"start": s.start, "stop": s.stop, "text": s.text,
                               "token_ids": [t.id for t in s.tokens]} for s in doc.sents]}


def subtree(tokens, head):
    ids = {head}
    while True:
        updated = ids | {t["id"] for t in tokens if t["head_id"] in ids}
        if updated == ids:
            return [t for t in tokens if t["id"] in ids]
        ids = updated


@lru_cache(maxsize=None)
def dictionary_kind(word):
    """'common' or 'proper' when every reading of the word known to the pymorphy3 dictionary is common, or every one is
    proper (a grammeme Name, Surn, Patr, Geox, Orgn or Trad, nir1/quality.py::PROPER_TAGS as in nir1/casing.py); None
    when the dictionary does not know the word or has readings of both kinds."""
    from nir1.quality import PROPER_TAGS, analyzer
    known = [p for p in analyzer().parse(word) if p.is_known]
    proper = [bool(p.tag.grammemes & PROPER_TAGS) for p in known]
    if known and not any(proper):
        return "common"
    if known and all(proper):
        return "proper"
    return None


def initial_word_case(token):
    """(lower, uncertain) for a formerly initial word that stops being first (research/method.md §17.2). An acronym or
    a word of fewer than two letters: as before (lowered unless PROPN or an acronym). PROPN with only common readings in
    the dictionary: lowered, uncertain. No PROPN tag with only proper readings: the capital kept, uncertain. Otherwise
    as before. `uncertain` gives the code uncertain_capital (nir1/generator.py::additional_conditions)."""
    text, propn = token["text"], token["pos"] == "PROPN"
    acronym = len(text) > 1 and text.isupper()
    before = not propn and not acronym
    if acronym or sum(ch.isalpha() for ch in text) < 2:
        return before, False
    kind = dictionary_kind(text)
    if propn and kind == "common":
        return True, True
    if not propn and kind == "proper":
        return False, True
    return before, False


def move_with_map(text, begin, end, destination, sent_start, sentence_tokens):
    """Move exact text with character provenance; only boundary spaces are rebuilt."""
    if begin <= destination <= end:
        return None
    cut_start, cut_end = begin, end
    if end < len(text) and text[end] == " ":
        cut_end += 1
    elif begin > sent_start and text[begin - 1] == " ":
        cut_start -= 1
    if cut_start <= destination <= cut_end:
        return None
    source = [(ch, i) for i, ch in enumerate(text)]
    group = source[begin:end]
    rest = source[:cut_start] + source[cut_end:]
    at = destination - (cut_end - cut_start if destination > cut_end else 0)
    result = rest[:at] + group + [(" ", None)] + rest[at:]
    # Lower or keep a formerly initial word by the casing rule (initial_word_case, research/method.md §17).
    old_first = sentence_tokens[0]
    new_first_origin = next((origin for ch, origin in result[sent_start:] if not ch.isspace()), None)
    capitalization = []
    for j, (ch, origin) in enumerate(result):
        if origin == old_first["start"] and new_first_origin != origin:
            if initial_word_case(old_first)[0]:
                lower = ch.lower()
                if len(lower) == 1 and lower != ch:
                    result[j] = (lower, origin)
                    capitalization.append({"source_index": origin, "from": ch, "to": lower})
    for j in range(sent_start, len(result)):
        ch, origin = result[j]
        if not ch.isspace():
            upper = ch.upper()
            if len(upper) == 1 and upper != ch:
                result[j] = (upper, origin)
                capitalization.append({"source_index": origin, "from": ch, "to": upper})
            break
    changed = "".join(ch for ch, _ in result)
    if changed == text:
        return None
    positions = {origin: i for i, (_, origin) in enumerate(result) if origin is not None}
    return changed, positions, capitalization


def transfer_answer(text, positions, old_start, old_answer):
    mapped = [positions.get(i) for i in range(old_start, old_start + len(old_answer))]
    if not mapped or any(i is None for i in mapped):
        return {"status": "UNMAPPABLE", "reason": "deleted_boundary_or_character"}
    if mapped != list(range(mapped[0], mapped[0] + len(mapped))):
        return {"status": "UNMAPPABLE", "reason": "answer_not_contiguous_or_reordered"}
    start, end = mapped[0], mapped[-1] + 1
    return {"status": "MAPPED", "text": text[start:end], "start": start, "end": end}


def temporal_group(group, head):
    words = {t["text"].lower() for t in group}
    # A date nested inside a recipient/name does not make that whole phrase temporal.
    head_word = head["text"].lower()
    return (head_word in TIME_WORDS | MONTHS or
        (head_word in {"период", "периоде"} and bool(words & TIME_WORDS)) or
        (bool(re.fullmatch(r"(?:[1-9]|[12]\d|3[01])", head_word)) and bool(words & MONTHS)) or (
        bool(re.fullmatch(r"(?:1\d{3}|20\d{2})", head_word)) and
        bool(words & {"в", "к", "с", "до", "после"}) and
        any(re.fullmatch(r"(?:1\d{3}|20\d{2})", w) for w in words)))


def decisions(common, complex_sentence, parser_matches):
    result = {}
    for name, extra in [("conservative", ["complex_sentence"] if complex_sentence else []), ("local", [])]:
        reasons = list(dict.fromkeys(common + extra))
        status = "REJECT" if reasons else "ELIGIBLE"
        if not reasons and not parser_matches:
            status, reasons = "REVIEW", ["parser_disagreement"]
        result[name] = {"status": status, "reasons": reasons,
                        "explanation": [REASONS[r] for r in reasons] or ["Структурные условия пройдены; смысл не подтверждён"]}
    return result


def propose(row, parsed, check, parser):
    sent = parsed["sentences"][check["sentence_index"]]
    tokens = [t for t in parsed["tokens"] if t["id"] in sent["token_ids"]]
    lookup = {t["id"]: t for t in tokens}
    root = next((t for t in tokens if t["rel"] == "root"), None)
    if root is None:
        return [], {"parse_error": "missing_root"}
    clause_heads = [t for t in tokens if t["rel"] in CLAUSE_RELS or (
        t["rel"] == "conj" and t["pos"] in {"VERB", "AUX", "ADJ"})]
    complex_sentence = bool(clause_heads) or any(t["text"] == ";" for t in tokens)
    pools = {"time_group_move": [], "argument_group_move": []}
    blocked = []
    for token in tokens:
        family = "argument_group_move" if token["rel"] in {"nsubj", "obj"} else "time_group_move" if token["rel"] in {"obl", "advmod"} else None
        if family is None or token["head_id"] not in lookup:
            continue
        parent = lookup[token["head_id"]]
        if parent["pos"] not in {"VERB", "AUX", "ADJ"}:
            continue
        group = subtree(tokens, token["id"])
        if family == "time_group_move" and not temporal_group(group, token):
            continue
        begin, end = group[0]["start"], group[-1]["stop"]
        inside = [t for t in tokens if begin <= t["start"] < end]
        if {t["id"] for t in inside} != {t["id"] for t in group}:
            blocked.append({"family": family, "head": token["id"], "reason": "noncontiguous_group"})
            continue
        destinations = [sent["start"]] + ([parent["start"]] if family == "time_group_move" else [])
        for dest in destinations:
            moved = move_with_map(row["context"], begin, end, dest, sent["start"], tokens)
            if moved is not None:
                pools[family].append((begin, token["start"], end, dest, token, parent, group, moved))
                break
    proposals, counts, seen = [], {}, set()
    for family, pool in pools.items():
        pool.sort(key=lambda item: (item[0], item[1]))
        counts[family] = {"movable_groups": len(pool), "not_selected": max(0, len(pool) - 1)}
        if not pool:
            continue
        begin, _, end, dest, token, parent, group, (text, mapping, capitalization) = pool[0]
        text_hash = digest(text)
        if text_hash in seen:
            counts[family]["duplicate_candidate"] = True
            continue
        seen.add(text_hash)
        common = []
        if any(t["pos"] == "PUNCT" for t in group):
            common.append("group_punctuation")
        if parent["id"] != root["id"]:
            common.append("different_clause")
        crossed = [t for t in tokens if min(begin, dest) <= t["start"] < max(end, dest)]
        if any(t["text"] in {",", ";", ":", "—", "(", ")", "«", "»", '"'} and t not in group for t in crossed):
            common.append("crossed_boundary")
        if any(t["text"].lower() in FOCUS for t in crossed):
            common.append("focus_scope")
        if family == "argument_group_move" and token["feats"].get("Case") != {"nsubj": "Nom", "obj": "Acc"}[token["rel"]]:
            common.append("morphology")
        answer = transfer_answer(text, mapping, int(row["answers"]["answer_start"][0]), row["answers"]["text"][0])
        if answer["status"] != "MAPPED":
            common.append("answer_transfer")
        reparsed = parser.parse(text)
        by_start = {t["start"]: t for t in reparsed["tokens"]}
        new_head = by_start.get(mapping.get(token["start"]))
        new_parent = by_start.get(mapping.get(parent["start"]))
        agrees = bool(new_head and new_parent and new_head["head_id"] == new_parent["id"] and new_head["rel"] == token["rel"])
        proposals.append({"family": family, "origin": "automatic_exploratory_proposal_not_validated_test",
                          "group": {"head_id": token["id"], "text": row["context"][begin:end], "start": begin, "end": end,
                                    "token_ids": [t["id"] for t in group], "relation": token["rel"], "parent_id": parent["id"]},
                          "destination_original_offset": dest, "context": text, "context_sha256": text_hash,
                          "answer": answer, "capitalization_changes": capitalization,
                          "group_token_mapping": [{"id": t["id"], "original_start": t["start"], "new_start": mapping.get(t["start"])} for t in group],
                          "reparse": {"group_attachment_agrees": agrees,
                                      "group_head": new_head, "expected_parent": new_parent},
                          "decisions": decisions(common, complex_sentence, agrees)})
    return proposals, {"complex_sentence_proxy": complex_sentence, "clause_heads": [t["id"] for t in clause_heads],
                       "counts": counts, "blocked_groups": blocked}


def attach_review(record, reviews):
    review = reviews.get(str(record["source"]["id"]))
    if review is None:
        record["analytical_review"] = {"status": "PENDING", "independent": False}
        for candidate in record["candidates"]:
            candidate["analytical_review"] = {"status": "PENDING", "independent": False}
        return
    if review["source_sha256"] != record["source_sha256"]:
        raise ValueError(f"Stale source review: {record['source']['id']}")
    record["analytical_review"] = {k: v for k, v in review.items() if k != "candidates"}
    for candidate in record["candidates"]:
        item = review.get("candidates", {}).get(candidate["family"])
        if item:
            if item["context_sha256"] != candidate["context_sha256"]:
                raise ValueError(f"Stale candidate review: {record['source']['id']} {candidate['family']}")
            candidate["analytical_review"] = item
        else:
            candidate["analytical_review"] = {"status": "PENDING", "independent": False}


def source_disposition(record):
    if record["input_check"]["status"] == "DEFER":
        return "DEFER_INPUT"
    semantic = record["analytical_review"].get("source_status")
    if semantic in {"REJECT", "REVIEW", "DEFER"}:
        return "DEFER_SEMANTICS"
    return "PRELIMINARY_ONLY" if semantic == "PLAUSIBLE" else "PENDING_SEMANTICS"


def summary_tables(records):
    candidates = [c for r in records for c in r["candidates"]]
    checks = Counter(code for r in records for code in r["input_check"]["reasons"])
    source_states = Counter(r["source_disposition"] for r in records)
    repeats = sum(r["input_check"]["exact_occurrences"] > 1 for r in records)
    spaces = sum(r["input_check"]["surrounding_whitespace"] for r in records)
    unused = sum(p["not_selected"] for r in records for p in r["opportunities"].get("counts", {}).values())
    duplicates = sum(bool(p.get("duplicate_candidate")) for r in records for p in r["opportunities"].get("counts", {}).values())
    lines = ["## Сводные проверки", "",
             f"Причины структурного отказа (могут пересекаться): `{dict(sorted(checks.items()))}`. Отрицательные координаты: {sum(r['source']['answers']['answer_start'][0] < 0 for r in records)}. Несколько точных вхождений ответа: {repeats}; пробелы по краям ответа: {spaces}.", "",
             f"Решение по исходным примерам: `{dict(sorted(source_states.items()))}`. DEFER_SEMANTICS дополнительно откладывает структурно корректные пары с сомнительным смыслом. PRELIMINARY_ONLY означает только предварительную оценку ассистента, не разрешение автоматически использовать пару как проверенный тест.", "",
             f"Дополнительные перемещаемые группы, не рассмотренные из-за лимита одной на семью: {unused}. Совпадения результата двух семейств, исключённые из пула: {duplicates}. Это счётчик возможностей текущих правил, а не всех лингвистически возможных перестановок.", "",
             "| Семейство | Всего кандидатов | PLAUSIBLE | REVIEW | REJECT |", "|---|---:|---:|---:|---:|"]
    for family in ["time_group_move", "argument_group_move"]:
        pool = [c for c in candidates if c["family"] == family]
        counts = Counter(c["analytical_review"]["status"] for c in pool)
        lines.append(f"| {family} | {len(pool)} | {counts['PLAUSIBLE']} | {counts['REVIEW']} | {counts['REJECT']} |")
    lines += ["", "| Структурный режим | ELIGIBLE | REVIEW | REJECT |", "|---|---:|---:|---:|"]
    for mode in ["conservative", "local"]:
        counts = Counter(c["decisions"][mode]["status"] for c in candidates)
        lines.append(f"| {mode} | {counts['ELIGIBLE']} | {counts['REVIEW']} | {counts['REJECT']} |")
    lines += ["", "Предварительные оценки всех кандидатов относятся к самим перестановкам. Для оценки полезного охвата дополнительно требуется допустимая исходная QA-пара. Структурно отклонённые предложения сохранены для анализа причин, а не как тестовый набор.", ""]
    ids = {r["source"]["id"] for r in records}
    highlights = {
        5349: "**QA 5349, полезный локальный перенос.** «В 1900 году Макс Планк установил, что тело может…» → «Макс Планк в 1900 году установил, что тело может…». Дата остаётся в главной части, придаточное и частица «только» внутри него не меняются. Это прямое основание исследовать локальное условие в настоящем сложноподчинённом предложении.",
        14204: "**QA 14204, ложное автоматическое разрешение.** «Указом … от 17 марта 1997 года … преобразован» → «От 17 марта 1997 года … Указом … преобразован». Дата ошибочно оторвана от документа. Оба режима и повторный разбор пропускают кандидат. Здесь стоит сначала проверить обычное ограничение на даты документов, а не объявлять необходимость нового общего алгоритма.",
        3186: "**QA 3186, обычных ограничений достаточно.** «Новый альбом Боуи был издан 8 января 2016 года» → «8 января 2016 года новый альбом Боуи был издан». Оба режима пропускают; ответ переносится с 28 на 0 без изменения текста.",
        551: "**QA 551, обоснованный отказ.** «…создал … модель…, которую он представил в 1824 году» → «В 1824 году … создал … модель…, которую он представил». Меняется привязка даты; обычное ограничение границы зависимой части уже обнаруживает проблему.",
    }
    lines += ["## Показательные наблюдения", ""]
    for q, note in highlights.items():
        if q in ids:
            lines += [note, ""]
    if {5291, 4861, 11039}.issubset(ids):
        lines += ["QA 5291, 4861 и 11039 тоже дают предварительно полезный охват локального режима, но связаны с инфинитивными, деепричастными и причастными конструкциями. Их нельзя представлять как ещё три доказанных примера сложноподчинённых предложений. QA 1912 и 3961 показывают возможную избыточность общих ограничений: оба режима их отклоняют, хотя предварительная смысловая оценка положительна.", ""]
    return lines


def render_report(records, provenance):
    exact = sum(r["input_check"]["exact_match"] for r in records)
    eligible = sum(r["input_check"]["status"] == "ELIGIBLE" for r in records)
    candidates = [(r, c) for r in records for c in r["candidates"]]
    statuses = Counter(c["analytical_review"]["status"] for _, c in candidates)
    local_only = [(r, c) for r, c in candidates if c["decisions"]["conservative"]["status"] == "REJECT" and c["decisions"]["local"]["status"] == "ELIGIBLE"]
    plausible_local = [(r, c) for r, c in local_only if c["analytical_review"]["status"] == "PLAUSIBLE" and r["analytical_review"].get("source_status") == "PLAUSIBLE"]
    lines = ["# Аудит SberQuAD перед реализацией генератора", "", "## Результат", "",
             f"Проверено **{len(records)} разных контекстов**, по одному вопросу на контекст. Точное совпадение исходного ответа и координат: **{exact}/{len(records)}**. Прошли все структурные входные проверки: **{eligible}/{len(records)}**. Остальные сохранены с причинами отказа без исправлений и замены выборки.", "",
             f"Автоматически предложено **{len(candidates)}** преобразований. Предварительные аналитические оценки кандидатов: `{dict(sorted(statuses.items()))}`. Локальный режим пропускает при консервативном отказе **{len(local_only)}** кандидатов; из них предварительно признаны содержательно допустимыми вместе с исходной QA-парой **{len(plausible_local)}**.", "",
             "ELIGIBLE означает только прохождение реализованных структурных условий. PLAUSIBLE — предварительная оценка ассистента. Независимая пользовательская или экспертная оценка не проводилась. Обучения и запуска QA-моделей не было.", "",
             "## Воспроизводимость", "", f"Источник: [{DATASET}](https://huggingface.co/datasets/{DATASET}), train, revision `{REVISION}`.", "",
             f"SHA-256 Parquet: `{provenance['parquet_sha256']}`. Всего строк: {provenance['train_rows']}; уникальных контекстов: {provenance['unique_contexts']}.", "",
             f"Первые {len(records)} контекстов после сортировки по SHA-256 строки `{SEED}\\n` + исходный контекст. Для каждого выбран минимальный числовой ID вопроса. Пропуски не восполняются. Первый ответ используется для аудита; исходный объект answers сохраняется полностью.", "",
             f"Версии: `{canonical(provenance['versions'])}`. Хеши весов Natasha сохранены в JSONL. Кандидаты получены автоматически; аналитические оценки подгружаются из отдельного файла и привязаны к хешам.", "",
             "## Политика входа и сравнения", "",
             "Проверяются диапазон координат, точная подстрока, токенные границы содержательной части ответа и вхождение в одно предложение. Пробелы по краям допускаются при входной проверке, но исходный текст ответа не обрезается и при переносе должен сохраниться целиком. Несовпадения, в том числе различия регистра, не исправляются.", "",
             "Рассматриваются группы obl/advmod с временными признаками вершины (словарь временных слов, календарная дата или период с годами) и группы nsubj/obj при глагольном, вспомогательном или адъективном предикате. Временная группа переносится в начало предложения; если это не даёт изменения, пробуется позиция перед её предикатом. Аргументная группа переносится в начало предложения. Выбирается первая по исходной позиции группа с непрерывным поддеревом и ненулевым изменением, не более одной на семью. Альтернативная позиция уже выбранной группы далее не проверяется. Остальные возможности записаны в JSONL. Перестановки iobj, nsubj:pass и преобразования залога в текущий набор не включены.", "",
             "Общие ограничения: собственная корневая клауза, отсутствие пересечённой пунктуационной границы и затронутых ограничителей, поддержанная морфология аргумента, непрерывный перенос ответа. Сложные группы с пунктуацией отклоняются. Консервативный режим дополнительно отклоняет всё предложение с зависимыми/сочинёнными клаузами; локальный допускает изменение внутри корневой клаузы. Несогласие повторного разбора переводит иначе допустимый кандидат в REVIEW.", "",
             "Это ограниченные операционные определения для пилота, а не полноценное распознавание смысловой эквивалентности. Предикат, отличный от корня, отклоняется и тогда, когда это инфинитивное дополнение; собственные границы всех клауз алгоритм не восстанавливает. Единственный тег Case не разрешает падежную неоднозначность. Область действия частиц приближённо проверяется по пересекаемому фрагменту. Сравнение проводится на одинаковом пуле кандидатов.", "",
             "Термин complex_sentence_proxy обозначает широкий структурный фильтр: в него входят acl, advcl, xcomp и другие связи, в том числе причастные, деепричастные и инфинитивные конструкции. Это не точная классификация сложных предложений в русской грамматике. Выигрыш на таких конструкциях нужно отличать от выигрыша на настоящем придаточном.", "",
             "Пилот разведочный: правила выделения даты и обработки регистра уточнялись при просмотре этих же данных. Результаты не являются оценкой на отложенном наборе. Лексика и грамматические ошибки источника не исправляются; при перестановке меняется лишь положение группы, соединительные пробелы и позиционный регистр. POS=PROPN может ошибочно сохранить прописную букву, а название с начальным прилагательным — потерять её; такие случаи отмечены в разборе.", ""]
    lines += summary_tables(records)
    lines += ["## Все исходные примеры", "", "| № | QA ID | Вход | Предварительная оценка исходной пары | Кандидатов |", "|---|---|---|---|---|"]
    for r in records:
        review = r["analytical_review"]
        lines.append(f"| {r['rank']} | {r['source']['id']} | {r['input_check']['status']} | {review.get('source_status', 'PENDING')} | {len(r['candidates'])} |")
    lines += ["", "## Разбор исходной разметки и преобразований", ""]
    for r in records:
        src, check, review = r["source"], r["input_check"], r["analytical_review"]
        lines += [f"### {r['rank']}. QA {src['id']}", "", f"Вопрос: {src['question']}", "",
                  f"Исходный ответ: `{src['answers']['text'][0]}`; начало: `{src['answers']['answer_start'][0]}`.", "",
                  f"Вход: **{check['status']}**. " + ("; ".join(REASONS[x] for x in check["reasons"]) or "Структурные проверки пройдены."), "",
                  f"Точных вхождений ответа: {check['exact_occurrences']}; пробелы по краям: {check['surrounding_whitespace']}. Итог по исходнику: **{r['source_disposition']}**.", "",
                  "Предварительная оценка: " + review.get("note", "Не выполнена."), ""]
        if review.get("parser_note"):
            lines += ["Наблюдение о разборе: " + review["parser_note"], ""]
        idx = check["sentence_index"]
        if idx is not None:
            lines += ["> " + r["parse"]["sentences"][idx]["text"], ""]
        if not r["candidates"]:
            lines += ["Кандидаты не предложены: " + ("исходная разметка отложена." if check["status"] != "ELIGIBLE" else "нет перемещаемой группы в пределах данного набора правил; подробности в JSONL."), ""]
        for c in r["candidates"]:
            prefix = src["context"][:r["parse"]["sentences"][idx]["start"]]
            suffix_len = len(src["context"]) - r["parse"]["sentences"][idx]["stop"]
            changed_sentence = c["context"][len(prefix):len(c["context"])-suffix_len if suffix_len else None]
            lines += [f"**{c['family']}**. Группа: «{c['group']['text']}».", "", "> " + changed_sentence, "",
                      "Перенос ответа: `" + canonical(c["answer"]) + "`.", ""]
            for mode, decision in c["decisions"].items():
                lines += [f"- {mode}: **{decision['status']}** — " + "; ".join(decision["explanation"])]
            lines += ["", "Аналитическая оценка кандидата: **" + c["analytical_review"]["status"] + "**. " + c["analytical_review"].get("note", "Не выполнена."), ""]
    lines += ["## Решение о следующем этапе", ""]
    if plausible_local:
        ids = ", ".join(str(r["source"]["id"]) for r, _ in plausible_local)
        lines += [f"Выбрана первая ветка плана: найдены реальные кандидаты для проверки более локального условия вместо запрета на всё предложение: QA {ids}. Их допустимость пока оценена только ассистентом. Этот результат обосновывает исследование охвата, но не доказывает новизну алгоритма.", "",
                  "Дальше целесообразен ограниченный генератор с явными условиями и отказом при сомнении. До заявления о новом методе нужно зафиксировать правила и сравнить их на другой, непересекающейся выборке с простыми ограничениями: принадлежностью своей части, запретом пересечения границ и проверкой типичной привязки дат документов. Считать отдельно число применимых преобразований, долю корректных среди них и причины ошибок; исходную семантически сомнительную разметку исключать без замены. Пользовательская проверка ограниченной выборки станет отдельным этапом, не уже выполненной экспертизой."]
    elif statuses.get("PENDING", 0):
        lines += ["Аналитический разбор ещё не завершён; выбирать научную гипотезу по автоматическим статусам преждевременно."]
    else:
        lines += ["Пока не найдены предварительно подтверждённые случаи дополнительного полезного охвата. Для следующего этапа достаточно простого генератора с обычными ограничениями; заявку на новый алгоритм оставить открытой."]
    lines += ["", "Слабый консервативный запрет выбран как диагностический ориентир. Выигрыш над ним нельзя выдавать за превосходство над ближайшим современным методом. Причины отказов, дефекты исходной разметки и ошибки парсера не являются ошибками тестируемой QA-модели.", "",
              "Перенос координат и сохранение соответствий сами по себе не заявляются новизной: близкая инфраструктура уже есть в [TextAttack](https://textattack.readthedocs.io/en/latest/_modules/textattack/shared/attacked_text.html) и [TextFlint MRC](https://textflint.readthedocs.io/en/latest/textflint.input_layer.component.sample.mrc_sample.html). Результаты этого аудита не закрывают поиск ближайших аналогов для метода допустимости.", "",
              "## Проверка результата", "", "Команды запуска и проверки находятся в README.md. Повторный запуск должен давать одинаковую выборку и содержимое JSONL при тех же версиях, весах, скрипте и аналитических оценках. Семантические заключения тестами координат не подтверждаются. Все цифры относятся только к выбранным контекстам; доверительные интервалы и обобщение на весь SberQuAD не заявляются. Ранее составленные 15 диагностических случаев хранятся отдельно и в эти подсчёты не включены.", ""]
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--contexts", type=int, default=50)
    cli.add_argument("--output", type=Path, default=ROOT / "data/sberquad_pilot.jsonl")
    cli.add_argument("--report", type=Path, default=ROOT / "research/corpus_audit.md")
    cli.add_argument("--reviews", type=Path, default=ROOT / "research/sberquad_reviews.json")
    cli.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/sberquad-audit")
    cli.add_argument("--offline", action="store_true", help="Use cached Parquet only")
    args = cli.parse_args()
    if args.contexts < 1:
        cli.error("--contexts must be positive")
    import requests
    import pyarrow.parquet as pq
    from natasha.data import NEWS_EMBEDDING, NEWS_MORPH, NEWS_SYNTAX
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    cache = args.cache_dir / f"train-{REVISION}.parquet"
    checksum = cache.with_suffix(".sha256")
    if not cache.exists():
        if args.offline:
            cli.error("No cached source; run once without --offline")
        response = requests.get(URL, timeout=(15, 90))
        response.raise_for_status()
        pq.read_table(__import__('io').BytesIO(response.content))
        pending = cache.with_suffix(".download")
        pending.write_bytes(response.content)
        pending.replace(cache)
        write_atomic(checksum, digest(response.content) + "\n")
    parquet_hash = digest(cache.read_bytes())
    if not checksum.exists() or checksum.read_text().strip() != parquet_hash:
        raise ValueError("Cached Parquet checksum mismatch; do not silently reuse or repair")
    rows = pq.read_table(cache).to_pylist()
    selected, unique_contexts = select_rows(rows, args.contexts)
    if len(selected) != args.contexts:
        cli.error("Requested more contexts than available")
    reviews_raw = json.loads(args.reviews.read_text(encoding="utf-8")) if args.reviews.exists() else {}
    reviews = reviews_raw.get("reviews", {})
    provenance = {"dataset": DATASET, "revision": REVISION, "split": "train", "source_url": URL,
                  "parquet_sha256": parquet_hash, "selection_seed": SEED, "train_rows": len(rows), "unique_contexts": unique_contexts,
                  "script_sha256": digest(Path(__file__).read_bytes()),
                  "reviews_sha256": digest(args.reviews.read_bytes()) if args.reviews.exists() else None,
                  "versions": {p: version(p) for p in ["natasha", "razdel", "numpy", "pyarrow", "navec", "slovnet"]},
                  "python_version": sys.version.split()[0], "coordinate_unit": "python_unicode_codepoint",
                  "model_sha256": {Path(p).name: digest(Path(p).read_bytes()) for p in [NEWS_EMBEDDING, NEWS_MORPH, NEWS_SYNTAX]}}
    parser = Parser()
    records = []
    for rank, row in enumerate(selected, 1):
        parsed = parser.parse(row["context"])
        check = validate_answer(row["context"], row["answers"]["text"][0], int(row["answers"]["answer_start"][0]), parsed["tokens"], parsed["sentences"])
        candidates, opportunities = propose(row, parsed, check, parser) if check["status"] == "ELIGIBLE" else ([], {"skipped": "source_annotation_deferred"})
        record = {"schema_version": "1.0", "rank": rank, "provenance": provenance, "source": row,
                  "source_sha256": digest(canonical(row)), "context_sha256": digest(row["context"]),
                  "input_check": check, "parse": parsed, "opportunities": opportunities, "candidates": candidates}
        attach_review(record, reviews)
        record["source_disposition"] = source_disposition(record)
        records.append(record)
        print(f"[{rank}/{len(selected)}] QA {row['id']}: {check['status']}, candidates={len(candidates)}", flush=True)
    write_atomic(args.output, "".join(canonical(r) + "\n" for r in records))
    write_atomic(args.report, render_report(records, provenance))
    print(canonical({"records": len(records), "source_exact": sum(r['input_check']['exact_match'] for r in records),
                     "source_eligible": sum(r['input_check']['status'] == 'ELIGIBLE' for r in records),
                     "candidates": sum(len(r['candidates']) for r in records), "output": str(args.output), "report": str(args.report)}))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
