"""Context-level moves of NIR-3: sentence_swap (PLAN_NIR3.md, Задача 14б; research/method.md §16.12).

swap(i) exchanges the adjacent sentences A = σ_i and B = σ_{i+1} of the parse of a text: P·A·s·B·Q -> P·B·s·A·Q, a
block permutation of three segments; no character is added, removed or changed, so the certificate is the map alone
and scripts/check_qa_export.py checks it unchanged. The decision follows method.md §16.12: REJECT on a hard
condition, else DEFER on a risk detector (closed lists by the lemmas of the parse), else ALLOW; the reason codes are
the conditions and detectors that fired, in the order of the lists.

A swap move has the fields of a move of nir3.moves that the chain and the export read (family, position, group = B,
destination_original_offset = A.start, context, character_map, mapped answers, decision, sentence_index = i,
answer_sentence, base, move_id) and `swap` — the spans of A and B in the text it is enumerated on.

apply_swap(state, move) applies a swap to a chain state:
- R1 (enumerated on the source): the blocks are the images of A, of the separator and of B in the current text; they
  must follow each other and hold no image of a character of another sentence (inserted commas and join spaces of
  moves inside A or B are carried with their block; method.md §16.12, clarification); a sentence takes part in at
  most one swap; a move inside A or B must have its window inside its sentence (method.md §16.12, compatibility).
- R2 (enumerated on the state): the blocks are the spans of the move; a source sentence takes part in at most
  MAX_SWAPS swaps of a chain.
"""
from __future__ import annotations

from functools import lru_cache

from nir1.generator import compact_mapping, input_schema_ok
from nir3 import chain, moves as mv
from scripts import audit_sberquad as engine
from scripts.audit_sberquad import canonical, digest

FAMILY, POSITION = "sentence_swap", "adjacent_sentences"
MAX_SWAPS = 2  # R2: swaps per source sentence in a chain (method.md §16.12)
CLOSING, OPENING, TERMINAL, DASHES = "»\"”’)]", "«\"„“([", ".!?…", "—–-"
ABBREVIATIONS = frozenset((
    "гг вв н.э т.е т.д т.п т.к т.н т.о др пр проч им ул пл пер просп наб кв стр рис табл гл см ср тыс млн млрд трлн "
    "руб коп долл ок св проф акад доц канд ген обл оз ст нач кон ед мн напр англ лат греч фр франц нем итал исп араб "
    "рус укр кит яп мин сек км кг мм га тт пос дер гос зав зам чел экз вып изд ред сб соч").split())
PRONOUN_LEMMAS = frozenset(("он", "она", "оно", "они"))
PRONOUN_FORMS = frozenset(("его", "ее", "их"))
DEMONSTRATIVES = frozenset(("этот", "тот", "такой", "таков", "данный", "указанный", "упомянутый", "вышеупомянутый",
                            "вышеназванный", "названный", "последний", "сей"))
ADVERBS = frozenset(("там", "туда", "оттуда", "тогда", "здесь", "тут", "сюда", "отсюда", "так", "затем", "потом",
                     "поэтому", "потому", "также", "тоже"))
CONNECTIVES = tuple(tuple(p.split()) for p in (
    "однако", "но", "а", "и", "да", "или", "либо", "зато", "причем", "притом", "впрочем", "итак", "следовательно",
    "ведь", "кстати", "напротив", "иначе", "кроме того", "кроме этого", "помимо этого", "помимо того", "при этом",
    "тем не менее", "вместе с тем", "между тем", "в то же время", "в свою очередь", "например", "таким образом",
    "тем самым", "в результате", "в итоге", "в конце концов", "впоследствии", "позже", "позднее", "после этого",
    "после того", "затем", "потом", "далее", "наконец", "более того", "к тому же", "в частности", "в том числе",
    "во-первых", "во-вторых", "в-третьих", "в-четвертых", "также", "тоже", "поэтому", "тогда", "так"))
# The round of revision of Задача 14в (method.md §16.12, recorded before the second evaluation): the list D.
EXTRA = tuple(tuple(p.split()) for p in (
    "параллельно", "одновременно", "аналогично", "именно", "только", "лишь", "вскоре", "ранее", "прежде", "сначала",
    "первоначально", "поначалу", "после", "до этого", "в ответ", "в знак", "в связи с этим", "в таком случае",
    "в этом случае", "в этих условиях", "при этом", "по сути", "собственно", "вместе с тем", "в отличие от",
    "несмотря на это", "в то же время"))
STARTS = CONNECTIVES + EXTRA
YEARS = (1000, 2099)
ORDER_WORDS = frozenset(("первый", "второй", "третий", "другой", "остальной", "оба", "следующий", "предыдущий",
                         "прежний", "последующий", "иной", "прочий"))
EXCEPTIONS = tuple(tuple(p.split()) for p in (
    "в том числе", "то есть", "так как", "так что", "так же как", "так называем*", "тем более что",
    "после того как", "до того как", "перед тем как", "с тех пор как", "в то время как", "для того чтобы",
    "тем не менее", "в первую очередь", "по крайней мере", "и так далее", "и тому подобное", "в том случае",
    "в таком случае", "тот или иной", "так или иначе"))
HARD = ("swap_separator", "swap_no_terminal", "swap_abbreviation", "swap_lowercase_start", "swap_unbalanced",
        "swap_answer_across", "swap_resplit")
RISK = ("swap_b_pronoun", "swap_b_demonstrative", "swap_b_pronominal_adverb", "swap_b_connective",
        "swap_b_order_word", "swap_b_no_subject", "swap_b_bare_subject", "swap_b_dash", "swap_b_short",
        "swap_a_first", "swap_a_short", "swap_a_connective", "swap_c_reference", "swap_b_new_noun",
        "swap_years_order", "swap_c_fragment")
SUBJECT = ("nsubj", "nsubj:pass")
MESSAGES = {
    "swap_separator": "Между предложениями не ровно один пробел",
    "swap_no_terminal": "Первое предложение пары не оканчивается знаком конца предложения",
    "swap_abbreviation": "Первое предложение пары оканчивается сокращением или инициалом",
    "swap_lowercase_start": "Предложение пары начинается не с прописной буквы",
    "swap_unbalanced": "В предложении пары не сбалансированы скобки или кавычки",
    "swap_answer_across": "Аннотация ответа лежит в обоих предложениях или задевает разделитель",
    "swap_resplit": "Новый текст делится на предложения иначе",
    "swap_b_pronoun": "Во втором предложении есть местоимение третьего лица",
    "swap_b_demonstrative": "Во втором предложении есть указательное слово",
    "swap_b_pronominal_adverb": "Во втором предложении есть местоименное наречие",
    "swap_b_connective": "Второе предложение начинается со связки",
    "swap_b_order_word": "Во втором предложении есть слово порядка или сопоставления",
    "swap_b_no_subject": "Во втором предложении нет выраженного подлежащего при личной форме глагола",
    "swap_b_bare_subject": "Подлежащее второго предложения — существительное без зависимых, названное в первом",
    "swap_b_dash": "Второе предложение начинается с тире",
    "swap_b_short": "Во втором предложении меньше трёх слов",
    "swap_a_first": "Первое предложение пары — первое в тексте",
    "swap_a_short": "В первом предложении пары меньше трёх слов",
    "swap_a_connective": "Первое предложение пары начинается со связки или указателя времени и порядка",
    "swap_c_reference": "В предложении после пары есть отсылка, которая после перестановки может перейти к другому предложению",
    "swap_b_new_noun": "Во втором предложении есть существительное, которое вводит первое",
    "swap_years_order": "Годы в предложениях пары идут по возрастанию: перестановка обратит хронологию",
    "swap_c_fragment": "Предложение после пары начинается со скобки или строчной буквы"}
POS_TAGS = {"NOUN": {"NOUN"}, "PROPN": {"NOUN"}, "PRON": {"NPRO"}, "DET": {"ADJF", "NPRO"},
            "ADJ": {"ADJF", "ADJS", "COMP", "PRTF"}, "ADV": {"ADVB", "PRED", "COMP"},
            "VERB": {"VERB", "INFN", "PRTF", "PRTS", "GRND"}, "AUX": {"VERB", "INFN"}, "NUM": {"NUMR", "ADJF"},
            "CCONJ": {"CONJ"}, "SCONJ": {"CONJ"}, "ADP": {"PREP"}, "PART": {"PRCL"}}


def decision(status, reasons):
    """The decision record of a swap in the form of nir1.generator.decision (its messages are for the core families)."""
    reasons = list(dict.fromkeys(reasons))
    return {"status": status, "reason_codes": reasons, "explanations": [MESSAGES[r] for r in reasons]
            or (["Условия перестановки пройдены; сохранение смысла независимо не подтверждено"]
                if status == "ALLOW" else [])}


def norm(text):
    return text.lower().replace("ё", "е")


@lru_cache(maxsize=65536)
def lemma(text, pos):
    """The pymorphy3 normal form of the first reading whose part of speech agrees with the parse (method.md §16.12)."""
    from nir1.quality import analyzer
    readings = analyzer().parse(text.lower())
    if not readings:
        return norm(text)
    tags = POS_TAGS.get(pos, set())
    chosen = next((r for r in readings if r.tag.POS in tags), readings[0])
    return norm(chosen.normal_form)


def is_word(token):
    return any(ch.isalnum() for ch in token["text"])


def sentence_tokens(parsed, sentence):
    ids = set(sentence["token_ids"])
    return [t for t in parsed["tokens"] if t["id"] in ids]


# ---- hard conditions -----------------------------------------------------------------------------------------

def abbreviation_end(text):
    """Whether a sentence ends with a period after a one-letter word or an abbreviation of the closed list."""
    body = text.rstrip(CLOSING)
    if not body.endswith("."):
        return False
    body = body[:-1]
    tail = ""
    for ch in reversed(body):
        if ch.isalpha() or ch in ".-":
            tail = ch + tail
        else:
            break
    tail = norm(tail).strip(".-")
    letters = [ch for ch in tail if ch.isalpha()]
    return len(letters) == 1 and "." not in tail or tail in ABBREVIATIONS


def starts_upper(text):
    rest = text.lstrip(OPENING)
    return bool(rest) and rest[0].isalpha() and rest[0].isupper()


def unbalanced(text):
    return (text.count("(") != text.count(")") or text.count("[") != text.count("]")
            or text.count("«") != text.count("»") or text.count('"') % 2
            or (text.count("„") + text.count("“") + text.count("”")) % 2)


def overlaps(a, b, c, d):
    return a < d and c < b


def hard_reasons(context, sentences, i, annotations, resplit):
    a, b = sentences[i], sentences[i + 1]
    a_text, b_text = context[a["start"]:a["stop"]], context[b["start"]:b["stop"]]
    reasons = []
    if context[a["stop"]:b["start"]] != " ":
        reasons.append("swap_separator")
    if not a_text.rstrip(CLOSING) or a_text.rstrip(CLOSING)[-1] not in TERMINAL:
        reasons.append("swap_no_terminal")
    if abbreviation_end(a_text):
        reasons.append("swap_abbreviation")
    if not starts_upper(a_text) or not starts_upper(b_text):
        reasons.append("swap_lowercase_start")
    if unbalanced(a_text) or unbalanced(b_text):
        reasons.append("swap_unbalanced")
    for text, start in annotations:
        end = start + len(text)
        if ((overlaps(start, end, a["start"], a["stop"]) and overlaps(start, end, b["start"], b["stop"]))
                or overlaps(start, end, a["stop"], b["start"])):
            reasons.append("swap_answer_across")
            break
    if resplit:
        reasons.append("swap_resplit")
    return reasons


# ---- risk detectors ------------------------------------------------------------------------------------------

def match(words, phrase, at):
    if at + len(phrase) > len(words):
        return False
    for word, pattern in zip(words[at:at + len(phrase)], phrase):
        if pattern.endswith("*"):
            if not word.startswith(pattern[:-1]):
                return False
        elif word != pattern:
            return False
    return True


def masked(words):
    """Indices of words inside a fixed expression that does not start the sentence (method.md §16.12)."""
    result = set()
    for phrase in EXCEPTIONS:
        for at in range(1, len(words)):
            if match(words, phrase, at):
                result.update(range(at, at + len(phrase)))
    return result


def reference_words(words):
    """The detectors of anaphora on the words of a sentence: (pronoun, demonstrative, adverb, order word)."""
    forms = [norm(t["text"]) for t in words]
    lemmas = [lemma(t["text"], t["pos"]) for t in words]
    skip = masked(forms)
    free = [k for k in range(len(words)) if k not in skip]
    return (any(lemmas[k] in PRONOUN_LEMMAS or forms[k] in PRONOUN_FORMS for k in free),
            any(lemmas[k] in DEMONSTRATIVES for k in free), any(forms[k] in ADVERBS for k in free),
            any(lemmas[k] in ORDER_WORDS for k in free))


def starts_with(words, phrases):
    forms = [norm(t["text"]) for t in words]
    return any(match(forms, phrase, 0) for phrase in phrases)


def years(words):
    return [int(t["text"]) for t in words
            if t["text"].isdigit() and len(t["text"]) == 4 and YEARS[0] <= int(t["text"]) <= YEARS[1]]


def risk_reasons(parsed, sentences, i):
    a_tokens = sentence_tokens(parsed, sentences[i])
    b_tokens = sentence_tokens(parsed, sentences[i + 1])
    b_words = [t for t in b_tokens if is_word(t)]
    a_words = [t for t in a_tokens if is_word(t)]
    pronoun, demonstrative, adverb, order_word = reference_words(b_words)
    reasons = []
    if pronoun:
        reasons.append("swap_b_pronoun")
    if demonstrative:
        reasons.append("swap_b_demonstrative")
    if adverb:
        reasons.append("swap_b_pronominal_adverb")
    if starts_with(b_words, STARTS):
        reasons.append("swap_b_connective")
    if order_word:
        reasons.append("swap_b_order_word")
    subjects = [t for t in b_tokens if t["rel"] in SUBJECT]
    if any(t["feats"].get("VerbForm") == "Fin" for t in b_tokens) and not subjects:
        reasons.append("swap_b_no_subject")
    if subjects:
        subject = subjects[0]
        bare = subject["pos"] == "NOUN" and not any(t["head_id"] == subject["id"] for t in b_tokens)
        if bare and lemma(subject["text"], subject["pos"]) in {lemma(t["text"], t["pos"]) for t in a_words}:
            reasons.append("swap_b_bare_subject")
    first = sentences[i + 1]["text"].lstrip(OPENING)[:1]
    if first and first in DASHES:
        reasons.append("swap_b_dash")
    if len(b_words) < 3:
        reasons.append("swap_b_short")
    if i == 0:
        reasons.append("swap_a_first")
    if len(a_words) < 3:
        reasons.append("swap_a_short")
    # the round of revision of Задача 14в (method.md §16.12)
    if starts_with(a_words, STARTS):
        reasons.append("swap_a_connective")
    c = sentences[i + 2] if i + 2 < len(sentences) else None
    c_words = [t for t in sentence_tokens(parsed, c) if is_word(t)] if c is not None else []
    if c is not None and (any(reference_words(c_words)) or starts_with(c_words, STARTS)):
        reasons.append("swap_c_reference")
    before = {lemma(t["text"], t["pos"]) for s in sentences[:i] for t in sentence_tokens(parsed, s) if is_word(t)}
    a_lemmas = {lemma(t["text"], t["pos"]) for t in a_words}
    if any(t["pos"] == "NOUN" and lemma(t["text"], t["pos"]) in a_lemmas - before for t in b_words):
        reasons.append("swap_b_new_noun")
    a_years, b_years = years(a_words), years(b_words)
    if a_years and b_years and min(b_years) > max(a_years):
        reasons.append("swap_years_order")
    if c is not None and c["text"][:1] and (c["text"][0] in "([" or c["text"][0].islower()):
        reasons.append("swap_c_fragment")
    return reasons


# ---- the move ------------------------------------------------------------------------------------------------

def block_positions(length, a0, a1, b0, b1):
    """{old index: new index} of P·A·s·B·Q -> P·B·s·A·Q for A = [a0, a1), s = [a1, b0), B = [b0, b1)."""
    positions = {}
    for k in range(length):
        if k < a0 or k >= b1:
            positions[k] = k
        elif k < a1:
            positions[k] = k + (b1 - b0) + (b0 - a1)
        elif k < b0:
            positions[k] = a0 + (b1 - b0) + (k - a1)
        else:
            positions[k] = k - (a1 - a0) - (b0 - a1)
    return positions


def swapped(context, a0, a1, b0, b1):
    return context[:a0] + context[b0:b1] + context[a1:b0] + context[a0:a1] + context[b1:]


def swap_move(row, parsed, i, base, parse, answer_sentences):
    context, sentences = row["context"], parsed["sentences"]
    a, b = sentences[i], sentences[i + 1]
    a0, a1, b0, b1 = a["start"], a["stop"], b["start"], b["stop"]
    new = swapped(context, a0, a1, b0, b1)
    texts = [context[s["start"]:s["stop"]] for s in sentences]
    texts[i], texts[i + 1] = texts[i + 1], texts[i]
    reparsed = parse.parse(new)
    resplit = [new[s["start"]:s["stop"]] for s in reparsed["sentences"]] != texts
    annotations = list(zip(row["answers"]["text"], row["answers"]["answer_start"]))
    hard = hard_reasons(context, sentences, i, annotations, resplit)
    risk = risk_reasons(parsed, sentences, i)
    status = "REJECT" if hard else "DEFER" if risk else "ALLOW"
    positions = block_positions(len(context), a0, a1, b0, b1)
    mapped = []
    for k, (text, start) in enumerate(annotations):
        item = engine.transfer_answer(new, positions, start, text)
        mapped.append(dict(item, source_answer_index=k, source_text=text, source_start=start))
    move = {"family": FAMILY, "position": POSITION, "context": new, "context_sha256": digest(new),
            "group": {"text": context[b0:b1], "start": b0, "end": b1, "relation": "sentence",
                      "token_ids": list(b["token_ids"])},
            "destination_original_offset": a0, "character_map": compact_mapping(positions),
            "capitalization_changes": [], "mapped_answers": mapped,
            "answers": ({"text": [m["text"] for m in mapped], "answer_start": [m["start"] for m in mapped]}
                        if all(m["status"] == "MAPPED" for m in mapped) else None),
            "decision": decision(status, hard + risk), "swap": {"a": [a0, a1], "b": [b0, b1]},
            "sentence_index": i, "answer_sentence": i in answer_sentences or i + 1 in answer_sentences,
            "base": base}
    move["move_id"] = mv.move_id(base, i, move)
    return move


def enumerate_swaps(row, parse, base=None):
    """All swaps of adjacent sentences of a QA row (a source or the row of a chain state), any decision."""
    base = base or digest(canonical(row))
    if not input_schema_ok(row) or row.get("is_impossible") is True:
        return {"eligible": False, "moves": []}
    parsed = parse.parse(row["context"])
    checks = mv.source_checks(row, parsed)
    if any(c["status"] != "ELIGIBLE" for c in checks):
        return {"eligible": False, "moves": []}
    answer_sentences = {c["sentence_index"] for c in checks}
    moves = [swap_move(row, parsed, i, base, parse, answer_sentences) for i in range(len(parsed["sentences"]) - 1)]
    return {"eligible": True, "moves": moves}


def swap_moves(profile, admit=("ALLOW",)):
    """An enumerator of nir3.search: swaps under a profile; admitted (profile_status ALLOW) are the swaps with a
    decision in `admit` and every annotation mapped (method.md §16.12: until Задача 14в for development only)."""
    def enumerate_(row, parse, base):
        moves = enumerate_swaps(row, parse, base)["moves"]
        for move in moves:
            ok = move["decision"]["status"] in admit and move["answers"] is not None
            move.update(profile=profile, profile_checks=None, profile_status="ALLOW" if ok else "REJECT")
        return moves
    enumerate_.name = f"sentence_swaps:{profile}:{'+'.join(admit)}"
    return enumerate_


# ---- applying a swap to a chain state ------------------------------------------------------------------------

def is_swap(move):
    return move["family"] == FAMILY


def r1_window_inside(record, span):
    window = record.get("window")
    return window is not None and span[0] <= window[0] and window[1] <= span[1]


def apply_swap(state, move, max_swaps=MAX_SWAPS):
    chain.same_profile(state, move)
    if move["answers"] is None:
        raise chain.ChainError("the swap does not map every annotation")
    k = move["sentence_index"]
    current = state.context
    if state.mode == "R1":
        if move["base"] != state.source_sha256:
            raise chain.ChainError("an R1 swap must be enumerated on the source")
        (a0, a1), (b0, b1) = move["swap"]["a"], move["swap"]["b"]
        for record in state.moves:
            if is_swap(record) and {record["sentence_index"], record["sentence_index"] + 1} & {k, k + 1}:
                raise chain.ChainError("R1: a sentence takes part in at most one swap")
            if not is_swap(record) and record["sentence_index"] in (k, k + 1):
                span = (a0, a1) if record["sentence_index"] == k else (b0, b1)
                if not r1_window_inside(record, span):
                    raise chain.ChainError("R1: a move whose window leaves its sentence cannot meet a swap of it")
        image_a = [state.mapping[i] for i in range(a0, a1) if i in state.mapping]
        image_b = [state.mapping[i] for i in range(b0, b1) if i in state.mapping]
        image_s = [state.mapping.get(i) for i in range(a1, b0)]
        if not image_a or not image_b or None in image_s:
            raise chain.ChainError("R1: a block of the swap is not mapped")
        x0, x1, y0, y1 = min(image_a), max(image_a) + 1, min(image_b), max(image_b) + 1
        if image_s != list(range(x1, y0)):
            raise chain.ChainError("R1: the separator does not lie between the blocks")
        own = set(range(a0, b1))
        if any(x0 <= p < y1 for i, p in state.mapping.items() if i not in own):
            raise chain.ChainError("R1: a block holds a character of another sentence")
        source_sentences = [k, k + 1]
    else:
        if move["base"] != state.state_id:
            raise chain.ChainError("an R2 swap must be enumerated on the current state")
        (x0, x1), (y0, y1) = move["swap"]["a"], move["swap"]["b"]
        source_sentences = [state.source_sentence(k), state.source_sentence(k + 1)]
        counts = state.swap_counts()
        if any(counts.get(s, 0) >= max_swaps for s in source_sentences):
            raise chain.ChainError("R2: too many swaps of one sentence")
    step = block_positions(len(current), x0, x1, y0, y1)
    context = swapped(current, x0, x1, y0, y1)
    certificate = chain.step_certificate(step, [], [], [], current, context)
    record = chain.move_record(move, state.depth + 1, certificate)
    record["source_sentences"] = source_sentences
    return chain.compose(state, context, step, [], [], record)
