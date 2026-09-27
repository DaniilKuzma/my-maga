"""Blind review packet for an independent check of the assistant's reviews (PLAN.md, З24).

50 items drawn from the already reviewed main-experiment packets of both corpora, per corpus:
15 allowed by some method (5 time, 5 argument, 5 other families), 5 deferred-only controls,
5 rejected-only controls. Each draw is a SHA-256 order under a fixed seed, at most one item per
context. The packet hides corpus, method, family, decision and the assistant's review; they are
kept in key.json, which the reviewer must not open before filling the form.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from razdel import sentenize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import review_selection as rs

SEED = "nir1-blind-2026-09-24"
CORPORA = ("sberquad", "xquad")
PLAN = {"allow time_group_move": 5, "allow argument_group_move": 5, "allow other": 5,
        "controls DEFER": 5, "controls REJECT": 5}
OUTPUT = ROOT / "outputs/blind_review"
# Form words -> rubric codes of review_selection.FIELDS; used by ingest_blind_review.py (З25).
FORM = {
    "source": ("Источник", {"ок": "OK", "сомнительно": "QUESTIONABLE", "ошибка": "DEFECT"}),
    "meaning": ("Смысл", {"тот же": "SAME", "не уверен": "UNSURE", "изменён": "CHANGED"}),
    "answer": ("Ответ", {"верен": "CORRECT", "не уверен": "UNSURE", "неверен": "WRONG"}),
    "grammar": ("Грамматика", {"норма": "OK", "не уверен": "UNSURE", "ошибка": "BROKEN"}),
}
WORDS_PER_MINUTE = 150
SECONDS_PER_DECISION = 15

INSTRUCTION = """# Независимая проверка тестов для вопросно-ответных моделей

Спасибо, что согласились помочь. Проверка займёт примерно {minutes} минут, её можно делать частями.

**Что это.** Программа переставляет части предложения, например обстоятельство времени или дополнение, чтобы получить тот же текст другими словами. Вопрос остаётся прежним, ответ переносится вместе с текстом. Нужно оценить, остался ли тест правильным. Какая программа или правило породили пример, намеренно не указано. Среди примеров есть и заведомо разные по качеству.

**Для каждого примера** даны вопрос, ответ, предложение до перестановки («Было») и после («Стало»). Если ответ стоит в другом предложении, оно приведено отдельно. Полный текст — в `packet.jsonl` по номеру примера, но обычно он не нужен.

**Заполните четыре строки**, дописав после двоеточия одно из слов в скобках:
- **Источник** — правильна ли сама исходная пара «вопрос — ответ» в тексте «Было»: `ок`, `сомнительно` (вопрос неясен, граница ответа странная), `ошибка` (ответ не отвечает на вопрос).
- **Смысл** — сохранилось ли содержание («кто, что, когда, где» и связи между ними): `тот же`, `не уверен`, `изменён`.
- **Ответ** — отвечает ли тот же фрагмент на тот же вопрос в тексте «Стало»: `верен`, `не уверен`, `неверен`.
- **Грамматика** — грамотен ли текст «Стало»: `норма`, `не уверен`, `ошибка`. Непривычный, но допустимый в русском порядок слов — это `норма`. Если хотите, отметьте это в комментарии.

Комментарий необязателен. Не открывайте `key.json`: там ответы программы и прежние оценки, заглядывание в них сделает проверку бессмысленной. Если сомневаетесь, пишите `не уверен` — это полезный ответ, а не ошибка.

---
"""


def order(purpose, key):
    return (hashlib.sha256(f"{SEED}/{purpose}\n{key}".encode("utf-8")).hexdigest(), key)


def stratum(item):
    if "controls_defer" in item["samples"]:
        return "controls DEFER"
    if "controls_reject" in item["samples"]:
        return "controls REJECT"
    family = item["family"] if item["family"] in rs.HISTORICAL_FAMILIES else "other"
    return f"allow {family}"


def load(corpus, root=ROOT):
    base = root / "outputs/main_experiment" / corpus
    selection = json.loads((base / "selection.json").read_text(encoding="utf8"))
    reviews = json.loads((base / "reviews.json").read_text(encoding="utf8"))["reviews"]
    packet = {p["item"]: p for p in map(json.loads, (base / "packet.jsonl").read_text(encoding="utf8").splitlines())}
    return [dict(it, corpus=corpus, content=packet[it["item"]], review=reviews[it["item"]]) for it in selection["items"]]


def choose(items):
    """PLAN per corpus, hash order, one item per context; a short stratum is reported, not refilled."""
    chosen, used = [], set()
    for name, size in PLAN.items():
        pool = sorted((i for i in items if stratum(i) == name), key=lambda i: order(name, i["key"]))
        taken = 0
        for i in pool:
            if taken == size:
                break
            if i["context_cluster"] not in used:
                chosen.append(i)
                used.add(i["context_cluster"])
                taken += 1
    return chosen


def sentence_span(text, begin, end):
    sentences = [(s.start, s.stop) for s in sentenize(text)]
    b = max([s for s, e in sentences if s <= begin] or [0])
    e = min([e for s, e in sentences if e >= end] or [len(text)])
    return b, e


def excerpt(content):
    """Changed sentence before/after and, if elsewhere, the sentence holding the original answer."""
    old, new = content["context"], content["new_context"]
    p = 0
    while p < min(len(old), len(new)) and old[p] == new[p]:
        p += 1
    s = 0
    while s < min(len(old), len(new)) - p and old[-1 - s] == new[-1 - s]:
        s += 1
    ob, oe = sentence_span(old, p, len(old) - s)
    nb, ne = sentence_span(new, p, len(new) - s)
    answer = content["answers"][0]
    answer_sentence = None
    if answer["start"] is not None and answer["start"] >= 0 and not ob <= answer["start"] < oe:
        ab, ae = sentence_span(old, answer["start"], answer["start"] + len(answer["text"]))
        answer_sentence = old[ab:ae]
    return old[ob:oe], new[nb:ne], answer_sentence


def build(root=ROOT):
    chosen = []
    for corpus in CORPORA:
        chosen += choose(load(corpus, root))
    chosen.sort(key=lambda i: order("packet", f"{i['corpus']}:{i['key']}"))
    packet, key, blocks, words = [], {}, [], 0
    for number, it in enumerate(chosen, 1):
        bid = f"B{number:02d}"
        c = it["content"]
        before, after, answer_sentence = excerpt(c)
        packet.append({"item": bid, "context": c["context"], "question": c["question"], "answers": c["answers"],
                       "new_context": c["new_context"], "new_answers": c["new_answers"]})
        key[bid] = {"corpus": it["corpus"], "packet_item": it["item"], "key": it["key"], "stratum": stratum(it),
                    "samples": it["samples"], "methods": it["methods"], "family": it["family"],
                    "context_cluster": it["context_cluster"],
                    "assistant_review": {k: it["review"][k] for k in ("source", "meaning", "answer", "grammar",
                                                                       "overall_status", "transformation_status")}}
        lines = [f"### {bid}", "", f"**Вопрос:** {c['question']}", "",
                 f"**Ответ:** {' / '.join(a['text'] for a in c['answers'])}", ""]
        if answer_sentence:
            lines += [f"**Предложение с ответом (не менялось):** {answer_sentence}", ""]
        lines += [f"**Было:** {before}", "", f"**Стало:** {after}", ""]
        for field, (label, options) in FORM.items():
            lines += [f"{label} ({' / '.join(options)}): ", ""]
        lines += ["Комментарий: ", "", "---", ""]
        blocks.append("\n".join(lines))
        words += sum(len(t.split()) for t in (c["question"], before, after, answer_sentence or ""))
    minutes = round(words / WORDS_PER_MINUTE + len(chosen) * len(FORM) * SECONDS_PER_DECISION / 60)
    markdown = INSTRUCTION.format(minutes=minutes) + "\n" + "\n".join(blocks)
    strata = {}
    for v in key.values():
        strata.setdefault(v["corpus"], {}).setdefault(v["stratum"], 0)
        strata[v["corpus"]][v["stratum"]] += 1
    meta = {"seed": SEED, "plan_per_corpus": PLAN, "strata": strata, "items": len(chosen),
            "estimated_minutes": minutes, "estimate": f"{words} words at {WORDS_PER_MINUTE} words/min + "
                                                       f"{len(FORM)} short decisions per item at ~{SECONDS_PER_DECISION} s"}
    return packet, key, markdown, meta


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUTPUT)
    args = cli.parse_args()
    packet, key, markdown, meta = build()
    args.output.mkdir(parents=True, exist_ok=True)
    targets = [args.output / n for n in ("packet.jsonl", "packet.md", "key.json")]
    if any(t.exists() for t in targets):
        cli.error(f"{args.output} already holds a packet; it is never redrawn (a filled form may exist)")
    targets[0].write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in packet), encoding="utf-8", newline="\n")
    targets[1].write_text(markdown, encoding="utf-8", newline="\n")
    targets[2].write_text(json.dumps({"meta": meta, "items": key}, ensure_ascii=False, indent=1) + "\n",
                          encoding="utf-8", newline="\n")
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
