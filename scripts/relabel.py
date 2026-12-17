"""Переразметка архива смысловых оценок по явной рубрике R2 (research/method.md §24).

  python scripts/relabel.py packet        -> outputs/relabel/units.jsonl, items.jsonl, batches/*.jsonl
  python scripts/relabel.py old           -> outputs/relabel/old_labels.jsonl (прежние метки, приведённые к общему виду)

Метка ставится не на элемент архива, а на единицу разметки:
- «ход» (step) — предложение «было → стало»; если в «было» стоит ответ, к ходу добавляются вопрос и ответ до и после
  (ответ отмечен скобками ⟦ ⟧); у перестановки предложений (sentence_swap) «было» и «стало» — несколько предложений;
- «исходная пара» (source) — вопрос, эталонный ответ и предложение с ответом в исходном тексте.
Одинаковые единицы из разных этапов (одинаковые тексты) размечаются один раз. Метки элементов архива выводятся из
меток единиц механически (§24.5). Пакеты для разметки (batches/) содержат только тексты: ни этапа, ни решения
генератора, ни семейства, ни прежних меток в них нет.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTPUT = ROOT / "outputs/relabel"
BATCH_SIZE = 60
SEED = "20261217"  # the order of the units in the batches: sha256(SEED + unit id)
OPEN, CLOSE = "⟦", "⟧"

# archive name -> (packet, labels, schema); schema says how the old label reads and how the new one is written
ARCHIVES = {
    "nir1_main_sberquad": ("outputs/main_experiment/sberquad/packet.jsonl", "outputs/main_experiment/sberquad/reviews.json", "nir1"),
    "nir1_main_xquad": ("outputs/main_experiment/xquad/packet.jsonl", "outputs/main_experiment/xquad/reviews.json", "nir1"),
    "nir1_locality": ("outputs/locality/fresh/packet.jsonl", "outputs/locality/fresh/reviews.json", "nir1"),
    "nir1_confirmation": ("outputs/confirmation/review_packet.jsonl", "outputs/confirmation/reviews.json", "confirmation"),
    "nir1_blind": ("outputs/blind_review/packet.jsonl", "outputs/blind_review/key.json", "blind"),
    "nir1_qa_pilot": ("outputs/qa_pilot/review/packet.jsonl", "outputs/qa_pilot/review/reviews.json", "triage"),
    "nir2_eval": ("outputs/nir2/eval/review/packet.jsonl", "outputs/nir2/eval/review/reviews.json", "triage"),
    "nir2_extension": ("outputs/nir2/extension/review/packet.jsonl", "outputs/nir2/extension/review/reviews.json", "triage"),
    "nir4_eda": ("outputs/nir4/review2/eda_review/packet.jsonl", "outputs/nir4/review2/eda_review/reviews.json", "triage"),
    "nir3_eval": ("outputs/nir3/eval/review/packet.jsonl", "outputs/nir3/eval/review/labels.jsonl", "chain"),
    "nir3_swaps_even": ("outputs/nir3/swaps/quality/even/packet.jsonl", "outputs/nir3/swaps/quality/even/labels.jsonl", "swap"),
    "nir3_swaps_odd": ("outputs/nir3/swaps/quality/odd/packet.jsonl", "outputs/nir3/swaps/quality/odd/labels.jsonl", "swap"),
    "nir4_acceptance": ("outputs/nir4/detectors/acceptance/packet.jsonl", "outputs/nir4/detectors/acceptance/labels.jsonl", "chain"),
    "nir4_guards": ("outputs/nir4/review2/guards_review/packet.jsonl", "outputs/nir4/review2/guards_review/labels.jsonl", "chain"),
    "nir4_eval_sberquad_pbase": ("outputs/nir4/eval/runs/eval-sberquad-pbase/packet/packet.jsonl", "outputs/nir4/eval/runs/eval-sberquad-pbase/packet/labels.jsonl", "chain"),
    "nir4_eval_sberquad_pstrict": ("outputs/nir4/eval/runs/eval-sberquad-pstrict/packet/packet.jsonl", "outputs/nir4/eval/runs/eval-sberquad-pstrict/packet/labels.jsonl", "chain"),
    "nir4_eval_xquad_pbase": ("outputs/nir4/eval/runs/eval-xquad-pbase/packet/packet.jsonl", "outputs/nir4/eval/runs/eval-xquad-pbase/packet/labels.jsonl", "chain"),
    "nir4_eval_xquad_pstrict": ("outputs/nir4/eval/runs/eval-xquad-pstrict/packet/packet.jsonl", "outputs/nir4/eval/runs/eval-xquad-pstrict/packet/labels.jsonl", "chain"),
    "ner_eval": ("outputs/ner/eval/review/packet.jsonl", "outputs/ner/eval/review/reviews.json", "ner"),
}


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path):
    with open(ROOT / path, encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sentence_bounds(text):
    """[(start, stop)] of the sentences of `text` by razdel (the segmenter the parsers of the project use)."""
    from razdel import sentenize
    return [(s.start, s.stop) for s in sentenize(text)]


def changed_sentences(before, after):
    """(before part, after part, start) — the whole sentences of the two texts that cover their difference; the text
    before `start` is the same in both. None when the texts are equal."""
    if before == after:
        return None
    prefix = 0
    limit = min(len(before), len(after))
    while prefix < limit and before[prefix] == after[prefix]:
        prefix += 1
    suffix = 0
    while suffix < limit - prefix and before[-1 - suffix] == after[-1 - suffix]:
        suffix += 1
    end_a, end_b = len(before) - suffix, len(after) - suffix

    def cover(text, lo, hi):
        bounds = sentence_bounds(text)
        hi = max(hi, lo + 1)
        inside = [(s, e) for s, e in bounds if s < hi and e > lo] or [min(bounds, key=lambda b: abs(b[0] - lo))]
        return inside[0][0], inside[-1][1]

    sa, ea = cover(before, prefix, end_a)
    sb, eb = cover(after, prefix, end_b)
    start = min(sa, sb)
    # the tail after the difference is common: stop both parts at the same distance from the end
    tail = max(len(before) - ea, len(after) - eb) if (len(before) - ea) == (len(after) - eb) else None
    if tail is None:
        tail = min(len(before) - ea, len(after) - eb)
    return before[start:len(before) - tail].strip(), after[start:len(after) - tail].strip(), start


def mark(text, start, end):
    return f"{text[:start]}{OPEN}{text[start:end]}{CLOSE}{text[end:]}"


def mark_first(text, answer):
    """The first occurrence of `answer` in `text` marked (case ignored when needed); the text as it is when absent."""
    if not answer:
        return text, False
    at = text.find(answer)
    if at < 0:
        at = text.lower().find(answer.lower())
    if at < 0:
        return text, False
    return mark(text, at, at + len(answer)), True


def step_unit(before, after, question=None, answer_before=None, answer_after=None, kind="step", mentions=None):
    """A unit of type step; its id is the hash of what the annotator sees."""
    unit = {"type": kind, "before": before, "after": after}
    if question is not None:
        unit |= {"question": question, "answer_before": answer_before, "answer_after": answer_after}
    if mentions:
        unit["mentions"] = list(mentions)
    unit["id"] = "s" + digest(json.dumps([unit.get(k) for k in ("type", "before", "after", "question", "answer_before",
                                                                 "answer_after", "mentions")], ensure_ascii=False))[:16]
    return unit


def source_unit(question, sentence, answer):
    unit = {"type": "source", "question": question, "sentence": sentence, "answer": answer}
    unit["id"] = "q" + digest(json.dumps([question, sentence, answer], ensure_ascii=False))[:16]
    return unit


def answer_sentence(context, start, end):
    """The sentence of `context` with the answer [start, end) marked, and the sentence before it (or "")."""
    bounds = sentence_bounds(context)
    index = next((i for i, (s, e) in enumerate(bounds) if s <= start < e), None)
    if index is None:
        return mark(context, start, end), ""
    s, e = bounds[index]
    previous = context[bounds[index - 1][0]:bounds[index - 1][1]] if index else ""
    return mark(context[s:e], start - s, end - s), previous


def qa_full_context(context, new_context, question, start_before, answer_before, start_after, answer_after):
    """(source unit, [step unit]) of a single move written as full texts with answer offsets."""
    sentence, previous = answer_sentence(context, start_before, start_before + len(answer_before))
    source = source_unit(question, (previous + " " + sentence).strip(), answer_before)
    part = changed_sentences(context, new_context)
    if part is None:
        return source, []
    before, after, offset = part
    lo = context.find(before, offset)
    with_answer = lo >= 0 and lo <= start_before < lo + len(before)
    if with_answer:
        b = mark(context, start_before, start_before + len(answer_before))[lo:lo + len(before) + 2]
        hi = new_context.find(after, offset)
        a = (mark(new_context, start_after, start_after + len(answer_after))[hi:hi + len(after) + 2]
             if hi >= 0 and start_after is not None and hi <= start_after < hi + len(after) else mark_first(after, answer_after)[0])
        return source, [step_unit(b, a, question, answer_before, answer_after)]
    return source, [step_unit(before, after)]


def items_of(name):
    """[(item uid, {"source": unit | None, "steps": [unit], "swap": bool})] of the archive `name`."""
    packet, _, schema = ARCHIVES[name]
    rows = read_jsonl(packet)
    out = []
    for row in rows:
        uid = f"{name}/{row.get('item', row.get('case_id'))}"
        if schema in ("nir1", "blind"):
            a, na = row["answers"][0], row["new_answers"][0]
            source, steps = qa_full_context(row["context"], row["new_context"], row["question"], a["start"], a["text"],
                                            na["start"], na["text"])
        elif schema == "confirmation":
            src, ta = row["source"], row["transformed_answer"]
            text, start = src["answers"]["text"][0], src["answers"]["answer_start"][0]
            source, steps = qa_full_context(src["context"], row["transformed_context"], src["question"], start, text,
                                            ta.get("start"), ta.get("text") or text)
        elif schema == "swap":
            text, start = row["answers"]["text"][0], row["answers"]["answer_start"][0]
            new_start = row["new_answers"]["answer_start"][0]
            source, steps = qa_full_context(row["context"], row["new_context"], row["question"], start, text,
                                            new_start, row["new_answers"]["text"][0])
            steps = [dict(s, type="swap") | {"id": "w" + s["id"][1:]} for s in steps]
        elif schema == "triage":
            gold_b = (row.get("gold_before") or row.get("gold") or [""])[0]
            gold_a = (row.get("gold_after") or [gold_b])[0]
            sb, sa = row["sentence_before"], row["sentence_after"]
            source = source_unit(row["question"], mark_first(sb, gold_b)[0], gold_b)
            if sb == sa:
                steps = []
            else:
                mb, found = mark_first(sb, gold_b)
                if found:
                    steps = [step_unit(mb, mark_first(sa, gold_a)[0], row["question"], gold_b, gold_a)]
                else:
                    steps = [step_unit(sb, sa)]
        elif schema == "chain":
            gold_b, gold_a = row["gold_before"][0], row["gold_after"][0]
            # one state of NIR-3 has no answer sentence (the answer spans sentences): the source is its answer alone
            sentence = row.get("answer_sentence_before") or f"{OPEN}{gold_b}{CLOSE}"
            source = source_unit(row["question"], mark_first(sentence, gold_b)[0] if OPEN not in sentence else sentence, gold_b)
            steps = []
            for step in row["steps"]:
                mb, found = mark_first(step["before"], gold_b)
                if found:
                    ma, _ = mark_first(step["after"], gold_a)
                    steps.append(step_unit(mb, ma, row["question"], gold_b, gold_a))
                else:
                    steps.append(step_unit(step["before"], step["after"]))
        elif schema == "ner":
            source = None
            changed = row["changed_sentence"]
            steps = [step_unit(changed["before"], changed["after"], mentions=row.get("mentions"), kind="ner")]
        else:
            raise ValueError(schema)
        out.append((uid, {"source": source, "steps": steps}))
    return out


def order_key(unit_id):
    return digest(SEED + unit_id)


REPEAT_SHARE = 0.04


def repeated(unit_id):
    return int(digest(SEED + "-repeat" + unit_id), 16) < REPEAT_SHARE * 2 ** 256


def mix_repeats(chosen, again, batch_size):
    """The units with their repeats spread over the batches; a repeat never shares a batch with its unit."""
    rows = list(chosen)
    batch_of = {u["id"]: n // batch_size for n, u in enumerate(rows)}
    batches = -(-len(rows) // batch_size)
    for r in sorted(again, key=lambda u: order_key(u["id"])):
        own = batch_of[r["id"][1:]]
        target = (own + batches // 2) % batches if batches > 1 else own
        rows.insert(min(len(rows), target * batch_size + batch_size // 2), r)
    return rows


def build_packet(output=OUTPUT, batch_size=BATCH_SIZE):
    units, items = {}, []
    for name in ARCHIVES:
        for uid, parts in items_of(name):
            entry = {"item": uid, "archive": name, "source": None, "steps": []}
            if parts["source"]:
                units.setdefault(parts["source"]["id"], parts["source"])
                entry["source"] = parts["source"]["id"]
            for step in parts["steps"]:
                units.setdefault(step["id"], step)
                entry["steps"].append(step["id"])
            items.append(entry)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "units.jsonl", sorted(units.values(), key=lambda u: u["id"]))
    write_jsonl(output / "items.jsonl", items)
    batches = output / "batches"
    batches.mkdir(exist_ok=True)
    for old in batches.glob("*.jsonl"):
        old.unlink()
    repeats = {}
    for kind, prefix in (("source", "q"), ("step", "s")):
        chosen = sorted((u for u in units.values() if (u["type"] == "source") == (kind == "source")),
                        key=lambda u: order_key(u["id"]))
        # §24.5: about 4 % of the units again under another id, in another batch (self-consistency, not accuracy)
        again = [dict(u, id="r" + u["id"]) for u in chosen if repeated(u["id"])]
        repeats |= {r["id"]: r["id"][1:] for r in again}
        chosen = mix_repeats(chosen, again, batch_size)
        for n in range(0, len(chosen), batch_size):
            write_jsonl(batches / f"{prefix}{n // batch_size + 1:03d}.jsonl",
                        [{k: v for k, v in u.items()} for u in chosen[n:n + batch_size]])
    write_jsonl(output / "repeats.jsonl", [{"repeat": k, "unit": v} for k, v in sorted(repeats.items())])
    counts = {"items": len(items), "units": dict(Counter(u["type"] for u in units.values())), "repeats": len(repeats),
              "items_by_archive": dict(Counter(i["archive"] for i in items)),
              "items_without_steps": sum(not i["steps"] for i in items),
              "step_references": sum(len(i["steps"]) for i in items)}
    (output / "packet.json").write_text(json.dumps(counts, ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
                                        newline="\n")
    return counts


# ---- §24.4: verdicts of units and labels of items ------------------------------------------------------------------

FIELD_VALUES = {"meaning": ("SAME", "UNSURE", "CHANGED"), "grammar": ("OK", "UNSURE", "MARKED", "BROKEN"),
                "answer": ("CORRECT", "UNSURE", "WRONG"), "coherence": ("OK", "UNSURE", "BROKEN"),
                "source": ("OK", "QUESTIONABLE", "DEFECT")}
NEGATIVE = {"CHANGED", "WRONG", "MARKED", "BROKEN", "DEFECT"}
POSITIVE = {"SAME", "CORRECT", "OK"}
GOOD, UNSURE, BAD = "good", "unsure", "bad"
RANK = {f: {v: n for n, v in enumerate(values)} for f, values in FIELD_VALUES.items()}


def fields_of(unit):
    if unit["type"] == "source":
        return ("source",)
    out = ["meaning", "grammar"]
    if "question" in unit:
        out.append("answer")
    if unit["type"] == "swap":
        out.append("coherence")
    return tuple(out)


def verdict(values):
    """good / unsure / bad of the values of one unit (§24.4)."""
    values = list(values)
    if any(v in NEGATIVE for v in values):
        return BAD
    if all(v in POSITIVE for v in values):
        return GOOD
    return UNSURE


def read_annotator(directory, units):
    """{unit id: {field: value, note}} of the files of an annotator; repeats (id r…) apart. Problems listed."""
    labels, repeats, problems = {}, {}, []
    for path in sorted(Path(directory).glob("*.jsonl")):
        for line in path.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            uid = row.get("id", "")
            base = uid[1:] if uid.startswith("r") else uid
            unit = units.get(base)
            if unit is None:
                problems.append(f"{path.name}: unknown id {uid}")
                continue
            entry = {}
            for field in fields_of(unit):
                value = row.get(field)
                if field == "answer" and value is None:
                    value = "CORRECT"
                if value not in FIELD_VALUES[field]:
                    problems.append(f"{path.name}: {uid} {field}={value!r}")
                    value = None
                entry[field] = value
            entry["note"] = row.get("note", "")
            (repeats if uid.startswith("r") else labels)[base] = entry
    missing = sorted(set(units) - set(labels))
    return labels, repeats, problems, missing


def unit_verdict(unit, entry):
    if entry is None or any(entry.get(f) is None for f in fields_of(unit)):
        return None
    return verdict(entry[f] for f in fields_of(unit))


def worst(entries, field, default):
    values = [e[field] for e in entries if e.get(field)]
    return max(values, key=lambda v: RANK[field][v]) if values else default


def item_label(item, schema, units, labels, verdicts=None):
    """The new label of an archive item in the terms of its old file (§24.4); `verdicts` — {unit id: good/unsure/bad}
    overriding the fields (the consensus labels): then the fields are not written, only the status / label."""
    steps = [labels.get(s) for s in item["steps"]]
    source = labels.get(item["source"]) if item["source"] else None
    if verdicts is not None:
        step_v = [verdicts.get(s) for s in item["steps"]]
        source_v = verdicts.get(item["source"]) if item["source"] else GOOD
        return label_from_verdicts(schema, step_v, source_v)
    if any(s is None for s in steps) or (item["source"] and source is None):
        return None
    step_v = [verdict(e[f] for f in fields_of(units[sid])) for sid, e in zip(item["steps"], steps)]
    source_v = verdict([source["source"]]) if source else GOOD
    out = label_from_verdicts(schema, step_v, source_v)
    if schema in ("nir1", "blind", "confirmation", "swap"):
        grammar = worst(steps, "grammar", "OK")
        fields = {"source": source["source"] if source else "OK", "meaning": worst(steps, "meaning", "SAME"),
                  "answer": worst(steps, "answer", "CORRECT"),
                  "grammar": "BROKEN" if grammar == "MARKED" else grammar, "grammar_r2": grammar}
        if schema == "swap":
            fields["coherence"] = worst(steps, "coherence", "OK")
        out["fields"] = fields
    return out


def label_from_verdicts(schema, step_v, source_v):
    if None in step_v or source_v is None:
        return None
    worst_step = BAD if BAD in step_v else UNSURE if UNSURE in step_v else GOOD
    if schema in ("nir1", "blind", "confirmation", "swap"):
        transformation = {GOOD: "PLAUSIBLE", UNSURE: "REVIEW", BAD: "REJECT"}[worst_step]
        overall = ("REJECT" if source_v == BAD else "REVIEW" if source_v == UNSURE and transformation == "PLAUSIBLE"
                   else transformation)
        return {"transformation_status": transformation, "overall_status": overall,
                "suitable": overall == "PLAUSIBLE", "verdict": {"PLAUSIBLE": GOOD, "REVIEW": UNSURE, "REJECT": BAD}[overall]}
    if schema == "triage":
        label = ("source_defect" if source_v == BAD else "transformation_defect" if worst_step == BAD
                 else "model_error" if worst_step == GOOD else "ambiguous")
        return {"label": label, "suitable": label == "model_error",
                "verdict": {"model_error": GOOD, "ambiguous": UNSURE}.get(label, BAD)}
    if schema == "chain":
        if BAD in step_v:
            return {"label": "defective_move", "move": step_v.index(BAD) + 1, "suitable": False, "verdict": BAD}
        if source_v == BAD:
            return {"label": "source_defect", "move": None, "suitable": False, "verdict": BAD}
        label = "ambiguous" if UNSURE in step_v else "sound"
        return {"label": label, "move": None, "suitable": label == "sound", "verdict": GOOD if label == "sound" else UNSURE}
    if schema == "ner":
        label = {GOOD: "sound", UNSURE: "ambiguous", BAD: "defective"}[worst_step]
        return {"label": label, "suitable": label == "sound", "verdict": worst_step}
    raise ValueError(schema)


def old_labels():
    """{item uid: {"verdict": good/unsure/bad, "label": the old label or status, "note": …}} of the published files."""
    from scripts import nir3_swap_quality
    out = {}
    for name, (packet, labels_path, schema) in ARCHIVES.items():
        path = ROOT / labels_path
        if schema in ("nir1",):
            reviews = json.loads(path.read_text(encoding="utf8"))["reviews"]
            for item, r in reviews.items():
                out[f"{name}/{item}"] = status_entry(r["overall_status"], r.get("note", ""), r.get("grammar"))
        elif schema == "confirmation":
            reviews = json.loads(path.read_text(encoding="utf8"))["reviews"]
            for r in reviews.values():
                out[f"{name}/{r['case_id']}"] = status_entry(r["status"], r.get("note", ""), None)
        elif schema == "blind":
            key = json.loads(path.read_text(encoding="utf8"))["items"]
            for item, k in key.items():
                r = k["assistant_review"]
                out[f"{name}/{item}"] = status_entry(r["overall_status"], "", r.get("grammar"))
        elif schema in ("triage", "ner"):
            reviews = json.loads(path.read_text(encoding="utf8"))["reviews"]
            for item, r in reviews.items():
                label = r["label"]
                v = {"model_error": GOOD, "sound": GOOD, "ambiguous": UNSURE}.get(label, BAD)
                out[f"{name}/{item}"] = {"verdict": v, "label": label, "note": r.get("note", "")}
        elif schema == "chain":
            for r in read_jsonl(labels_path):
                label = r["label"]
                v = {"sound": GOOD, "ambiguous": UNSURE}.get(label, BAD)
                out[f"{name}/{r['item']}"] = {"verdict": v, "label": label, "move": r.get("move"), "note": r.get("note", "")}
        elif schema == "swap":
            for r in read_jsonl(labels_path):
                overall = nir3_swap_quality.statuses(r)[1]
                out[f"{name}/{r['item']}"] = status_entry(overall, r.get("note", ""), r.get("grammar"))
    return out


def status_entry(status, note, grammar):
    return {"verdict": {"PLAUSIBLE": GOOD, "REVIEW": UNSURE, "REJECT": BAD}[status], "label": status, "note": note,
            "grammar": grammar}


MARKED_WORDS = ("marked", "маркир", "непривыч", "необычн", "глагол в конце")


def merge(annotator="a1", output=OUTPUT):
    """labels_<strict|annotator>.jsonl: the labels of every item by the annotator (A1 — the strict labelling)."""
    units = {u["id"]: u for u in read_jsonl(output / "units.jsonl")}
    items = read_jsonl(output / "items.jsonl")
    labels, repeats, problems, missing = read_annotator(output / annotator, units)
    rows = []
    for item in items:
        schema = ARCHIVES[item["archive"]][2]
        label = item_label(item, schema, units, labels)
        rows.append({"item": item["item"], "archive": item["archive"], "schema": schema, "independent": False,
                     "annotator": annotator, **(label or {"missing": True})})
    name = "labels_strict.jsonl" if annotator == "a1" else f"labels_{annotator}.jsonl"
    write_jsonl(output / name, rows)
    unit_rows = [{"id": uid, "type": units[uid]["type"], **e, "verdict": unit_verdict(units[uid], e)}
                 for uid, e in sorted(labels.items())]
    write_jsonl(output / f"{annotator}_units.jsonl", unit_rows)
    same = [unit_verdict(units[u], labels[u]) == unit_verdict(units[u], r) for u, r in repeats.items() if u in labels]
    return {"units_labelled": len(labels), "units_missing": len(missing), "problems": problems[:20],
            "problem_count": len(problems), "items": len(rows), "items_missing": sum("missing" in r for r in rows),
            "repeats": len(repeats), "repeat_verdict_agreement": round(sum(same) / len(same), 4) if same else None}


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("packet", help="units, items and batches of the relabelling")
    command = sub.add_parser("merge", help="labels of the items by an annotator (a1 — the strict labelling)")
    command.add_argument("--annotator", default="a1")
    args = cli.parse_args()
    if args.command == "packet":
        print(json.dumps(build_packet(), ensure_ascii=False, indent=1))
    elif args.command == "merge":
        print(json.dumps(merge(args.annotator), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
