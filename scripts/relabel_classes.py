"""Классы брака среди допущенных ходов (research/method.md §24.9, §24.17).

  python scripts/relabel_classes.py  -> outputs/relabel/classes.json

Совокупность — различные ходы (единицы step) допущенных элементов: НИР-1 (ALLOW хотя бы у одного метода главного
эксперимента), НИР-2 (размеченные тесты слоя S2), шаги ALLOW цепочек (разбор НИР-3, пакеты прогонов eval, приёмка
детекторов). Непригоден — вердикт хода у A1 не «хорошо». Запись хода восстанавливается nir3/moves.py::enumerate_moves
на тексте «было»; признаки — семейство, позиция вставки, сторона переноса относительно p, отношение группы к вершине,
«глагол последний» (условия 2–5 §23.2), длина группы. Классы — значения и пары значений; кандидат — не меньше 15
непригодных и доля не меньше 0,5; крупный — нижняя граница Уилсона выше фона (одиночные кандидаты — все).
В файл пишутся только id и признаки, без текстов.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import relabel

OUTPUT = relabel.OUTPUT / "classes.json"
FEATURES = ("family", "position", "side", "relation", "verb_last", "length")
MIN_UNFIT, MIN_SHARE = 15, 0.5  # §24.9
Z = 1.959963984540054


def wilson(k, n):
    if not n:
        return [None, None]
    p = k / n
    centre, half = p + Z * Z / (2 * n), Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    return [round((centre - half) / (1 + Z * Z / n), 4), round((centre + half) / (1 + Z * Z / n), 4)]


# ---- the population ------------------------------------------------------------------------------------------------

def population(output=relabel.OUTPUT):
    """{unit id: {"sources": {source}, "families": {family from a key}}} of the admitted moves (§24.17)."""
    items = {i["item"]: i for i in relabel.read_jsonl(output / "items.jsonl")}
    units = {u["id"]: u for u in relabel.read_jsonl(output / "units.jsonl")}
    found = defaultdict(lambda: {"sources": set(), "families": set()})
    problems = []

    def add(uid, step, source, family=None):
        steps = items[uid]["steps"]
        if step >= len(steps):
            problems.append(f"{uid}: step {step + 1} of {len(steps)}")
            return
        unit = steps[step]
        if units[unit]["type"] != "step":
            return
        found[unit]["sources"].add(source)
        if family:
            found[unit]["families"].add(family)

    for corpus in ("sberquad", "xquad"):
        selection = json.loads((ROOT / f"outputs/main_experiment/{corpus}/selection.json").read_text(encoding="utf8"))
        for item in selection["items"]:
            if any(v == "ALLOW" for v in item["methods"].values()):
                add(f"nir1_main_{corpus}/{item['item']}", 0, "nir1", item["family"])

    tests = {}  # test_id -> item uid of the archive (§24.15)
    for directory, archive in (("outputs/nir2/eval/review", "nir2_eval"), ("outputs/nir2/extension/review", "nir2_extension")):
        key = json.loads((ROOT / directory / "key.json").read_text(encoding="utf8"))
        for test_id, entry in key["tests"].items():
            prior = entry["prior"]
            if prior is None:
                uid = f"{archive}/{entry['review_item']}"
            else:
                base, name = prior["from"].split("#")
                uid = (f"nir1_qa_pilot/{name}" if base == "outputs/qa_pilot/review" else
                       f"nir1_main_{base.rsplit('/', 1)[1]}/{name}" if base.startswith("outputs/main_experiment/") else
                       tests[name] if base == "outputs/nir2/eval/review" else None)
                if uid is None:
                    raise ValueError(f"{test_id}: unknown origin {prior['from']}")
            tests.setdefault(test_id, uid)
        for group in key["groups"].values():
            if (group["suite"], group["layer"]) == ("S2", "ALLOW"):
                for test in group["items"]:
                    add(tests[test["test_id"]], 0, "nir2")

    nir3 = json.loads((ROOT / "outputs/nir3/eval/review/key.json").read_text(encoding="utf8"))
    for item in nir3["items"]:
        if not item["selected"]:
            continue
        uid = f"nir3_eval/{item['review_item']}" if item["review_item"] else tests[item["state_id"]]
        if len(item["generator_statuses"]) != len(item["families"]):  # three states of NIR-3: statuses all ALLOW
            problems.append(f"{uid}: {len(item['generator_statuses'])} statuses, {len(item['families'])} families "
                            f"({'/'.join(sorted(set(item['generator_statuses'])))}); the steps by the families")
        for step, (status, family) in enumerate(zip(item["generator_statuses"], item["families"])):
            if status == "ALLOW":
                add(uid, step, "nir3", family)
    for run in ("eval-sberquad-pbase", "eval-sberquad-pstrict", "eval-xquad-pbase", "eval-xquad-pstrict"):
        key = json.loads((ROOT / "outputs/nir4/eval/runs" / run / "packet/key.json").read_text(encoding="utf8"))
        for item in key["items"]:
            if item["selected"]:
                if len(item["generator_statuses"]) != len(item["families"]):
                    problems.append(f"{run}/{item['review_item']}: statuses and families differ in number")
                for step, (status, family) in enumerate(zip(item["generator_statuses"], item["families"])):
                    if status == "ALLOW":
                        add(f"nir4_{run.replace('-', '_')}/{item['review_item']}", step, "nir4_eval", family)
    acceptance = json.loads((ROOT / "outputs/nir4/detectors/acceptance/key.json").read_text(encoding="utf-8"))
    for item in acceptance["items"]:
        if item["generator_status"] == "ALLOW":
            add(f"nir4_acceptance/{item['item']}", 0, "nir4_acceptance", item["family"])
    return dict(found), units, problems


# ---- the record of a move and its features -------------------------------------------------------------------------

def clean(text):
    return text.replace("⟦", "").replace("⟧", "")


def move_of(unit, parse):
    """The move of nir3/moves.py whose text after the move is «after» of the unit, or None (§24.17)."""
    from nir3 import moves as mv
    before, after = clean(unit["before"]), clean(unit["after"])
    marked = re.search(r"⟦(.*?)⟧", unit["before"])
    if marked:
        answer, start = marked.group(1), unit["before"].index("⟦")
    else:
        word = re.search(r"\w+", before)
        if word is None:
            return None
        answer, start = word.group(0), word.start()
    row = {"id": unit["id"], "title": "", "context": before, "question": unit.get("question") or "Что?",
           "answers": {"text": [answer], "answer_start": [start]}}
    result = mv.enumerate_moves(row, parse)
    hits = [m for m in result["moves"] if m["context"] == after]
    return hits[0] if hits else None


def features(move, parsed):
    from nir4.detectors import verb_final
    tokens = {t["id"]: t for t in parsed["tokens"]}
    group = move["group"]
    parent = tokens.get(group.get("parent_id")) if group.get("parent_id") else None
    head = tokens.get(group.get("head_id")) if group.get("head_id") else None
    n = len(group.get("token_ids") or [])
    out = {"family": move["family"], "position": move.get("position") or "none",
           "relation": group.get("relation") or "none", "length": "1" if n == 1 else "2-3" if n <= 3 else "4+"}
    t = move["destination_original_offset"]
    if parent is None:
        out["side"] = "нет p"
        out["verb_last"] = "нет"
        return out
    was = "до" if group["start"] < parent["start"] else "после"
    lands = "до" if t <= parent["start"] else "после"
    out["side"] = f"{was}→{lands}"
    sentence = parsed["sentences"][move["sentence_index"]]["token_ids"]
    last = (head is not None and head["id"] in sentence and parent["id"] in sentence and was == "после" and lands == "до"
            and verb_final.ends_part(move, parent))
    out["verb_last"] = "да" if last else "нет"
    return out


# ---- the classes ---------------------------------------------------------------------------------------------------

def classes(rows, base):
    """Every value and every pair of values of two features: n, unfit, share, Wilson interval, candidate, large."""
    groups = defaultdict(list)
    for r in rows:
        for f in FEATURES:
            groups[((f, r["features"][f]),)].append(r)
        for a, b in combinations(FEATURES, 2):
            groups[((a, r["features"][a]), (b, r["features"][b]))].append(r)
    out = []
    for name, members in groups.items():
        k = sum(r["unfit"] for r in members)
        n = len(members)
        share = round(k / n, 4)
        low, high = wilson(k, n)
        candidate = k >= MIN_UNFIT and share >= MIN_SHARE
        out.append({"class": {f: v for f, v in name}, "features": len(name), "moves": n, "unfit": k, "share": share,
                    "wilson95": [low, high], "bad": sum(r["a1"] == relabel.BAD for r in members),
                    "consensus_unfit": sum(r["consensus"] != relabel.GOOD for r in members),
                    "candidate": candidate,
                    "large": candidate and (len(name) == 1 or low > base)})
    return sorted(out, key=lambda c: (-c["large"], -c["candidate"], -(c["wilson95"][0] or 0), -c["moves"]))


def build(output=OUTPUT):
    from nir3 import moves as mv
    admitted, units, problems = population()
    a1 = {r["id"]: r["verdict"] for r in relabel.read_jsonl(relabel.OUTPUT / "a1_units.jsonl")}
    consensus = {r["id"]: r["verdict"] for r in relabel.read_jsonl(relabel.OUTPUT / "consensus_units.jsonl")}
    parse = mv.parser()
    rows, unmatched, mismatched = [], [], []
    for uid in sorted(admitted):
        unit = units[uid]
        move = move_of(unit, parse)
        if move is None:
            unmatched.append(uid)
            continue
        families = admitted[uid]["families"]
        if families and move["family"] not in families:
            mismatched.append({"id": uid, "move": move["family"], "keys": sorted(families)})
        rows.append({"id": uid, "sources": sorted(admitted[uid]["sources"]), "a1": a1[uid], "consensus": consensus[uid],
                     "unfit": a1[uid] != relabel.GOOD, "features": features(move, parse.parse(clean(unit["before"])))})
    base = round(sum(r["unfit"] for r in rows) / len(rows), 4)
    table = classes(rows, base)
    by_source = {s: {"moves": sum(s in a["sources"] for a in admitted.values()),
                     "matched": sum(s in r["sources"] for r in rows),
                     "unfit": sum(s in r["sources"] and r["unfit"] for r in rows)}
                 for s in ("nir1", "nir2", "nir3", "nir4_eval", "nir4_acceptance")}
    document = {"schema": "relabel_classes", "definitions": "research/method.md §24.9, §24.17", "independent": False,
                "population": {"moves": len(admitted), "matched": len(rows), "unmatched": len(unmatched),
                               "family_mismatches": len(mismatched), "by_source": by_source,
                               "step_problems": problems},
                "base_unfit_share": base, "base_bad_share": round(sum(r["a1"] == relabel.BAD for r in rows) / len(rows), 4),
                "rule": {"min_unfit": MIN_UNFIT, "min_share": MIN_SHARE},
                "counts": {"classes": len(table), "candidates": sum(c["candidate"] for c in table),
                           "large": sum(c["large"] for c in table)},
                "classes": [c for c in table if c["candidate"]],
                "features_by_value": {f: dict(sorted(Counter(r["features"][f] for r in rows).items())) for f in FEATURES},
                "unmatched": unmatched, "family_mismatches": mismatched,
                "moves": [{"id": r["id"], "sources": r["sources"], "a1": r["a1"], "consensus": r["consensus"],
                           **r["features"]} for r in rows]}
    document["coverage"] = coverage(document)
    relabel.write_json(output, document)
    return document


# ---- coverage of the large classes by the guards (§24.18) ----------------------------------------------------------

COVER = {"verb_final": lambda m: m["family"] == "argument_group_move" and m["verb_last"] == "да",
         "object_fronting": lambda m: (m["family"] == "argument_group_move" and m["relation"] == "obj"
                                       and m["side"] == "после→до")}


def coverage(document):
    """For every large class: the unfit moves covered by verb_final and by the new guard object_fronting, the rest and
    whether it stays above the background (unfit >= 15 and the lower Wilson bound above it) — §24.18."""
    base = document["base_unfit_share"]
    out = []
    for c in document["classes"]:
        if not c["large"]:
            continue
        members = [m for m in document["moves"] if all(m[f] == v for f, v in c["class"].items())]
        unfit = lambda ms: sum(m["a1"] != relabel.GOOD for m in ms)
        covered = {name: unfit([m for m in members if rule(m)]) for name, rule in COVER.items()}
        rest = [m for m in members if not any(rule(m) for rule in COVER.values())]
        k, n = unfit(rest), len(rest)
        low = wilson(k, n)[0]
        out.append({"class": c["class"], "moves": c["moves"], "unfit": c["unfit"], "covered_unfit": covered,
                    "rest": {"moves": n, "unfit": k, "share": round(k / n, 4) if n else None, "wilson_low": low},
                    "rest_above_background": k >= MIN_UNFIT and low is not None and low > base})
    return out


if __name__ == "__main__":
    doc = build()
    print(json.dumps({k: doc[k] for k in ("population", "base_unfit_share", "base_bad_share", "counts")},
                     ensure_ascii=False, indent=1))
    print("rest above the background:", [c["class"] for c in doc["coverage"] if c["rest_above_background"]])
