"""Задача 6 (research/validity.md §16): the count from the labels of Задачи 4 and 5 and the signals of scripts/validity_signals.py.

  python scripts/validity_selection.py main      -> outputs/validity/selection/result.json
  python scripts/validity_selection.py tables    the tables of research/validity.md §17
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "4")
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import validity_models_plan as plan, validity_models_result as five, validity_packet as c, validity_signals as signals, validity_tydi_result as four
from validity import models as m5, result as m4, selection as s

OUT = signals.OUT
QA = ("sberquad_val_eval", "xquad_ru", "E", "TyDi QA")
BUDGETS = (750, 1500, 3000)
TITLES = five.TITLES


def rows_of_models(reading):
    """The labelled tests of Задача 5; a violation has the weight of its test."""
    key, a1 = json.loads(signals.KEYS["models"].read_text(encoding="utf-8")), five.tydi.labels_of_a1()
    fields, out = m5.fields_of_tests(key, a1), {}
    for corpus, groups in key["corpora"].items():
        pairs = plan.pairs_of(corpus)
        some = set(five.whole(corpus, {m for m, _ in pairs}))
        good, weight, of = m5.valid(fields[corpus], reading), m5.weights(groups), defaultdict(list)
        for (m, t), (x, _, broken) in pairs.items():
            if m in some and t in weight:
                of[t].append((x, broken))
        out[corpus] = {t: {"context": x[0][0], "w": weight[t], "pairs": len(x), "failed": sum(b for _, b in x), "broken": [weight[t]] * sum(b for _, b in x), "good": good[t]}
                       for t, x in of.items()}
    return out


def rows_of_tydi(reading):
    """The labelled tests of Задача 4: pairs were drawn, so the weight of a test is the sum of the weights of its drawn pairs over
    the number of its pairs."""
    folder = signals.KEYS["tydi"].parent
    key = json.loads(signals.KEYS["tydi"].read_text(encoding="utf-8"))
    a1 = {r["id"]: r for p in sorted((folder / "a1").glob("*.jsonl")) for r in c.read(p)}
    good, pairs = m4.valid(m4.fields_of_tests(key, a1), reading), four.read_pairs()
    size = Counter((broken, g) for _, g, broken in pairs.values())
    drawn = [tuple(p) for x in key["samples"].values() for p in x]
    taken = Counter((pairs[p][2], pairs[p][1]) for p in drawn)
    of, out = defaultdict(list), {}
    for (m, t), (x, g, broken) in pairs.items():
        of[t].append((x, broken))
    for p in drawn:
        x, g, broken = pairs[p]
        t, w = p[1], size[broken, g] / taken[broken, g]
        row = out.setdefault(t, {"context": x, "w": 0., "pairs": len(of[t]), "failed": sum(b for _, b in of[t]), "broken": [], "good": good[t]})
        row["w"] += w / row["pairs"]
        if broken:
            row["broken"].append(w)
    return out


def yandex():
    """{unit: the step is valid by the labels of A3} of TyDi QA."""
    fits = m4.READINGS["main"]
    return {r["id"]: all(r[f] in fits[f] for f in ("grammar", "meaning", "answer")) for r in c.read(signals.KEYS["tydi"].parent / "yandex/units.jsonl") if r["id"][0] == "s"}


def load(reading):
    """{corpus: [row with its signals]}."""
    tests = rows_of_models(reading) | {"TyDi QA": rows_of_tydi(reading)}
    units, judge = signals.labelled(), yandex()
    path = OUT / "delta_lp.jsonl"
    delta = {r["id"]: r["delta_lp"] for r in c.read(path)} if path.exists() else {}
    out = defaultdict(list)
    for r in c.read(OUT / "signals.jsonl"):
        corpus, t = r["corpus"], r["test"]
        if t in tests[corpus]:
            unit = units[corpus][t]
            out[corpus].append(tests[corpus][t] | r | {"delta": delta.get(unit), "yandex": judge.get(unit) if corpus == "TyDi QA" else None})
    if {k: len(x) for k, x in out.items()} != {k: len(x) for k, x in tests.items()}:
        raise SystemExit("a labelled test has no signals")
    return dict(out)


def rules_only(r):
    return r["layer"] == "ALLOW" or r["codes"] == ["parser_disagreement"]


def best_delta(rows, share):
    """The tests with the greatest ΔLP, as many (by weight) as `share` of all."""
    total, taken, out = sum(r["w"] for r in rows), 0., set()
    for r in sorted(rows, key=lambda r: (-r["delta"], r["test"])):
        if taken + r["w"] / 2 > share * total:
            break
        taken += r["w"]
        out.add(r["test"])
    return [r["test"] in out for r in rows]


def kept(rows):
    allow, risk = [r["layer"] == "ALLOW" for r in rows], [r["layer"] != "REJECT" for r in rows]
    out = {"all": [True] * len(rows), "ALLOW": allow, "ALLOW+DEFER": risk, "rules": [rules_only(r) for r in rows], "reparse": [r["reparse"] for r in rows],
           "udpipe": [r["udpipe"] for r in rows], "ALLOW&udpipe": [a and r["udpipe"] for a, r in zip(allow, rows)], "ALLOW&guards": [a and not r["guards"] for a, r in zip(allow, rows)]}
    if all(r["delta"] is not None for r in rows):
        share = lambda mask: sum(r["w"] for r, yes in zip(rows, mask) if yes) / sum(r["w"] for r in rows)
        out |= {"delta=ALLOW": best_delta(rows, share(allow)), "delta=ALLOW+DEFER": best_delta(rows, share(risk))}
    if all(r["yandex"] is not None for r in rows):
        out["yandex"] = [r["yandex"] for r in rows]
    return out


def strata(rows):
    out = {"generator": [r["layer"] for r in rows], "rules": [rules_only(r) for r in rows], "reparse": [r["reparse"] for r in rows], "udpipe": [r["udpipe"] for r in rows]}
    if all(r["delta"] is not None for r in rows):
        total, order, place = sum(r["w"] for r in rows), sorted(range(len(rows)), key=lambda i: rows[i]["delta"]), 0.
        out["delta"] = [0] * len(rows)
        for i in order:
            out["delta"][i] = min(int(3 * place / total), 2)
            place += rows[i]["w"]
    if all(r["yandex"] is not None for r in rows):
        out["yandex"] = [r["yandex"] for r in rows]
    return out | {"control": [s.thirds(r["test"]) for r in rows]}


def by_codes(rows):
    """Defects among the tests of every code, all and with this code only, and of ALLOW."""
    codes = sorted({x for r in rows for x in r["codes"]})
    out = {"ALLOW": s.defects(rows, [r["layer"] == "ALLOW" for r in rows]), "all": s.defects(rows, [True] * len(rows)), "codes": {}}
    for code in codes:
        out["codes"][code] = {"any": s.defects(rows, [code in r["codes"] for r in rows]), "sole": s.defects(rows, [signals.sole(r) == code for r in rows])}
    return out


def torn(rows):
    """Tests with a torn date by layers, and what the rule would take from ALLOW."""
    out = {}
    for g in ("ALLOW", "DEFER", "REJECT"):
        own = [r for r in rows if r["layer"] == g and r["torn"]]
        out[g] = s.defects(rows, [r["layer"] == g and bool(r["torn"]) for r in rows]) | {
            "not_valid": sum(not r["good"] for r in own), "sentences": len({r["sentence"] for r in own}), "caught_by_date_split": sum("date_split" in r["guards"] for r in own)}
    out["valid_in_ALLOW"] = [[r["corpus"], r["test"], r["torn"]] for r in rows if r["layer"] == "ALLOW" and r["torn"] and r["good"]]
    return out


def main_result():
    out = {"readings": {}, "layers": {}, "weights": {}}
    for reading in ("main", "second"):
        data = load(reading)
        out["readings"][reading] = {corpus: s.selections(rows, kept(rows)) for corpus, rows in data.items()}
        if reading == "main":
            out["weights"] = {k: {"tests": len(x), "sum_of_weights": sum(r["w"] for r in x)} for k, x in data.items()}
            out["layers"] = {corpus: s.layers(rows, strata(rows), BUDGETS) for corpus, rows in data.items()}
        qa = [r | {"context": f"{k}:{r['context']}"} for k in QA for r in data[k]]
        out[f"codes_{reading}"] = {"QA": by_codes(qa), "NER": by_codes(data["NER"])}
        out[f"torn_{reading}"] = {k: torn(x) for k, x in {**data, "QA": qa}.items()}
        out[f"reparse_{reading}"] = {k: {"removed": s.defects(x, [r["codes"] == ["parser_disagreement"] for r in x]), "ALLOW": s.defects(x, [r["layer"] == "ALLOW" for r in x])}
                                     for k, x in {**data, "QA": qa}.items()}
    (OUT / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("written", {k: (x["tests"], round(x["sum_of_weights"])) for k, x in out["weights"].items()})


if __name__ == "__main__":
    {"main": main_result}[sys.argv[1]]()
