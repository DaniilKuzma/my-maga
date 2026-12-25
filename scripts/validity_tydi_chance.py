"""Задача 4, after the runs and before any label (research/validity.md §11.5). Written before the runs were finished.

  python scripts/validity_tydi_chance.py gap        -> outputs/validity/tydi/gap.json        the naive gap: is У1 testable at all
  python scripts/validity_tydi_chance.py chance     -> chance.json     У1 and У1б for 2000, 3000, 4000 labels on the real pairs:
                                                       only the validity is random; the plan and the shares allowed by the labels
  python scripts/validity_tydi_chance.py precision  -> precision.json  Т1–Т3 for 2000 pairs, descriptively for 3000 (grid of §9.6)
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import validity_estimate as v  # sets one thread per process before numpy

import numpy as np

import validity
from validity import estimate as e, simulate as s
from scripts.validity_tydi import MODELS, write


def complete():
    """The five runs, all finished; the chance is not counted on a part of them."""
    runs = {m: json.loads((s.TYDI["runs"] / m / "run.json").read_text(encoding="utf-8")) for m in MODELS}
    bad = [m for m, r in runs.items() if r["status"] != "complete"]
    if bad or len({r["items"] for r in runs.values()}) != 1:
        raise SystemExit(f"runs not complete: {bad}")


def table(rows, contexts):
    out = np.zeros((contexts, 3, 2, 3))
    np.add.at(out, (rows[:, 0], e.MASS, np.where(rows[:, 3] == 1, e.BROKEN, e.OTHER), rows[:, 2]), 1)
    return out


def naive(rows, contexts):
    """The naive rates and their gap with 95 % intervals (percentiles for shares, normal for the gap; §10.1)."""
    t = table(rows, contexts)
    point = e.quantities(t.sum(0))
    draws = e.quantities(e.resample(t, validity.RESAMPLES, np.random.default_rng(validity.SEEDS["bootstrap"])))
    return {k: {"value": float(point[k]), "interval": e.interval(float(point[k]), draws[k], "normal" if k == "gap_naive" else "percentile", k != "gap_naive")}
            for k in ("naive_ALLOW", "naive_all", "gap_naive")}


def gap(_):
    complete()
    out = {}
    for unit in ("article", "paragraph"):
        rows, contexts, tests, models = s.load_tydi(unit)
        out[unit] = {"units": contexts, "tests": tests, **naive(rows, contexts)}
    rows, contexts, _, models = s.load_tydi()
    cells = lambda r: {"pairs": np.bincount(r[:, 2], minlength=3).tolist(), "violations": np.bincount(r[r[:, 3] == 1, 2], minlength=3).tolist()}
    violated = rows[rows[:, 3] == 1]
    document = {"testable": out["article"]["gap_naive"]["interval"][0] > 0, **out, "together": cells(rows),
                "distinct_tests_with_a_violation": np.bincount(np.unique(violated[:, 1:3], axis=0)[:, 1], minlength=3).tolist(),
                "by_model": {m: {**cells(rows[rows[:, 4] == i]), **naive(rows[rows[:, 4] == i], contexts)} for i, m in enumerate(models)}}
    write("gap.json", document)
    print(json.dumps(document, ensure_ascii=False, indent=1))


def chance(args):
    complete()
    rows, parts = [], collections.defaultdict(list)
    tasks = [(who, a, b, 1000, "real", False) for who in ("expected chance", "plan") for a, b in v.chunks(args.repetitions, 50)]
    for task, (_, _, out) in zip(tasks, v.run(s.budget, tasks)):
        parts[task[0]].append(out)
    for who, out in parts.items():
        out = np.concatenate(out)
        for b, labels in enumerate(s.LABELS):
            h1, h1b = out[:, b, 0] > 0, out[:, b, 1] > 0
            rows.append({"labeller": who, "labels": labels or "all", "repetitions": len(out), "h1": h1.mean(), "h1b": h1b.mean(), "both": (h1 & h1b).mean(),
                         "width_theta_all": out[:, b, 2].mean(), "distinct_tests": out[:, b, 3].mean()})
            print(json.dumps(rows[-1], default=float), flush=True)
    both = next(r["both"] for r in rows if r["labeller"] == "expected chance" and r["labels"] == 3000)
    write("chance.json", {"threshold": .5, "chance_at_3000": float(both), "tell_the_user": bool(both < .5), "cells": json.loads(json.dumps(rows, default=float))})


def widths(x, rng):
    """The widths of the three ways from the estimates (repetition, way) and their ratios with intervals (§9.6)."""
    width = lambda a: np.diff(np.percentile(a, [2.5, 97.5], axis=0), axis=0)[0]
    w, b = width(x), np.array([width(x[rng.integers(0, len(x), len(x))]) for _ in range(1000)])
    ratio = lambda j: {"ratio": float(w[j] / w[2]), "interval": np.percentile(b[:, j] / b[:, 2], [2.5, 97.5]).tolist()}
    return {"width": w[:3].tolist(), "t1": ratio(0), "t2": ratio(1)}


def precision(args):
    complete()
    rng, got, rows = np.random.default_rng(validity.SEEDS["simulation"]), collections.defaultdict(list), []
    tasks = [(i, a, b, 0, "real", n) for n in (2000, 3000) for i in range(len(s.GRID)) for a, b in v.chunks(args.repetitions, 250)]
    for t, (_, _, out) in zip(tasks, v.run(s.precision, tasks)):
        got[t[0], t[5]].append(out[:, :, 0])
    for (i, n), x in got.items():
        rows.append({"shares": list(s.GRID)[i], "labels": n, **widths(np.concatenate(x), rng)})
        print(json.dumps(rows[-1]), flush=True)
    write("precision.json", {"repetitions": args.repetitions, "grid": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    for f, repetitions in ((gap, 0), (chance, 2000), (precision, 5000)):
        c = commands.add_parser(f.__name__)
        c.add_argument("--repetitions", type=int, default=repetitions)
        c.set_defaults(run=f)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
