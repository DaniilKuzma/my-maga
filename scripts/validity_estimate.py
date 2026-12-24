"""Задача 3 of PLAN_VALIDITY.md: the simulations and the retrospective of the estimator (research/validity.md §9).

  python scripts/validity_estimate.py choice         -> outputs/validity/estimate/choice.json      coverage, the seeds of the choice
  python scripts/validity_estimate.py check          -> check.json      У2: the chosen interval on new seeds
  python scripts/validity_estimate.py power          -> power.json      У1, У1б, the expected chance (§9.5)
  python scripts/validity_estimate.py precision      -> precision.json  Т1–Т3 (§9.6)
  python scripts/validity_estimate.py budget         -> budget.json     2000–4000 labels at the corrected size (§10.7)
  python scripts/validity_estimate.py precision_size -> precision_size.json  Т1–Т3 at that size, 2000 and 3000 labels
  python scripts/validity_estimate.py retrospective  -> retrospective.json  E, SberQuAD eval, XQuAD (§9.7)

No model is run, no label is made. The simulations take 20–30 minutes on 16 processes; a result is written once per command.
"""
from __future__ import annotations

import argparse
import collections
import json
from multiprocessing import Pool
import os
from pathlib import Path
import sys
import time

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one thread per process: the processes are the parallelism

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import validity
from validity import estimate as e, retrospective, simulate as s

OUTPUT = ROOT / "outputs/validity/estimate"
WORKERS = min(16, max(1, (os.cpu_count() or 2) - 4))
KEEP, THRESHOLD = .935, .93  # §9.4: the primary interval stays; У2


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(name, document):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / name).write_text(json.dumps(document, ensure_ascii=False, indent=1, default=lambda x: x.item()) + "\n", encoding="utf-8", newline="\n")


def run(function, tasks):
    """The results of the tasks in their order; the seeds are those of the repetitions, so the split does not matter."""
    start = time.time()
    with Pool(WORKERS) as pool:
        out = []
        for i, r in enumerate(pool.imap(function, tasks), 1):
            out.append(r)
            if i % max(1, len(tasks) // 10) == 0:
                print(f"{i}/{len(tasks)} {time.time() - start:.0f} s", flush=True)
    return out


def chunks(repetitions, size):
    return [(a, min(repetitions, a + size)) for a in range(0, repetitions, size)]


def coverage(purpose, repetitions, resamples=1000):
    names = list(s.scenarios())
    tasks = [(purpose, i, name, a, b, resamples) for i, name in enumerate(names, 1) for a, b in chunks(repetitions, 250)]
    parts = collections.defaultdict(list)
    for number, _, out, refused in run(s.coverage, tasks):
        parts[number].append((out, refused))
    rows = []
    for i, name in enumerate(names, 1):
        p, _, point, truth = s.labelled_population(purpose, i, name)
        out, refused = (np.concatenate(x) for x in zip(*parts[i]))
        row = {"scenario": name, "u2": not name.startswith("G"), "pairs": p.N.tolist(), "violations": p.mass.sum(0)[:3].tolist(),
               "A": p.a.round(4).tolist(), "Q": p.q.round(4).tolist(), "theta_all": point["theta_all"], "theta_ALLOW": point["theta_ALLOW"],
               "shift_from_the_truth": {k: point[k] - truth[k] for k in s.JUDGED},
               "refused": {"ALLOW": refused[:, 0].mean(), "all": refused[:, 1].mean()}, "coverage": {}, "below": {}, "above": {}, "width": {}}
        for m, method in enumerate(e.METHODS):
            for k, q in enumerate(s.QUANTITIES):
                read_ = ~(refused[:, 0] if q.endswith("_ALLOW") else refused.any(1) if q in e.GAPS else refused[:, 1])
                low, high = out[read_, m, k].T
                for what, value in (("coverage", (low <= point[q]) & (point[q] <= high)), ("below", high < point[q]),
                                    ("above", low > point[q]), ("width", high - low)):
                    row[what].setdefault(method, {})[q] = float(value.mean()) if read_.any() else None
        rows.append(row)
    return rows


def least(rows, method, quantities):
    return min((r["coverage"][method][q], r["scenario"], q) for r in rows if r["u2"] for q in quantities)


def choose(rows, quantities):
    first, second = (least(rows, m, quantities) for m in e.METHODS)
    keep = first[0] >= KEEP or first[0] >= second[0]
    return {"method": e.METHODS[0] if keep else e.METHODS[1], "least_coverage": dict(zip(e.METHODS, (first, second)))}


def choice(args):
    rows = coverage("choice", args.repetitions)
    document = {"repetitions": args.repetitions, "resamples": 1000, "shares": choose(rows, s.JUDGED), "gaps": choose(rows, e.GAPS), "scenarios": rows}
    write("choice.json", document)
    print(document["shares"], document["gaps"], sep="\n")


def check(args):
    chosen = read(OUTPUT / "choice.json")
    rows = coverage("check", args.repetitions)
    method, gaps = chosen["shares"]["method"], chosen["gaps"]["method"]
    worst = least(rows, method, s.JUDGED)
    write("check.json", {"repetitions": args.repetitions, "resamples": 1000, "method": {"shares": method, "gaps": gaps},
                         "u2": {"passed": worst[0] >= THRESHOLD, "threshold": THRESHOLD, "least_coverage": worst},
                         "least_coverage": {m: {"shares": least(rows, m, s.JUDGED), "gaps": least(rows, m, e.GAPS)} for m in e.METHODS},
                         "scenarios": rows})
    print(method, gaps, worst)


def power(args):
    method = e.METHODS.index(read(OUTPUT / "choice.json")["gaps"]["method"])
    cells = s.power_cells()
    parts, redraws = collections.defaultdict(list), collections.Counter()
    for number, _, out, again in run(s.power, [(i, a, b, 1000) for i in range(len(cells)) for a, b in chunks(args.repetitions, 125)]):
        parts[number].append(out)
        redraws[number] += again
    rows = []
    for i, (size, budget, who) in enumerate(cells):
        row = {"size": size, "labels": budget, "labeller": who, "redraws": redraws[i]}
        for m, name in enumerate(e.METHODS):
            h1, h1b, gap, blind = np.concatenate(parts[i])[:, m].T
            row[name] = {"h1": h1.mean(), "h1b": h1b.mean(), "both": (h1 & h1b).mean(), "outcomes": {
                "both hold": (gap & h1 & h1b).mean(), "h1 holds, h1b not shown": (gap & h1 & ~h1b).mean(),
                "h1 fails": (gap & ~h1).mean(), "untestable": (~gap).mean()}, "blind passes h1": blind.mean(),
                "h1 holds, h1b not shown, blind passes h1": (gap & h1 & ~h1b & blind).mean()}
        rows.append(row)
        x = row[e.METHODS[method]]
        print(f"{size:10s} {budget} {who:28s} У1 {x['h1']:.3f} У1б {x['h1b']:.3f} both {x['both']:.3f}")
    get = lambda size: next(r for r in rows if (r["size"], r["labels"], r["labeller"]) == (size, 2000, "plan"))[e.METHODS[method]]["h1"]
    write("power.json", {"repetitions": args.repetitions, "resamples": 1000, "method": e.METHODS[method], "posterior": s.POSTERIOR,
                         "fork_1": {"threshold": .8, **{size: get(size) for size in s.SIZES}, "passed": min(get("E"), get("60 % of E")) >= .8},
                         "cells": rows})


def precision(args):
    rng, rows = np.random.default_rng(validity.SEEDS["simulation"]), []
    got, widths = collections.defaultdict(list), collections.defaultdict(list)
    for number, _, out in run(s.precision, [(i, a, b, 0) for i in range(len(s.GRID)) for a, b in chunks(args.repetitions, 250)]):
        got[number].append(out[:, :, 0])
    for number, _, out in run(s.precision, [(i, a, b, 1000) for i in range(len(s.GRID)) for a, b in chunks(args.repetitions // 10, 25)]):
        widths[number].append(out)
    method = e.METHODS.index(read(OUTPUT / "choice.json")["shares"]["method"])
    for i, name in enumerate(s.GRID):
        x = np.concatenate(got[i])
        width = lambda a: np.diff(np.percentile(a, [2.5, 97.5], axis=0), axis=0)[0]
        w = width(x)
        b = np.array([width(x[rng.integers(0, len(x), len(x))]) for _ in range(1000)])
        ci = lambda i, j: np.percentile(b[:, i] / b[:, j], [2.5, 97.5]).tolist()
        p, own = s.precision_population(i), np.concatenate(widths[i]).mean(0)[:, method]
        broken = p.mass.sum(0)[:3]
        rows.append({"shares": name, "truth": float((p.a * broken).sum() / (p.q * p.N).sum()), "mean": x.mean(0).tolist(),
                     "labels_way_2": s.allocation(p), "width": dict(zip(s.WAYS, w.tolist())),
                     "t1": {"ratio": w[0] / w[2], "interval": ci(0, 2)}, "t2": {"ratio": w[1] / w[2], "interval": ci(1, 2)},
                     "second_sample": {"ratio": w[3] / w[2], "interval": ci(3, 2)},
                     "mean_width_of_the_intervals": dict(zip(s.WAYS, own.tolist()))})
        print(name, np.round(100 * w, 2), "T1 %.2f" % (w[0] / w[2]), np.round(ci(0, 2), 2), "T2 %.3f" % (w[1] / w[2]), np.round(ci(1, 2), 3),
              "own %s" % np.round(100 * own, 2))
    grid, control = rows[:-1], rows[-1]["t2"]
    write("precision.json", {"repetitions": args.repetitions, "t1": all(r["t1"]["ratio"] >= 2 for r in grid),
                             "t2": all(r["t2"]["ratio"] >= 1.05 and r["t2"]["interval"][0] > 1 for r in grid),
                             "t3": control["interval"][0] <= 1 <= control["interval"][1] <= 1.05, "grid": rows})


def budget(args):
    """§10.7: 2000, 3000, 4000 labels and everything labelled at the corrected size of TyDi QA; Т1–Т3 for 2000 and 3000."""
    rows, parts = [], collections.defaultdict(list)
    tasks = [(who, a, b, 1000, "questions", redraw) for redraw in (True, False) for who in ("expected chance", "plan")
             for a, b in chunks(args.repetitions if who != "plan" else args.repetitions // 2, 20)]
    for task, (_, _, out) in zip(tasks, run(s.budget, tasks)):
        parts[task[0], task[5]].append(out)
    for (who, redraw), out in parts.items():
        out = np.concatenate(out)
        for b, labels in enumerate(s.LABELS):
            h1, h1b = out[:, b, 0] > 0, out[:, b, 1] > 0
            rows.append({"labeller": who, "contexts_redrawn": redraw, "labels": labels or "all", "repetitions": len(out), "h1": h1.mean(),
                         "h1b": h1b.mean(), "both": (h1 & h1b).mean(), "width_theta_all": out[:, b, 2].mean(), "distinct_tests": out[:, b, 3].mean()})
            print(rows[-1], flush=True)
    write("budget.json", {"tests": s.TESTS.tolist(), "questions": s.QUESTIONS, "cells": rows})


def precision_size(args):
    """§10.7: the ratios of Т1–Т3 at the corrected size, 2000 and 3000 labels."""
    rng, rows, got, own = np.random.default_rng(validity.SEEDS["simulation"]), [], collections.defaultdict(list), collections.defaultdict(list)
    grid = [(i, n) for n in (2000, 3000) for i in range(len(s.GRID))]
    tasks = [(i, a, b, 0, "questions", n) for i, n in grid for a, b in chunks(args.repetitions, 250)]
    for t, (_, _, out) in zip(tasks, run(s.precision, tasks)):
        got[t[0], t[5]].append(out[:, :, 0])
    tasks = [(i, a, b, 1000, "questions", n) for i, n in grid for a, b in chunks(args.repetitions // 25, 10)]
    for t, (_, _, out) in zip(tasks, run(s.precision, tasks)):
        own[t[0], t[5]].append(out)
    width = lambda a: np.diff(np.percentile(a, [2.5, 97.5], axis=0), axis=0)[0]
    for i, n in grid:
        x = np.concatenate(got[i, n])
        w, o = width(x), np.concatenate(own[i, n]).mean(0)[:, 0]
        b = np.array([width(x[rng.integers(0, len(x), len(x))]) for _ in range(1000)])
        ci = lambda j: np.percentile(b[:, j] / b[:, 2], [2.5, 97.5]).tolist()
        rows.append({"shares": list(s.GRID)[i], "labels": n, "width": w[:3].tolist(), "t1": {"ratio": w[0] / w[2], "interval": ci(0)},
                     "t2": {"ratio": w[1] / w[2], "interval": ci(1)}, "mean_width_of_the_intervals": o[:3].tolist(),
                     "ratios_of_the_mean_widths": [o[0] / o[2], o[1] / o[2]]})
        print(json.dumps(rows[-1], default=float), flush=True)
    write("precision_size.json", {"repetitions": args.repetitions, "grid": rows})


def retrospect(args):
    chosen = read(OUTPUT / "choice.json")
    table = retrospective.table(validity.RESAMPLES, chosen["shares"]["method"], chosen["gaps"]["method"])
    portability = retrospective.portability()
    write("retrospective.json", {"resamples": validity.RESAMPLES, "table": table, "valid_share_given_a_correct_source": portability})
    for r in table:
        p, i = r["point"], r["interval"][r["chosen"]["gaps"]]["gap_corrected"]
        print(f"{r['corpus']:20s} {r['reading']:10s}", *(f"{k} {100 * p[k]:.2f}" for k in s.QUANTITIES[:4]), "gap %+.2f [%+.2f; %+.2f]" % tuple(100 * x for x in (p["gap_corrected"], *i)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    for f, repetitions in ((choice, 2000), (check, 2000), (power, 1000), (precision, 5000), (budget, 2000), (precision_size, 5000)):
        c = commands.add_parser(f.__name__)
        c.add_argument("--repetitions", type=int, default=repetitions)
        c.set_defaults(run=f)
    commands.add_parser("retrospective").set_defaults(run=retrospect)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
