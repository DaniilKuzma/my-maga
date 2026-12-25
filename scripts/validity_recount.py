"""The second way for the main numbers of Задача 3 (research/validity.md §9.8). Imports nothing from the package validity.

  python scripts/validity_recount.py table       the points of the retrospective straight from the files, no numpy
  python scripts/validity_recount.py simulation  coverage and power by an explicit list of pairs and a variance formula
                                                 (linearisation over the contexts), without a bootstrap
  python scripts/validity_recount.py thinnings   the power at the size of TyDi QA over 200 random thinnings of E
  python scripts/validity_recount.py precision   §11.5: Т1–Т3 on the real pairs of TyDi QA, own seeds and 20 000 repetitions
  python scripts/validity_recount.py tydi        §11.5: the naive gap and the chance of У1 and У1б on the real pairs of TyDi QA
  python scripts/validity_recount.py precision_labels  §12.9: Т1–Т3 with the shares measured by the labels
  python scripts/validity_recount.py labels      §12.9: θ, У1 and У1б from the labels and the key, the variance linearised over the articles
  python scripts/validity_recount.py labels_a3   §12.9: the same with the labels of A3, and the agreement of A1 and A3
They compare with outputs/validity/estimate/*.json (tydi — with outputs/validity/tydi/*.json) and write recount*.json there.
"""
from collections import defaultdict
import glob
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DONE = ROOT / "outputs/validity/estimate"
FOLDERS = {"sberquad_val_eval": ("eval", "sberquad"), "sberquad_train_free": ("extension", "sberquad"), "xquad_ru": ("eval", "xquad")}
FILES = {"marked_ok": "labels_marked_ok", "strict": "labels_strict", "yandex": "labels_yandex", "consensus": "labels_consensus"}
LAYERS = ["ALLOW", "DEFER", "REJECT"]


def load(path):
    text = (ROOT / path).read_text(encoding="utf-8")
    return [json.loads(x) for x in text.splitlines() if x.strip()] if path.endswith("l") else json.loads(text)


def excluded(model, corpus):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from nir4 import registry
    return set(registry.excluded_contexts(model, corpus))


def correct_pairs(corpus):
    for path in sorted(glob.glob(str(ROOT / f"outputs/nir2/{FOLDERS[corpus][0]}/runs/{corpus}/*/S2/predictions.jsonl"))):
        rows = load(str(Path(path).relative_to(ROOT)).replace("\\", "/"))
        out = excluded(rows[0]["model"], corpus)
        yield from (r for r in rows if r["source_correct"] and r["context_cluster"] not in out)


def table():
    keys = {s: load(f"outputs/nir2/{s}/review/key.json") for s in ("eval", "extension")}
    verdict = {k: {r["item"]: r["verdict"] for r in load(f"outputs/relabel/{f}.jsonl")} for k, f in FILES.items()}

    def item(stage, test):
        prior = keys[stage]["tests"][test]["prior"]
        if prior is None:
            return f"nir2_{stage}/{keys[stage]['tests'][test]['review_item']}"
        file, name = prior["from"].split("#")
        if "nir2/eval" in file:
            return item("eval", name)
        for mark, prefix in (("qa_pilot", "nir1_qa_pilot"), ("main_experiment", "nir1_main_" + file.split("/")[-1])):
            if mark in file:
                return f"{prefix}/{name}"
        return f"nir1_locality/{name}"

    worst, done = 0, {(r["corpus"], r["reading"]): r["point"] for r in load("outputs/validity/estimate/retrospective.json")["table"]}
    for corpus, (stage, first) in FOLDERS.items():
        n, v, status = dict.fromkeys(LAYERS, 0), dict.fromkeys(LAYERS, 0), {}
        for r in correct_pairs(corpus):
            n[r["status"]] += 1
            v[r["status"]] += r["test_correct"] is False
            status[r["test_id"]] = r["status"]
        for reading, good in verdict.items():
            up, down, seen = defaultdict(float), defaultdict(float), defaultdict(list)
            for g in keys[stage]["groups"].values():
                if g["corpus"] == corpus and g["suite"] == "S2":
                    for i in g["items"]:
                        layer = status[i["test_id"]]
                        if g["layer"] == layer or (g["layer"] == "B" and layer == "REJECT"):
                            w = g["violations"] / g["selected"]
                            down[layer] += w
                            up[layer] += w * (good[item(stage, i["test_id"])] == "good")
            for i in load(f"outputs/main_experiment/{first}/selection.json")["items"]:
                for sample, layer in (("main", "ALLOW"), ("controls_defer", "DEFER"), ("controls_reject", "REJECT")):
                    if sample in i["samples"] and i["methods"]["M2"] == layer:
                        seen[layer].append(good[f"nir1_main_{first}/{i['item']}"] == "good")
            line = {}
            for name, s in (("ALLOW", LAYERS[:1]), ("all", LAYERS)):
                errors = sum(v[g] * up[g] / down[g] for g in s)
                line[f"naive_{name}"] = sum(v[g] for g in s) / sum(n[g] for g in s)
                line[f"numerator_{name}"] = errors / sum(n[g] for g in s)
                line[f"theta_{name}"] = errors / sum(n[g] * sum(seen[g]) / len(seen[g]) for g in s)
            difference = max(abs(x - done[corpus, reading][k]) for k, x in line.items())
            worst = max(worst, difference)
            print(f"{corpus:20s} {reading:10s}", " ".join(f"{k} {100 * x:.2f}" for k, x in line.items()), f"| largest difference {difference:.1e}")
    print("largest difference with retrospective.json:", f"{worst:.1e}")


def simulation(thinnings=None):
    """thinnings — the command `thinnings`: the size of TyDi QA only, the pairs of E are thinned anew every 10 repetitions."""
    import numpy as np
    rows, contexts, tests = [], {}, {}
    for r in correct_pairs("sberquad_train_free"):
        rows.append((contexts.setdefault(r["context_cluster"], len(contexts)), tests.setdefault(r["test_id"], len(tests)),
                     LAYERS.index(r["status"]), int(not r["test_correct"])))
    everything = np.array(rows)

    def corpus(rng, thin):
        """Explicit pairs of the corpus; thin — keep a random part of the tests of each layer (the size of TyDi QA)."""
        if not thin:
            return everything
        share = np.array([6877, 5290, 17632]) / np.bincount(everything[:, 2])
        return everything[(rng.random(len(tests))[everything[:, 1]] < share[everything[:, 2]])]

    def chances(p, a, q):
        """The chance of every pair's test to be valid: a for the tests some model fails, the rest so that the layer has q."""
        failed = np.zeros(len(tests), bool)
        failed[p[p[:, 3] == 1, 1]] = True
        failed = failed[p[:, 1]]
        rest = np.array([(q[g] * (p[:, 2] == g).sum() - a[g] * (failed & (p[:, 2] == g)).sum()) / (~failed & (p[:, 2] == g)).sum() for g in range(3)])
        return np.where(failed, np.array(a)[p[:, 2]], rest[p[:, 2]]), rest

    def one(rng, p, by_context, good, budget, share=1., chance=None):
        """Point estimates and the standard deviations by linearisation. With `chance` the labels are drawn anew for every copy
        of a context (as if the contexts were different), else a test has one label in all copies, as in the project."""
        m = int(round(share * len(contexts)))
        pick = rng.integers(0, len(contexts), m)
        rows = np.concatenate([by_context[c] for c in pick])
        copy = np.repeat(np.arange(m), [len(by_context[c]) for c in pick])
        if chance is None:
            y = good[rows]
        else:
            _, unit = np.unique(copy * len(tests) + p[rows, 1], return_inverse=True)
            y = rng.random(unit.max() + 1)[unit] < chance[rows]
        g, v = p[rows, 2], p[rows, 3] == 1
        V, C, dV, dC, a, dE, dG = ([], [], [], [], [], [], [])
        for k in range(3):
            total = {}
            for name, mask in (("broken", (g == k) & v), ("rest", (g == k) & ~v)):
                every = np.flatnonzero(mask)
                chosen = rng.permutation(every)[:budget[k]]
                share_valid = y[chosen].mean()
                mass = np.bincount(copy[every], minlength=m)
                labelled = np.bincount(copy[chosen], weights=y[chosen] - share_valid, minlength=m)
                # the estimated number of valid pairs and the contribution of every context to it
                total[name] = len(every), mass, len(every) * share_valid, mass * share_valid + len(every) / len(chosen) * labelled
            V.append(total["broken"][0]); dV.append(total["broken"][1]); a.append(total["broken"][2]); dE.append(total["broken"][3])
            C.append(total["rest"][0]); dC.append(total["rest"][1])
            dG.append((total["broken"][2] + total["rest"][2], total["broken"][3] + total["rest"][3]))
        N, dN = [x + z for x, z in zip(V, C)], [x + z for x, z in zip(dV, dC)]

        def ratio(top, dtop, bottom, dbottom):
            t, b = sum(top), sum(bottom)
            return t / b, (sum(dtop) - t / b * sum(dbottom)) / b
        out = {}
        for name, s in (("ALLOW", [0]), ("all", [0, 1, 2])):
            G, dg = [dG[k][0] for k in s], [dG[k][1] for k in s]
            out["naive", name] = ratio([V[k] for k in s], [dV[k] for k in s], [N[k] for k in s], [dN[k] for k in s])
            out["theta", name] = ratio([a[k] for k in s], [dE[k] for k in s], G, dg)
            rate = [V[k] / N[k] for k in s]
            out["blind", name] = ratio([r * x for r, x in zip(rate, G)],
                                       [r * d + x * (dV[k] - r * dN[k]) / N[k] for r, d, x, k in zip(rate, dg, G, s)], G, dg)
        for name in ("naive", "theta", "blind"):
            out["gap", name] = tuple(x - z for x, z in zip(out[name, "all"], out[name, "ALLOW"]))
        return out, lambda z: (((z - z.mean()) ** 2).sum() * m / (m - 1)) ** .5

    def index(p):
        order = np.argsort(p[:, 0], kind="stable")
        return np.split(order, np.searchsorted(p[order, 0], np.arange(1, len(contexts))))

    plan, result = ((.89, .72, .07), (.81, .72, .12)), {"coverage": [], "power": []}
    check = load("outputs/validity/estimate/check.json")
    method = check["method"]["shares"]
    worst = check["u2"]["least_coverage"][1]
    wanted = {"01 plan": plan, worst: next((r["A"], r["Q"]) for r in check["scenarios"] if r["scenario"] == worst)}
    for number, (name, (a, q)) in enumerate(wanted.items() if not thinnings else ()):
        rng = np.random.default_rng([77, number])
        p = corpus(rng, True)
        good = rng.random(len(tests))[p[:, 1]] < chances(p, a, q)[0]
        truth = {"all": p[good, 3].mean(), "ALLOW": p[good & (p[:, 2] == 0), 3].mean()}
        by, hit = index(p), defaultdict(list)
        for _ in range(2000):
            out, sd = one(rng, p, by, good, (150, 150, 700))
            for s in truth:
                t, z = out["theta", s]
                hit[s].append(abs(np.log(t / truth[s])) < 1.96 * sd(z) / t)
        mine = {s: float(np.mean(x)) for s, x in hit.items()}
        project = next(r for r in check["scenarios"] if r["scenario"] == name)["coverage"]
        result["coverage"].append({"scenario": name, "formula": mine, "project": {m: {s: project[m][f"theta_{s}"] for s in truth} for m in project}})
        print(name, mine, "| project:", result["coverage"][-1]["project"], flush=True)
    posterior = (((.865 * 141, 141), (.717 * 157, 157), (.051 * 135, 135)), ((109, 134), (18, 25), (3, 25)))
    cells = {(r["size"], r["labels"], r["labeller"]): r for r in load("outputs/validity/estimate/power.json")["cells"]}
    for number, (size, thin, share) in enumerate((("E", False, 1.), ("60 % of E", False, .6), ("TyDi", True, 1.))):
        if thinnings and not thin:
            continue
        for who in ("plan", "expected chance"):
            for own in (False, True):
                rng = np.random.default_rng([78, number, len(who), own])
                p = corpus(rng, thin)
                by, passed = index(p), []
                fixed = chances(p, *plan)[0]
                for repetition in range(thinnings * 10 if thinnings else 1000):
                    if thinnings and repetition % 10 == 0:
                        p = corpus(rng, thin)
                        by, fixed = index(p), chances(p, *plan)[0]
                    chance = fixed
                    while who != "plan":
                        a, q = ([rng.beta(k + .5, n - k + .5) for k, n in x] for x in posterior)
                        chance, rest = chances(p, a, q)
                        if (rest >= 0).all() and (rest <= 1).all():
                            break
                    good = None if own else rng.random(len(tests))[p[:, 1]] < chance
                    out, sd = one(rng, p, by, good, (150, 150, 700), share, chance if own else None)
                    (n, dn), (t, dt), (b, db) = (out["gap", k] for k in ("naive", "theta", "blind"))
                    low = lambda x, z: x - 1.96 * sd(z) > 0
                    passed.append((low(n / 2 - t, dn / 2 - dt) and low(n / 2 + t, dn / 2 + dt), low(b - t, db - dt) and low(b + t, db + dt)))
                passed = np.array(passed)
                mine = {"h1": float(passed[:, 0].mean()), "h1b": float(passed[:, 1].mean()), "both": float(passed.all(1).mean())}
                project = {k: cells[size, 2000, who]["normal"][k] for k in mine}
                result["power"].append({"size": size, "labeller": who, "labels_of_every_copy_drawn_anew": own, "formula": mine, "project": project})
                print(size, who, "copies apart" if own else "copies equal", mine, "| project:", project, flush=True)
    result["method"] = method
    (DONE / ("recount_thinnings.json" if thinnings else "recount.json")).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def tydi_pairs():
    """(article, test, layer, violation, model) of the pairs with a correct source."""
    folder = "outputs/validity/tydi"
    article, tests, units, rows = load(f"{folder}/units.json"), {}, {}, []
    for path in sorted(glob.glob(str(ROOT / folder / "runs/*/predictions.jsonl"))):
        for r in load(str(Path(path).relative_to(ROOT)).replace("\\", "/")):
            if r["source_correct"]:
                rows.append((units.setdefault(article[r["context_cluster"]], len(units)), tests.setdefault(r["test_id"], len(tests)),
                             LAYERS.index(r["status"]), int(r["test_correct"] is False), r["model"]))
    return rows, len(units), len(tests)


def linearised(units, V, N, dV, dN, cells, parts, good, unit):
    """((θ and its contributions of the units) for all layers and ALLOW, the gaps — naive, corrected, blind) from the labelled
    parts of the cells (layer, violation, pairs); contributions are linear terms, their deviation is the error."""
    import numpy as np
    E, G, dE, dG = np.zeros(3), np.zeros(3), np.zeros((3, units)), np.zeros((3, units))
    for (g, v, every), part in zip(cells, parts):
        share = good[part].mean()
        d = share * (dV[g] if v else dN[g] - dV[g]) + len(every) / len(part) * np.bincount(unit[part], weights=good[part] - share, minlength=units)
        G[g] += share * len(every); dG[g] += d
        if v:
            E[g], dE[g] = share * len(every), d
    rate = V / N
    B, dB = rate * G, rate[:, None] * dG + (G / N)[:, None] * (dV - rate[:, None] * dN)

    def both(top, dtop, bottom, dbottom):
        r, r0 = top.sum() / bottom.sum(), top[0] / bottom[0]
        return (r, (dtop.sum(0) - r * dbottom.sum(0)) / bottom.sum()), (r0, (dtop[0] - r0 * dbottom[0]) / bottom[0])
    rates = [both(V, dV, N, dN), both(E, dE, G, dG), both(B, dB, G, dG)]
    return rates[1], [(x[0] - y[0], x[1] - y[1]) for x, y in rates]


def widths_of(number, a, q, repetitions, part=0):
    """The widths of theta_all of the three ways for 2000 pairs: articles with replacement, copies carry one label."""
    import numpy as np
    rows, m, tests = tydi_pairs()
    unit, test, layer, broken = np.array([r[:4] for r in rows]).T
    order = np.argsort(unit, kind="stable")
    unit, test, layer, broken = unit[order], test[order], layer[order], broken[order] == 1
    size = np.bincount(unit, minlength=m)
    first = np.cumsum(size) - size
    failed = np.zeros(tests, bool)
    failed[test[broken]] = True
    failed = failed[test]
    count = lambda mask: np.bincount(layer[mask], minlength=3).astype(float)
    N, V, F = count(broken | ~broken), count(broken), count(failed)
    a, q = np.array(a), np.array(q)
    chance = np.where(failed, a[layer], ((q * N - a * F) / (N - F))[layer])
    good_broken, good_rest = (a * V).sum(), (q * N - a * V).sum()
    x, y = good_broken / V.sum(), good_rest / (N - V).sum()
    theta = good_broken / (good_broken + good_rest)
    x, y = V.sum() * (1 - theta) * (x * (1 - x)) ** .5, (N - V).sum() * theta * (y * (1 - y)) ** .5
    many = round(2000 * x / (x + y))
    rng, est = np.random.default_rng([80, number, *([part] if part else [])]), np.empty((repetitions, 3))
    for k in range(repetitions):
        pick = rng.integers(0, m, m)
        n = size[pick]
        pairs = np.repeat(first[pick] - np.cumsum(n) + n, n) + np.arange(n.sum())
        pairs = pairs[rng.permutation(len(pairs))]  # then the first ones of any group are its random sample
        good = rng.random(tests)[test[pairs]] < chance[pairs]
        v, g = broken[pairs], layer[pairs]
        est[k, 0] = (good & v)[:2000].sum() / good[:2000].sum()
        e, r = v.sum() * good[v][:many].mean(), (~v).sum() * good[~v][:2000 - many].mean()
        est[k, 1] = e / (e + r)
        e = r = 0
        for j, labels in enumerate((150, 150, 700)):
            e += (v & (g == j)).sum() * good[v & (g == j)][:labels].mean()
            r += (~v & (g == j)).sum() * good[~v & (g == j)][:labels].mean()
        est[k, 2] = e / (e + r)
    return rng, est


def ratios(rng, est):
    import numpy as np
    width = lambda e: np.diff(np.percentile(e, [2.5, 97.5], axis=0), axis=0)[0]
    w, draws = width(est), np.array([width(est[rng.integers(0, len(est), len(est))]) for _ in range(500)])
    return {"width": w.tolist(), **{t: {"ratio": w[j] / w[2], "interval": np.percentile(draws[:, j] / draws[:, 2], [2.5, 97.5]).tolist()} for t, j in (("t1", 0), ("t2", 1))}}


def precision(repetitions=20000):
    import numpy as np
    done, out = load("outputs/validity/tydi/precision.json")["grid"], []
    grid = {f"REJECT {round(100 * q)}%": ((.89, .72, .07 / .12 * q), (.81, .72, q)) for q in (.04, .08, .12, .20)}
    for number, (name, (a, q)) in enumerate({**grid, "control": ((.40,) * 3, (.45,) * 3)}.items()):
        line = {"shares": name, **ratios(*widths_of(number, a, q, repetitions))}
        line["project"] = next({t: r[t] for t in ("t1", "t2")} for r in done if r["shares"] == name and r["labels"] == 2000)
        out.append(line)
        print(name, np.round(100 * np.array(line["width"]), 2), *(f"{t} {line[t]['ratio']:.3f} {np.round(line[t]['interval'], 3)} project {line['project'][t]['ratio']:.3f}" for t in ("t1", "t2")), flush=True)
    (ROOT / "outputs/validity/tydi/recount_precision.json").write_text(json.dumps({"repetitions": repetitions, "grid": out}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def precision_labels(repetitions=20000, workers=10):
    """Т1–Т3 with the shares measured by the labels (§12.9), in parallel parts."""
    from multiprocessing import Pool
    import numpy as np
    project, out = load("outputs/validity/tydi/result_precision.json"), {}
    with Pool(workers) as pool:
        for number, name in enumerate(("measured", "control"), 10):
            parts = pool.starmap(widths_of, [(number, *project[name]["shares"], repetitions // 20, k) for k in range(1, 21)])
            out[name] = {**ratios(np.random.default_rng([81, number]), np.concatenate([x for _, x in parts])), "project": {t: project[name][t] for t in ("t1", "t2")}}
            print(name, json.dumps(out[name]), flush=True)
    (ROOT / "outputs/validity/tydi/recount_result_precision.json").write_text(json.dumps({"repetitions": repetitions, **out}, indent=1) + "\n", encoding="utf-8", newline="\n")


def tydi(repetitions=2000):
    """The pairs stay as they are, only the validity and the choice of the labels are random; the variance is linearised over
    the articles, without a bootstrap. A layer with fewer violations than its labels is labelled whole."""
    import numpy as np
    folder = "outputs/validity/tydi"
    rows, m, tests = tydi_pairs()
    model = np.array([r[4] for r in rows])
    unit, test, layer, broken = np.array([r[:4] for r in rows]).T
    broken = broken == 1
    by_unit = lambda x: np.bincount(unit, weights=x.astype(float), minlength=m)
    deviation = lambda z: (((z - z.mean()) ** 2).sum() * m / (m - 1)) ** .5
    allow = layer == 0

    def naive(of):
        z, point = [], []
        for s in (of, of & allow):
            point.append(broken[s].sum() / s.sum())
            z.append(by_unit(s * (broken - point[-1])) / s.sum())
        d = 1.96 * deviation(z[0] - z[1])
        return point[0], point[1], point[0] - point[1] - d, point[0] - point[1] + d

    project = load(f"{folder}/gap.json")
    result = {"gap": {}, "chance": []}
    for name in ["together", *sorted(set(model))]:
        mine = naive(model == name if name != "together" else np.ones(len(rows), bool))
        theirs = project["article"] if name == "together" else project["by_model"][name]
        result["gap"][name] = {"all": mine[0], "ALLOW": mine[1], "gap_interval": mine[2:]}
        print(f"{name:18s} all {100 * mine[0]:.2f} ALLOW {100 * mine[1]:.2f} gap {100 * mine[2]:.2f}..{100 * mine[3]:.2f} | project",
              " ".join(f"{100 * x:.2f}" for x in (theirs["naive_all"]["value"], theirs["naive_ALLOW"]["value"], *theirs["gap_naive"]["interval"])), flush=True)

    failed = np.zeros(tests, bool)
    failed[test[broken]] = True
    failed = failed[test]
    count = lambda mask: np.bincount(layer[mask], minlength=3).astype(float)
    N, V, F = count(np.ones(len(rows), bool)), count(broken), count(failed)
    dV, dN = (np.array([by_unit((layer == g) & x) for g in range(3)]) for x in (broken, np.ones(len(rows), bool)))
    cells = [(g, v, np.flatnonzero((layer == g) & (broken == v))) for g in range(3) for v in (True, False)]
    posterior = (((.865 * 141, 141), (.717 * 157, 157), (.051 * 135, 135)), ((109, 134), (18, 25), (3, 25)))
    budgets, theirs = (2000, 3000, 4000, None), load(f"{folder}/chance.json")["cells"]
    for number, who in enumerate(("expected chance", "plan")):
        rng, passed = np.random.default_rng([79, number]), np.zeros((repetitions, len(budgets), 2), bool)
        for k in range(repetitions):
            while True:
                a, q = ((.89, .72, .07), (.81, .72, .12)) if who == "plan" else ([rng.beta(x + .5, n - x + .5) for x, n in y] for y in posterior)
                a, rest = np.array(a), (np.array(q) * N - np.array(a) * F) / (N - F)
                if (rest >= 0).all() and (rest <= 1).all():
                    break
            good = rng.random(tests)[test] < np.where(failed, a[layer], rest[layer])
            order = [rng.permutation(c) for _, _, c in cells]
            for b, labels in enumerate(budgets):
                parts = [mixed[:round(labels * (.35 if g == 2 else .075))] if labels else mixed for (g, _, _), mixed in zip(cells, order)]
                _, ((n, zn), (t, zt), (s, zs)) = linearised(m, V, N, dV, dN, cells, parts, good, unit)
                low = lambda x, z: x - 1.96 * deviation(z) > 0
                passed[k, b] = (low(n / 2 - t, zn / 2 - zt) and low(n / 2 + t, zn / 2 + zt), low(s - t, zs - zt) and low(s + t, zs + zt))
        for b, labels in enumerate(budgets):
            x, p = passed[:, b], next(r for r in theirs if r["labeller"] == who and r["labels"] == (labels or "all"))
            mine = {"h1": float(x[:, 0].mean()), "h1b": float(x[:, 1].mean()), "both": float(x.all(1).mean())}
            result["chance"].append({"labeller": who, "labels": labels or "all", "formula": mine, "project": {i: p[i] for i in mine}})
            print(who, labels or "all", mine, "| project:", result["chance"][-1]["project"], flush=True)
    (ROOT / folder / "recount.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def labels_a3():
    """The agreement of A1 and A3 over the units, counted anew, and the numbers of `labels` with A3."""
    folder = "outputs/validity/tydi"
    labels("yandex/units.jsonl", f"{folder}/recount_agreement.json", lambda: load(f"{folder}/agreement.json")["with_the_labels_of_a3"])
    first, second = ({r["id"]: r for r in rows_of(f"{folder}/review/{name}")} for name in ("a1/*.jsonl", "yandex/units.jsonl"))
    fits = {"main": ("OK", "MARKED"), "second": ("OK",)}
    good = {"q": lambda r, _: r["source"] == "OK", "s": lambda r, x: r["grammar"] in fits[x] and (r["meaning"], r["answer"]) == ("SAME", "CORRECT")}
    out, theirs = {}, load(f"{folder}/agreement.json")["a1_a3"]
    for kind, fields in (("q", ["source"]), ("s", ["grammar", "meaning", "answer"])):
        ids = [i for i in second if i[0] == kind]
        views = {f: [(first[i][f], second[i][f]) for i in ids] for f in fields} | {f"valid_{x}": [(good[kind](first[i], x), good[kind](second[i], x)) for i in ids] for x in fits}
        for name, seen in views.items():
            n, same = len(seen), sum(x == y for x, y in seen) / len(seen)
            by_chance = sum(sum(x == v for x, _ in seen) * sum(y == v for _, y in seen) for v in {v for x in seen for v in x}) / n ** 2
            mine, project = (n, round(same, 4), round((same - by_chance) / (1 - by_chance), 4)), tuple(theirs[kind][name][x] for x in ("n", "agreement", "cohen_kappa"))
            out[f"{kind}_{name}"] = {"formula": mine, "project": project}
            print(kind, name, mine, "| project:", project, flush=True)
    path = ROOT / folder / "recount_agreement.json"
    path.write_text(json.dumps({"agreement": out, "with_the_labels_of_a3": json.loads(path.read_text(encoding="utf-8"))}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def rows_of(pattern):
    return [r for path in sorted(glob.glob(str(ROOT / pattern))) for r in load(str(Path(path).relative_to(ROOT)).replace("\\", "/"))]


def labels(files="a1/*.jsonl", to="outputs/validity/tydi/recount_result.json", of_project=lambda: load("outputs/validity/tydi/result.json")["readings"]):
    """The result of Задача 4 straight from the labels of the units, the key and the predictions."""
    import numpy as np
    folder = "outputs/validity/tydi"
    key, unit_of = load(f"{folder}/review/key.json"), load(f"{folder}/units.json")
    row = {r["id"]: r for r in rows_of(f"{folder}/review/{files}")}
    reading = {"main": ("OK", "MARKED"), "second": ("OK",)}
    fits = {name: {t: row[x["source"]]["source"] == "OK" and row[x["step"]]["grammar"] in grammar and row[x["step"]]["meaning"] == "SAME"
                   and row[x["step"]]["answer"] == "CORRECT" for t, x in key["tests"].items()} for name, grammar in reading.items()}
    articles, number, pairs = {}, {}, []
    for path in sorted(glob.glob(str(ROOT / folder / "runs/*/predictions.jsonl"))):
        for r in load(str(Path(path).relative_to(ROOT)).replace("\\", "/")):
            if r["source_correct"]:
                number[r["model"], r["test_id"]] = len(pairs)
                pairs.append((articles.setdefault(unit_of[r["context_cluster"]], len(articles)), LAYERS.index(r["status"]), r["test_correct"] is False, r["test_id"]))
    m, unit, layer, broken = len(articles), *(np.array(x) for x in list(zip(*pairs))[:3])
    by_unit = lambda x: np.bincount(unit, weights=x.astype(float), minlength=m)
    deviation = lambda z: (((z - z.mean()) ** 2).sum() * m / (m - 1)) ** .5
    V, N = (np.bincount(layer[x], minlength=3).astype(float) for x in (broken, np.ones(len(pairs), bool)))
    dV, dN = (np.array([by_unit((layer == g) & x) for g in range(3)]) for x in (broken, np.ones(len(pairs), bool)))
    cells = [(g, v, np.flatnonzero((layer == g) & (broken == v))) for g in range(3) for v in (True, False)]
    chosen = {True: [number[tuple(x)] for x in key["samples"]["violations"]], False: [number[tuple(x)] for x in key["samples"]["random"]]}
    parts = [np.array([i for i in chosen[v] if layer[i] == g]) for g, v, _ in cells]
    if any(not set(part) <= set(every) for (_, _, every), part in zip(cells, parts)):
        raise SystemExit("a labelled pair is not in the cell of its sample")
    project, out = of_project(), {}
    for name, fit in fits.items():
        good = np.array([fit.get(x[3], False) for x in pairs], float)
        thetas, gaps = linearised(m, V, N, dV, dN, cells, parts, good, unit)
        line = {}
        for k, (x, z) in zip(("theta_all", "theta_ALLOW"), thetas):
            half = 1.96 * deviation(z) / x
            line[k] = [x, x * np.exp(-half), x * np.exp(half)]
        (n, zn), (t, zt), (b, zb) = gaps
        for k, x, z in (("gap_naive", n, zn), ("gap_corrected", t, zt), ("gap_blind", b, zb), ("h1_minus", n / 2 - t, zn / 2 - zt), ("h1_plus", n / 2 + t, zn / 2 + zt),
                        ("h1b_minus", b - t, zb - zt), ("h1b_plus", b + t, zb + zt)):
            line[k] = [x, x - 1.96 * deviation(z), x + 1.96 * deviation(z)]
        line = {k: [float(y) for y in x] for k, x in line.items()}
        out[name] = {"formula": line, "project": {k: [project[name]["point"][k], *(project[name]["interval"][k] or [None, None])] for k in line},
                     "h1": line["h1_minus"][1] > 0 and line["h1_plus"][1] > 0, "h1b": line["h1b_minus"][1] > 0 and line["h1b_plus"][1] > 0}
        for k in line:
            print(name, f"{k:14s}", *(" ".join("—" if y is None else f"{100 * y:7.3f}" for y in out[name][w][k]) + " |" for w in ("formula", "project")))
        print(name, {k: out[name][k] for k in ("h1", "h1b")}, "| project:", {k: project[name]["hypothesis"][k] for k in ("h1", "h1b")}, flush=True)
    (ROOT / to).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    {"table": table, "labels": labels, "labels_a3": labels_a3, "tydi": tydi, "precision": precision, "precision_labels": precision_labels, "simulation": simulation, "thinnings": lambda: simulation(200)}[sys.argv[1]]()
