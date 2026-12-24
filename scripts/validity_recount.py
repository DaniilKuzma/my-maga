"""The second way for the main numbers of Задача 3 (research/validity.md §9.8). Imports nothing from the package validity.

  python scripts/validity_recount.py table       the points of the retrospective straight from the files, no numpy
  python scripts/validity_recount.py simulation  coverage and power by an explicit list of pairs and a variance formula
                                                 (linearisation over the contexts), without a bootstrap
  python scripts/validity_recount.py thinnings   the power at the size of TyDi QA over 200 random thinnings of E
They compare with outputs/validity/estimate/*.json; the last two write recount.json and recount_thinnings.json there.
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


if __name__ == "__main__":
    {"table": table, "simulation": simulation, "thinnings": lambda: simulation(200)}[sys.argv[1]]()
