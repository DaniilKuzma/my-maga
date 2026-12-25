"""Planning of Задача 5 (research/validity.md §14): what is labelled, the width and the coverage of the intervals, the chance of
the comparisons. No label is read or made: the validity of a test is drawn with the shares measured on TyDi QA (§13.2).

  python scripts/validity_models_plan.py size                   the strata of tests, the chosen tests and the units to label
  python scripts/validity_models_plan.py simulate CORPUS [N]    width, coverage and p-values over N repetitions (default 1000)
  python scripts/validity_models_plan.py chance                 after `simulate` of E and NER: the comparisons shown by Holm
They write outputs/validity/models/plan_*.json. The suites of the tests (not in git) are needed only for `size`.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import validity
from validity import estimate as e

OUT = ROOT / "outputs/validity/models"
SEED = "validity-models-2026-12-25"
LLM = "qwen2.5-7b-instruct-nf4"
ALL = 10 ** 9
RUNS = {"sberquad_val_eval": ("eval", "extension"), "xquad_ru": ("eval", "extension"), "sberquad_train_free": ("extension",), "sberquad_train_free_a": ("extension",)}
SUITES = {"sberquad_val_eval": "eval", "xquad_ru": "eval", "E": "extension"}
SMALL = {"broken": (ALL, ALL, ALL), "other": (200, 200, 400)}
LABELS = {"sberquad_val_eval": SMALL, "xquad_ru": SMALL, "NER": SMALL, "E": {"broken": (ALL, ALL, 1400), "other": (400, 400, 1000)}}
SHARES = {"broken": (.76, .74, .14), "other": (.85, .75, .22)}  # §13.2, the main reading: violations and other pairs
ON_E_A = "|E_A"  # the pairs of a model on the part E_A, for the comparisons with mdeberta_ctrl


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def pairs_of(corpus):
    """{(model, test): (context, layer, violation)} with a correct source, the models admitted to the corpus."""
    from nir4 import registry
    out = {}
    if corpus == "NER":
        for path in sorted((ROOT / "outputs/ner/eval/runs").glob("*/records.jsonl")):
            out.update({(r["model"], r["test_id"]): (r["document"], r["status"], bool(r["soft"]["violated"])) for r in rows(path) if r["soft"]["found_source"]})
        return out
    for name in ("sberquad_train_free", "sberquad_train_free_a") if corpus == "E" else (corpus,):
        for stage in RUNS[name]:
            for path in sorted((ROOT / f"outputs/nir2/{stage}/runs/{name}").glob("*/S2/predictions.jsonl")):
                model = path.parts[-3]
                if model != "rubert_sberquad":  # diagnostic, not admitted (NIR2.md §9.1)
                    out.update(e.read_pairs(rows(path), registry.excluded_contexts(model, name)))
        llm = ROOT / f"outputs/nir4/review2/llm/predictions/{name}.jsonl"
        out.update(e.read_pairs(rows(llm)) if llm.exists() else {})
    return out


def strata(pairs):
    """{test: (layer, broken by at least one model)}."""
    out = {}
    for (_, t), (_, g, broken) in pairs.items():
        out[t] = g, bool(broken) or out.get(t, (g, False))[1]
    return out


def select(corpus, of_tests):
    """{(stratum, layer): tests} — the first ones by SHA-256 of the seed, the corpus and the test."""
    order = lambda t: hashlib.sha256("\n".join((SEED, corpus, t)).encode()).hexdigest()
    return {(s, g): sorted((t for t, x in of_tests.items() if x == (g, s == "broken")), key=order)[:n]
            for s, budget in LABELS[corpus].items() for g, n in zip(validity.LAYERS, budget)}


def write(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def size():
    from validity import packet
    out, sources, steps, total = {}, set(), set(), 0
    for corpus in LABELS:
        pairs = pairs_of(corpus)
        of_tests = strata(pairs)
        chosen = select(corpus, of_tests)
        tests = {t for x in chosen.values() for t in x}
        models = defaultdict(lambda: {k: [0, 0, 0] for k in ("pairs", "violations", "labelled_violations", "labelled_other")})
        for (m, t), (_, g, broken) in pairs.items():
            for k, yes in (("pairs", True), ("violations", broken), ("labelled_violations", broken and t in tests), ("labelled_other", not broken and t in tests)):
                models[m][k][validity.LAYERS.index(g)] += bool(yes)
        out[corpus] = {"strata": {s: [sum(x == (g, s == "broken") for x in of_tests.values()) for g in validity.LAYERS] for s in LABELS[corpus]},
                       "chosen": {s: [len(chosen[s, g]) for g in validity.LAYERS] for s in LABELS[corpus]}, "tests": len(tests), "models": models}
        total += len(tests)
        if corpus != "NER":
            name = "sberquad_train_free" if corpus == "E" else corpus
            with open(ROOT / f"outputs/nir2/{SUITES[corpus]}/suites/{name}/S2/suite.jsonl", encoding="utf-8") as f:
                units = [packet.units_of(r) for r in map(json.loads, f) if r["test_id"] in tests]
            sources |= {a["id"] for a, _ in units}
            steps |= {b["id"] for _, b in units}
            out[corpus]["units"] = {"sources": len({a["id"] for a, _ in units}), "steps": len({b["id"] for _, b in units})}
    out["total"] = {"tests": total, "sources": len(sources), "steps": len(steps), "ner_steps": out["NER"]["tests"]}
    out["total"]["units"] = sum(out["total"][k] for k in ("sources", "steps", "ner_steps"))
    write("plan_size.json", out)
    print(json.dumps({k: v if k == "total" else {x: v[x] for x in v if x != "models"} for k, v in out.items()}, ensure_ascii=False, indent=1))


def with_e_a(pairs):
    """The four models of E once more on E_A, the tests given to mdeberta_ctrl."""
    contexts = {r["context_cluster"] for r in rows(ROOT / "outputs/nir2/extension/runs/sberquad_train_free_a/mdeberta_ctrl/S2/predictions.jsonl")}
    return pairs | {(m + ON_E_A, t): x for (m, t), x in pairs.items() if m not in (LLM, "mdeberta_ctrl") and x[0] in contexts}


def comparisons(corpus, models):
    """The pairs of models of the correction of Holm (§14.4)."""
    if corpus not in ("E", "NER"):
        return []
    whole = sorted(m for m in models if ON_E_A not in m and m not in (LLM, "mdeberta_ctrl"))
    out = [(a, b) for i, a in enumerate(whole) for b in whole[i + 1:]]
    return out + ([("mdeberta_ctrl", m + ON_E_A) for m in whole] if corpus == "E" else [])


def simulate(corpus, repetitions=1000, resamples=400):
    pairs = with_e_a(pairs_of(corpus)) if corpus == "E" else pairs_of(corpus)
    of_tests = strata(pairs)
    models, context = sorted({m for m, _ in pairs}), {t: x[0] for (_, t), x in pairs.items()}
    tests = sorted(of_tests, key=lambda t: (context[t], t))
    number = {t: i for i, t in enumerate(tests)}
    layer = np.array([validity.LAYERS.index(of_tests[t][0]) for t in tests])
    broken = np.array([of_tests[t][1] for t in tests])
    _, start, count = np.unique([context[t] for t in tests], return_index=True, return_counts=True)  # contexts of the sorted tests
    pair = np.array(sorted((number[t], models.index(m), int(not v)) for (m, t), (_, _, v) in pairs.items()))
    first = np.searchsorted(pair[:, 0], np.arange(len(tests) + 1))
    n, k = len(start), len(models)
    rng = np.random.default_rng(np.random.SeedSequence([validity.SEEDS["simulation"], 5, list(LABELS).index(corpus)]))
    valid = rng.random(len(tests)) < np.where(broken, np.array(SHARES["broken"])[layer], np.array(SHARES["other"])[layer])

    def runs(starts, lengths):
        return np.repeat(starts - np.concatenate(([0], np.cumsum(lengths)[:-1])), lengths) + np.arange(lengths.sum())

    def table(t, c, m, s, w):
        cell = ((c * k + m) * 3) * 6 + s * 3 + layer[t]
        add = lambda what, x: np.bincount(cell + 6 * what, weights=x, minlength=n * k * 18)
        return (add(0, np.ones(len(t))) + add(1, w) + add(2, w * valid[t])).reshape(n, k, 3, 2, 3)

    everything = table(pair[:, 0], np.repeat(np.arange(n), count)[pair[:, 0]], pair[:, 1], pair[:, 2], np.ones(len(pair)))
    truth = e.quantities(everything.sum(0))
    hits, widths, p_values, read = defaultdict(list), defaultdict(list), [], defaultdict(list)
    asked = [(models.index(a), models.index(b)) for a, b in comparisons(corpus, models)]
    for _ in range(repetitions):
        drawn = rng.integers(0, n, n)
        copy = runs(start[drawn], count[drawn])                       # the test behind every copy
        c_of = np.repeat(np.arange(n), count[drawn])
        weight = np.zeros(len(copy))
        for s, budget in LABELS[corpus].items():
            for g, size_ in enumerate(budget):
                ids = np.flatnonzero((broken[copy] == (s == "broken")) & (layer[copy] == g))
                q = min(size_, len(ids))
                weight[rng.choice(ids, q, replace=False)] = len(ids) / q
        lengths = first[copy + 1] - first[copy]
        which, slot = runs(first[copy], lengths), np.repeat(np.arange(len(copy)), lengths)
        a = table(copy[slot], c_of[slot], pair[which, 1], pair[which, 2], weight[slot])
        point, draws = e.quantities(a.sum(0)), e.quantities(e.resample(a, resamples, rng))
        labelled = weight[slot] > 0
        good = labelled & valid[copy[slot]] & (pair[which, 2] == 0)
        for q, inside in (("theta_all", np.ones(len(slot), bool)), ("theta_ALLOW", layer[copy[slot]] == 0)):
            enough = np.bincount(pair[which, 1][good & inside], minlength=k) >= e.MIN_VALID_BROKEN
            read[q].append(enough)
            low, high = np.nanpercentile(draws[q], [2.5, 97.5], axis=0)
            hits[q].append(np.where(enough, (low <= truth[q]) & (truth[q] <= high), np.nan))
            widths[q].append(np.where(enough, (high - low) / 2, np.nan))
        for i, j in asked:
            z = abs(point["theta_all"][i] - point["theta_all"][j]) / (draws["theta_all"][:, i] - draws["theta_all"][:, j]).std(ddof=1)
            p_values.append(math.erfc(z / 2 ** .5))
    line = lambda x, i: None if np.isnan(np.array(x)[:, i]).all() else float(np.nanmean(np.array(x)[:, i]))
    out = {"corpus": corpus, "repetitions": repetitions, "resamples": resamples, "shares": SHARES, "models": {
        m: {q: {"truth": float(truth[q][i]), "read": float(np.mean(np.array(read[q])[:, i])), "coverage": line(hits[q], i), "half_width": line(widths[q], i)}
            for q in ("theta_all", "theta_ALLOW")} for i, m in enumerate(models)}}
    write(f"plan_{corpus}.json", out | ({"comparisons": comparisons(corpus, models), "p_values": np.round(np.array(p_values).reshape(repetitions, -1), 6).tolist()[:1000]} if asked else {}))
    for m, x in out["models"].items():
        print(f"{corpus} {m:28s}", *(f"{q}: {100 * v['truth']:.1f} ±{100 * (v['half_width'] or 0):.1f} covered {v['coverage'] or 0:.3f} read {v['read']:.2f} |" for q, v in x.items()))


def holm(p):
    """Adjusted p-values."""
    order, out = np.argsort(p), np.empty(len(p))
    out[order] = np.minimum(1, np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1)))
    return out


def chance():
    done = [json.loads((OUT / f"plan_{c}.json").read_text(encoding="utf-8")) for c in ("E", "NER")]
    names = [(d["corpus"], *x) for d in done for x in d["comparisons"]]
    p = np.hstack([np.array(d["p_values"][:min(len(x["p_values"]) for x in done)]) for d in done])
    shown = np.array([holm(r) < .05 for r in p])
    truth = {(d["corpus"], m): x["theta_all"]["truth"] for d in done for m, x in d["models"].items()}
    out = {"family": len(names), "shown_on_average": float(shown.sum(1).mean()),
           "comparisons": [{"corpus": c, "models": [a, b], "difference": truth[c, a] - truth[c, b], "chance": float(shown[:, i].mean())} for i, (c, a, b) in enumerate(names)]}
    write("plan_chance.json", out)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    {"size": size, "simulate": lambda c, r=1000: simulate(c, int(r)), "chance": chance}[command](*rest)
