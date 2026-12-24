"""The corrected rates on the viewed corpora with the labels at hand (research/validity.md §9.7): E, SberQuAD eval, XQuAD.

Violations — the packets of НИР-2 with their inclusion probabilities; the share of valid tests in a layer — the random tests of
НИР-1, not conditioned on a correct source. No model is run and no label is made.
"""
from __future__ import annotations

from collections import defaultdict
import json

import numpy as np

import validity
from validity import estimate as e

READINGS = {"marked_ok": "labels_marked_ok", "strict": "labels_strict", "yandex": "labels_yandex", "consensus": "labels_consensus"}
CORPORA = {  # corpus: folder of the runs, key of the review, corpus of НИР-1, whether its random tests come from other contexts
    "sberquad_val_eval": ("outputs/nir2/eval/runs", "eval", "sberquad", True),
    "sberquad_train_free": ("outputs/nir2/extension/runs", "extension", "sberquad", True),
    "xquad_ru": ("outputs/nir2/eval/runs", "eval", "xquad", False)}
SUITE = "outputs/nir2/eval/suites/xquad_ru/S2/suite.jsonl"  # not in git: only for `portability`
SHUFFLES = 400


def rows(path):
    with open(validity.ROOT / path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read(path):
    return json.loads((validity.ROOT / path).read_text(encoding="utf-8"))


def verdicts():
    return {k: {r["item"]: r["verdict"] == "good" for r in rows(f"outputs/relabel/{name}.jsonl")} for k, name in READINGS.items()}


def items():
    """{(stage, test): item of the relabelling}: a test labelled earlier keeps the item of its first packet."""
    out = {}
    for stage in ("eval", "extension"):
        for t, r in read(f"outputs/nir2/{stage}/review/key.json")["tests"].items():
            if r["prior"] is None:
                out[stage, t] = f"nir2_{stage}/{r['review_item']}"
                continue
            source, name = r["prior"]["from"].split("#")
            out[stage, t] = (out["eval", name] if "nir2/eval" in source else f"nir1_qa_pilot/{name}" if "qa_pilot" in source
                             else f"nir1_main_{source.rsplit('/', 1)[1]}/{name}" if "main_experiment" in source else f"nir1_locality/{name}")
    return out


def pairs_of(corpus):
    from nir4 import registry
    out = {}
    for path in sorted((validity.ROOT / CORPORA[corpus][0] / corpus).glob("*/S2/predictions.jsonl")):
        model = path.parts[-3]
        out.update(e.read_pairs(rows(path.relative_to(validity.ROOT)), registry.excluded_contexts(model, corpus)))
    return out


def violations(corpus, pairs, names):
    """({pair: weight}, {test: item}) — ALLOW and DEFER from their groups, REJECT from the group of all tests (layer B)."""
    stage, weights, labels = CORPORA[corpus][1], {}, {}
    for g in read(f"outputs/nir2/{stage}/review/key.json")["groups"].values():
        if (g["corpus"], g["suite"]) != (corpus, "S2"):
            continue
        for i in g["items"]:
            key = g["model"], i["test_id"]
            if pairs[key][1] == ("REJECT" if g["layer"] == "B" else g["layer"]):
                weights[key], labels[i["test_id"]] = 1 / g["inclusion_probability"], names[stage, i["test_id"]]
    return weights, labels


def random_tests(corpus):
    """{item: (context, layer, key)} of the random tests of НИР-1: the admitted ones of `main` and 25 of DEFER and REJECT."""
    name, out = CORPORA[corpus][2], {}
    for i in read(f"outputs/main_experiment/{name}/selection.json")["items"]:
        layer = ("ALLOW" if "main" in i["samples"] and i["methods"]["M2"] == "ALLOW" else "DEFER" if "controls_defer" in i["samples"]
                 else "REJECT" if "controls_reject" in i["samples"] else None)
        if layer:
            out[f"nir1_main_{name}/{i['item']}"] = i["context_cluster"], layer, i["key"]
    return out


def shuffled_gaps(total, pairs, weights, contexts, labels):
    """The corrected gap when the labels are permuted over all labelled tests of both samples: `total` with new valid weights."""
    keys, rng = sorted(labels), np.random.default_rng(validity.SEEDS["shuffle"])
    number, values = {k: i for i, k in enumerate(keys)}, np.array([labels[k] for k in keys], float)
    units = [(number[k[1]], 3 * e.BROKEN + validity.LAYERS.index(pairs[k][1]), w) for k, w in weights.items()]
    units += [(number[i], 3 * e.OTHER + validity.LAYERS.index(layer), 1) for i, (_, layer) in contexts.items()]
    test, cell, weight = map(np.array, zip(*units))
    t = np.repeat(total[None], SHUFFLES, axis=0)
    for r in range(SHUFFLES):
        t[r, e.VALID] = np.bincount(cell, weights=weight * rng.permutation(values)[test], minlength=6).reshape(2, 3)
    return e.quantities(t, "all")["gap_corrected"]


def table(resamples=validity.RESAMPLES, method="percentile", gap_method="percentile"):
    names, good, out = items(), verdicts(), []
    for corpus, (_, _, _, apart) in CORPORA.items():
        pairs, drawn = pairs_of(corpus), random_tests(corpus)
        weights, item = violations(corpus, pairs, names)
        other, contexts = {(None, i): 1 for i in drawn}, {i: r[:2] for i, r in drawn.items()}
        build = lambda labels: e.count(pairs, weights, other, labels, "all", contexts, apart)
        for reading, verdict in good.items():
            labels = {**{t: verdict[i] for t, i in item.items()}, **{i: verdict[i] for i in drawn}}
            counts = build(labels)
            r = {m: e.estimate(counts, m, m, resamples) for m in e.METHODS}
            point = r["percentile"]["point"]
            total = sum(b.sum(0) for b in counts.blocks)
            gaps = shuffled_gaps(total, pairs, weights, contexts, labels)
            out.append({"corpus": corpus, "reading": reading, "contexts": len(counts.blocks[0]), "pairs": total[e.MASS, e.OTHER].tolist(),
                        "violations": total[e.MASS, e.BROKEN].tolist(),
                        "a": (total[e.VALID, e.BROKEN] / total[e.LABELLED, e.BROKEN]).tolist(),
                        "b": (total[e.VALID, e.OTHER] / total[e.LABELLED, e.OTHER]).tolist(),
                        "labels": {k: counts.labels[i].astype(int).tolist() for i, k in enumerate(("tests", "valid", "pairs"))},
                        "point": point, "refused": r["percentile"]["refused"], "unseen": r["percentile"]["unseen"],
                        "interval": {m: r[m]["interval"] for m in e.METHODS}, "chosen": {"shares": method, "gaps": gap_method},
                        "shuffled_gap_corrected": {"mean": float(np.mean(gaps)), "range_95": np.percentile(gaps, [2.5, 97.5]).tolist()}})
    return out


def portability(resamples=validity.RESAMPLES):
    """Whether b_g may be measured once (§2.4): the valid share of the random tests of XQuAD against that of their pairs with a
    correct source, four models; contexts are resampled. None without the suite (it is not in git)."""
    if not (validity.ROOT / SUITE).exists():
        return None
    drawn, good = random_tests("xquad_ru"), verdicts()
    test = {r["test_key"]: r["test_id"] for r in rows(SUITE)}
    pairs, out = pairs_of("xquad_ru"), []
    models = sorted({m for m, _ in pairs})
    for reading, verdict in good.items():
        for layer in validity.LAYERS:
            per = defaultdict(lambda: np.zeros((2 + len(models), 2)))  # all tests; pairs of all models; each model: number, valid
            for i, (context, g, key) in drawn.items():
                if g != layer:
                    continue
                x = np.array([1, verdict[i]])
                per[context][0] += x
                for k, m in enumerate(models):
                    if (m, test[key]) in pairs:
                        per[context][1] += x
                        per[context][2 + k] += x
            a = np.array(list(per.values()))
            rng = np.random.default_rng(validity.SEEDS["bootstrap"])
            share = lambda t: e._ratio(t[..., 1], t[..., 0])
            draws = share(np.einsum("rc,cij->rij", rng.multinomial(len(a), np.ones(len(a)) / len(a), resamples).astype(float), a))
            whole = share(a.sum(0))
            out.append({"reading": reading, "layer": layer, "tests": int(a.sum(0)[0, 0]), "valid_share": float(whole[0]),
                        "pairs_with_a_correct_source": int(a.sum(0)[1, 0]), "valid_share_of_the_pairs": float(whole[1]),
                        "difference": float(whole[1] - whole[0]), "interval": np.nanpercentile(draws[:, 1] - draws[:, 0], [2.5, 97.5]).tolist(),
                        "by_model": {m: {"tests": int(a.sum(0)[2 + k, 0]), "valid_share": float(whole[2 + k])} for k, m in enumerate(models)}})
    return out
