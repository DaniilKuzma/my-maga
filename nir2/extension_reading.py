"""Analysis, review and conclusions of the NIR-2 extension (PLAN_NIR2.md, block 6, Задача 23;
research/nir2_extension_protocol.md §8-9). The rules were fixed before the data; this module applies them
mechanically to the registered runs of Задача 22.

- Corpora: E (sberquad_train_free) — the four admitted models, mbert_tydiqa without the E contexts matched to TyDi
  QA; E_A — the control model and mdeberta_squad2 (its E run restricted to E_A); sberquad_val_eval and xquad_ru —
  the control model and mdeberta_squad2 (its run of the main experiment); rubert_sberquad on both, descriptive only
  (protocol_addendum "rubert_sberquad_descriptive"). Layers of the suite S2: S2 = ALLOW, D = DEFER, B = B.
- Small-events rule (protocol §8, differences of violation rates only): a group with fewer than 5 violations is
  read by its Wilson 95% interval (violations / tests with a correct source) instead of its bootstrap interval;
  X - Y with Y small and X not is shown ("X more than Y") only when the bootstrap lower bound of X lies above the
  Wilson upper bound of Y; a difference towards the small group is never shown; two small groups -> few_events.
  The low-data rule (fewer than 20 tests with a correct source) comes first. few_events counts as not shown in the
  majority rule of В1.
- В1 on E: families and positions on S2, more critical by at least 3 of the 4 models. В4 on E: reading.types.
  В6 on E: hard tests of S2 and B. В2′: mdeberta_ctrl - mdeberta_squad2, violation rate on S2, two-sided;
  sberquad_val_eval main, E_A and xquad_ru transfer checks.
- Review (protocol §9): groups (E, S2, layer, model) of the four models and (corpus, S2, layer, mdeberta_ctrl) for
  sberquad_val_eval / E_A / xquad_ru; cap of protocol НИР-2 §7 (the largest c <= 100 with at most 600 new tests);
  prior labels of NIR-1 and of the main NIR-2 review by test key; the ALLOW groups of rubert_sberquad join the packet
  only when the 600 new tests are not exceeded with them. В3 and В5 on E pool the four models with weights
  1 / inclusion probability; the false-alarm shares of the control model and of rubert_sberquad are descriptive.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path

from nir2 import extension, metrics, reading, triage
from scripts.audit_sberquad import digest, write_atomic

ROOT = extension.ROOT
E, E_A = extension.CORPUS, extension.CORPUS_A
MAIN, TRANSFER = "sberquad_val_eval", "xquad_ru"
FOUR = tuple(extension.SETTINGS["admission"][E])
CONTROL, PAIR = extension.TRAINING["name"], extension.TRAINING["pair"]
DESCRIPTIVE = "rubert_sberquad"
SMALL = extension.SETTINGS["small_events"]["threshold"]
CAP_TOP = extension.SETTINGS["review"]["cap_per_group"]
LIMIT = extension.SETTINGS["review"]["new_tests_limit_for_the_extension"]
RUNS = extension.OUTPUT / "runs"
MAIN_RUNS = ROOT / "outputs/nir2/eval/runs"
MAIN_REVIEW = ROOT / "outputs/nir2/eval/review"
REVIEW = extension.OUTPUT / "review"
Z = 1.959963984540054


# ---- records -----------------------------------------------------------------------------------------------

def run_path(label, model, name="S2"):
    """Directory of a registered run: E_A, E, the eval corpora (control, descriptive) or the main experiment."""
    if model == PAIR and label in (MAIN, TRANSFER):
        return MAIN_RUNS / f"{label}/{model}/{name}"
    if model == PAIR and label == E_A:
        return RUNS / f"{E}/{model}/{name}"
    return RUNS / f"{label}/{model}/{name}"


def parts():
    """{context sha256: "A" | "B"} of the contexts of E."""
    return {digest(r["context"]): extension.part_of(r["context"]) for r in extension.file_rows(extension.FILES["E"])}


def tydiqa_excluded():
    document = json.loads(extension.DATA_MANIFEST.read_text(encoding="utf8"))
    return set(document["tydiqa_on_E"]["excluded_contexts_sha256"])


def rows_of(directory):
    return [json.loads(line) for line in (Path(directory) / "predictions.jsonl").read_text(encoding="utf8").splitlines()]


def records(label, model, name="S2", part_of=None):
    """Prediction records of one (corpus, model) run admitted by protocol §5 and the addendum; (records, dropped)."""
    rows = rows_of(run_path(label, model, name))
    if label == E_A and model == PAIR:
        part_of = part_of or parts()
        rows = [r for r in rows if part_of[r["context_cluster"]] == "A"]
    if label in (MAIN, TRANSFER) and model == PAIR:
        return metrics.admitted(rows, model, label)
    if label == E and model == "mbert_tydiqa":
        excluded = tydiqa_excluded()
        kept = [r for r in rows if r["context_cluster"] not in excluded]
        return kept, len(rows) - len(kept)
    return rows, 0


def plan():
    """{corpus label: [models]} of the analysis; the descriptive model is listed apart."""
    return {E: list(FOUR), E_A: [CONTROL, PAIR], MAIN: [CONTROL, PAIR, DESCRIPTIVE], TRANSFER: [CONTROL, PAIR, DESCRIPTIVE]}


def load(seed=metrics.SEED, count=metrics.RESAMPLES):
    """{label: (Corpus, {("S2", model): records}, {model: dropped})}; one resampling matrix per corpus label."""
    part_of = parts()
    result = {}
    for label, names in plan().items():
        kept, dropped = {}, {}
        for model in names:
            kept[("S2", model)], dropped[model] = records(label, model, part_of=part_of)
        if label == E_A:
            ids = [{r["test_id"] for r in kept[("S2", m)]} for m in names]
            if ids[0] != ids[1]:
                raise ValueError("E_A: the control model and its pair have different tests")
        contexts = {r["context_cluster"] for rs in kept.values() for r in rs}
        result[label] = (metrics.Corpus(contexts, seed, count), kept, dropped)
    return result


# ---- small-events rule -------------------------------------------------------------------------------------

def wilson(k, n, z=Z):
    """Wilson 95% interval of k / n."""
    if not n:
        return None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, centre - half), metrics.DIGITS), round(min(1.0, centre + half), metrics.DIGITS)]


def events(a, b, entry, threshold=SMALL):
    """Verdict of a - b of the violation rate (groups a, b of metrics.group) with the small-events rule; the
    entry gets the facts of the rule when it applies."""
    if entry is None:
        return "no_data"
    if entry.get("low_data"):
        return "insufficient_data"
    va, vb = a["violations"], b["violations"]
    if va >= threshold and vb >= threshold:
        return reading.verdict(entry)
    entry["small_events"] = {"violations": [va, vb], "threshold": threshold}
    if va < threshold and vb < threshold:
        return "few_events"
    big, small, sign = (a, b, "above_0") if vb < threshold else (b, a, "below_0")
    bound = wilson(small["violations"], small["source_correct"])[1]
    entry["small_events"].update(wilson_upper_of_small=bound, bootstrap_low_of_other=big["violation_rate"]["ci95"][0])
    return sign if big["violation_rate"]["ci95"][0] > bound else "few_events"


def compare(corpus, per_model, field, measure="violation_rate"):
    """В1 on E for one field: reading.compare with the small-events rule."""
    names = sorted(per_model)
    groups, low = {}, {}
    for model in names:
        values = sorted({x[field] for x in per_model[model]})
        groups[model] = {v: metrics.group(corpus, [x for x in per_model[model] if x[field] == v]) for v in values}
        low[model] = sorted(v for v, (g, _) in groups[model].items() if g[measure] is None or g[measure].get("low_data"))
    values = sorted({v for model in names for v in groups[model]})
    pairs = {}
    for f, g in combinations(values, 2):
        per = {}
        for model in names:
            entry = reading.minus(groups[model][f], groups[model][g], measure) \
                if f in groups[model] and g in groups[model] else None
            judged = events(groups[model][f][0], groups[model][g][0], entry) if entry is not None else "no_data"
            per[model] = {"difference": entry, "verdict": judged}
        above = sorted(m for m, e in per.items() if e["verdict"] == "above_0")
        below = sorted(m for m, e in per.items() if e["verdict"] == "below_0")
        reading_text = f"{f} more critical than {g}" if len(above) >= reading.MAJORITY else \
            f"{g} more critical than {f}" if len(below) >= reading.MAJORITY else "not shown by the majority"
        pairs[f"{f} - {g}"] = {"models": per, "above_0": above, "below_0": below,
                               "few_events": sorted(m for m, e in per.items() if e["verdict"] == "few_events"),
                               "reading": reading_text}
    return {"groups": {m: {v: reading.brief(p[0]) for v, p in groups[m].items()} for m in names},
            "low_data": low, "pairs": pairs,
            "critical": sorted(p["reading"] for p in pairs.values() if p["reading"] != "not shown by the majority")}


# ---- analysis ----------------------------------------------------------------------------------------------

def layers_of(corpus, kept, model):
    out = {}
    for layer in ("S2", "D", "B"):
        _, status = reading.LAYERS[layer]
        members = [x for x in kept[("S2", model)] if status in x["layers"]]
        if members:
            out[layer] = reading.brief(metrics.group(corpus, members)[0])
    return out


def source_quality(label, model, part_of):
    """EM, F1 and the share of correct sources with bootstrap intervals over the source contexts (descriptive)."""
    import numpy as np
    rows, dropped = records(label, model, "sources", part_of)
    corpus = metrics.Corpus({r["context_cluster"] for r in rows})
    base = corpus.vector(rows, "tests")
    result = {"questions": len(rows), "dropped": dropped}
    for name, field in (("em", "source_em"), ("f1", "source_f1"), ("correct_share", "source_correct")):
        numerator = corpus.vector(rows, field)
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = (corpus.weights @ numerator) / (corpus.weights @ base)
        result[name] = {"value": round(float(numerator.sum()) / len(rows), metrics.DIGITS),
                        "ci95": metrics.interval(draws)}
    return result


def b2_prime(loaded):
    """В2′: mdeberta_ctrl - mdeberta_squad2 on S2 (ALLOW); two-sided with the small-events rule."""
    out = {"comparison": f"{CONTROL} - {PAIR}", "layer": "S2", "measure": "violation_rate", "corpora": {}}
    for label in (MAIN, E_A, TRANSFER):
        corpus, kept, dropped = loaded[label]
        groups = {}
        for model in (CONTROL, PAIR):
            members = [x for x in kept[("S2", model)] if "ALLOW" in x["layers"]]
            groups[model] = metrics.group(corpus, members)
        entry = reading.minus(groups[CONTROL], groups[PAIR], "violation_rate")
        judged = events(groups[CONTROL][0], groups[PAIR][0], entry)
        consistency = reading.minus(groups[CONTROL], groups[PAIR], "consistency_rate")
        out["corpora"][label] = {
            "role": "main" if label == MAIN else "transfer check",
            "models": {m: reading.brief(g[0]) for m, g in groups.items()}, "dropped": dropped,
            "violation_rate": {"difference": entry, "verdict": judged},
            "consistency_rate": {"difference": consistency, "verdict": reading.verdict(consistency),
                                 "note": "descriptive"},
            "reading": {"above_0": f"difference shown: the violation rate is higher for {CONTROL}",
                        "below_0": f"difference shown: the violation rate is lower for {CONTROL}",
                        "not_shown": "difference not shown", "few_events": "few events",
                        "insufficient_data": "insufficient data", "no_data": "no data"}[judged]}
    return out


def pooled_eval_e(loaded):
    """Descriptive: violations and tests with a correct source on S2 of the four models, SberQuAD eval + E."""
    result = {}
    _, kept_e, _ = loaded[E]
    for model in FOUR:
        main, _ = metrics.admitted(rows_of(MAIN_RUNS / f"{MAIN}/{model}/S2"), model, MAIN)
        parts_ = {}
        for name, rs in ((MAIN, main), (E, kept_e[("S2", model)])):
            allow = [r for r in rs if "ALLOW" in r["layers"]]
            parts_[name] = {"violations": sum(r["violation"] for r in allow),
                            "source_correct": sum(r["source_correct"] for r in allow)}
        v = sum(p["violations"] for p in parts_.values())
        n = sum(p["source_correct"] for p in parts_.values())
        result[model] = {**parts_, "pooled": {"violations": v, "source_correct": n,
                                               "violation_rate": round(v / n, metrics.DIGITS) if n else None}}
    return {"note": "descriptive only (protocol §8, §10): no pooled conclusions eval + E", "models": result}


def analyse(seed=metrics.SEED, count=metrics.RESAMPLES):
    """reading of the extension: В1, В4, В6 on E, В2′, descriptive numbers of the control and descriptive models."""
    loaded = load(seed, count)
    part_of = parts()
    corpus, kept, dropped = loaded[E]
    s2 = reading.layer_records(kept, "S2")
    document = {"schema": "nir2_extension_reading", "protocol": "research/nir2_extension_protocol.md §8",
                "rule": "a difference is read only when its 95% interval lies on one side of 0 and no side is "
                        "low_data; the small-events rule for differences of violation rates",
                "small_events_threshold": SMALL, "majority": reading.MAJORITY, "bootstrap": {"seed": seed,
                                                                                         "resamples": count}}
    document[E] = {
        "models": sorted(s2), "dropped": dropped,
        "layers": {m: layers_of(corpus, kept, m) for m in sorted(s2)},
        "B1": {"layer": "S2", "family": compare(corpus, s2, "family"), "position": compare(corpus, s2, "position")},
        "B4": {"layer": "S2", "models": {m: reading.types(corpus, rs) for m, rs in s2.items()}},
        "B6": {layer: reading.hard(reading.layer_records(kept, layer)) for layer in ("S2", "B")}}
    document["B2_prime"] = b2_prime(loaded)
    control = {}
    for label in (MAIN, E_A, TRANSFER):
        c, k, _ = loaded[label]
        control[label] = {"layers": layers_of(c, k, CONTROL),
                          "sources": source_quality(label, CONTROL, part_of),
                          "pair_sources": source_quality(label, PAIR, part_of)}
    document["control_descriptive"] = control
    document["rubert_sberquad_descriptive"] = {
        "label": "descriptive, admitted by the calibration done after the result of the check on the control model; "
                 "outside В1–В6, pooled false-alarm shares and the majority rule",
        "corpora": {label: {"layers": layers_of(loaded[label][0], loaded[label][1], DESCRIPTIVE),
                            "sources": source_quality(label, DESCRIPTIVE, part_of)} for label in (MAIN, TRANSFER)}}
    document["pooled_eval_E"] = pooled_eval_e(loaded)
    return document


def hard_tests_document(document):
    """outputs/nir2/hard_tests_extension.json: the hard tests of layers S2 and B on E."""
    return {"schema": "nir2_hard_tests", "definition": "research/NIR2.md §6.7: a violation for at least two models "
                                                       "among the models with a correct source on the test",
            "corpora": {E: {layer: {k: document[E]["B6"][layer][k] for k in ("tests", "count", "list")}
                            for layer in ("S2", "B")}}}


def strip_lists(document):
    import copy
    stripped = copy.deepcopy(document)
    for layer in stripped[E]["B6"].values():
        layer.pop("list")
    return stripped


# ---- review packet -----------------------------------------------------------------------------------------

def prior_labels():
    """{test_key: {label, from}}: NIR-1 labels (triage.prior_labels) and the labels of the main NIR-2 review."""
    labels = triage.prior_labels()
    key, _, main = triage.read_reviews(MAIN_REVIEW)
    for test_id, entry in key["tests"].items():
        labels.setdefault(entry["test_key"], {"label": main[test_id]["label"],
                                              "from": f"outputs/nir2/eval/review#{test_id}"})
    return labels


def review_runs():
    """[(group corpus label, model, run directory, descriptive)] of the review (protocol §9 and the addendum)."""
    runs = [(E, m, RUNS / f"{E}/{m}/S2", False) for m in FOUR]
    runs += [(label, CONTROL, RUNS / f"{label}/{CONTROL}/S2", False) for label in (MAIN, E_A, TRANSFER)]
    runs += [(label, DESCRIPTIVE, RUNS / f"{label}/{DESCRIPTIVE}/S2", True) for label in (MAIN, TRANSFER)]
    return runs


def violation_groups():
    """{(label, "S2", layer, model): {violations, source_correct, descriptive}} with the admission of `records`;
    the descriptive model enters with its ALLOW layer only."""
    part_of = parts()
    groups = {}
    for label, model, _, descriptive in review_runs():
        rows, _ = records(label, model, part_of=part_of)
        for layer in (("ALLOW",) if descriptive else ("ALLOW", "DEFER", "B")):
            members = [r for r in rows if layer in r["layers"]]
            groups[(label, "S2", layer, model)] = {
                "violations": [r for r in members if r["violation"]],
                "source_correct": sum(r["source_correct"] for r in members), "descriptive": descriptive}
    return groups


def ranked(group, seed=triage.SEED):
    return sorted(group["violations"], key=lambda r: (triage.order("violations", f"{r['test_id']}\n{r['model']}", seed),
                                                      r["test_id"], r["model"]))


def tests_of_runs():
    """{test_id: nir2_test} of the suites of the review runs."""
    return triage.suite_tests([d for _, _, d, _ in review_runs()])


def cap_rule(groups, tests, prior, seed=triage.SEED):
    """Protocol §9: the largest c <= 100 with at most 600 new tests over the protocol groups; then the ALLOW groups
    of the descriptive model join only if the total stays within 600 at that c. (cap, {c: new}, with_descriptive,
    new with descriptive)."""
    order = {key: ranked(g, seed) for key, g in groups.items()}
    protocol_keys = [k for k, g in groups.items() if not g["descriptive"]]
    new = {}
    for cap in range(CAP_TOP, 0, -1):
        chosen = {r["test_id"] for k in protocol_keys for r in order[k][:cap]}
        new[cap] = sum(tests[t]["test_key"] not in prior for t in chosen)
        if new[cap] <= LIMIT:
            everything = {r["test_id"] for k in groups for r in order[k][:cap]}
            with_descriptive = sum(tests[t]["test_key"] not in prior for t in everything)
            return cap, new, with_descriptive <= LIMIT, with_descriptive
    raise ValueError("no cap keeps the tests to review within the limit")


def build_packet(output=REVIEW, seed=triage.SEED):
    """The review packet of the extension (triage.build_packet with the groups, admission and prior labels of the
    extension); written once."""
    output = Path(output)
    if (output / "key.json").exists():
        raise triage.ReviewError("the review packet exists; it is made once")
    groups, tests, prior = violation_groups(), tests_of_runs(), prior_labels()
    cap, new, include, with_descriptive = cap_rule(groups, tests, prior, seed)
    if not include:
        groups = {k: g for k, g in groups.items() if not g["descriptive"]}
    selected, chosen = {}, defaultdict(dict)
    for key in sorted(groups):
        group = groups[key]
        picked = ranked(group, seed)[:cap]
        for r in picked:
            chosen[r["test_id"]][r["model"]] = r
        total = len(group["violations"])
        selected["/".join(key)] = {
            "corpus": key[0], "suite": key[1], "layer": key[2], "model": key[3], "violations": total,
            "selected": len(picked), "inclusion_probability": round(len(picked) / total, 6) if total else None,
            "source_correct": group["source_correct"], "descriptive": group["descriptive"],
            "items": [{"test_id": r["test_id"], "context_cluster": r["context_cluster"], "divergence": r["divergence"]}
                      for r in picked]}
    units = sorted(chosen, key=lambda t: (triage.order("packet", t, seed), t))
    packet, items = [], {}
    for test_id in units:
        test = tests[test_id]
        label = prior.get(test["test_key"])
        answers = sorted(chosen[test_id], key=lambda m: (triage.order("answers", f"{test_id}\n{m}", seed), m))
        entry = {"test_id": test_id, "test_key": test["test_key"], "prior": label, "review_item": None,
                 "answers": {chr(65 + i): m for i, m in enumerate(answers)}}
        if label is None:
            entry["review_item"] = f"R{len(packet) + 1:04d}"
            packet.append(triage.packet_item(entry["review_item"], test, [chosen[test_id][m] for m in answers]))
        items[test_id] = entry
    output.mkdir(parents=True, exist_ok=True)
    write_atomic(output / "packet.jsonl", "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in packet))
    key = {"schema": "nir2_review_key", "seed": seed, "cap": cap,
           "cap_rule": "research/nir2_extension_protocol.md §9 (protocol НИР-2 §7): the largest c <= 100 with at most "
                       "600 new tests over the protocol groups",
           "new_tests_by_cap": {str(c): n for c, n in sorted(new.items(), reverse=True)},
           "descriptive_groups": {"included": include, "new_tests_with_them": with_descriptive,
                                  "rule": "protocol_addendum rubert_sberquad_descriptive: ALLOW violations of "
                                          "rubert_sberquad join only if the 600 new tests are not exceeded"},
           "packet_sha256": digest((output / "packet.jsonl").read_bytes()),
           "runs": [{"corpus": l, "model": m, "path": d.relative_to(ROOT).as_posix(), "descriptive": x}
                    for l, m, d, x in review_runs()],
           "rubric": triage.RUBRIC, "groups": selected, "tests": items,
           "counts": {"violations_selected": sum(g["selected"] for g in selected.values()), "tests": len(items),
                      "with_prior_label": sum(i["prior"] is not None for i in items.values()),
                      "to_review": len(packet)}}
    write_atomic(output / "key.json", json.dumps(key, ensure_ascii=False, indent=1) + "\n")
    template = {"packet_sha256": key["packet_sha256"], "reviewer": None, "independent": False, "procedure": None,
                "reviews": {p["item"]: {"label": None, "model_error_types": {}, "note": ""} for p in packet}}
    write_atomic(output / "reviews.template.json", json.dumps(template, ensure_ascii=False, indent=1) + "\n")
    return key


# ---- review reading ----------------------------------------------------------------------------------------

def rows_for(key, labels, corpus_name, layer, models, keep=None):
    """Reviewed (test, model) pairs of one layer of the given models, weight 1 / inclusion probability."""
    suite, status = reading.LAYERS[layer]
    rows, violations, source_correct = [], 0, 0
    for _, group in sorted(key["groups"].items()):
        if (group["corpus"], group["suite"], group["layer"]) != (corpus_name, suite, status) or \
                group["model"] not in models:
            continue
        violations += group["violations"]
        source_correct += group["source_correct"]
        for item in group["items"]:
            if keep is None or keep(item["test_id"]):
                rows.append({"context_cluster": item["context_cluster"], "test_id": item["test_id"],
                             "model": group["model"], "label": labels[item["test_id"]]["label"],
                             "weight": 1 / group["inclusion_probability"]})
    return rows, violations, source_correct


def corpus_of(key, corpus_name, seed=metrics.SEED, count=metrics.RESAMPLES):
    contexts = {i["context_cluster"] for g in key["groups"].values() if g["corpus"] == corpus_name for i in g["items"]}
    return metrics.Corpus(contexts or {"-"}, seed, count)


def false_alarm_reading(key, labels, allow_ids, seed=metrics.SEED, count=metrics.RESAMPLES):
    """В3 (ALLOW against B) and В5 on E pooled over the four models; the control and descriptive models per corpus
    and layer, descriptive."""
    result = {"schema": "nir2_extension_false_alarms", "protocol": "research/nir2_extension_protocol.md §8-9",
              "pooling": "reviewed (test, model) pairs of the four models on E, each weighted by 1 / inclusion "
                         "probability of its group; bootstrap over contexts",
              "labels": {"false_alarm": list(reading.FALSE_LABELS), "ambiguous": ["ambiguous"],
                         "model_error": ["model_error"]}}
    corpus = corpus_of(key, E, seed, count)
    layers, draws = {}, {}
    for layer in ("S2", "D", "B"):
        rows, violations, source_correct = rows_for(key, labels, E, layer, FOUR)
        layers[layer], draws[layer] = reading.pooled(corpus, rows, source_correct)
        layers[layer]["violations"] = violations
    rows, _, _ = rows_for(key, labels, E, "B", FOUR, lambda t: t not in allow_ids)
    layers["B∖S2"], draws["B∖S2"] = reading.pooled(corpus, rows)
    differences = {f"{a} - {b}": {bound: reading.fa_difference(layers[a], layers[b], draws[a], draws[b], bound)
                                  for bound in ("false_alarm", "false_alarm_upper")}
                   for a, b in (("B", "S2"), ("D", "S2"))}
    allow = reading.verdict(differences["B - S2"]["false_alarm"])
    defer = reading.verdict(differences["D - S2"]["false_alarm"])
    result[E] = {
        "layers": layers, "differences": differences,
        "reading": {
            "B3_allow_vs_B": {"difference": "B - S2", "verdict": allow,
                              "reading": {"above_0": "shown: ALLOW selection lowers the false-alarm share against B",
                                          "below_0": "refuted: the false-alarm share of S2 is higher than of B",
                                          "not_shown": "difference not shown", "insufficient_data": "insufficient data",
                                          "no_data": "no data"}[allow]},
            "B5_defer_vs_allow": {"difference": "D - S2", "verdict": defer,
                                  "reading": {"above_0": "confirmed", "below_0": "refuted"}.get(defer,
                                                                                               "insufficient data")}}}
    descriptive = {}
    for model, corpora in ((CONTROL, (MAIN, E_A, TRANSFER)), (DESCRIPTIVE, (MAIN, TRANSFER))):
        descriptive[model] = {}
        for corpus_name in corpora:
            c = corpus_of(key, corpus_name, seed, count)
            descriptive[model][corpus_name] = {}
            for layer in ("S2", "D", "B"):
                rows, violations, source_correct = rows_for(key, labels, corpus_name, layer, (model,))
                if not violations and not rows:
                    continue
                share, _ = reading.pooled(c, rows, source_correct)
                descriptive[model][corpus_name][layer] = {**share, "violations": violations}
    result["descriptive"] = descriptive
    return result


# ---- conclusions -------------------------------------------------------------------------------------------

CONFIRMED, NOT_CONFIRMED, INSUFFICIENT = "подтверждено", "не подтверждено", "данных недостаточно"
REFUTED = "опровергнуто"  # protocol §8: an interval below 0 (REVIEW.md, finding 10; PLAN_REVIEW_FIXES.md, Задача 18)
FEW = "мало событий"


def one_sided(verdict):
    if verdict in ("insufficient_data", "no_data"):
        return INSUFFICIENT
    if verdict == "few_events":
        return FEW
    return {"above_0": CONFIRMED, "below_0": REFUTED}.get(verdict, NOT_CONFIRMED)


def two_sided(verdict):
    if verdict in ("insufficient_data", "no_data", "few_events"):
        return INSUFFICIENT
    return CONFIRMED if verdict in ("above_0", "below_0") else NOT_CONFIRMED


def defer_rule(verdict):
    return {"above_0": CONFIRMED, "below_0": REFUTED}.get(verdict, INSUFFICIENT)


def summary_of(verdicts):
    counts = Counter(verdicts)
    if counts[CONFIRMED] >= reading.MAJORITY:
        return CONFIRMED
    return INSUFFICIENT if counts[INSUFFICIENT] * 2 >= len(verdicts) else NOT_CONFIRMED


def value(entry):
    return None if entry is None else {k: entry[k] for k in ("value", "ci95", "low_data", "small_events") if k in entry}


def conclude(read, fa, hard, labels):
    """Verdicts of the extension mapped mechanically (as scripts/nir2_eval.py::conclusions, with the small-events
    rule); the descriptive parts are kept apart."""
    questions = {}
    e = read[E]
    critical = e["B1"]["family"]["critical"] + e["B1"]["position"]["critical"]
    s2 = {m: layers["S2"] for m, layers in e["layers"].items()}
    questions["B1"] = {"corpus": E, "layer": "S2",
                       "models": {m: {k: value(g.get(k)) for k in ("violation_rate", "consistency_rate")}
                                  | {"violations": g["violations"], "source_correct": g["source_correct"]}
                                  for m, g in s2.items()},
                       "critical": {f: e["B1"][f]["critical"] for f in ("family", "position")},
                       "few_events_pairs": {f: sorted(k for k, p in e["B1"][f]["pairs"].items() if p["few_events"])
                                            for f in ("family", "position")},
                       "low_data": {f: sorted({v for vs in e["B1"][f]["low_data"].values() for v in vs})
                                    for f in ("family", "position")},
                       "verdict": CONFIRMED if critical else NOT_CONFIRMED,
                       "verdict_of": "a family or position more critical by at least 3 of 4 models on E"}
    b2 = read["B2_prime"]
    questions["B2_prime"] = {
        "comparison": b2["comparison"],
        "corpora": {c: {"role": d["role"], "violation_rate": value(d["violation_rate"]["difference"]),
                        "verdict": two_sided(d["violation_rate"]["verdict"]), "reading": d["reading"],
                        "consistency_rate": value(d["consistency_rate"]["difference"]),
                        "models": {m: {k: value(g.get(k)) for k in ("violation_rate", "consistency_rate")}
                                   | {"violations": g["violations"], "source_correct": g["source_correct"]}
                                   for m, g in d["models"].items()}}
                    for c, d in b2["corpora"].items()},
        "verdict": two_sided(b2["corpora"][MAIN]["violation_rate"]["verdict"]),
        "verdict_of": "the violation rates of the control model and its pair differ on SberQuAD eval"}
    f = fa[E]
    questions["B3"] = {"corpus": E,
                       "false_alarm": {layer: value(f["layers"][layer].get("false_alarm")) for layer in ("S2", "D", "B", "B∖S2")},
                       "false_alarm_upper": {layer: value(f["layers"][layer].get("false_alarm_upper"))
                                             for layer in ("S2", "D", "B")},
                       "model_error": {layer: value(f["layers"][layer].get("model_error")) for layer in ("S2", "D", "B")},
                       "B - S2": value(f["differences"]["B - S2"]["false_alarm"]),
                       "verdict": one_sided(f["reading"]["B3_allow_vs_B"]["verdict"]),
                       "verdict_of": "ALLOW lowers the false-alarm share against B on E"}
    b4 = {m: {"violations": t["violations"], "most_frequent": t["most_frequent"]["type"],
              "difference": value(t["most_frequent"]["difference"]), "verdict": one_sided(t["most_frequent"]["verdict"]),
              "counts": {k: s["count"] for k, s in t["shares"].items()}} for m, t in e["B4"]["models"].items()}
    questions["B4"] = {"corpus": E, "models": b4, "verdict": summary_of([v["verdict"] for v in b4.values()]),
                       "verdict_of": "a most frequent automatic type per model (summary over the four models on E)"}
    questions["B5"] = {"corpus": E, "D - S2": value(f["differences"]["D - S2"]["false_alarm"]),
                       "false_alarm": {layer: value(f["layers"][layer].get("false_alarm")) for layer in ("S2", "D")},
                       "verdict": defer_rule(f["reading"]["B5_defer_vs_allow"]["verdict"]),
                       "verdict_of": "DEFER carries a higher false-alarm share than ALLOW on E"}
    b6 = {}
    for layer in ("S2", "B"):
        listed = hard["corpora"][E][layer]["list"]
        reviewed = {h["test_id"]: labels[h["test_id"]]["label"] for h in listed if h["test_id"] in labels}
        b6[layer] = {k: e["B6"][layer][k] for k in ("tests", "count", "share", "by_family", "by_position",
                                                    "by_models_violated")}
        b6[layer]["reviewed"] = {"tests": len(reviewed), "labels": dict(sorted(Counter(reviewed.values()).items())),
                                 "model_error_tests": sorted(t for t, l in reviewed.items() if l == "model_error")}
    questions["B6"] = {"corpus": E, **b6, "verdict": CONFIRMED if any(b6[l]["count"] for l in ("S2", "B")) else NOT_CONFIRMED,
                       "verdict_of": "tests violated by at least two models exist on E"}
    return {"schema": "nir2_extension_conclusions", "protocol": "research/nir2_extension_protocol.md §8",
            "mapping": {"one_sided": "above_0 -> подтверждено; below_0 -> опровергнуто; not shown -> не подтверждено; "
                                     "low data -> данных недостаточно; few events -> мало событий",
                        "two_sided (В2′)": "above_0 or below_0 -> подтверждено; not shown -> не подтверждено; low data "
                                           "or few events -> данных недостаточно",
                        "В5": "above_0 -> подтверждено; below_0 -> опровергнуто; otherwise данных недостаточно",
                        "В1": "подтверждено when a pair passes the majority rule (few events = not shown)",
                        "В4": "per model one_sided; подтверждено when at least 3 models confirm",
                        "В6": "подтверждено when there are hard tests on E"},
            "main_experiment": "the verdicts of the main experiment are not revised", "independent_labels": False,
            "questions": questions,
            "descriptive": {"control": {"sources": {c: d["sources"] for c, d in read["control_descriptive"].items()},
                                        "false_alarms": fa["descriptive"][CONTROL]},
                            "rubert_sberquad": {**read["rubert_sberquad_descriptive"],
                                                "false_alarms": fa["descriptive"][DESCRIPTIVE]},
                            "pooled_eval_E": read["pooled_eval_E"]}}
