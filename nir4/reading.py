"""Stage read of the pipeline (PLAN_NIR4.md, Задача 4; research/NIR4.md §4.3): descriptive numbers of one model.

Definitions — research/NIR2.md §6 and research/method.md §16, the measures of the reading of NIR-3 (protocol §6, §8)
without its verdicts: the verdicts of Ц1–Ц6 and В1–В6 belong to the protocols of NIR-2 and NIR-3, the pipeline gives
none. Intervals — bootstrap over the source contexts (the function of NIR-1 through nir2/metrics.py), percentiles
2.5–97.5; fewer than 20 observations in a denominator — "low_data".

- single_step — the shares of the stage test (metrics.json): per layer tests, tests with a correct source, violations,
  the violation and consistency rates; the source questions.
- chains — per strategy: questions, questions in the search, skips, chain questions (a state of depth >= 2 in S(D));
  per budget b (the run with the largest budget read as its prefix, scripts/nir3_eval.py::stop_at): the success share
  (a violation among the first b queries), violating states per 100 queries, how searches end (violation, budget
  spent without one, whole space, strategy stopped) and the share "budget spent without a violation"; queries to the
  first violation; Q_min.
- minimal_chains — distinct minimal states: lengths, classes, fully checked interacting chains, inapplicable
  deletions, recertification.
- review — once every item of the packet has a label and the key is opened: the shares of false alarms among the
  distinct minimal states (lower bound: defective move or source defect; upper: also ambiguous), weighted by
  1 / inclusion probability of the group, overall and by length. In every state of the labelling (Задача 18): the
  openings of the texts of the items on the page «Результаты» before their labels were written
  (review.reveal_check) and the agreement of the reviewers when there are several files of labels.
- validity — only with the setting `validity` (PLAN_VALIDITY.md, Задача 8; research/validity.md §19): the error rate on
  the valid tests and the shares of valid tests by layer (nir4/valid_rate.py). The false alarms of `review` are then
  counted over the sample of violations alone.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json

from nir2 import metrics
from nir4 import pipeline, reveals, review, valid_rate

READ_CODE = (*review.REVIEW_CODE, "nir2/metrics.py", "scripts/main_experiment.py", "nir4/reading.py")
ENDS = ("violation", "budget", "space", "strategy")


def ratio(corpus, records, num, den, scale=1.0):
    """{value, ci95[, low_data]} of sum(num) / sum(den) over records with a context_cluster, bootstrap over contexts."""
    import numpy as np
    if not records:
        return None
    n, d = corpus.vector(records, num), corpus.vector(records, den)
    if not d.sum():
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = scale * (corpus.weights @ n) / (corpus.weights @ d)
    entry = {"value": round(float(scale * n.sum() / d.sum()), metrics.DIGITS), "ci95": metrics.interval(draws)}
    if len(records) < metrics.LOW_DATA:
        entry["low_data"] = True
    return entry


def single_step(run):
    document = json.loads((run.stage("test").dir / "metrics.json").read_text(encoding="utf8"))
    keep = ("tests", "contexts", "source_correct", "violations", "violation_rate", "consistency_rate",
            "divergence_of_violations")
    return {"layers": {layer: {k: group.get(k) for k in keep} for layer, group in document["layers"].items()},
            "layer_differences": document["layer_differences"], "sources": document["sources"],
            "records_dropped_by_exclusion": document["records_dropped_by_exclusion"]}


def chains(run, corpus_of):
    from scripts import nir3_eval
    s = run.settings
    searched = run.stage("search").dir
    records = pipeline.records_of(searched / "searches.jsonl")
    layers = {r["input_index"]: r["layers"] for r in pipeline.records_of(searched / "spaces.jsonl")}
    contexts = {r["context_cluster"] for r in records if r["searched"]}
    corpus = corpus_of(contexts)
    q_min = defaultdict(Counter)
    minimized = pipeline.records_of(run.stage("minimize").dir / "minimizations.jsonl")
    for line in minimized:
        if line["type"] == "qmin":
            q_min[line["strategy"]].update({b: n for b, n in line["q_min"].items()})
    result = {}
    for strategy in s["strategies"]:
        own = [r for r in records if r["strategy"] == strategy]
        found = [r for r in own if r["searched"]]
        chain_questions = {r["input_index"] for r in found if sum(layers[r["input_index"]][1:]) > 0}
        part = {"questions": len(own), "searched": len(found),
                "skipped": dict(sorted(Counter(r["skip_reason"] for r in own if not r["searched"]).items())),
                "chain_questions": len(chain_questions),
                "depth_capped": sum(r["space"].get("depth_capped") is not None for r in found), "by_budget": {}}
        for b in s["budgets"]:
            rows = []
            for r in found:
                end = nir3_eval.stop_at(r, b)
                rows.append({"context_cluster": r["context_cluster"], "question": 1.0,
                             "success": float(end == "violation"), "spent": float(end == "budget"),
                             "violating": float(sum(v["query_index"] <= b for v in r["violations"])),
                             "queries": float(min(r["queries"], b)), "chain": r["input_index"] in chain_questions,
                             "end": end})
            chain_rows = [x for x in rows if x["chain"]]
            part["by_budget"][str(b)] = {
                "success_share": ratio(corpus, rows, "success", "question"),
                "success_share_chain_questions": ratio(corpus, chain_rows, "success", "question"),
                "violating_states_per_100_queries": ratio(corpus, rows, "violating", "queries", 100.0),
                "budget_spent_without_violation": ratio(corpus, rows, "spent", "question"),
                "ends": {end: sum(x["end"] == end for x in rows) for end in ENDS},
                "questions_with_violation": int(sum(x["success"] for x in rows)),
                "violating_states": int(sum(x["violating"] for x in rows)),
                "queries": int(sum(x["queries"] for x in rows)),
                "q_min": q_min[strategy].get(str(b), 0)}
        firsts = [r["queries_to_first_violation"] for r in found if r["queries_to_first_violation"] is not None]
        part["queries_to_first_violation"] = {"questions": len(firsts),
                                              "mean": round(sum(firsts) / len(firsts), 4) if firsts else None}
        result[strategy] = part
    return result


def minimal_chains(run):
    lines = [r for r in pipeline.records_of(run.stage("minimize").dir / "minimizations.jsonl") if r["type"] == "min"]
    distinct = {}
    for line in lines:
        distinct.setdefault(line["minimal"]["state_id"], line)
    interacting = [x for x in distinct.values() if x["class"] == "interaction"]
    return {"minimizations": len(lines), "distinct": len(distinct),
            "by_length": dict(sorted(Counter(str(x["minimal"]["length"]) for x in distinct.values()).items())),
            "classes": dict(sorted(Counter(x["class"] for x in distinct.values()).items())),
            "interaction_fully_checked": sum(x["fully_checked"] is True for x in interacting),
            "interaction_not_fully_checked": sum(x["fully_checked"] is False for x in interacting),
            "deletions_inapplicable": sum(x["deletions_inapplicable"] for x in distinct.values()),
            "recertified": sum(x["recertified"] for x in distinct.values())}


def review_numbers(run, corpus_of):
    """The false alarms of the labelled packet, or the state of the labelling."""
    directory = run.stage("packet").dir
    check = review.reveal_check(run)
    extra = {"reveals": {k: v for k, v in check.items() if k != "revealed"}, "agreement": review.agreement(directory)}
    labels, missing = review.read_labels(directory)
    if missing:
        return {"status": "labels_incomplete", "labelled": len(labels), "missing": len(missing), **extra}
    if not (directory / "key_opened.json").exists():
        return {"status": "key_not_opened", "labelled": len(labels), **extra}
    key = json.loads((directory / "key.json").read_text(encoding="utf8"))
    probability = {g: v["inclusion_probability"] for g, v in key["groups"].items()}
    observations = []
    for item in key["items"]:
        if not item["selected"] or item.get("sample") == "others":
            continue
        label = labels[item["review_item"]]["label"]
        weight = 1.0 / probability[item["group"]]
        observations.append({"context_cluster": item["context_cluster"], "length": item["length"], "weight": weight,
                             "lower": weight * (label in review.FALSE_ALARM),
                             "upper": weight * (label in review.FALSE_ALARM + ("ambiguous",)), "label": label})
    corpus = corpus_of({o["context_cluster"] for o in observations})

    def shares(part):
        return {"observations": len(part), "lower": ratio(corpus, part, "lower", "weight"),
                "upper": ratio(corpus, part, "upper", "weight"),
                "labels": dict(sorted(Counter(o["label"] for o in part).items()))}

    reviewers = Counter(l["reviewer"] for l in labels.values())
    return {"status": "complete", "labelled": len(labels), "reviewers": dict(sorted(reviewers.items())),
            "independent": sorted({l["independent"] for l in labels.values()}), "all": shares(observations), **extra,
            "by_length": {"1": shares([o for o in observations if o["length"] == 1]),
                          "2+": shares([o for o in observations if o["length"] >= 2])}}


def read_stage(run):
    s = run.settings
    stage = run.stage("read")
    sources = ["test", "packet"] + (["search", "minimize"] if s["kind"] == "chains" else [])
    for name in sources:
        if not run.stage(name).complete:
            raise pipeline.PipelineError(f"этап read требует завершённого этапа {name}")
    inputs = {}
    for name in sources:
        inputs.update(run.stage(name).manifest["outputs"])
    packet = run.stage("packet").dir
    changed = review.labels_problems(packet)  # labels edited after the key is opened (second review, Задача 16)
    if changed:
        raise pipeline.PipelineError(f"этап read: {changed[0]}; верните метки, при которых открыт ключ")
    names = ("key_opened.json", review.LOG, *review.label_files(packet))  # the labels of every reviewer and their log
    for path in [packet / name for name in names] + [run.dir / reveals.JOURNAL]:  # and the journal of openings
        if path.exists():
            inputs[run.relative(path)] = pipeline.digest(path.read_bytes())
    two = "validity" in s
    if stage.begin(inputs, pipeline.stage_code(READ_CODE + (valid_rate.CODE if two else ()), s), derived=True):
        return stage.manifest
    boot = s["bootstrap"]
    corpus_of = lambda contexts: metrics.Corpus(contexts, boot["seed"], boot["resamples"]) if contexts else None  # noqa: E731
    document = {"schema": "nir4_reading", "model": s["model"], "corpus": s["corpus"], "kind": s["kind"],
                "combo": pipeline.combo(s) if s["kind"] == "chains" else None,
                "definitions": "research/NIR2.md §6; research/method.md §16; research/nir3_protocol.md §6",
                "verdicts": None, "bootstrap": {"unit": "source context", **boot, "interval": "percentile 95%",
                                                 "low_data_below": metrics.LOW_DATA},
                "single_step": single_step(run),
                "chains": chains(run, corpus_of) if s["kind"] == "chains" else None,
                "minimal_chains": minimal_chains(run) if s["kind"] == "chains" else None,
                "review": review_numbers(run, corpus_of), **({"validity": valid_rate.of_run(run)} if two else {})}
    pipeline.write_atomic(stage.dir / "reading.json", pipeline.dump(document))
    counts = {"review": document["review"]["status"]}
    return stage.finish([stage.dir / "reading.json"], counts)
