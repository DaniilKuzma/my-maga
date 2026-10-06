"""Review packet of the pipeline and its labels (PLAN_NIR4.md, Задача 4; research/NIR4.md §4.3).

Items — the distinct minimal states of the stage minimize (kind chains) or the distinct violating tests of the stage
test (kind single_step; a test is a state of depth 1, its test id is its state id). Groups, order and cap follow the
protocol of NIR-3 §9: groups (corpus, length 1 / 2 / >= 3, step class: no_defer, defer, reject); inside a group the
order SHA-256(order_seed + "\\n" + state id); the cap c — the largest integer <= cap_per_group with at most
new_labels_limit items in all; the inclusion probability of a group — selected / all. Labels of earlier reviews are
not carried over: the packet of a run is a fresh sample.

packet.jsonl shows what the rater needs and nothing else: the question, the answers before and after, every step as the
changed sentences before and after (the view of NIR-3) and, for the highlighting of the review page, the texts before
and after with the answers and the moved groups as character spans. The model, strategy, mode, profile, corpus and
generator decisions are hidden in key.json, which is not opened before every label is written (open_key).
labels.template.jsonl — the label format of NIR-3 with the fields reviewer and independent.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json

from nir4 import pipeline, registry
from scripts.audit_sberquad import canonical, digest

LABELS = ("sound", "defective_move", "source_defect", "ambiguous")  # the rubric of NIR-3 (protocol §9)
FALSE_ALARM = ("defective_move", "source_defect")
ASSISTANT = "assistant"
REVIEW_CODE = (*pipeline.CHAIN_CODE, "nir2/suite.py", "nir4/review.py")


class ReviewError(ValueError):
    pass


# ---- items -------------------------------------------------------------------------------------------------

def step_class(statuses):
    return "reject" if "REJECT" in statuses else "defer" if "DEFER" in statuses else "no_defer"


def group_of(item):
    length = f"{min(item['length'], 3)}{'+' if item['length'] >= 3 else ''}"
    return f"{item['corpus']}|{length}|{step_class(item['generator_statuses'])}"


def chain_items(run):
    """{state id: item} of the distinct minimal states (no texts)."""
    s = run.settings
    minimized, searched = run.stage("minimize").dir, run.stage("search").dir
    statuses = {}
    for export in pipeline.records_of(minimized / "minimal_states.jsonl"):
        statuses[export["chain"]["state_id"]] = [m.get("generator_status", m["status"]) for m in export["chain"]["moves"]]
    found = defaultdict(set)
    for record in pipeline.records_of(searched / "searches.jsonl"):
        for violation in record["violations"]:
            found[violation["state_id"]].add(record["strategy"])
    items = {}
    for record in pipeline.records_of(minimized / "minimizations.jsonl"):
        if record["type"] != "min":
            continue
        minimal = record["minimal"]
        item = items.setdefault(minimal["state_id"], {
            "kind": "chain", "corpus": s["corpus"], "state_id": minimal["state_id"],
            "input_index": record["input_index"], "context_cluster": record["context_cluster"],
            "length": minimal["length"], "class": record["class"], "fully_checked": record["fully_checked"],
            "families": minimal["families"], "positions": minimal["positions"],
            "generator_statuses": statuses[minimal["state_id"]], "found": set(), "origin": None})
        item["found"] |= found[record["violation_state_id"]]
        origin = [record["violation_state_id"], minimal["indices"]]
        if item["origin"] is None or origin < item["origin"]:
            item["origin"] = origin
    return items


def test_items(run):
    """{test id: item} of the violating tests of the stage test, the excluded contexts of the model dropped."""
    s = run.settings
    directory = run.stage("test").dir
    excluded = registry.excluded_contexts(s["model"], s["corpus"])
    predictions = directory / "run/predictions.jsonl"
    if not predictions.exists():
        return {}
    tests = {t["test_id"]: t for t in pipeline.records_of(directory / "suite.jsonl")}
    items = {}
    for record in pipeline.records_of(predictions):
        if not record["violation"] or record["context_cluster"] in excluded:
            continue
        test = tests[record["test_id"]]
        items[record["test_id"]] = {
            "kind": "test", "corpus": s["corpus"], "state_id": record["test_id"], "input_index": test["input_index"],
            "context_cluster": record["context_cluster"], "length": 1, "class": "single_step", "fully_checked": None,
            "families": [record["family"]], "positions": [record["position"]], "generator_statuses": [test["status"]],
            "found": set(record["layers"]), "origin": record["test_id"]}
    return items


def selection(items, review):
    """(cap, groups, chosen): the first c of every group in hash order, c the largest integer <= cap_per_group with at
    most new_labels_limit selected items."""
    groups = defaultdict(list)
    for state_id, item in items.items():
        groups[group_of(item)].append(state_id)
    for keys in groups.values():
        keys.sort(key=lambda k: digest(review["order_seed"] + "\n" + k))
    total = lambda c: sum(min(c, len(keys)) for keys in groups.values())  # noqa: E731
    cap = max(c for c in range(review["cap_per_group"] + 1) if total(c) <= review["new_labels_limit"])
    return cap, dict(groups), {g: keys[:cap] for g, keys in groups.items()}


# ---- views -------------------------------------------------------------------------------------------------

def spans(indices):
    """[[start, end)] of the runs of sorted character indices."""
    result = []
    for i in sorted(set(indices)):
        if result and result[-1][1] == i:
            result[-1][1] = i + 1
        else:
            result.append([i, i + 1])
    return result


def answer_spans(text_and_starts):
    return [[start, start + len(text)] for text, start in text_and_starts if start >= 0]


def view(question, before, after, steps, gold_before, starts_before, mapped_after, moved_before, moved_after, parse):
    from scripts import nir3_eval
    return {"question": question, "gold_before": list(gold_before), "gold_after": [a["text"] for a in mapped_after],
            "answer_sentence_before": nir3_eval.answer_sentence(parse, before, starts_before[0]) if starts_before
            and starts_before[0] >= 0 else None,
            "answer_sentence_after": nir3_eval.answer_sentence(parse, after, mapped_after[0]["start"]),
            "steps": steps, "context_before": before, "context_after": after,
            "answers_before": answer_spans(zip(gold_before, starts_before)),
            "answers_after": [[a["start"], a["end"]] for a in mapped_after],
            "moved_before": moved_before, "moved_after": moved_after}


def chain_view(s, item, rows, parse, second):
    """The view of a minimal chain, rebuilt as scripts/nir3_eval.py::packet_item rebuilds it: the states of the
    prefixes of the minimal subchain of the violating chain."""
    from nir3 import search
    from nir4 import minimize  # the builder of the minimization of the pipeline (research/method.md §19)
    from scripts import nir3_eval
    row = rows[item["input_index"]]
    space = pipeline.build_space(s, item["input_index"], row, parse, second)
    violation_state, indices = item["origin"]
    chain_ = minimize.Chain(space, space.representative[violation_state])
    builder = minimize.Minimizer(space, None, set())
    states = [space.root] + [builder.build(chain_, list(indices[:j])) for j in range(1, len(indices) + 1)]
    if states[-1] is None or states[-1].state_id != item["state_id"]:
        raise ReviewError(f"минимальная цепочка {item['state_id'][:12]}… не восстановилась")
    steps = []
    for before, after in zip(states, states[1:]):
        b, a = nir3_eval.changed_sentences(parse, before.context, after.context)
        steps.append({"before": b, "after": a})
    source, final = states[0], states[-1]
    moved_after = [list(span) for span in search.group_images(final)]
    inverse = {target: original for original, target in final.mapping.items()}
    moved_before = spans(inverse[p] for a, b in moved_after for p in range(a, b) if p in inverse)
    return view(source.source["question"], source.context, final.context, steps, source.source["answers"]["text"],
                source.source["answers"]["answer_start"], final.mapped_answers(), moved_before, moved_after, parse)


def test_view(test, parse):
    """The view of a test of NIR-2: one step; the moved group by the certificate of the primary derivation."""
    from nir3 import chain
    from scripts import nir3_eval
    source, after = test["source"], test["new_context"]
    b, a = nir3_eval.changed_sentences(parse, source["context"], after)
    group = test["primary"]["group"]
    mapping = chain.positions_of(test["certificate"]["character_map"])
    moved_after = spans(mapping[i] for i in range(group["start"], group["end"]) if i in mapping)
    return view(test["question"], source["context"], after, [{"before": b, "after": a}], source["answers"]["text"],
                source["answers"]["answer_start"], test["mapped_answers"], [[group["start"], group["end"]]],
                moved_after, parse)


# ---- packet ------------------------------------------------------------------------------------------------

def packet_stage(run):
    s = run.settings
    stage = run.stage("packet")
    source = run.stage("test") if s["kind"] == "single_step" else run.stage("minimize")
    if not source.complete:
        raise pipeline.PipelineError(f"этап packet требует завершённого этапа {source.name}")
    inputs = dict(source.manifest["outputs"])
    if s["kind"] == "chains":
        inputs.update(run.stage("search").manifest["outputs"])
    if stage.begin(inputs, pipeline.stage_code(REVIEW_CODE, s)):
        return stage.manifest
    items = chain_items(run) if s["kind"] == "chains" else test_items(run)
    cap, groups, chosen = selection(items, s["review"])
    selected = sorted((k for keys in chosen.values() for k in keys),
                      key=lambda k: digest(s["review"]["order_seed"] + "-packet\n" + s["corpus"] + "\n" + k))
    numbers = {k: f"N{n + 1:04d}" for n, k in enumerate(selected)}
    parse, second = pipeline.engines(s) if selected else (None, None)
    lines = []
    if s["kind"] == "chains":
        rows = dict(enumerate(registry.rows_of(s["corpus"])))
        for count, k in enumerate(selected, 1):
            lines.append(canonical({"item": numbers[k], **chain_view(s, items[k], rows, parse, second)}))
            stage.progress(count, len(selected))
    else:
        tests = {t["test_id"]: t for t in pipeline.records_of(run.stage("test").dir / "suite.jsonl")}
        for count, k in enumerate(selected, 1):
            lines.append(canonical({"item": numbers[k], **test_view(tests[k], parse)}))
            stage.progress(count, len(selected))
    text = "".join(line + "\n" for line in lines)
    pipeline.write_atomic(stage.dir / "packet.jsonl", text)
    packet_sha256 = digest(text)
    hidden = {"model": s["model"], "corpus": s["corpus"], "kind": s["kind"],
              "mode": s["chain_mode"] if s["kind"] == "chains" else None,
              "profile": s["profile"] if s["kind"] == "chains" else None}
    key = {"schema": "nir4_review_key", "rules": "research/nir3_protocol.md §9 (без переноса прежних меток)",
           "review": s["review"], "cap": cap, "new_labels": len(selected), "packet_sha256": packet_sha256, **hidden,
           "groups": {g: {"items": len(keys), "selected": len(chosen[g]),
                          "inclusion_probability": round(len(chosen[g]) / len(keys), 6)}
                      for g, keys in sorted(groups.items())},
           "items": [{**{k: v for k, v in items[key_].items() if k != "found"}, "group": group_of(items[key_]),
                      "found": sorted(items[key_]["found"]), "selected": numbers.get(key_) is not None,
                      "review_item": numbers.get(key_)} for key_ in sorted(items)]}
    pipeline.write_atomic(stage.dir / "key.json", pipeline.dump(key))
    template = "".join(canonical({"item": numbers[k], "label": None, "move": None, "note": "", "reviewer": None,
                                  "independent": None, "packet_sha256": packet_sha256}) + "\n" for k in selected)
    pipeline.write_atomic(stage.dir / "labels.template.jsonl", template)
    counts = {"items": len(items), "selected": len(selected), "cap": cap,
              "groups": {g: v["items"] for g, v in key["groups"].items()}}
    return stage.finish([stage.dir / f for f in ("packet.jsonl", "key.json", "labels.template.jsonl")], counts)


# ---- labels ------------------------------------------------------------------------------------------------

def read_labels(directory):
    """{item: label record} of labels.jsonl checked against the packet: every item at most once, a known label, the
    number of a step for a defective move, a reviewer, independent false for the assistant, the packet hash. Missing
    items are allowed here (a labelling in progress); `complete` tells whether every item has a label."""
    packet = [json.loads(l) for l in (directory / "packet.jsonl").read_text(encoding="utf8").splitlines() if l.strip()]
    packet_sha256 = digest((directory / "packet.jsonl").read_text(encoding="utf8"))
    steps = {p["item"]: len(p["steps"]) for p in packet}
    labels = {}
    path = directory / "labels.jsonl"
    lines = path.read_text(encoding="utf8").splitlines() if path.exists() else []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        label = json.loads(line)
        item = label.get("item")
        where = f"labels.jsonl, строка {number}"
        if item not in steps:
            raise ReviewError(f"{where}: неизвестный элемент {item!r}")
        if item in labels:
            raise ReviewError(f"{where}: повторная метка элемента {item}")
        if label.get("label") not in LABELS:
            raise ReviewError(f"{where}: метка {label.get('label')!r} — допустимо: {', '.join(LABELS)}")
        if label["label"] == "defective_move" and not (isinstance(label.get("move"), int) and
                                                       not isinstance(label.get("move"), bool) and
                                                       1 <= label["move"] <= steps[item]):
            raise ReviewError(f"{where}: для дефектного хода нужен номер шага от 1 до {steps[item]}")
        if not (isinstance(label.get("reviewer"), str) and label["reviewer"].strip()):
            raise ReviewError(f"{where}: не указан оценщик (reviewer)")
        if not isinstance(label.get("independent"), bool):
            raise ReviewError(f"{where}: independent — true или false")
        if label["reviewer"] == ASSISTANT and label["independent"]:
            raise ReviewError(f"{where}: метки ассистента — independent: false")
        if label.get("packet_sha256") != packet_sha256:
            raise ReviewError(f"{where}: метка относится к другому пакету")
        labels[item] = label
    return labels, set(steps) - set(labels)


def open_key(directory):
    """Mark the key opened once every item has a label (key_opened.json with the hash of the labels)."""
    labels, missing = read_labels(directory)
    if missing:
        raise ReviewError(f"ключ открывается после всех меток: нет меток у {len(missing)} элементов")
    marker = {"opened_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "labels_sha256": digest((directory / "labels.jsonl").read_bytes()), "labels": len(labels),
              "reviewers": dict(sorted(Counter(l["reviewer"] for l in labels.values()).items()))}
    pipeline.write_atomic(directory / "key_opened.json", pipeline.dump(marker))
    return marker
