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

Labels (Задача 18). labels.jsonl — the labels the reading uses — belongs to the reviewer who wrote its first label; any
other reviewer writes labels.<name>.jsonl in the same format, for the agreement of the reviewers (share and Cohen's
kappa over the four labels of the rubric, counted mechanically). write_label is how the page «Разбор» writes a label:
checked like read_labels, the file rewritten in the order of the packet, every write appended to labels.log.jsonl
(file, item, label, move, reviewer, time). Labels do not change once the key is opened. reveal_check compares the
journal of the openings of texts on the page «Результаты» (nir4/reveals.py) with the time of the last write of each
label of labels.jsonl: the items whose texts were opened before their label was written.

The packet of two samples (settings `validity`; PLAN_VALIDITY.md, Задача 8; research/validity.md §19): violating tests and
tests without a violation of every layer, for the error rate on the valid tests (nir4/valid_rate.py). Its groups are
«violations/ALLOW» …, the cells the settings give the sizes of; every line of its packet.jsonl has "rubric": "word_order",
which tells the readers of the labels that a label «sound» must say the order of the words: word_order "usual" or "marked"
(null for the other labels). Packets without the setting and their labels are as before.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path
import re

from nir4 import pipeline, registry, reveals, settings
from scripts.audit_sberquad import canonical, digest

LABELS = ("sound", "defective_move", "source_defect", "ambiguous")  # the rubric of NIR-3 (protocol §9)
FALSE_ALARM = ("defective_move", "source_defect")
ASSISTANT = "assistant"
REVIEW_CODE = (*pipeline.CHAIN_CODE, "nir2/suite.py", "nir4/review.py", "nir4/reveals.py")
MAIN = "labels.jsonl"  # the labels of the reading
LOG = "labels.log.jsonl"  # every write of a label by write_label
OTHER = re.compile(r"labels\.([A-Za-z0-9_-]{1,40})\.jsonl")  # the labels of another reviewer
NOT_LABELS = ("labels.template.jsonl", LOG)
NOTE_LIMIT = 2000
WORD_ORDER = "word_order"  # the rubric of the packet of two samples, and the field of its labels (research/validity.md §19.2)
ORDERS = ("usual", "marked")
EXAMPLE = "labels-example"  # the reviewer of the labels of the demonstration: not a labelling (research/validity.md §19.5)
SAMPLES = settings.VALIDITY_SAMPLES
LAYERS = settings.VALIDITY_LAYERS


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


def test_items(run, every=False):
    """{test id: item} of the violating tests of the stage test, the excluded contexts of the model dropped; with `every`,
    of all tests with a correct source, each with its sample and its layer (the packet of two samples)."""
    s = run.settings
    directory = run.stage("test").dir
    excluded = registry.excluded_contexts(s["model"], s["corpus"])
    predictions = directory / "run/predictions.jsonl"
    if not predictions.exists():
        return {}
    tests = {t["test_id"]: t for t in pipeline.records_of(directory / "suite.jsonl")}
    items = {}
    for record in pipeline.records_of(predictions):
        if not record["source_correct" if every else "violation"] or record["context_cluster"] in excluded:
            continue
        test = tests[record["test_id"]]
        items[record["test_id"]] = {
            "kind": "test", "corpus": s["corpus"], "state_id": record["test_id"], "input_index": test["input_index"],
            "context_cluster": record["context_cluster"], "length": 1, "class": "single_step", "fully_checked": None,
            "families": [record["family"]], "positions": [record["position"]], "generator_statuses": [test["status"]],
            "found": set(record["layers"]), "origin": record["test_id"]}
        if every:
            items[record["test_id"]].update(sample=SAMPLES[not record["violation"]], layer=record["status"])
    return items


def two_samples(items, s):
    """(None, groups, chosen) of the packet of two samples: in every sample and layer the first n tests in the hash order of
    selection(), n by the field `validity` of the settings (research/validity.md §19.1)."""
    groups = defaultdict(list)
    for test_id, item in items.items():
        groups[cell_of(item)].append(test_id)
    for keys in groups.values():
        keys.sort(key=lambda k: digest(s["review"]["order_seed"] + "\n" + k))
    size = {f"{sample}/{layer}": n for sample in SAMPLES for layer, n in zip(LAYERS, s["validity"][sample])}
    return None, dict(groups), {g: keys[:size[g]] for g, keys in groups.items()}


def cell_of(item):
    return f"{item['sample']}/{item['layer']}"


def selection(items, review):
    """(cap, groups, chosen): the first c of every group in hash order, c the largest integer <= cap_per_group with at
    most new_labels_limit selected items."""
    groups = defaultdict(list)
    for state_id, item in items.items():
        groups[group_of(item)].append(state_id)
    for keys in groups.values():
        keys.sort(key=lambda k: digest(review["order_seed"] + "\n" + k))
    total = lambda c: sum(min(c, len(keys)) for keys in groups.values())  # noqa: E731
    # past the largest group every c selects the same items, so the search stops there and a cap that keeps every item
    # is cap_per_group itself, as before (second review, finding 10: cap_per_group = 10^18 hung the stage packet)
    top = min(review["cap_per_group"], max((len(keys) for keys in groups.values()), default=0))
    cap = max(c for c in range(top + 1) if total(c) <= review["new_labels_limit"])
    if cap == top:
        cap = review["cap_per_group"]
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
    two = "validity" in s
    items = chain_items(run) if s["kind"] == "chains" else test_items(run, every=two)
    cap, groups, chosen = two_samples(items, s) if two else selection(items, s["review"])
    group = cell_of if two else group_of
    rubric = {"rubric": WORD_ORDER} if two else {}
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
            lines.append(canonical({"item": numbers[k], **test_view(tests[k], parse), **rubric}))
            stage.progress(count, len(selected))
    text = "".join(line + "\n" for line in lines)
    pipeline.write_atomic(stage.dir / "packet.jsonl", text)
    packet_sha256 = digest(text)
    hidden = {"model": s["model"], "corpus": s["corpus"], "kind": s["kind"],
              "mode": s["chain_mode"] if s["kind"] == "chains" else None,
              "profile": s["profile"] if s["kind"] == "chains" else None}
    key = {"schema": "nir4_review_key", "rules": "research/nir3_protocol.md §9 (без переноса прежних меток)",
           "review": s["review"], "cap": cap, "new_labels": len(selected), "packet_sha256": packet_sha256, **hidden,
           **({"validity": s["validity"]} if two else {}),
           "groups": {g: {"items": len(keys), "selected": len(chosen[g]),
                          "inclusion_probability": round(len(chosen[g]) / len(keys), 6)}
                      for g, keys in sorted(groups.items())},
           "items": [{**{k: v for k, v in items[key_].items() if k != "found"}, "group": group(items[key_]),
                      "found": sorted(items[key_]["found"]), "selected": numbers.get(key_) is not None,
                      "review_item": numbers.get(key_)} for key_ in sorted(items)]}
    pipeline.write_atomic(stage.dir / "key.json", pipeline.dump(key))
    template = "".join(canonical({"item": numbers[k], "label": None, "move": None, "note": "", "reviewer": None,
                                  "independent": None, "packet_sha256": packet_sha256,
                                  **({WORD_ORDER: None} if two else {})}) + "\n" for k in selected)
    pipeline.write_atomic(stage.dir / "labels.template.jsonl", template)
    counts = {"items": len(items), "selected": len(selected), "cap": cap,
              "groups": {g: v["items"] for g, v in key["groups"].items()}}
    return stage.finish([stage.dir / f for f in ("packet.jsonl", "key.json", "labels.template.jsonl")], counts)


# ---- labels ------------------------------------------------------------------------------------------------

def packet_facts(directory):
    """(packet SHA-256, {item: number of steps}, the items in the order of the packet)."""
    text = (directory / "packet.jsonl").read_text(encoding="utf8")
    packet = [json.loads(l) for l in pipeline.text_lines(text) if l.strip()]  # THIRD_REVIEW.md, finding 4
    return digest(text), {p["item"]: len(p["steps"]) for p in packet}, [p["item"] for p in packet]


def asks_word_order(directory):
    """Whether the packet is one of two samples, whose labels «sound» say the order of the words (every line of it does)."""
    with open(directory / "packet.jsonl", encoding="utf8") as stream:
        first = stream.readline()
    return bool(first.strip()) and json.loads(first).get("rubric") == WORD_ORDER


def read_labels(directory, name=MAIN):
    """{item: label record} of a file of labels (labels.jsonl by default) checked against the packet: every item at
    most once, a known label, the number of a step for a defective move, a reviewer, independent false for the
    assistant, the packet hash. Missing items are allowed here (a labelling in progress); the second value is the set
    of the items without a label."""
    packet_sha256, steps, _ = packet_facts(directory)
    ordered = asks_word_order(directory)
    labels = {}
    path = directory / name
    lines = pipeline.text_lines(path.read_text(encoding="utf8")) if path.exists() else []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        label = json.loads(line)
        item = label.get("item")
        where = f"{name}, строка {number}"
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
        if ordered:
            check_word_order(label["label"], label.get(WORD_ORDER), f"{where}: ")
            if label["reviewer"] == EXAMPLE and label["independent"]:
                raise ReviewError(f"{where}: метки-пример — independent: false")
        labels[item] = label
    return labels, set(steps) - set(labels)


def check_word_order(label, order, where=""):
    """The order of the words of a label of the packet of two samples: chosen for «sound», absent for the others."""
    if label == "sound" and order not in ORDERS:
        raise ReviewError(f"{where}у метки sound этого пакета нужен порядок слов ({WORD_ORDER}): {' или '.join(ORDERS)}")
    if label != "sound" and order is not None:
        raise ReviewError(f"{where}порядок слов ({WORD_ORDER}) указывается только у метки sound")


def open_key(directory):
    """Mark the key opened once every item has a label: key_opened.json with the hash of labels.jsonl and of every file
    of labels of the packet (labels.<name>.jsonl of the other reviewers go to their agreement, nir4/reading.py;
    THIRD_REVIEW.md, finding 8)."""
    labels, missing = read_labels(directory)
    if missing:
        raise ReviewError(f"ключ открывается после всех меток: нет меток у {len(missing)} элементов")
    marker = {"opened_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "labels_sha256": digest((directory / "labels.jsonl").read_bytes()), "labels": len(labels),
              "reviewers": dict(sorted(Counter(l["reviewer"] for l in labels.values()).items())),
              "label_files_sha256": {name: digest((directory / name).read_bytes()) for name in label_files(directory)}}
    pipeline.write_atomic(directory / "key_opened.json", pipeline.dump(marker))
    return marker


def labels_problems(directory):
    """The labels against the key opened (second review, finding 10; PLAN_SECOND_REVIEW.md, Задача 16): once
    key_opened.json is written, labels.jsonl must keep the hash it had then — an edit by hand after the key would change
    the reading. [] before the key is opened."""
    marker_path = Path(directory) / "key_opened.json"
    if not marker_path.exists():
        return []
    marker = pipeline.read_json(marker_path)
    path = Path(directory) / MAIN
    if not path.exists():
        return [f"packet: ключ открыт, а файла меток {MAIN} нет"]
    if digest(path.read_bytes()) != marker["labels_sha256"]:
        return [f"packet: метки {MAIN} изменены после открытия ключа (хеш не совпадает с key_opened.json)"]
    pinned = marker.get("label_files_sha256")
    if pinned is None:  # a key opened before Задача 4 of PLAN_NIR4_FINISH.md pins labels.jsonl only
        return []
    problems = []
    for name in sorted(set(pinned) | set(label_files(Path(directory)))):
        file = Path(directory) / name
        if name not in pinned:
            problems.append(f"packet: файл меток {name} появился после открытия ключа")
        elif not file.exists():
            problems.append(f"packet: файла меток {name} нет, а ключ его закрепил")
        elif digest(file.read_bytes()) != pinned[name]:
            problems.append(f"packet: метки {name} изменены после открытия ключа (хеш не совпадает с key_opened.json)")
    return problems


# ---- labels written by the page «Разбор» (Задача 18) --------------------------------------------------------

def valid_reviewer(name):
    return isinstance(name, str) and 0 < len(name) <= 64 and name == name.strip() and name.isprintable()


def label_files(directory):
    """The files of labels of the packet: labels.jsonl first, then labels.<name>.jsonl of the other reviewers."""
    names = sorted(p.name for p in directory.glob("labels.*.jsonl")
                   if OTHER.fullmatch(p.name) and p.name not in NOT_LABELS)
    return ([MAIN] if (directory / MAIN).exists() else []) + names


def slug(reviewer):
    """The part of the file name of a reviewer: the name itself if it is short Latin, else a hash (never the names
    of the template and of the log)."""
    plain = re.fullmatch(r"[A-Za-z0-9_-]{1,40}", reviewer) and reviewer not in ("template", "log")
    return reviewer if plain else "r" + digest(reviewer)[:12]


def file_for(directory, reviewer):
    """labels.jsonl if it is empty or holds only this reviewer's labels; labels.<name>.jsonl otherwise."""
    owners = {l["reviewer"] for l in read_labels(directory)[0].values()}
    return MAIN if not owners or owners == {reviewer} else f"labels.{slug(reviewer)}.jsonl"


def write_label(directory, item, label, move, note, reviewer, word_order=None):
    """Write (or replace) the label of an item for a reviewer: {"file", "label"}; ReviewError with the reason. word_order —
    of the packet of two samples only (asks_word_order)."""
    if (directory / "key_opened.json").exists():
        raise ReviewError("ключ пакета открыт: метки больше не меняются")
    if not valid_reviewer(reviewer):
        raise ReviewError("укажите имя оценщика (до 64 знаков); ассистент — assistant")
    packet_sha256, steps, order = packet_facts(directory)
    if item not in steps:
        raise ReviewError(f"неизвестный элемент {item!r}")
    if label not in LABELS:
        raise ReviewError("выберите метку рубрики: " + ", ".join(LABELS))
    if label == "defective_move":
        if not (isinstance(move, int) and not isinstance(move, bool) and 1 <= move <= steps[item]):
            raise ReviewError(f"для дефектного хода нужен номер шага от 1 до {steps[item]}")
    else:
        move = None
    extra = {}
    if asks_word_order(directory):
        check_word_order(label, word_order)
        extra = {WORD_ORDER: word_order}
    elif word_order is not None:
        raise ReviewError("порядок слов в этом пакете не размечается")
    note = (note or "").replace("\r\n", "\n").strip()
    if len(note) > NOTE_LIMIT:
        raise ReviewError(f"заметка длиннее {NOTE_LIMIT} знаков")
    name = file_for(directory, reviewer)
    labels, _ = read_labels(directory, name)
    record = {"item": item, "label": label, "move": move, "note": note, "reviewer": reviewer,
              "independent": reviewer != ASSISTANT and not (extra and reviewer == EXAMPLE),
              "packet_sha256": packet_sha256, **extra}
    labels[item] = record
    pipeline.write_atomic(directory / name, "".join(canonical(labels[i]) + "\n" for i in order if i in labels))
    entry = {"file": name, "item": item, "label": label, "move": move, **extra, "reviewer": reviewer, "utc": reveals.now()}
    with open(directory / LOG, "ab") as stream:
        stream.write((canonical(entry) + "\n").encode("utf-8"))
    return {"file": name, "label": record}


def write_log(directory):
    path = directory / LOG
    if not path.exists():
        return []
    return [json.loads(l) for l in pipeline.text_lines(path.read_text(encoding="utf8")) if l.strip()]


def kappa(first, second):
    """Cohen's kappa of two lists of labels over the rubric; None when the agreement by chance is 1."""
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second)) / n
    a, b = Counter(first), Counter(second)
    chance = sum(a[k] * b[k] for k in LABELS) / (n * n)
    return None if chance >= 1 else round((observed - chance) / (1 - chance), 4)


def agreement(directory):
    """The agreement of every pair of files of labels on their common items."""
    files = {name: read_labels(directory, name)[0] for name in label_files(directory)}
    pairs = []
    for first, second in combinations(files, 2):
        common = sorted(set(files[first]) & set(files[second]))
        if not common:
            continue
        x, y = [files[first][i] for i in common], [files[second][i] for i in common]
        pairs.append({"files": [first, second],
                      "reviewers": [", ".join(sorted({l["reviewer"] for l in files[n].values()}))
                                    for n in (first, second)],
                      "common": len(common),
                      "agreement": round(sum(a["label"] == b["label"] for a, b in zip(x, y)) / len(common), 4),
                      "agreement_with_move": round(sum(a["label"] == b["label"] and a["move"] == b["move"]
                                                       for a, b in zip(x, y)) / len(common), 4),
                      "kappa": kappa([a["label"] for a in x], [b["label"] for b in y])})
    return {"files": {name: len(labels) for name, labels in files.items()}, "pairs": pairs}


def reveal_check(run):
    """Which items of the packet had their texts opened on the page «Результаты» (the journal of the run) before the
    last write of their label in labels.jsonl. An item without a label yet, or whose label was not written by the page
    (no time in the log), counts as opened before its label. `revealed` — the first opening of every opened item."""
    directory = run.stage("packet").dir
    key = json.loads((directory / "key.json").read_text(encoding="utf8"))
    item_of = {i["state_id"]: i["review_item"] for i in key["items"] if i["selected"]}
    entries = reveals.journal(run.dir)
    labels, _ = read_labels(directory)
    written = {}
    for entry in write_log(directory):
        if entry["file"] == MAIN:
            written[entry["item"]] = entry["utc"]  # the last write counts: it is the label in the file
    revealed = {}
    for entry in entries:
        if entry["state_id"] in item_of:
            revealed.setdefault(item_of[entry["state_id"]], entry["utc"])
    before, unknown = [], 0
    for item, first in sorted(revealed.items()):
        if item not in labels:
            before.append(item)
        elif item not in written:
            unknown += 1
            before.append(item)
        elif reveals.moment(first) < reveals.moment(written[item]):
            before.append(item)
    return {"journal": reveals.JOURNAL, "journal_kept": bool(registry.corpus_entry(run.settings["corpus"])["evaluation"]),
            "reveals": len(entries), "states_revealed": len({e["state_id"] for e in entries}),
            "packet_items_revealed": len(revealed), "revealed_before_label": len(before),
            "items_revealed_before_label": before, "label_time_unknown": unknown, "revealed": revealed}
