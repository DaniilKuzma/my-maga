"""The page «Результаты» (PLAN_NIR4.md, Задача 17; research/NIR4.md §21).

A run is a directory under outputs/nir4/ with the settings.json of the pipeline (found by walking the directory; the
prediction cache and the job logs are not walked). For a run the page shows the tables of its stages with their
intervals — the single-step tests of the stage test (metrics.json: layers, differences between layers, families and
positions, the source questions) and the chains of the stage read (reading.json: strategies and budgets, minimal
chains, review); a comparison of the strategies when several were run (a table and server-side SVG charts); the
critical chains of the report (report.py::critical_chains: identifiers, lengths, classes, families, strategies; no
texts) with filters by length, class, family and strategy; and the downloads: report.md, report.json, reading.json,
the critical chains as CSV and JSON.

A critical chain is opened on its own page: the source text and the transformed one side by side, the answers, the
moved groups (numbered by step) and the changes of case highlighted by the character map of the certificate, the
checks of the record (the independent checker of the export among them), the moves with their decisions and reason
codes, the answers of the model. The groups are placed by the rule of nir3/search.py::group_images and the packet of
review.py: in R1 by the composite map (the groups are in source coordinates), in R2 through the step maps; their
source positions by the inverse of the composite map. For a run of kind single_step the critical chains are the
violating tests of the stage test, viewed through their certificate. The texts of the corpora are shown only on the
page of one chain; for an evaluation corpus only after a separate action of the user (the protocols read those texts
only at the review), and every such opening — and every download of the record of a chain of an evaluation corpus — is
written to the journal of the run (nir4/reveals.py: the chain and the time; решение пользователя 06.10.2026). Only
the POST actions of the pages write the journal (POST /results/reveal — the texts of a chain, POST /results/record — the
download of its record; both with the HX-Request of the pages, from_the_pages); a GET writes nothing and shows the
texts of an evaluation corpus, or gives the record, only for a chain whose opening is already in the journal (REVIEW.md,
finding 11; PLAN_REVIEW_FIXES.md, Задача 10).

A run of the task NER (PLAN_NER.md, Задача 15) has its own page (result_ner.html): the notes of a demonstration corpus
or of the stub, the counts of the checkers, the downloads, and the tables of the stages test and read
(nir4/ner_stages.py: layers, types of entities, transitions of positions, intervals over the documents, the paired
form of the person at the start of a sentence, descriptive). It has no critical chains, no page of a chain and no
packet: those routes answer 404 for it.
"""
from __future__ import annotations

import csv
import html
import io
import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from markupsafe import Markup

from nir3 import chain as chain_module
from nir4 import pipeline, registry, report as report_module, reveals, review as review_module, \
    settings as settings_module
from nir4.web.runs import from_the_pages
from nir4.web.views import STAGE_STATUS

OUTPUT_ROOT = settings_module.OUTPUT_ROOT
PAGE = 100  # rows of critical chains on one page
DISCOVERY_SECONDS = 3.0  # the walk of outputs/nir4/ is reused this long
STATE_ID = re.compile(r"[0-9a-f]{64}")
CHAIN_LINE = re.compile(rb'"id":"\d+:chain:([0-9a-f]{64})"')
TEST_LINE = re.compile(rb'"test_id":"([0-9a-f]{64})"')
LAYERS = ("ALLOW", "DEFER", "B")
CLASSES = {"single_step": "одношаговая", "interaction": "взаимодействие"}
DIVERGENCE = {"empty": "пустой ответ", "wrong_span": "другой отрезок", "boundary_shift": "сдвиг границы",
              "inside_moved_group": "внутри перемещённой группы", "both_correct": "оба верны",
              "improved": "исправление"}
CHECKS = {"export_checker": "независимый проверщик экспорта (scripts/check_qa_export.py)",
          "steps_allowed": "каждый шаг допущен профилем", "sentences_stable": "деление на предложения не изменилось",
          "answer_tokens": "ответ на границах токенов"}
CSV_FIELDS = ("state_id", "input_index", "length", "class", "fully_checked", "families", "positions", "found",
              "budget")
SERIES = {"S0": 1, "S1": 2, "S2": 3, "S3": 4, "S4": 5}  # a strategy keeps its colour whatever else is shown
FILES = {"report.md": ("report.md", "text/markdown; charset=utf-8"),
         "report.json": ("report.json", "application/json"),
         "reading.json": ("read/reading.json", "application/json"),
         "reveals.jsonl": (reveals.JOURNAL, "application/x-ndjson; charset=utf-8")}


class ResultsError(ValueError):
    pass


# ---- runs --------------------------------------------------------------------------------------------------

def discover(root):
    """{key: settings} of the runs under outputs/nir4/ of the root; the key is the directory relative to it."""
    root = Path(root)
    base = root / OUTPUT_ROOT
    found = {}
    for current, dirs, files in os.walk(base):
        here = Path(current)
        dirs[:] = sorted(d for d in dirs if not (here == base and d in settings_module.RESERVED))
        if "settings.json" not in files:
            continue
        dirs[:] = []  # the stages of a run are not runs
        try:
            value = json.loads((here / "settings.json").read_text(encoding="utf8"))
        except (OSError, ValueError):
            continue
        if not (isinstance(value, dict) and value.get("schema") == settings_module.SCHEMA
                and isinstance(value.get("output"), str) and (root / value["output"]).resolve() == here.resolve()):
            continue
        found[value["output"][len(OUTPUT_ROOT) + 1:]] = value
    return dict(sorted(found.items()))


def signature(*paths):
    """What the cached readings of files depend on: their sizes and times."""
    result = []
    for path in paths:
        try:
            stat = Path(path).stat()
            result.append((str(path), stat.st_size, stat.st_mtime_ns))
        except OSError:
            result.append((str(path), None, None))
    return tuple(result)


def stages_of(run):
    return {name: run.stage(name).manifest for name in pipeline.IMPLEMENTED}


def complete(stages, name):
    return bool(stages.get(name)) and stages[name]["status"] in ("complete", "skipped")


def evaluation_corpus(corpus):
    """An evaluation corpus of the registry; a corpus of the user never is one, and its copy is not needed to tell it
    (THIRD_REVIEW.md, finding 4: a run on a corpus of the user without its copy in .cache/nir4_corpora/)."""
    if registry.is_ner_corpus(corpus):
        return bool(registry.NER_CORPORA[corpus]["evaluation"])
    return not registry.is_custom_corpus(corpus) and bool(registry.corpus_entry(corpus)["evaluation"])


def is_ner(s):
    return isinstance(s, dict) and s.get("task") == registry.NER_TASK


def corpus_problem(corpus):
    """Why the corpus of a run cannot be read now (a corpus of the user without its copy), else None."""
    if registry.is_ner_corpus(corpus):
        try:
            registry.ner_rows(corpus)
        except registry.RegistryError as error:
            return str(error)
        return None
    try:
        registry.corpus_entry(corpus)
    except registry.RegistryError as error:
        return str(error)
    return None


def run_summary(key, s, root):
    run = pipeline.Run(s, root)
    stages = stages_of(run)
    done = [n for n in pipeline.IMPLEMENTED if complete(stages, n)]
    corpus = registry.CORPORA.get(s.get("corpus")) or registry.NER_CORPORA.get(s.get("corpus"), {})
    try:  # a model or a corpus of the user (second review, Задача 17)
        note = registry.out_of_protocol(s) if "model" in s and "corpus" in s else None
    except (registry.RegistryError, KeyError, TypeError):
        note = None
    return {"key": key, "protocol_note": note, "llm_note": note == registry.LLM_OUT_OF_PROTOCOL, "name": s.get("name"), "model": s.get("model"), "corpus": s.get("corpus"),
            "evaluation": bool(corpus.get("evaluation")), "kind": s.get("kind"), "mode": s.get("chain_mode"),
            "profile": s.get("profile"), "strategies": s.get("strategies", []), "budgets": s.get("budgets", []),
            "task": s.get("task", "qa"),
            "done": len(done), "stages": len(pipeline.IMPLEMENTED), "last": done[-1] if done else None,
            "report": (run.dir / "report.md").exists(), "url": run_url(key)}


def run_url(key, path="/results/run", **params):
    query = {"run": key, **{k: v for k, v in params.items() if v not in (None, "")}}
    return f"{path}?{urlencode(query)}"


# ---- tables ------------------------------------------------------------------------------------------------

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def by_group(layer, field):
    """Rows of a breakdown of a layer of metrics.json (by family or by position)."""
    return [{"name": name, **{k: group.get(k) for k in ("tests", "source_correct", "violations", "violation_rate",
                                                         "consistency_rate")}}
            for name, group in sorted((layer.get(field) or {}).items())]


def single_step_tables(run):
    metrics = read_json(run.stage("test").dir / "metrics.json")
    layers = [{"layer": name, **metrics["layers"][name],
               "families": by_group(metrics["layers"][name], "by_family"),
               "positions": by_group(metrics["layers"][name], "by_position")}
              for name in LAYERS if name in metrics["layers"]]
    return {"layers": layers, "differences": metrics.get("layer_differences", {}), "sources": metrics.get("sources"),
            "dropped": metrics.get("records_dropped_by_exclusion")}


def validity_table(reading):
    """What the page shows of the error rate on the valid tests and of the passport of the generator (PLAN_VALIDITY.md, Задача 8):
    the cells as in report.md (nir4/report.py::validity_section); None for a run without the setting `validity`."""
    validity = (reading or {}).get("validity")
    if validity is None:
        return None
    state = report_module.validity_state(validity)
    result = {"state": state, "annotators": report_module.annotators(validity),
              "example": report_module.EXAMPLE_NOTE if validity["example"] else None, "note": report_module.VALIDITY_NOTE}
    if state:
        return result
    layers, cell = reading["single_step"]["layers"], report_module.rate
    sets = [{"name": name, **{k: validity["sets"][s][k] for k in ("pairs", "violations", "labelled", "valid")},
             "usual": report_module.share((layers.get(layer) or {}).get("violation_rate")),
             **{reading_: cell(entry) for reading_, entry in validity["sets"][s]["theta"].items()}}
            for s, name, layer in report_module.VALIDITY_SETS]
    passport = [{"layer": g, "pairs": x["pairs"], "labelled": sum(x["labelled"].values()),
                 "violations": cell(x["valid_share"]["violations"]["main"]), "others": cell(x["valid_share"]["others"]["main"]),
                 **{reading_: cell(entry) for reading_, entry in x["valid_share"]["all"].items()}}
                for g, x in report_module.in_order(validity["layers"], report_module.VALIDITY_LAYERS)]
    return {**result, "sets": sets, "passport": passport}


def ner_tables(run, stages):
    """The tables of an NER run (PLAN_NER.md, Задача 15): by the metrics of the stage test and, once read is complete,
    its reading; the cells as in report.md of the run (nir4/ner_stages.py::share)."""
    from nir4 import ner_stages
    from nir_ner import definitions as ner_definitions
    metrics = read_json(run.stage("test").dir / "metrics.json")
    rates, tally = metrics["rates"], metrics["tally"]
    layers = [{"layer": layer, "tests": ner_stages.layer_tests(tally, layer),
               **{f"{mode}_{kind}": ner_stages.share(rates[mode][layer][key])
                  for mode in ner_definitions.MATCHES for kind, key in (("tests", "tests"), ("mentions", "mentions"))}}
              for layer in rates["soft"]]
    types = [{"layer": layer, **{kind: ner_stages.share(rates["soft"][layer]["mentions_by_type"].get(kind))
                                 for kind in ner_definitions.TYPES}} for layer in rates["soft"]]
    transitions = [{"layer": layer, "type": kind, "transition": transition, "mentions": cell["mentions"],
                    "found": cell["soft"]["found_source"], "violations": cell["soft"]["violations"],
                    "reverse": cell["soft"]["reverse"]}
                   for layer in tally for kind, cells in tally[layer]["entities"].items()
                   for transition, cell in cells.items()]
    paired, former = [], []
    if complete(stages, "read"):
        reading = read_json(run.stage("read").dir / "reading.json")
        paired = [{"key": key, **{f: entry[f] for f in ("for", "against", "p")}}
                  for key, entry in reading["paired_per"].items()]
        for layer, entry in reading["former_form"].items():
            # None when a layer has no PER mention of one of the two groups (nir_ner/reading.py::former_form):
            # a small sample gave HTTP 500 here (FOURTH_REVIEW.md, О1)
            delta = entry["delta"] or {}
            interval = f" [{delta['ci95'][0]:.3f}; {delta['ci95'][1]:.3f}]" if delta.get("ci95") and \
                len(delta["ci95"]) == 2 else ""
            former.append({"layer": layer, "initial": ner_stages.share(entry["internal->initial"]),
                           "internal": ner_stages.share(entry["internal"]),
                           "delta": "—" if delta.get("value") is None else
                           f"{delta['value']:+.3f}{interval}{' (мало данных)' if entry.get('low_data') else ''}"})
    return {"layers": layers, "types": types, "types_order": list(ner_definitions.TYPES), "transitions": transitions,
            "paired": paired, "former": former, "low_data": metrics["bootstrap"]["low_data_below"]}


def ner_page(request, templates, key, run, root):
    """The page of an NER run (result_ner.html)."""
    from nir4 import ner_stages
    s, stages = run.settings, stages_of(run)
    generate = run.stage("generate").manifest["counts"] if complete(stages, "generate") else None
    downloads = [(name, run_url(key, "/results/download", file=name)) for name, (path, _) in FILES.items()
                 if (run.dir / path).exists()]
    context = {"page": "results", "key": key, "s": s, "summary": run_summary(key, s, root),
               "stages": [{"stage": n, "status": STAGE_STATUS.get((stages[n] or {}).get("status"), "не начат")}
                          for n in pipeline.IMPLEMENTED],
               "notes": ner_stages.notes(s), "generate": generate, "downloads": downloads,
               "corpus_problem": corpus_problem(s["corpus"]),
               "tables": ner_tables(run, stages) if complete(stages, "test") else None}
    return templates.TemplateResponse(request, "result_ner.html", context)


def strategy_rows(chains):
    rows = []
    for strategy in sorted(chains, key=lambda x: SERIES.get(x, 99)):
        part = chains[strategy]
        for budget, x in sorted(part["by_budget"].items(), key=lambda bx: int(bx[0])):
            rows.append({"strategy": strategy, "series": SERIES.get(strategy, 1), "budget": int(budget), **x})
    return rows


# ---- charts (SVG on the server; native tooltips through <title>, no scripts) --------------------------------

def tick_step(top):
    for step in (0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100):
        if top / step <= 5:
            return step
    return top / 5


def chart(rows, measure, title, unit_scale=1.0, share=True):
    """Points with 95 % intervals of `measure` for each strategy and budget. One budget: strategies along the axis;
    several: budgets along the axis, a line per strategy."""
    points = [r for r in rows if r.get(measure)]
    if not points:
        return None
    strategies = sorted({r["strategy"] for r in points}, key=lambda s: SERIES.get(s, 99))
    budgets = sorted({r["budget"] for r in points})
    by_x = "strategy" if len(budgets) == 1 else "budget"
    categories = strategies if by_x == "strategy" else budgets
    highs = [r[measure]["ci95"][1] if r[measure].get("ci95") else r[measure]["value"] for r in points]
    top = 1.0 if share else max(highs) * 1.1 or 1.0
    step = tick_step(top)
    top = step * -(-top // step)
    width, height, left, right, upper, lower = 560, 250, 52, 96 if by_x == "budget" else 16, 28, 38
    plot_w, plot_h = width - left - right, height - upper - lower
    x_of = lambda i: left + plot_w * (i + 0.5) / len(categories)  # noqa: E731
    y_of = lambda v: upper + plot_h * (1 - max(0.0, min(v, top)) / top)  # noqa: E731
    number = lambda v: report_module.number(float(v), 4 if share else 2)  # noqa: E731
    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">',
           f'<text class="chart-title" x="{left}" y="16">{html.escape(title)}</text>']
    for k in range(round(top / step) + 1):
        y = y_of(k * step)
        out.append(f'<line class="grid" x1="{left}" x2="{left + plot_w}" y1="{y:.1f}" y2="{y:.1f}"/>'
                   f'<text class="axis" x="{left - 6}" y="{y + 4:.1f}" text-anchor="end">'
                   f'{f"{k * step:g}".replace(".", ",")}</text>')
    for i, category in enumerate(categories):
        label = category if by_x == "strategy" else f"бюджет {category}"
        out.append(f'<text class="axis" x="{x_of(i):.1f}" y="{height - lower + 18}" text-anchor="middle">'
                   f'{html.escape(str(label))}</text>')
    dodge = 0 if by_x == "strategy" else min(10.0, plot_w / len(categories) / (len(strategies) + 1))
    ends = []  # (y, strategy) of the last point of each line, for the direct labels
    for n, strategy in enumerate(strategies):
        own = sorted((r for r in points if r["strategy"] == strategy), key=lambda r: r["budget"])
        offset = (n - (len(strategies) - 1) / 2) * dodge
        series = SERIES.get(strategy, 1)
        coords, marks = [], []
        for r in own:
            i = categories.index(strategy if by_x == "strategy" else r["budget"])
            x, entry = x_of(i) + offset, r[measure]
            coords.append((x, y_of(entry["value"])))
            low, high = entry.get("ci95") or (entry["value"], entry["value"])
            tip = (f"{strategy}, бюджет {r['budget']}: {number(entry['value'])} [{number(low)}; {number(high)}]"
                   + (" (мало данных)" if entry.get("low_data") else ""))
            bottom, top_, middle = y_of(low), y_of(high), y_of(entry["value"])
            caps = "".join(f'<line class="whisker" x1="{x - 4:.1f}" x2="{x + 4:.1f}" y1="{y:.1f}" y2="{y:.1f}"/>'
                           for y in (bottom, top_))
            marks.append(f'<g class="point series-{series}"><title>{html.escape(tip)}</title>'
                         f'<line class="whisker" x1="{x:.1f}" x2="{x:.1f}" y1="{bottom:.1f}" y2="{top_:.1f}"/>{caps}'
                         f'<circle cx="{x:.1f}" cy="{middle:.1f}" r="5"/></g>')
        if by_x == "budget" and len(coords) > 1:  # the line under its points
            path = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
            out.append(f'<polyline class="line series-{series}" points="{path}"/>')
        out.extend(marks)
        if by_x == "budget" and coords:
            ends.append((coords[-1][1], strategy))
    if ends and len(strategies) <= 4:  # direct labels for a few lines, moved apart so that they never overlap
        placed = []
        for y, strategy in sorted(ends):
            y = max(y, placed[-1] + 13) if placed else y
            placed.append(y)
            out.append(f'<text class="direct" x="{left + plot_w + 18:.1f}" y="{y + 4:.1f}">'
                       f'{html.escape(strategy)}</text>')
    out.append("</svg>")
    return Markup("".join(out))


# ---- critical chains ---------------------------------------------------------------------------------------

def chain_sources(run):
    s = run.settings
    if s["kind"] == "single_step":
        return (run.stage("test").dir / "suite.jsonl", run.stage("test").dir / "run/predictions.jsonl")
    return (run.stage("search").dir / "searches.jsonl", run.stage("minimize").dir / "minimizations.jsonl")


@lru_cache(maxsize=8)
def critical_cached(root, settings_text, files):
    run = pipeline.Run(json.loads(settings_text), root)
    return report_module.critical_chains(run)


def critical(run):
    return critical_cached(str(run.root), json.dumps(run.settings, sort_keys=True), signature(*chain_sources(run)))


def ready_for_chains(run, stages):
    return complete(stages, "test") if run.settings["kind"] == "single_step" else complete(stages, "minimize")


def filter_options(chains, s):
    return {"length": sorted({c["length"] for c in chains}),
            "class": sorted({c["class"] for c in chains}),
            "family": sorted({f for c in chains for f in c["families"]}),
            "strategy": list(s.get("strategies", [])) if s.get("kind") == "chains" and
            len(s.get("strategies", [])) > 1 else []}


def chosen_filters(params, options):
    """The filters of a request that name an existing value; anything else is ignored."""
    chosen = {}
    for name in ("length", "class", "family", "strategy"):
        value = params.get(name)
        if value in (None, ""):
            continue
        allowed = [str(v) for v in options[name]]
        if str(value) in allowed:
            chosen[name] = int(value) if name == "length" else str(value)
    return chosen


def apply_filters(chains, chosen):
    def keep(c):
        return ((chosen.get("length") is None or c["length"] == chosen["length"])
                and (chosen.get("class") is None or c["class"] == chosen["class"])
                and (chosen.get("family") is None or chosen["family"] in c["families"])
                and (chosen.get("strategy") is None or chosen["strategy"] in c["found"]))
    return [c for c in chains if keep(c)]


def chains_csv(chains):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(CSV_FIELDS)
    for c in chains:
        writer.writerow([";".join(map(str, c[f])) if isinstance(c[f], list) else
                         "" if c[f] is None else c[f] for f in CSV_FIELDS])
    return stream.getvalue()


# ---- one chain ---------------------------------------------------------------------------------------------

@lru_cache(maxsize=16)
def line_index(path, files, pattern):
    """{identifier: (offset, length)} of the lines of a JSONL file, by the pattern of its identifier."""
    index, offset = {}, 0
    with open(path, "rb") as stream:
        for line in stream:
            found = re.search(pattern, line)
            if found:
                index.setdefault(found.group(1).decode("ascii"), (offset, len(line)))
            offset += len(line)
    return index


def record_of(path, pattern, identifier):
    path = Path(path)
    index = line_index(str(path), signature(path), pattern)
    if identifier not in index:
        return None
    offset, length = index[identifier]
    with open(path, "rb") as stream:
        stream.seek(offset)
        return json.loads(stream.read(length))


@lru_cache(maxsize=8)
def minimizations_cached(path, files):
    """{minimal state id: the first «min» line} without the heavy lists."""
    result = {}
    for line in pipeline.records_of(Path(path)):
        if line["type"] == "min":
            result.setdefault(line["minimal"]["state_id"], {k: v for k, v in line.items()
                                                            if k not in ("queried", "inapplicable_subchains")})
    return result


@lru_cache(maxsize=8)
def sources_cached(path, files):
    """{input index: the answer of the model on the source question} from the search records."""
    result = {}
    for record in pipeline.records_of(Path(path)):
        result.setdefault(record["input_index"], {"prediction": record.get("source_prediction"),
                                                  "correct": record.get("source_correct"),
                                                  "em": record.get("source_em"), "f1": record.get("source_f1")})
    return result


@lru_cache(maxsize=8)
def predictions_cached(path, files):
    keep = ("source_prediction", "test_prediction", "divergence", "source_correct", "test_correct", "violation",
            "source_em", "source_f1", "test_em", "test_f1", "layers")
    return {r["test_id"]: {k: r.get(k) for k in keep} for r in pipeline.records_of(Path(path))}


def spans(indices):
    return [tuple(s) for s in review_module.spans(indices)]


def segments(text, layers):
    """The text cut at the edges of the highlighted spans: [{"text", "classes", "tags"}]; layers — [(class,
    [(start, end, tag or None)])], a tag (the number of a step) is shown where its span begins."""
    size = len(text)
    cuts = {0, size}
    for _, marked in layers:
        for start, end, _ in marked:
            cuts.update((max(0, min(start, size)), max(0, min(end, size))))
    edges = sorted(cuts)
    result = []
    for a, b in zip(edges, edges[1:]):
        if a == b:
            continue
        classes = sorted({name for name, marked in layers for start, end, _ in marked if start <= a and b <= end})
        tags = sorted({tag for _, marked in layers for start, _, tag in marked if start == a and tag is not None})
        result.append({"text": text[a:b], "classes": classes, "tags": tags})
    return result


def chain_marks(record):
    """(before, after): the highlighted spans of an exported minimal state."""
    composite = chain_module.positions_of(record["character_map"])
    inverse = {target: source for source, target in composite.items()}
    moves = record["chain"]["moves"]
    steps = None if record["chain"]["mode"] == "R1" else [
        chain_module.positions_of(m["step_certificate"]["character_map"]) for m in moves]
    moved_before, moved_after = [], []
    for j, move in enumerate(moves):
        indices = range(move["group"]["start"], move["group"]["end"])
        if steps is None:
            images = [composite[i] for i in indices if i in composite]
        else:
            images = list(indices)
            for step in steps[j:]:
                images = [step[i] for i in images if i in step]
        if not images:
            continue
        start, end = min(images), max(images) + 1
        moved_after.append((start, end, move["step"]))
        origin = spans(inverse[p] for p in range(start, end) if p in inverse)
        moved_before += [(a, b, move["step"] if k == 0 else None) for k, (a, b) in enumerate(origin)]
    source = record["source"]
    answers_before = [(start, start + len(text), None) for text, start in
                      zip(source["answers"]["text"], source["answers"]["answer_start"]) if start >= 0]
    answers_after = [(a["start"], a["end"], None) for a in record["mapped_answers"]]
    cap_before = [(c["source_index"], c["source_index"] + 1, None) for c in record["capitalization_changes"]]
    cap_after = [(composite[c["source_index"]], composite[c["source_index"]] + 1, None)
                 for c in record["capitalization_changes"] if c["source_index"] in composite]
    return ([("moved", moved_before), ("answer", answers_before), ("case", cap_before)],
            [("moved", moved_after), ("answer", answers_after), ("case", cap_after)])


def test_marks(test):
    mapping = chain_module.positions_of(test["certificate"]["character_map"])
    group = test["primary"]["group"]
    moved_after = [(a, b, 1 if k == 0 else None) for k, (a, b) in
                   enumerate(spans(mapping[i] for i in range(group["start"], group["end"]) if i in mapping))]
    source = test["source"]
    answers_before = [(start, start + len(text), None) for text, start in
                      zip(source["answers"]["text"], source["answers"]["answer_start"]) if start >= 0]
    answers_after = [(a["start"], a["end"], None) for a in test["mapped_answers"]]
    changes = test["certificate"].get("capitalization_changes") or []
    cap_before = [(c["source_index"], c["source_index"] + 1, None) for c in changes]
    cap_after = [(mapping[c["source_index"]], mapping[c["source_index"]] + 1, None) for c in changes
                 if c["source_index"] in mapping]
    return ([("moved", [(group["start"], group["end"], 1)]), ("answer", answers_before), ("case", cap_before)],
            [("moved", moved_after), ("answer", answers_after), ("case", cap_after)])


def explain(code):
    """The explanation of a reason code: the generator, the swap of sentences, the detectors of semester 4."""
    from nir1.generator import MESSAGES
    from nir3.context_moves import MESSAGES as SWAP
    if code in MESSAGES:
        return MESSAGES[code]
    if code in SWAP:
        return SWAP[code]
    try:
        return pipeline.guard_explanation(code)
    except StopIteration:
        return None


def move_rows(moves):
    rows = []
    for move in moves:
        rows.append({"step": move["step"], "family": move["family"], "position": move["position"],
                     "sentence": move.get("sentence_index"), "answer_sentence": move.get("answer_sentence"),
                     "group": move["group"].get("text"), "relation": move["group"].get("relation"),
                     "status": move["status"], "generator_status": move.get("generator_status", move["status"]),
                     "codes": [(code, explain(code)) for code in move.get("reason_codes") or []],
                     "profile_checks": move.get("profile_checks") or {},
                     "certificate": (move.get("step_certificate_sha256") or "")[:16]})
    return rows


def answer(prediction):
    if not prediction:
        return None
    return {"text": prediction.get("text") or "", "empty": bool(prediction.get("empty")) or not prediction.get("text")}


def chain_page(run, state_id):
    """Everything the page of one critical chain shows (texts included)."""
    s = run.settings
    if s["kind"] == "single_step":
        test = record_of(run.stage("test").dir / "suite.jsonl", TEST_LINE.pattern, state_id)
        if test is None:
            return None
        predictions = run.stage("test").dir / "run/predictions.jsonl"
        model = predictions_cached(str(predictions), signature(predictions)).get(state_id, {})
        before, after = test_marks(test)
        primary = test["primary"]
        derivation = next((d for d in test.get("derivations", []) if d.get("candidate_id") ==
                           primary.get("candidate_id")), {})
        move = {"step": 1, "family": primary["family"], "position": primary["position"], "group": primary["group"],
                "status": test["status"], "generator_status": test["status"],
                "reason_codes": test.get("reason_codes") or [], "step_certificate_sha256":
                primary.get("certificate_sha256"), "sentence_index": None, "answer_sentence": None}
        checks = [("сертификат переноса разметки проверен", derivation.get("certificate_check") == "passed",
                   derivation.get("certificate_check"))]
        return {"kind": "test", "question": test["question"], "before": segments(test["source"]["context"], before),
                "after": segments(test["new_context"], after), "moves": move_rows([move]), "checks": checks,
                "status": test["status"], "layers": test.get("layers", []),
                "answers": {"gold": test["source"]["answers"]["text"],
                            "mapped": [a["text"] for a in test["mapped_answers"]]},
                "model": {"before": answer(model.get("source_prediction")),
                          "after": answer(model.get("test_prediction")),
                          "source_correct": model.get("source_correct"), "divergence": model.get("divergence")},
                "record": test, "minimization": None}
    exported = record_of(run.stage("minimize").dir / "minimal_states.jsonl", CHAIN_LINE.pattern, state_id)
    if exported is None:
        return None
    minimized = run.stage("minimize").dir / "minimizations.jsonl"
    line = minimizations_cached(str(minimized), signature(minimized)).get(state_id, {})
    searched = run.stage("search").dir / "searches.jsonl"
    source = sources_cached(str(searched), signature(searched)).get(exported["input_index"], {})
    before, after = chain_marks(exported)
    checks = [(CHECKS.get(name, name), value, None) for name, value in exported["chain"]["checks"].items()
              if name != "checker_error"]
    if exported["chain"]["checks"].get("checker_error"):
        checks.append(("ошибка проверщика", False, exported["chain"]["checks"]["checker_error"]))
    minimal = line.get("minimal", {})
    return {"kind": "chain", "question": exported["question"],
            "before": segments(exported["source"]["context"], before), "after": segments(exported["context"], after),
            "moves": move_rows(exported["chain"]["moves"]),
            "checks": checks, "status": exported["status"], "layers": [],
            "answers": {"gold": exported["source"]["answers"]["text"],
                        "mapped": [a["text"] for a in exported["mapped_answers"]]},
            "model": {"before": answer(source.get("prediction")), "after": answer(minimal.get("prediction")),
                      "source_correct": source.get("correct"), "divergence": minimal.get("divergence")},
            "record": exported, "minimization": line}


# ---- routes ------------------------------------------------------------------------------------------------

def router(queue, templates):
    routes = APIRouter()
    found = {"at": 0.0, "runs": {}}

    def runs():
        if time.monotonic() - found["at"] > DISCOVERY_SECONDS:
            found["runs"], found["at"] = discover(queue.root), time.monotonic()
        return found["runs"]

    def run_or_404(key):
        settings = runs().get(key) if isinstance(key, str) else None
        if settings is None:
            found["at"] = 0.0
            settings = runs().get(key) if isinstance(key, str) else None
        if settings is None:
            raise HTTPException(404, "нет такого прогона")
        return pipeline.Run(settings, queue.root)

    def chain_list(run, params):
        chains = critical(run)
        options = filter_options(chains, run.settings)
        chosen = chosen_filters(params, options)
        return chains, options, chosen, apply_filters(chains, chosen)

    def page_number(params, total):
        try:
            number = int(params.get("page") or 1)
        except ValueError:
            number = 1
        pages = max(1, -(-total // PAGE))
        return min(max(1, number), pages), pages

    def chains_context(run, key, params):
        stages = stages_of(run)
        if not ready_for_chains(run, stages):
            return {"key": key, "ready": False, "kind": run.settings["kind"]}
        chains, options, chosen, shown = chain_list(run, params)
        number, pages = page_number(params, len(shown))
        rows = shown[(number - 1) * PAGE:number * PAGE]
        return {"key": key, "ready": True, "kind": run.settings["kind"], "per_page": PAGE, "total": len(chains),
                "shown": len(shown), "rows": rows,
                "options": options, "chosen": chosen, "page": number, "pages": pages, "classes": CLASSES,
                "chain_url": lambda state: run_url(key, "/results/chain", state=state, **chosen),
                "page_url": lambda n: run_url(key, "/results/run", page=n, **chosen),
                "csv_url": run_url(key, "/results/download", file="chains.csv", **chosen),
                "json_url": run_url(key, "/results/download", file="chains.json", **chosen)}

    @routes.get("/results", response_class=HTMLResponse)
    def results_page(request: Request):
        rows = [run_summary(key, s, queue.root) for key, s in runs().items()]
        return templates.TemplateResponse(request, "results.html", {"page": "results", "runs": rows})

    @routes.get("/results/run", response_class=HTMLResponse)
    def run_page(request: Request, run: str):
        key, run_ = run, run_or_404(run)
        if is_ner(run_.settings):
            return ner_page(request, templates, key, run_, queue.root)
        s, stages = run_.settings, stages_of(run_)
        single = single_step_tables(run_) if complete(stages, "test") else None
        reading = read_json(run_.stage("read").dir / "reading.json") if complete(stages, "read") else None
        rows = strategy_rows(reading["chains"]) if reading and reading.get("chains") else []
        charts = []
        if rows and (len({r["strategy"] for r in rows}) > 1 or len({r["budget"] for r in rows}) > 1):
            charts = [c for c in (chart(rows, "success_share", "Доля вопросов с нарушением, 95 % ДИ"),
                                  chart(rows, "violating_states_per_100_queries",
                                        "Нарушающих состояний на 100 запросов, 95 % ДИ", share=False)) if c]
        checker = None
        if complete(stages, "generate") and (run_.stage("generate").dir / "checker.json").exists():
            checker = read_json(run_.stage("generate").dir / "checker.json")
        downloads = [(name, run_url(key, "/results/download", file=name)) for name, (path, _) in FILES.items()
                     if (run_.dir / path).exists()]
        context = {"page": "results", "key": key, "s": s, "summary": run_summary(key, s, queue.root),
                   "stages": [{"stage": n, "status": STAGE_STATUS.get((stages[n] or {}).get("status"), "не начат")}
                              for n in pipeline.IMPLEMENTED],
                   "single": single, "reading": reading, "validity": validity_table(reading), "strategy_rows": rows, "charts": charts,
                   "several_strategies": len({r["strategy"] for r in rows}) > 1, "checker": checker,
                   "downloads": downloads, "layers": LAYERS, "divergence": DIVERGENCE, "classes": CLASSES,
                   "reveals": reveals.summary(run_.dir) if evaluation_corpus(s["corpus"]) else None,
                   "corpus_problem": corpus_problem(s["corpus"]),
                   "series": SERIES,
                   "chains": chains_context(run_, key, request.query_params)}
        return templates.TemplateResponse(request, "result.html", context)

    def not_ner(run_):
        """No chains, no page of a chain and no record of one for an NER run."""
        if is_ner(run_.settings):
            raise HTTPException(404, "у прогона NER нет цепочек")
        return run_

    @routes.get("/results/chains", response_class=HTMLResponse)
    def chains_fragment(request: Request, run: str):
        run_ = not_ner(run_or_404(run))
        return templates.TemplateResponse(request, "_chains.html",
                                          {"chains": chains_context(run_, run, request.query_params)})

    def chain_entry(request, run, state):
        """(run, its chain `state`, the chains, the filters, the shown chains) or 404."""
        run_ = not_ner(run_or_404(run))
        if not STATE_ID.fullmatch(state) or not ready_for_chains(run_, stages_of(run_)):
            raise HTTPException(404, "нет такой цепочки")
        chains, _, chosen, shown = chain_list(run_, request.query_params)
        entry = next((c for c in chains if c["state_id"] == state), None)
        if entry is None:
            raise HTTPException(404, "нет такой цепочки")
        return run_, entry, chosen, shown

    def evaluation_of(run_):
        return evaluation_corpus(run_.settings["corpus"])

    @routes.get("/results/chain", response_class=HTMLResponse)
    def chain_view(request: Request, run: str, state: str):
        """The page of a chain. The texts of an evaluation corpus — only when their opening is in the journal (the
        action POST /results/reveal); the GET itself writes nothing (PLAN_REVIEW_FIXES.md, Задача 10)."""
        run_, entry, chosen, shown = chain_entry(request, run, state)
        evaluation = evaluation_of(run_)
        opened = reveals.of_state(run_.dir, state) if evaluation else []
        reveal = not evaluation or bool(opened)
        view = chain_page(run_, state) if reveal else None
        if reveal and view is None:
            raise HTTPException(404, "нет записи цепочки")
        ids = [c["state_id"] for c in shown]
        place = ids.index(state) if state in ids else None

        def neighbour(i):
            if place is None or not 0 <= i < len(ids):
                return None
            return run_url(run, "/results/chain", state=ids[i], **chosen)
        context = {"page": "results", "key": run, "s": run_.settings, "entry": entry, "view": view,
                   "evaluation": evaluation, "reveal": reveal, "classes": CLASSES, "divergence": DIVERGENCE,
                   "opened": opened,
                   "position": (place + 1) if place is not None else None, "shown": len(ids),
                   "previous": neighbour(place - 1) if place is not None else None,
                   "next": neighbour(place + 1) if place is not None else None,  # in the order of the filtered list
                   "back": run_url(run, "/results/run", **chosen) + "#chains",
                   "reveal_url": run_url(run, "/results/reveal", state=state, **chosen),
                   "record_url": run_url(run, "/results/record", state=state)}
        return templates.TemplateResponse(request, "chain.html", context)

    @routes.post("/results/reveal", dependencies=[Depends(from_the_pages)])
    def reveal_texts(request: Request, run: str, state: str):
        """Open the texts of a chain of an evaluation corpus: the opening is journaled, then the page of the chain
        (HX-Redirect) shows them."""
        run_, entry, chosen, _ = chain_entry(request, run, state)
        if evaluation_of(run_):
            reveals.record(run_.dir, state, entry["input_index"], "chain")
        return Response(status_code=204,
                        headers={"HX-Redirect": run_url(run, "/results/chain", state=state, **chosen)})

    @routes.post("/results/record", dependencies=[Depends(from_the_pages)])
    def record_download(request: Request, run: str, state: str):
        """The download of the record of a chain with its texts: journaled for an evaluation corpus, then the file
        (HX-Redirect to the GET of the record, which the browser saves)."""
        run_, entry, _, _ = chain_entry(request, run, state)
        if chain_page(run_, state) is None:
            raise HTTPException(404, "нет записи цепочки")
        if evaluation_of(run_):
            reveals.record(run_.dir, state, entry["input_index"], "record")
        return Response(status_code=204, headers={"HX-Redirect": run_url(run, "/results/record", state=state)})

    @routes.get("/results/record")
    def chain_record(run: str, state: str):
        """The record of a chain as a file; of an evaluation corpus only when its opening is in the journal (the GET
        writes nothing)."""
        run_ = not_ner(run_or_404(run))
        if not STATE_ID.fullmatch(state) or not ready_for_chains(run_, stages_of(run_)):
            raise HTTPException(404, "нет такой цепочки")
        view = chain_page(run_, state)
        if view is None:
            raise HTTPException(404, "нет записи цепочки")
        if evaluation_of(run_) and not reveals.of_state(run_.dir, state):
            raise HTTPException(403, "тексты этой цепочки не раскрыты: выгрузка — кнопкой на странице цепочки")
        body = json.dumps(view["record"], ensure_ascii=False, sort_keys=True, indent=1) + "\n"
        return Response(body.encode("utf-8"), media_type="application/json", headers={
            "Content-Disposition": f'attachment; filename="{run_.settings["name"]}-{state[:16]}.json"'})

    @routes.get("/results/download")
    def download(request: Request, run: str, file: str):
        run_ = run_or_404(run)
        name = run_.settings["name"]
        if file in FILES:
            path, media = FILES[file]
            if not (run_.dir / path).exists():
                raise HTTPException(404, f"файла {file} ещё нет")
            body = (run_.dir / path).read_bytes()
        elif file in ("chains.csv", "chains.json"):
            if is_ner(run_.settings) or not ready_for_chains(run_, stages_of(run_)):
                raise HTTPException(404, "критических цепочек ещё нет")
            _, _, chosen, shown = chain_list(run_, request.query_params)
            if file == "chains.csv":
                body, media = chains_csv(shown).encode("utf-8-sig"), "text/csv; charset=utf-8"
            else:
                body = (json.dumps({"run": run, "settings_sha256": run_.sha256, "filters": chosen, "chains": shown},
                                   ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode("utf-8")
                media = "application/json"
        else:
            raise HTTPException(404, "такой выгрузки нет")
        return Response(body, media_type=media,
                        headers={"Content-Disposition": f'attachment; filename="{name}-{file.replace("/", "-")}"'})

    return routes
