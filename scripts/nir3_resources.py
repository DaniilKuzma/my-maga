"""Resources and the parameters of the protocol on the dev part (PLAN_NIR3.md, Задача 15; research/NIR3.md §24).

The rule, the grid and the cost model are research/NIR3.md §24.1 (recorded before the runs).

spaces — without models, in W processes: for every question of dev and every mode and profile (the five families,
  without sentence_swap) the space S(D) of nir3.search.Space grown layer by layer to D = 4: states by depth, seconds
  to each depth. Fills the parse cache with the texts of S(4) (R2 at depth 4 is counted for the first time).
  -> outputs/nir3/resources/spaces_dev.json (counts only).
search [--device cuda] — the four models without SberQuAD on the GPU with a fresh prediction cache (every query is
  physical). Questions in parts of CHUNK: the spaces of a part are built once (timed, warm parse cache) to D = 4; then
  every model in turn (loaded, unloaded) runs the grid — S0, and S1, S2, S3, S4 (b = 2, 3, 4) at D = 2, 3, 4, budget
  64 — on every space. Results at the budgets 8, 16, 32 are the initial segments of the run at 64; at D = 3 S1–S4
  (b = 2) run again with the budgets 8 and 16 and must give the segments, and their violations are minimized
  (nir3/minimize.py). Per model: adapter time per query, distinct states per question for every (D, B_max, b) over the
  grid, overhead of the strategies per configuration, the results of the strategies at every budget.
  -> outputs/nir3/resources/search_dev.json (counts only).
choose — the cost model and the rule of §24.1 on the two files -> outputs/nir3/resources/choice.json.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import itertools
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir2 import models, runner
from nir3 import adapter, chain, minimize, moves as mv, oracle, profiles, search
from scripts.audit_sberquad import digest, write_atomic
from scripts.nir3_spaces import distribution

OUTPUT = ROOT / "outputs/nir3/resources"
DEV = "data/sberquad_val_dev.jsonl"
CORPUS = "sberquad_val_dev"
MODELS = ("mbert_squad1", "xlmr_large_squad2", "mdeberta_squad2", "mbert_tydiqa")
COMBOS = tuple((mode, profile) for mode in chain.MODES for profile in profiles.PROFILES)
DEPTHS = (2, 3, 4)
BUDGETS = (8, 16, 32, 64)
BEAMS = (2, 3, 4)
SEED = 0
CHECK_DEPTH, CHECK_BUDGETS, CHECK_STRATEGIES = 3, (8, 16), (("S1", None), ("S2", None), ("S3", None), ("S4", 2))
CHUNK = 100
WORKERS = 6
WORKER = {}
# §24.1: the corpora of the main experiment and the admitted models (research/NIR3.md §4)
EVAL_MODELS = ("mbert_squad1", "xlmr_large_squad2", "mdeberta_squad2", "mbert_tydiqa", "mdeberta_ctrl")
CORPORA = {"sberquad_val_eval": (3139, EVAL_MODELS),
           "xquad_ru": (1190, ("mbert_squad1", "xlmr_large_squad2", "mdeberta_squad2", "xlmr_large_sberquad",
                               "mdeberta_ctrl")),
           "sberquad_train_free_a": (10428, EVAL_MODELS)}
PROXY = {"mdeberta_ctrl": "mdeberta_squad2", "xlmr_large_sberquad": "xlmr_large_squad2"}
FRACTIONS = (1.0, 0.5, 0.25, 0.125)
MARGIN = 1.25
LIMIT_HOURS = 12.0


def rows_of(path):
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf8").splitlines() if line.strip()]


def combo_key(mode, profile):
    return f"{mode}|{profile}"


def grid():
    """(strategy, depth, beam) of the grid of §24.1."""
    yield "S0", 1, None
    for depth in DEPTHS:
        for strategy in ("S1", "S2", "S3"):
            yield strategy, depth, None
        for beam in BEAMS:
            yield "S4", depth, beam


def params_of(strategy, depth, beam):
    return {"depth": depth, "seed": SEED, **({"beam": beam} if beam is not None else {})}


def in_setting(strategy, depth, beam, d, b):
    """Is the run (strategy, depth, beam) part of the protocol at depth d and beam b?"""
    return strategy == "S0" or (depth == d and (strategy != "S4" or beam == b))


def build(row, index, mode, profile, parse, second):
    """(space, seconds to depth 1..4, states at depth 1..4) of one question."""
    started = time.perf_counter()
    space = search.Space(row, CORPUS, index, mode, profile, parse, [search.sentence_moves(profile, second)])
    seconds = []
    for depth in range(1, max(DEPTHS) + 1):
        space.grow(depth)
        seconds.append(time.perf_counter() - started)
    return space, seconds, space.layers(max(DEPTHS))


# ---- spaces without models ---------------------------------------------------------------------------------

def init_worker():
    WORKER["parse"], WORKER["second"] = mv.parser(), profiles.SecondParser()


def space_question(task):
    index, row = task
    result = {}
    for mode, profile in COMBOS:
        _, seconds, layers = build(row, index, mode, profile, WORKER["parse"], WORKER["second"])
        result[combo_key(mode, profile)] = {"seconds": seconds, "layers": layers}
    return index, result


def spaces_summary(items):
    """Per mode and profile: states of S(d) per question, questions with states of depth d and over the budgets,
    seconds to depth d (first build in this run)."""
    depth = max(DEPTHS)
    result = {}
    for mode, profile in COMBOS:
        key = combo_key(mode, profile)
        part = [i[key] for i in items]
        by_depth = {}
        for d in range(1, depth + 1):
            states = [sum(p["layers"][:d]) for p in part]
            seconds = [p["seconds"][d - 1] for p in part]
            by_depth[str(d)] = {"states": distribution(states),
                                "questions_with_states_at_depth": sum(p["layers"][d - 1] > 0 for p in part),
                                "questions_over_budget": {str(b): sum(s > b for s in states) for b in BUDGETS},
                                "seconds": {"total": round(sum(seconds), 1), "mean": round(sum(seconds) / len(part), 4),
                                            "max": round(max(seconds), 1)}}
        result[key] = by_depth
    return result


def spaces(path=OUTPUT / "spaces_dev.json", limit=None, workers=WORKERS):
    rows = list(enumerate(rows_of(DEV)[:limit]))
    started = time.time()
    items = {}
    with multiprocessing.Pool(workers, initializer=init_worker) as pool:
        for done, (index, item) in enumerate(pool.imap(space_question, rows), 1):
            items[index] = item
            if done % 50 == 0:
                print(done, "questions", round(time.time() - started, 1), flush=True)
    ordered = [items[i] for i in sorted(items)]
    slowest = sorted(((sum(c["seconds"][-1] for c in item.values()), index) for index, item in items.items()),
                     reverse=True)[:5]
    report = {"schema": "nir3_resources_spaces_dev", "input": DEV, "input_sha256": digest((ROOT / DEV).read_bytes()),
              "questions": len(ordered), "workers": workers, "max_depth": max(DEPTHS), "budgets": list(BUDGETS),
              "combos": spaces_summary(ordered),
              "slowest_questions": [{"input_index": i, "seconds": round(s, 1)} for s, i in slowest],
              "seconds": round(time.time() - started, 1)}
    if limit is None:
        write_atomic(path, json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return report


# ---- the grid with models ------------------------------------------------------------------------------------

class TimedReader:
    """The reader of a model; the time of every call (windows, forward pass, answers and signal) is added up."""

    def __init__(self, reader, owner):
        self.reader, self.owner = reader, owner

    def predict_with_signal(self, pairs, golds=None):
        started = time.perf_counter()
        result = self.reader.predict_with_signal(pairs, golds)
        if self.reader.device == "cuda":
            self.reader.torch.cuda.synchronize()
        self.owner.model_seconds += time.perf_counter() - started
        self.owner.batches += 1
        return result


class TimedOracle(oracle.Oracle):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_seconds = self.load_seconds = 0.0
        self.batches = self.loads = 0

    @property
    def reader(self):
        if self._reader is None:
            started = time.perf_counter()
            self._reader = TimedReader(adapter.Reader(self.name, self.device), self)
            self.load_seconds += time.perf_counter() - started
            self.loads += 1
        return self._reader

    def unload(self):
        if self._reader is not None:
            torch = self._reader.reader.torch
            self._reader = None
            gc.collect()
            if self.device == "cuda":
                torch.cuda.empty_cache()


def run_summary(record, order, ids):
    return {"searched": record["searched"], "skip": record["skip_reason"],
            "order": tuple(ids.setdefault(k, len(ids)) for k in order),
            "violations": [(v["query_index"], v["depth"]) for v in record["violations"]],
            "complete": record["space"]["complete"]}


class Results:
    """The results of the strategies at every budget, per model, mode, profile, strategy, depth and beam."""

    def __init__(self):
        self.table = defaultdict(Counter)

    def add(self, model, combo, strategy, depth, beam, run):
        for budget in BUDGETS:
            key = (model, combo, strategy, depth, beam, budget)
            counts = self.table[key]
            counts["questions"] += 1
            if not run["searched"]:
                counts[f"skipped_{run['skip']}"] += 1
                continue
            counts["searched"] += 1
            queries = min(budget, len(run["order"]))
            counts["queries"] += queries
            found = [(q, d) for q, d in run["violations"] if q <= budget]
            counts["budget_cut"] += len(run["order"]) > budget
            counts["complete"] += run["complete"] and len(run["order"]) <= budget
            if found:
                counts["questions_with_violation"] += 1
                counts["violations"] += len(found)
                counts["queries_to_first_violation"] += min(q for q, _ in found)
                counts["first_violation_depth_ge_2"] += min(found)[1] >= 2
                for _, d in found:
                    counts[f"violations_depth_{d}"] += 1

    def export(self):
        rows = []
        for (model, combo, strategy, depth, beam, budget), counts in sorted(
                self.table.items(), key=lambda kv: tuple("" if x is None else str(x) for x in kv[0])):
            rows.append({"model": model, "combo": combo, "strategy": strategy, "depth": depth, "beam": beam,
                         "budget": budget, **dict(sorted(counts.items()))})
        return rows


def settings():
    return [(d, b, beam) for d in DEPTHS for b in BUDGETS for beam in BEAMS]


def union_sizes(runs):
    """{(group, d, budget, beam): distinct states} of one question and one model; runs — {(combo, strategy, depth,
    beam): order}; group — all for the six combos, or one combo."""
    sizes = {}
    groups = {"all": None, **{combo_key(*c): combo_key(*c) for c in COMBOS}}
    for group, only in groups.items():
        for d, budget, beam in settings():
            states = set()
            for (combo, strategy, depth, b), order in runs.items():
                if (only is None or combo == only) and in_setting(strategy, depth, b, d, beam):
                    states.update(order[:budget])
            sizes[(group, d, budget, beam)] = len(states)
    everything = set()
    for order in runs.values():
        everything.update(order)
    sizes[("all", "any", 64, "any")] = len(everything)
    return sizes


def search_dev(device="cuda", path=OUTPUT / "search_dev.json", limit=None, chunk=CHUNK):
    rows = list(enumerate(rows_of(DEV)[:limit]))
    parse, second = mv.parser(), profiles.SecondParser()
    info = models.device_info(device)
    started = time.time()
    directory = tempfile.TemporaryDirectory()
    oracles = {m: TimedOracle(m, device, cache_dir=directory.name) for m in MODELS}
    excluded = {m: set(models.spec_of(m)["excluded_contexts"].get(CORPUS, [])) for m in MODELS}
    results = Results()
    build_seconds = []  # per question: seconds to depth 1..4 summed over the six combos
    space_states = Counter()
    unions = {m: Counter() for m in MODELS}
    per_model = {m: Counter() for m in MODELS}
    overhead = {m: Counter() for m in MODELS}  # (strategy, depth, beam) -> seconds without the model
    check = {m: Counter() for m in MODELS}
    minimal = {m: Counter() for m in MODELS}
    for start in range(0, len(rows), chunk):
        part = rows[start:start + chunk]
        spaces_of = {}
        for index, row in part:
            total = [0.0] * max(DEPTHS)
            for mode, profile in COMBOS:
                space, seconds, layers = build(row, index, mode, profile, parse, second)
                spaces_of[(index, combo_key(mode, profile))] = space
                total = [a + b for a, b in zip(total, seconds)]
                for d in range(max(DEPTHS)):
                    space_states[(combo_key(mode, profile), d + 1)] += layers[d]
            build_seconds.append(total)
        for model in MODELS:
            model_oracle = oracles[model]
            model_oracle.reader  # loaded before the timed runs (load_seconds)
            calls, seconds = model_oracle.calls, model_oracle.model_seconds
            for index, row in part:
                ids, runs = {}, {}
                skip = digest(row["context"]) in excluded[model]
                for mode, profile in COMBOS:
                    combo = combo_key(mode, profile)
                    space = spaces_of[(index, combo)]
                    for strategy, depth, beam in grid():
                        before, model_before = time.perf_counter(), model_oracle.model_seconds
                        record, _, order = search.run(space, model_oracle, strategy, params_of(strategy, depth, beam),
                                                      max(BUDGETS), excluded=skip)
                        overhead[model][(strategy, depth, beam)] += ((time.perf_counter() - before)
                                                                    - (model_oracle.model_seconds - model_before))
                        summary = run_summary(record, order, ids)
                        runs[(combo, strategy, depth, beam)] = summary["order"]
                        results.add(model, combo, strategy, depth, beam, summary)
                unions[model].update(union_sizes(runs))
                per_model[model]["sources"] += not skip
            per_model[model]["grid_calls"] += model_oracle.calls - calls
            per_model[model]["grid_model_seconds"] += model_oracle.model_seconds - seconds
            # the initial segments and the minimization (timed apart from the grid)
            for index, row in part:
                skip = digest(row["context"]) in excluded[model]
                for mode, profile in COMBOS:
                    space = spaces_of[(index, combo_key(mode, profile))]
                    for strategy, beam in CHECK_STRATEGIES:
                        params = params_of(strategy, CHECK_DEPTH, beam)
                        full_record, _, full = search.run(space, model_oracle, strategy, params, max(BUDGETS),
                                                          excluded=skip)
                        for budget in CHECK_BUDGETS:
                            before = time.perf_counter()
                            record, _, order = search.run(space, model_oracle, strategy, params, budget, excluded=skip)
                            check[model]["seconds"] += time.perf_counter() - before
                            check[model]["runs"] += 1
                            expected = [(v["state_id"], v["query_index"]) for v in full_record["violations"]
                                        if v["query_index"] <= budget]
                            same = (order == full[:budget]
                                    and [(v["state_id"], v["query_index"]) for v in record["violations"]] == expected)
                            check[model]["identical"] += same
                            if not record["violations"]:
                                continue
                            calls_before, model_before = model_oracle.calls, model_oracle.model_seconds
                            before = time.perf_counter()
                            records, _, asked = minimize.minimize_search(space, model_oracle, record, order)
                            counts = minimal[model]
                            counts["seconds"] += time.perf_counter() - before
                            counts["model_seconds"] += model_oracle.model_seconds - model_before
                            counts["new_calls"] += model_oracle.calls - calls_before
                            counts["violations"] += len(records)
                            counts["q_min"] += len(asked)
                            counts["searched_queries"] += len(order)
                            for r in records:
                                counts[f"class_{r['class']}"] += 1
            model_oracle.flush()
            model_oracle.unload()
            print(start + len(part), model, round(time.time() - started, 1), flush=True)
    for model in MODELS:
        per_model[model].update({"all_calls": oracles[model].calls, "model_seconds": oracles[model].model_seconds,
                                 "load_seconds": oracles[model].load_seconds, "loads": oracles[model].loads,
                                 "batches": oracles[model].batches})
    directory.cleanup()
    n = len(rows)
    report = {
        "schema": "nir3_resources_search_dev", "input": DEV, "input_sha256": digest((ROOT / DEV).read_bytes()),
        "questions": n, "models": list(MODELS), "combos": [combo_key(*c) for c in COMBOS], "depths": list(DEPTHS),
        "budgets": list(BUDGETS), "beams": list(BEAMS), "seed": SEED, "chunk": chunk, "device": info,
        "code_sha256": {p: digest((ROOT / p).read_bytes()) for p in (
            "nir3/search.py", "nir3/oracle.py", "nir3/adapter.py", "nir3/minimize.py", "nir3/chain.py", "nir3/moves.py",
            "nir3/profiles.py", "nir3/parse_cache.py", "scripts/nir3_resources.py")},
        "build": {"seconds_to_depth": {str(d + 1): round(sum(q[d] for q in build_seconds), 1) for d in range(max(DEPTHS))},
                  "per_question_to_depth": {str(d + 1): distribution([round(q[d], 3) for q in build_seconds])
                                            for d in range(max(DEPTHS))},
                  "states": {f"{c}|{d}": v for (c, d), v in sorted(space_states.items())}},
        "models_resources": {m: {**dict(per_model[m]),
                                 "union_check": per_model[m]["sources"] + unions[m][("all", "any", 64, "any")]
                                 == per_model[m]["grid_calls"]} for m in MODELS},
        "queries_per_question": {m: {f"{g}|{d}|{b}|{beam}": round((unions[m][(g, d, b, beam)]
                                                                 + per_model[m]["sources"]) / n, 4)
                                     for g, d, b, beam in sorted(unions[m], key=str) if d != "any"} for m in MODELS},
        "overhead_seconds": {m: {f"{s}|{d}|{b}": round(v, 2) for (s, d, b), v in sorted(overhead[m].items(), key=str)}
                             for m in MODELS},
        "segments_check": {m: dict(check[m]) for m in MODELS},
        "minimization": {m: dict(minimal[m]) for m in MODELS},
        "results": results.export(),
        "peak_vram_mb": runner.vram_peak(), "seconds": round(time.time() - started, 1)}
    if limit is None:
        write_atomic(path, json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return report


# ---- the cost model and the rule of §24.1 ---------------------------------------------------------------------

def measures(search_report, model_names=MODELS):
    """Per dev question and model: g (queries for every setting over the whole grid), t (adapter seconds per query),
    s (overhead seconds per setting); c (build seconds per question to each depth)."""
    n = search_report["questions"]
    result = {"c": {d: search_report["build"]["seconds_to_depth"][str(d)] / n for d in DEPTHS}, "g": {}, "t": {}, "s": {}}
    for m in model_names:
        resources = search_report["models_resources"][m]
        result["t"][m] = resources["grid_model_seconds"] / resources["grid_calls"]
        result["g"][m] = {(d, b, beam): search_report["queries_per_question"][m][f"all|{d}|{b}|{beam}"]
                          for d, b, beam in settings()}
        ovh = search_report["overhead_seconds"][m]
        result["s"][m] = {(d, beam): (ovh["S0|1|None"] + sum(ovh[f"{s}|{d}|None"] for s in ("S1", "S2", "S3"))
                                      + ovh[f"S4|{d}|{beam}"]) / n for d in DEPTHS for beam in BEAMS}
    return result


def cost(measure, fraction, depth, budget, beam, workers=WORKERS):
    """Projected hours of Задача 18 (§24.1): {"hours", "models", "spaces", "overhead"} (seconds before the margin)."""
    models_seconds = spaces_seconds = overhead_seconds = 0.0
    dev_models = list(measure["g"])
    for questions, admitted in CORPORA.values():
        count = fraction * questions
        spaces_seconds += count * measure["c"][depth] / workers
        for m in admitted:
            proxy = PROXY.get(m, m)
            g = (max(measure["g"][x][(depth, budget, beam)] for x in dev_models) if m in PROXY
                 else measure["g"][m][(depth, budget, beam)])
            models_seconds += count * g * measure["t"][proxy]
            overhead_seconds += count * measure["s"][proxy][(depth, beam)]
    total = MARGIN * (models_seconds + spaces_seconds + overhead_seconds)
    return {"hours": total / 3600, "models": models_seconds, "spaces": spaces_seconds, "overhead": overhead_seconds}


def choose_values(measure, limit_hours=LIMIT_HOURS):
    """The order of §24.1: f, then D, then B_max, then b — each the largest that fits with the smallest of the rest."""
    fits = lambda f, d, b, beam: cost(measure, f, d, b, beam)["hours"] <= limit_hours
    steps = []
    fraction = next((f for f in FRACTIONS if fits(f, min(DEPTHS), min(BUDGETS), min(BEAMS))), None)
    if fraction is None:
        return {"fraction": min(FRACTIONS), "depth": min(DEPTHS), "budget_max": min(BUDGETS), "beam": min(BEAMS),
                "fits": False}
    depth = max(d for d in DEPTHS if fits(fraction, d, min(BUDGETS), min(BEAMS)))
    budget = max(b for b in BUDGETS if fits(fraction, depth, b, min(BEAMS)))
    beam = max(x for x in BEAMS if fits(fraction, depth, budget, x))
    return {"fraction": fraction, "depth": depth, "budget_max": budget, "beam": beam, "fits": True}


def choose(path=OUTPUT / "choice.json"):
    search_report = json.loads((OUTPUT / "search_dev.json").read_text(encoding="utf8"))
    measure = measures(search_report)
    table = [{"fraction": f, "depth": d, "budget_max": b, "beam": beam,
              **{k: round(v, 4) for k, v in cost(measure, f, d, b, beam).items()}}
             for f in FRACTIONS for d, b, beam in settings()]
    chosen = choose_values(measure)
    at = cost(measure, chosen["fraction"], chosen["depth"], chosen["budget_max"], chosen["beam"])
    report = {"schema": "nir3_resources_choice", "rule": "research/NIR3.md §24.1", "limit_hours": LIMIT_HOURS,
              "margin": MARGIN, "workers": WORKERS, "corpora": {k: {"questions": n, "models": list(m)}
                                                                for k, (n, m) in CORPORA.items()},
              "proxy": PROXY,
              "measures": {"c_seconds_per_question": measure["c"],
                           "t_seconds_per_query": measure["t"],
                           "g_queries_per_question": {m: {f"{d}|{b}|{x}": v for (d, b, x), v in g.items()}
                                                      for m, g in measure["g"].items()},
                           "s_seconds_per_question": {m: {f"{d}|{x}": v for (d, x), v in s.items()}
                                                      for m, s in measure["s"].items()}},
              "chosen": chosen, "cost_at_chosen": at, "table": table}
    write_atomic(path, json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return report


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["spaces", "search", "choose"])
    cli.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    cli.add_argument("--limit", type=int, default=None, help="the first rows only, nothing is written")
    cli.add_argument("--workers", type=int, default=WORKERS)
    args = cli.parse_args(argv)
    if args.command == "spaces":
        report = spaces(limit=args.limit, workers=args.workers)
    elif args.command == "search":
        report = search_dev(models.pick_device(args.device), limit=args.limit)
    else:
        report = choose()
    if args.limit is not None or args.command == "choose":
        print(json.dumps({k: v for k, v in report.items() if k not in ("results", "table")}, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
