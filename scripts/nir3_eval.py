"""Main experiment of NIR-3 on the evaluation corpora (PLAN_NIR3.md, задачи 17–19; research/nir3_protocol.md).

Added after the freeze as a code revision (research/nir3_manifest.json, addenda). Every command first checks the freeze
(scripts/nir3_protocol.py verify) and the free disk space; texts of the corpora are not printed or written, only counts.

spaces [--corpus C] [--workers W] — Задача 17, without models: for every question of the sample (protocol §2) and every
  mode and profile (§4) the space S(D) of nir3.search.Space with the depth cap of the protocol (D = 4, cap 1000):
  states by depth, depth_capped, seconds to each depth, sequences along the graph of the search, the counts of the
  expansions (checker failures among them), for Ц5 the naive numbers (R1: sequences of all candidates with mapped
  answers and of admitted moves, Задача 10; R2: candidates with mapped answers against admitted ones on the expansions);
  on the questions of the checker sample (CHECKER_SHARE of the contexts by hash) every state of S(D) is exported again
  and validated by scripts/check_qa_export.py. Questions run in W processes and are appended to
  outputs/nir3/eval/spaces/<corpus>.jsonl as they finish (a stopped run continues); at the end the file is sorted and
  summarized -> outputs/nir3/eval/spaces/<corpus>.json. The corpus sberquad_val_dev is the reference of the forecast.
warm [--corpus C] — after `spaces`: WARM_SHARE of the contexts of each corpus (by hash) built again with the parse
  cache filled, as Задача 18 builds them: the spaces must equal the first pass, the ratio of the seconds gives the build
  time c(D) of the forecast (research/NIR3.md §24.1 defines it with a filled cache) -> <corpus>.warm.json.
forecast — the forecast of research/nir3_protocol.md §7 after Задача 17 and the reduction rule, with the build time of
  the first pass and with the filled cache; the decision by the filled cache -> outputs/nir3/eval/forecast.json.
build [--corpus C] [--workers W] — Задача 18, phase 1, without models: the six spaces of every question of the sample
  built to D = 4 with the cap (filled parse cache), checked against the counts of Задача 17, and stored without the
  parser and the enumerators (pickle, zlib) under outputs/nir3/eval/runs/spaces/<corpus>/<index>.pkl.z; a marker
  complete.json closes the corpus. A stopped build continues.
runs [--corpus C] [--device cuda] — Задача 18, phase 2, GPU: for every corpus (main corpus first) and admitted model
  (protocol §3) the strategies S0–S4 of the protocol (§5: D = 4, b = 4, budget 64) on every stored space of every
  question, the excluded contexts of the model skipped; on SEGMENTS_SHARE of the contexts (by hash) every strategy runs
  again with the budgets 8 and 16 and must give the initial segment of the run with 64 (a difference stops the step).
  One question at a time is appended to outputs/nir3/eval/runs/<corpus>/<model>/searches.jsonl (nir3_search records of
  research/NIR3.md §7.1) and states.jsonl (exports of the violating states); a stopped run continues after the last
  whole question. Waits for the build of a corpus. At the end of a (corpus, model): search_run.json and the addenda
  entry kind "run".
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import multiprocessing
import pickle
import subprocess
from pathlib import Path
import statistics
import sys
import tempfile
import time
import zlib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir2 import models, runner
from nir3 import adapter, chain, moves as mv, parse_cache, profiles, search
from scripts import check_qa_export, nir3_protocol as protocol, nir3_resources as resources
from scripts.audit_sberquad import canonical, digest, write_atomic
from scripts.nir3_spaces import distribution, naive, per_sentence

OUTPUT = ROOT / "outputs/nir3/eval"
SETTINGS = protocol.PROTOCOL_SETTINGS
DEPTH, CAP = SETTINGS["depth"], SETTINGS["depth_cap_states"]
COMBOS = tuple(tuple(c.split("|")) for c in SETTINGS["combos"])
BUDGETS = SETTINGS["budgets"]
FILES = {**{name: c["file"] for name, c in SETTINGS["corpora"].items()}, "sberquad_val_dev": "data/sberquad_val_dev.jsonl"}
ORDER = ("sberquad_val_dev", "xquad_ru", "sberquad_val_eval", "sberquad_train_free")
CHECKER_SHARE, CHECKER_SEED = 0.05, "nir3-checker"
WORKERS = 10
WORKER = {}


def fraction(seed, context):
    return int(digest(seed + "\n" + context)[:16], 16) / 2 ** 64


def in_sample(context, share=SETTINGS["sample"]["fraction"]):
    return share >= 1.0 or fraction(SETTINGS["sample"]["seed"], context) < share


def rows_of(corpus):
    path = ROOT / FILES[corpus]
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]


def require_freeze():
    problems = protocol.verify()
    if problems:
        raise SystemExit("the freeze is not intact:\n" + "\n".join(problems))


def init_worker():
    WORKER["parse"], WORKER["second"] = mv.parser(), profiles.SecondParser()


def combo_item(row, corpus, index, mode, profile, parse, second, checker):
    started = time.perf_counter()
    space = search.Space(row, corpus, index, mode, profile, parse, [search.sentence_moves(profile, second)], cap=CAP)
    seconds = []
    for depth in range(1, DEPTH + 1):
        space.grow(depth)
        seconds.append(round(time.perf_counter() - started, 4))
    layers = space.layers(DEPTH)
    item = {"layers": layers, "depth_capped": space.depth_cap, "seconds": seconds,
            "sequences": space.sequences(DEPTH), "counts": space.expansion_counts(DEPTH),
            "source_moves": sum(m["answers"] is not None for m in space.source_moves),
            "admitted_source_moves": len(space.admitted_source_moves)}
    if mode == "R1":
        item["naive_sequences"] = naive(per_sentence(space.source_moves, False), DEPTH)[1]
        item["admitted_sequences"] = naive(per_sentence(space.source_moves, True), DEPTH)[1]
    elif space.root is not None:
        expanded = [space.root] + [s for layer in space.traverse(DEPTH - 1) for s in layer
                                   if space.depth_cap is None or s.depth < space.depth_cap]
        found = [m for s in expanded for m in space.moves_of(s)]
        item["expansions"] = len(expanded)
        item["candidates_with_answers"] = sum(m["answers"] is not None for m in found)
        item["admitted_candidates"] = sum(search.admitted(m) for m in found)
    if checker:
        passed = failed = 0
        for layer in space.traverse(DEPTH):
            for state in layer:
                try:
                    check_qa_export.validate(state.export(state.checks))
                    passed += 1
                except chain.CHECKER_ERRORS:
                    failed += 1
        item["checker_sample"] = {"passed": passed, "failed": failed}
    return item


def question(task):
    corpus, index, row = task
    checker = fraction(CHECKER_SEED, row["context"]) < CHECKER_SHARE
    result = mv.enumerate_moves(row, WORKER["parse"])
    record = {"corpus": corpus, "input_index": index, "id": row.get("id"), "context_cluster": digest(row["context"]),
              "eligible": result["eligible"], "checker_sample": checker, "combos": {}}
    for mode, profile in COMBOS:
        record["combos"][f"{mode}|{profile}"] = combo_item(row, corpus, index, mode, profile, WORKER["parse"],
                                                           WORKER["second"], checker)
    return record


def done_of(path):
    if not path.exists():
        return {}
    records = {}
    for line in path.read_text(encoding="utf8").splitlines():
        if line.strip():
            record = json.loads(line)
            records[record["input_index"]] = record
    return records


def summarize(corpus, records):
    """Counts of one corpus (counts only): per mode and profile."""
    n = len(records)
    eligible = [r for r in records if r["eligible"]]
    combos = {}
    for mode, profile in COMBOS:
        key = f"{mode}|{profile}"
        items = [r["combos"][key] for r in records]
        by_depth = {}
        for d in range(1, DEPTH + 1):
            states = [sum(i["layers"][:d]) for i in items]
            seconds = [i["seconds"][d - 1] for i in items]
            by_depth[str(d)] = {
                "states": distribution(states), "sequences": sum(i["sequences"][d - 1] for i in items),
                "questions_with_states_at_depth": sum(i["layers"][d - 1] > 0 for i in items),
                "questions_over_budget": {str(b): sum(s > b for s in states) for b in BUDGETS},
                "seconds": {"total": round(sum(seconds), 1), "mean": round(sum(seconds) / n, 4),
                            "p95": distribution(seconds)["p95"], "max": round(max(seconds), 1)}}
        counts = Counter()
        for i in items:
            counts.update(i["counts"])
        part = {"by_depth": by_depth, "expansion_counts": dict(sorted(counts.items())),
                "depth_capped": dict(sorted(Counter(str(i["depth_capped"]) for i in items
                                                    if i["depth_capped"] is not None).items())),
                "source_moves": sum(i["source_moves"] for i in items),
                "admitted_source_moves": sum(i["admitted_source_moves"] for i in items),
                "questions_with_move": sum(i["layers"][0] > 0 for i in items),
                "chain_questions": sum(i["layers"][1] > 0 for i in items)}
        if mode == "R1":
            part["naive_sequences"] = [sum(i["naive_sequences"][d] for i in items) for d in range(DEPTH)]
            part["admitted_sequences"] = [sum(i["admitted_sequences"][d] for i in items) for d in range(DEPTH)]
        else:
            for key_ in ("expansions", "candidates_with_answers", "admitted_candidates"):
                part[key_] = sum(i.get(key_, 0) for i in items)
        sample = [i["checker_sample"] for i in items if "checker_sample" in i]
        part["checker_sample"] = {"questions": len(sample), "passed": sum(s["passed"] for s in sample),
                                  "failed": sum(s["failed"] for s in sample)}
        combos[key] = part
    totals = [sum(r["combos"][f"{m}|{p}"]["seconds"][-1] for m, p in COMBOS) for r in records]
    slowest = sorted(zip(totals, (r["input_index"] for r in records)), reverse=True)[:5]
    return {"schema": "nir3_eval_spaces", "corpus": corpus, "file": FILES[corpus],
            "file_sha256": digest((ROOT / FILES[corpus]).read_bytes()), "depth": DEPTH, "cap": CAP,
            "questions": n, "eligible": len(eligible), "contexts": len({r["context_cluster"] for r in records}),
            "checker_share": CHECKER_SHARE, "checker_seed": CHECKER_SEED,
            "checker_sample_questions": sum(r["checker_sample"] for r in records), "combos": combos,
            "seconds_per_question": distribution([round(t, 3) for t in totals]),
            "slowest_questions": [{"input_index": i, "seconds": round(s, 1)} for s, i in slowest]}


def spaces(corpus, workers=WORKERS, limit=None, directory=OUTPUT / "spaces"):
    require_freeze()
    parse_cache.require_free(ROOT)
    rows = [(i, row) for i, row in enumerate(rows_of(corpus)) if in_sample(row["context"])][:limit]
    trial = tempfile.TemporaryDirectory() if limit is not None else None  # a trial keeps nothing
    directory = Path(trial.name) if trial else directory
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{corpus}.jsonl"
    done = done_of(path)
    tasks = [(corpus, i, row) for i, row in rows if i not in done]
    started = time.time()
    print(corpus, len(rows), "questions,", len(done), "done before", flush=True)
    if tasks:
        with multiprocessing.Pool(workers, initializer=init_worker) as pool, path.open("a", encoding="utf8") as out:
            for count, record in enumerate(pool.imap_unordered(question, tasks), 1):
                out.write(canonical(record) + "\n")
                out.flush()
                if count % 100 == 0:
                    parse_cache.require_free(ROOT)
                    print(corpus, len(done) + count, round(time.time() - started, 1), flush=True)
    records = sorted(done_of(path).values(), key=lambda r: r["input_index"])
    assert [r["input_index"] for r in records] == [i for i, _ in rows]
    text = "".join(canonical(r) + "\n" for r in records)
    write_atomic(path, text)
    summary = {**summarize(corpus, records), "records_sha256": digest(text),
               "seconds_this_run": round(time.time() - started, 1)}
    if trial:
        trial.cleanup()
    else:
        write_atomic(directory / f"{corpus}.json", json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    return summary


# ---- the forecast of the protocol §7 ----------------------------------------------------------------------------

def capped_load(records, depth, cap=max(BUDGETS)):
    """Mean over questions of Σ over the six combos of min(|S(depth)|, cap)."""
    return statistics.mean(sum(min(sum(r["combos"][f"{m}|{p}"]["layers"][:depth]), cap) for m, p in COMBOS)
                           for r in records)


def build_seconds(records, depth):
    return statistics.mean(sum(r["combos"][f"{m}|{p}"]["seconds"][depth - 1] for m, p in COMBOS) for r in records)


def projected(measure, loads, builds, depth, fraction_=1.0, budget=max(BUDGETS), beam=None):
    """Hours of Задача 18 by the model of research/NIR3.md §24.1 with the corpus factors of the protocol §7:
    the contribution of the models and the overhead of the strategies scaled by r_c, the build of the spaces as
    measured in Задача 17."""
    beam = beam or SETTINGS["strategies"]["S4"]["beam"]
    dev_models = list(measure["g"])
    parts = {}
    for corpus, facts in SETTINGS["corpora"].items():
        r = loads[corpus][depth] / loads["sberquad_val_dev"][depth]
        count = fraction_ * facts["questions"]
        models_seconds = overhead = 0.0
        for m in facts["models"]:
            proxy = resources.PROXY.get(m, m)
            g = (max(measure["g"][x][(depth, budget, beam)] for x in dev_models) if m in resources.PROXY
                 else measure["g"][m][(depth, budget, beam)])
            models_seconds += count * g * r * measure["t"][proxy]
            overhead += count * measure["s"][proxy][(depth, beam)] * r
        parts[corpus] = {"r": round(r, 4), "models": models_seconds, "overhead": overhead,
                         "spaces": count * builds[corpus][depth] / resources.WORKERS}
    total = resources.MARGIN * sum(v["models"] + v["overhead"] + v["spaces"] for v in parts.values())
    return {"hours": total / 3600, "corpora": parts}


def decide(hours_of):
    """The reduction rule of the protocol §7: D, then the fraction; hours_of(depth, fraction) -> hours."""
    limit = SETTINGS["gpu_budget_hours"]
    if hours_of(DEPTH, 1.0) <= limit:
        return {"depth": DEPTH, "fraction": 1.0, "reduced": False}
    if hours_of(3, 1.0) <= limit:
        return {"depth": 3, "fraction": 1.0, "reduced": True}
    for f in (0.5, 0.25, 0.125):
        if hours_of(3, f) <= limit:
            return {"depth": 3, "fraction": f, "reduced": True}
    return {"depth": 3, "fraction": 0.125, "reduced": True, "over_budget": True}


# ---- the build of the spaces with the parse cache filled (c(D) of research/NIR3.md §24.1) --------------------------

WARM_SHARE, WARM_SEED = 0.10, "nir3-warm"


def warm_question(task):
    """The six spaces of one question built again: states by depth and seconds to each depth."""
    corpus, index, row = task
    result = {"input_index": index, "combos": {}}
    for mode, profile in COMBOS:
        started = time.perf_counter()
        space = search.Space(row, corpus, index, mode, profile, WORKER["parse"],
                             [search.sentence_moves(profile, WORKER["second"])], cap=CAP)
        seconds = []
        for depth in range(1, DEPTH + 1):
            space.grow(depth)
            seconds.append(round(time.perf_counter() - started, 4))
        result["combos"][f"{mode}|{profile}"] = {"layers": space.layers(DEPTH), "seconds": seconds}
    return result


def warm(corpus, workers=WORKERS, directory=OUTPUT / "spaces"):
    """After the first pass (`spaces`) of the corpus: the questions of WARM_SHARE of the contexts (by hash) built
    again with the parse cache filled, as Задача 18 builds them; the spaces must equal the first pass; the ratio of
    the seconds (again / first) by depth. -> <corpus>.warm.json"""
    require_freeze()
    first = done_of(directory / f"{corpus}.jsonl")
    rows = [(i, row) for i, row in enumerate(rows_of(corpus))
            if in_sample(row["context"]) and fraction(WARM_SEED, row["context"]) < WARM_SHARE]
    started = time.time()
    with multiprocessing.Pool(workers, initializer=init_worker) as pool:
        again = sorted(pool.imap_unordered(warm_question, [(corpus, i, row) for i, row in rows]),
                       key=lambda r: r["input_index"])
    same = sum(all(r["combos"][k]["layers"] == first[r["input_index"]]["combos"][k]["layers"] for k in r["combos"])
               for r in again)
    ratio, sums = {}, {}
    for d in range(1, DEPTH + 1):
        cold = sum(first[r["input_index"]]["combos"][k]["seconds"][d - 1] for r in again for k in r["combos"])
        hot = sum(r["combos"][k]["seconds"][d - 1] for r in again for k in r["combos"])
        sums[str(d)] = {"first": round(cold, 1), "again": round(hot, 1)}
        ratio[str(d)] = round(hot / cold, 4) if cold else None
    summary = {"schema": "nir3_eval_spaces_warm", "corpus": corpus, "share": WARM_SHARE, "seed": WARM_SEED,
               "questions": len(again), "spaces_equal_to_first_pass": same, "seconds": sums, "ratio": ratio,
               "seconds_this_run": round(time.time() - started, 1)}
    write_atomic(directory / f"{corpus}.warm.json", json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    return summary


def forecast(path=OUTPUT / "forecast.json", directory=OUTPUT / "spaces"):
    """The forecast of the protocol §7 with the build of the spaces of the first pass of Задача 17 (cold parse cache)
    and with the build again (filled cache, c(D) of research/NIR3.md §24.1: first pass × the ratio of `warm`); the
    reduction rule for both; the decision — by the filled cache (addenda of Задача 17)."""
    require_freeze()
    records = {c: sorted(done_of(directory / f"{c}.jsonl").values(), key=lambda r: r["input_index"]) for c in ORDER}
    loads = {c: {d: capped_load(records[c], d) for d in (3, DEPTH)} for c in ORDER}
    first = {c: {d: build_seconds(records[c], d) for d in (3, DEPTH)} for c in ORDER}
    ratios = {c: json.loads((directory / f"{c}.warm.json").read_text(encoding="utf8"))["ratio"]
              for c in SETTINGS["corpora"]}
    again = {c: {d: first[c][d] * ratios[c][str(d)] for d in (3, DEPTH)} for c in SETTINGS["corpora"]}
    measure = resources.measures(json.loads((resources.OUTPUT / "search_dev.json").read_text(encoding="utf8")))
    variants = {}
    for name, builds in (("first_pass", first), ("filled_cache", again)):
        hours = lambda d, f, b=builds: projected(measure, loads, b, d, f)["hours"]
        variants[name] = {"build_seconds": builds, "at_depth_4": projected(measure, loads, builds, DEPTH),
                          "at_depth_3": projected(measure, loads, builds, 3), "decision": decide(hours)}
    report = {"schema": "nir3_eval_forecast", "protocol": "research/nir3_protocol.md §7",
              "limit_hours": SETTINGS["gpu_budget_hours"], "loads": loads, "warm_ratio": ratios,
              "variants": variants, "decision": variants["filled_cache"]["decision"]}
    write_atomic(path, json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return report


# ---- Задача 18: the runs of the protocol ---------------------------------------------------------------------------

RUNS = OUTPUT / "runs"
STORED = RUNS / "spaces"
EVAL = tuple(SETTINGS["corpora"])  # sberquad_val_eval (main), xquad_ru, sberquad_train_free
STRATEGIES = tuple(SETTINGS["strategies"])
RUN_BUDGET = SETTINGS["run_budget"]
SEGMENTS_SHARE, SEGMENTS_SEED = SETTINGS["segments_check"]["share"], SETTINGS["segments_check"]["seed"]
SEGMENT_BUDGETS = tuple(SETTINGS["segments_check"]["budgets"])
TYDIQA_ON_E = ROOT / "outputs/nir2/extension/data_manifest.json"


def stored_path(corpus, index):
    return STORED / corpus / f"{index}.pkl.z"


def build_question(task):
    """Build, check against Задача 17 and store the six spaces of one question."""
    corpus, index, row, expected = task
    spaces_ = {}
    for mode, profile in COMBOS:
        key = f"{mode}|{profile}"
        space = search.Space(row, corpus, index, mode, profile, WORKER["parse"],
                             [search.sentence_moves(profile, WORKER["second"])], cap=CAP)
        space.grow(DEPTH)
        if space.layers(DEPTH) != expected[key]["layers"] or space.depth_cap != expected[key]["depth_capped"]:
            raise RuntimeError(f"{corpus} {index} {key}: the space differs from Задача 17")
        # the stored space is fully built: the search needs neither the parser nor the enumerators
        space.parse, space.enumerators, space._moves = None, (), {}
        spaces_[key] = space
    path = stored_path(corpus, index)
    pending = path.with_name(path.name + ".tmp")
    pending.write_bytes(zlib.compress(pickle.dumps(spaces_, protocol=pickle.HIGHEST_PROTOCOL), 1))
    pending.replace(path)
    return index


def build(corpus, workers=WORKERS):
    require_freeze()
    parse_cache.require_free(ROOT)
    first = done_of(OUTPUT / "spaces" / f"{corpus}.jsonl")
    rows = [(i, row) for i, row in enumerate(rows_of(corpus)) if in_sample(row["context"])]
    (STORED / corpus).mkdir(parents=True, exist_ok=True)
    tasks = [(corpus, i, row, first[i]["combos"]) for i, row in rows if not stored_path(corpus, i).exists()]
    started = time.time()
    print(corpus, "build", len(rows), "questions,", len(rows) - len(tasks), "stored before", flush=True)
    if tasks:
        with multiprocessing.Pool(workers, initializer=init_worker) as pool:
            for count, _ in enumerate(pool.imap_unordered(build_question, tasks), 1):
                if count % 200 == 0:
                    parse_cache.require_free(ROOT)
                    print(corpus, "built", len(rows) - len(tasks) + count, round(time.time() - started, 1), flush=True)
    stored = sum(stored_path(corpus, i).exists() for i, _ in rows)
    assert stored == len(rows)
    marker = {"corpus": corpus, "questions": len(rows), "seconds_this_run": round(time.time() - started, 1),
              "bytes": sum(stored_path(corpus, i).stat().st_size for i, _ in rows)}
    write_atomic(STORED / corpus / "complete.json", json.dumps(marker, ensure_ascii=False, indent=1) + "\n")
    return marker


def load_spaces(corpus, index):
    return pickle.loads(zlib.decompress(stored_path(corpus, index).read_bytes()))


def excluded_contexts(corpus, model):
    """SHA-256 of the contexts excluded for the model on the corpus (protocol §3)."""
    excluded = set(models.spec_of(model)["excluded_contexts"].get(corpus, []))
    if model == "mbert_tydiqa" and corpus == "sberquad_train_free":
        document = json.loads(TYDIQA_ON_E.read_text(encoding="utf8"))
        excluded |= set(document["tydiqa_on_E"]["excluded_contexts_sha256"])
    return excluded


def params_of(strategy):
    return dict(SETTINGS["strategies"][strategy])


def gpu_state():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def question_runs(spaces_, model_oracle, skip, check, counts):
    """(record lines, export lines) of every strategy and combo on one question; the segments check."""
    lines, exports = [], {}
    for mode, profile in COMBOS:
        key = f"{mode}|{profile}"
        space = spaces_[key]
        for strategy in STRATEGIES:
            params = params_of(strategy)
            record, states, order = search.run(space, model_oracle, strategy, params, RUN_BUDGET, excluded=skip)
            lines.append(canonical(record))
            for state_id, export in states.items():
                exports.setdefault((key, state_id), canonical(export))
            if not check:
                continue
            found = [(v["state_id"], v["query_index"]) for v in record["violations"]]
            for budget in SEGMENT_BUDGETS:
                again, _, part = search.run(space, model_oracle, strategy, params, budget, excluded=skip)
                same = part == order[:budget] and \
                    [(v["state_id"], v["query_index"]) for v in again["violations"]] == \
                    [(s, q) for s, q in found if q <= budget]
                counts["segments_checked"] += 1
                if not same:
                    raise RuntimeError(f"segments differ: {key} {strategy} budget {budget} question "
                                       f"{record['input_index']}")
    return lines, list(exports.values())


def complete_questions(path, per_question):
    """Indices with all their records in a searches.jsonl; the file is cut back to them (a partial last question of a
    stopped run is dropped)."""
    if not path.exists():
        return set()
    lines = [l for l in path.read_text(encoding="utf8").splitlines() if l.strip()]
    whole, kept, by_index = [], set(), defaultdict(list)
    for line in lines:
        try:
            by_index[json.loads(line)["input_index"]].append(line)
        except ValueError:
            continue
    for index in sorted(by_index):
        if len(by_index[index]) == per_question:
            whole.extend(by_index[index])
            kept.add(index)
    if len(whole) != len(lines):
        write_atomic(path, "".join(l + "\n" for l in whole))
    return kept


def summary_of(path):
    """Counts of a searches.jsonl per combo and strategy (at the run budget)."""
    table = defaultdict(Counter)
    for line in path.read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        c = table[f"{r['mode']}|{r['profile']}|{r['strategy']}"]
        c["records"] += 1
        if not r["searched"]:
            c[f"skipped_{r['skip_reason']}"] += 1
            continue
        c["searched"] += 1
        c["queries"] += r["queries"]
        c["violations"] += len(r["violations"])
        c["with_violation"] += bool(r["violations"])
        c["depth_capped"] += r["space"].get("depth_capped") is not None
    return {k: dict(sorted(v.items())) for k, v in sorted(table.items())}


def run_model(corpus, model, device="cuda"):
    require_freeze()
    parse_cache.require_free(ROOT)
    rows = [(i, row) for i, row in enumerate(rows_of(corpus)) if in_sample(row["context"])]
    directory = RUNS / corpus / model
    directory.mkdir(parents=True, exist_ok=True)
    searches, states = directory / "searches.jsonl", directory / "states.jsonl"
    per_question = len(COMBOS) * len(STRATEGIES)
    done = complete_questions(searches, per_question)
    excluded = excluded_contexts(corpus, model)
    model_oracle = resources.TimedOracle(model, device)
    before = gpu_state()
    started, counts = time.time(), Counter()
    print(corpus, model, len(rows), "questions,", len(done), "done before; GPU", before, flush=True)
    with searches.open("a", encoding="utf8") as out, states.open("a", encoding="utf8") as out_states:
        for count, (index, row) in enumerate([(i, r) for i, r in rows if i not in done], 1):
            skip = digest(row["context"]) in excluded
            check = fraction(SEGMENTS_SEED, row["context"]) < SEGMENTS_SHARE
            lines, exports = question_runs(load_spaces(corpus, index), model_oracle, skip, check, counts)
            out.write("".join(l + "\n" for l in lines))
            out_states.write("".join(e + "\n" for e in exports))
            out.flush()
            out_states.flush()
            if count % 200 == 0:
                model_oracle.flush()
                parse_cache.require_free(ROOT)
                print(corpus, model, len(done) + count, round(time.time() - started, 1), flush=True)
    model_oracle.flush()
    assert complete_questions(searches, per_question) == {i for i, _ in rows}
    exports = sorted(set(l for l in states.read_text(encoding="utf8").splitlines() if l.strip()))
    write_atomic(states, "".join(l + "\n" for l in exports))
    manifest = {
        "schema": "nir3_search_run", "corpus": corpus, "model": runner.model_identity(model),
        "adapter_settings": adapter.SETTINGS, "adapter_settings_sha256": adapter.settings_sha256(),
        "device": models.device_info(device), "gpu_before": before, "input": FILES[corpus],
        "input_sha256": digest((ROOT / FILES[corpus]).read_bytes()), "questions": len(rows),
        "combos": list(SETTINGS["combos"]), "strategies": SETTINGS["strategies"], "budget": RUN_BUDGET,
        "depth_cap": CAP, "excluded_contexts": len(excluded),
        "searches_sha256": digest(searches.read_text(encoding="utf8")),
        "states_sha256": digest(states.read_text(encoding="utf8")), "states": len(exports),
        "segments_checked_this_run": counts["segments_checked"], "calls_this_run": model_oracle.calls,
        "cache_hits_this_run": model_oracle.hits, "model_seconds_this_run": round(model_oracle.model_seconds, 1),
        "load_seconds": round(model_oracle.load_seconds, 1), "seconds_this_run": round(time.time() - started, 1),
        "peak_vram_mb": runner.vram_peak(), "summary": summary_of(searches), "status": "complete"}
    write_atomic(directory / "search_run.json", json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    entry = {"kind": "run", "key": f"{corpus}|{model}", "manifest": (directory / "search_run.json").relative_to(ROOT).as_posix(),
             "searches_sha256": manifest["searches_sha256"], "states_sha256": manifest["states_sha256"],
             "questions": len(rows), "summary": manifest["summary"]}
    protocol.add_addenda([entry], "Задача 18")
    model_oracle.unload()
    return manifest


def runs(corpora=EVAL, device="cuda"):
    for corpus in corpora:
        marker = STORED / corpus / "complete.json"
        while not marker.exists():  # the build runs in its own process
            time.sleep(60)
        for model in SETTINGS["corpora"][corpus]["models"]:
            manifest = run_model(corpus, model, device)
            print(json.dumps({k: manifest[k] for k in ("corpus", "questions", "states", "seconds_this_run",
                                                       "model_seconds_this_run", "segments_checked_this_run")},
                             ensure_ascii=False), flush=True)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["spaces", "warm", "forecast", "build", "runs"])
    cli.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    cli.add_argument("--corpus", choices=ORDER, default=None, help="spaces: one corpus (default: all, in ORDER)")
    cli.add_argument("--workers", type=int, default=WORKERS)
    cli.add_argument("--limit", type=int, default=None, help="spaces: the first questions only, nothing is summarized")
    args = cli.parse_args(argv)
    if args.command == "spaces":
        for corpus in [args.corpus] if args.corpus else ORDER:
            summary = spaces(corpus, args.workers, args.limit)
            print(json.dumps({k: summary[k] for k in ("corpus", "questions", "eligible", "records_sha256",
                                                      "seconds_this_run")}, ensure_ascii=False), flush=True)
    elif args.command == "build":
        for corpus in [args.corpus] if args.corpus else list(EVAL):
            print(json.dumps(build(corpus, args.workers), ensure_ascii=False), flush=True)
    elif args.command == "runs":
        runs([args.corpus] if args.corpus else list(EVAL), models.pick_device(args.device))
    elif args.command == "warm":
        for corpus in [args.corpus] if args.corpus else list(SETTINGS["corpora"]):
            print(json.dumps(warm(corpus, args.workers), ensure_ascii=False), flush=True)
    else:
        report = forecast()
        print(json.dumps({name: {"decision": v["decision"], "hours_4": round(v["at_depth_4"]["hours"], 2),
                                 "hours_3": round(v["at_depth_3"]["hours"], 2)}
                          for name, v in report["variants"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
