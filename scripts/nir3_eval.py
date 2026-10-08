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
minimize [--corpus C] — Задача 19, GPU: every distinct violating state of every combo of every run is minimized
  (nir3/minimize.py, K_int of the protocol) on the stored space, each with its own minimizer, all the states it queried
  kept; every run with a violation is repeated from the cache (it must give its record) and its Q_min at every budget
  is the number of states the minimizations of its violations within the budget queried outside the initial segment
  (protocol §5) -> minimizations.jsonl and minimal_states.jsonl (exports) next to searches.jsonl; addenda kind
  "minimization".
transfer [--corpus C] — Задача 19, Ц6, GPU: every distinct minimal state of a corpus asked of every admitted model (its
  excluded contexts skipped); a minimal state must violate the models it was found for -> runs/<corpus>/transfer.jsonl.
analysis — Задача 19: the reading of Ц1, Ц2, Ц4 (automatic part), Ц5 and Ц6 by the rules of the protocol §8
  (nir3/reading.py) and the descriptive counts -> outputs/nir3/summary.json, reading.json, critical_chains.json
  (counts and identifiers only); Ц3 and the confirmation of Ц4 wait for the review (Задача 20).
packet — Задача 20 (protocol §9): the distinct minimal states in groups (corpus, length 1 / 2 / >= 3, DEFER step),
  the first c of every group in the order SHA-256("nir3-review" + state id), c the largest <= 100 with at most 600 new
  labels; the labels of the reviews of NIR-2 carried over for the states of depth 1 (state id = test id); the packet
  shows the question, the answers and every step as the changed sentences before and after, with the model, strategy,
  mode, profile, corpus and generator decision hidden -> outputs/nir3/eval/review/packet.jsonl, key.json (not opened
  before every label is written), labels.template.jsonl; addenda kind "review_packet".
review — Задача 20: the labels (labels.jsonl, independent false) joined with the key: Ц3 (protocol §8) and the
  confirmation of Ц4 -> review/summary.json, review/reading.json, outputs/nir3/critical_chains_confirmed.json.
conclusions — Задача 21, descriptive: how every search ends at every budget (a violation, the budget spent without one,
  the whole space queried, the strategy stopped), the cost in queries (logical by strategy, physical calls, Q_min), the
  confirmed chains with the weights of the review, the review of the minimal chains of the gains of Ц1 and the violating
  and estimated confirmed states per 100 queries of Ц2 (protocol §8, descriptive) -> outputs/nir3/conclusions.json;
  addenda kind "conclusions".
handoff — Задача 23: the 748 labelled states of the review as the regression set of the casing rule nir1 recase for
  semester 4 (41 with a casing error: step, kind, generator decision, another defect noted or not; 707 unchanged)
  -> outputs/nir3/recase_regression.json; addenda kind "recase_regression".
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
from nir3 import adapter, chain, minimize, moves as mv, parse_cache, profiles, reading, search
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
        with multiprocessing.Pool(workers, initializer=init_worker) as pool, \
                path.open("a", encoding="utf8", newline="\n") as out:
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
    with searches.open("a", encoding="utf8", newline="\n") as out, \
            states.open("a", encoding="utf8", newline="\n") as out_states:  # LF (PLAN_REVIEW_FIXES.md, Задача 4)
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


# ---- Задача 19: minimization of every violation (protocol §5) -----------------------------------------------------

def restore(space, profile, parse, second):
    """A stored space ready to build new states (minimization re-derives moves on the states of R2)."""
    space.parse, space.enumerators = parse, (search.sentence_moves(profile, second),)
    return space


def records_by_question(path):
    """[(input_index, [records])] of a searches.jsonl, in the order of the file."""
    current, records = None, []
    with path.open(encoding="utf8") as lines:
        for line in lines:
            record = json.loads(line)
            if record["input_index"] != current and records:
                yield current, records
                records = []
            current = record["input_index"]
            records.append(record)
    if records:
        yield current, records


def done_minimized(path):
    """Questions of a minimizations.jsonl closed by their "done" line; the file is cut back to them."""
    if not path.exists():
        return set()
    lines = [l for l in path.read_text(encoding="utf8").splitlines() if l.strip()]
    done, kept, pending = set(), [], []
    for line in lines:
        try:
            item = json.loads(line)
        except ValueError:
            break
        pending.append(line)
        if item["type"] == "done":
            done.add(item["input_index"])
            kept.extend(pending)
            pending = []
    if len(kept) != len(lines):
        write_atomic(path, "".join(l + "\n" for l in kept))
    return done


def minimize_question(corpus, model, index, records, model_oracle, parse, second, skip):
    """(minimization lines, minimal state exports) of one question: every distinct violating state of every combo is
    minimized with its own minimizer (all its queried states kept); Q_min of every run with a violation at every
    budget from the run repeated (from the cache: the same record) and the states its minimizations queried."""
    stored = load_spaces(corpus, index)
    by_combo = defaultdict(list)
    for record in records:
        by_combo[f"{record['mode']}|{record['profile']}"].append(record)
    lines, exports = [], {}
    for key, runs_ in by_combo.items():
        if not any(r["violations"] for r in runs_):
            continue
        mode, profile = key.split("|")
        space = restore(stored[key], profile, parse, second)
        queried = {}
        for record in runs_:
            for violation in record["violations"]:
                state_id = violation["state_id"]
                if state_id in queried:
                    continue
                minimizer = minimize.Minimizer(space, model_oracle, set(), SETTINGS["k_int"])
                result, export = minimizer.minimize(space.representative[state_id])
                queried[state_id] = minimizer.asked
                lines.append(canonical({"type": "min", "corpus": corpus, "model": model, "input_index": index,
                                        "combo": key, "context_cluster": record["context_cluster"], **result,
                                        "queried": minimizer.asked}))
                exports.setdefault((key, result["minimal"]["state_id"]), canonical(export))
        for record in runs_:
            if not record["violations"]:
                continue
            again, _, order = search.run(space, model_oracle, record["strategy"], params_of(record["strategy"]),
                                         RUN_BUDGET, excluded=skip)
            q_min = {}
            for budget in BUDGETS:
                asked = set()
                for violation in record["violations"]:
                    if violation["query_index"] <= budget:
                        asked.update(queried[violation["state_id"]])
                q_min[str(budget)] = len(asked - set(order[:budget]))
            lines.append(canonical({"type": "qmin", "input_index": index, "combo": key, "strategy": record["strategy"],
                                    "q_min": q_min, "record_same": canonical(again) == canonical(record)}))
    lines.append(canonical({"type": "done", "input_index": index}))
    return lines, list(exports.values())


def minimize_model(corpus, model, device="cuda"):
    require_freeze()
    parse_cache.require_free(ROOT)
    directory = RUNS / corpus / model
    out, out_states = directory / "minimizations.jsonl", directory / "minimal_states.jsonl"
    done = done_minimized(out)
    excluded = excluded_contexts(corpus, model)
    contexts = {i: row["context"] for i, row in enumerate(rows_of(corpus))}
    model_oracle = resources.TimedOracle(model, device)
    parse, second = mv.parser(), profiles.SecondParser()
    started, count, calls = time.time(), 0, Counter()
    print(corpus, model, "minimize,", len(done), "questions done before; GPU", gpu_state(), flush=True)
    with out.open("a", encoding="utf8", newline="\n") as lines_out, \
            out_states.open("a", encoding="utf8", newline="\n") as states_out:  # LF (PLAN_REVIEW_FIXES.md)
        for index, records in records_by_question(directory / "searches.jsonl"):
            if index in done or not any(r["violations"] for r in records):
                continue
            skip = digest(contexts[index]) in excluded
            lines, exports = minimize_question(corpus, model, index, records, model_oracle, parse, second, skip)
            lines_out.write("".join(l + "\n" for l in lines))
            states_out.write("".join(e + "\n" for e in exports))
            lines_out.flush()
            states_out.flush()
            count += 1
            if count % 100 == 0:
                model_oracle.flush()
                parse_cache.require_free(ROOT)
                print(corpus, model, "minimized questions", len(done) + count, round(time.time() - started, 1), flush=True)
    model_oracle.flush()
    exports = sorted(set(l for l in out_states.read_text(encoding="utf8").splitlines() if l.strip()))
    write_atomic(out_states, "".join(l + "\n" for l in exports))
    items = [json.loads(l) for l in out.read_text(encoding="utf8").splitlines() if l.strip()]
    mins = [i for i in items if i["type"] == "min"]
    qmins = [i for i in items if i["type"] == "qmin"]
    entry = {"kind": "minimization", "key": f"{corpus}|{model}",
             "minimizations_sha256": digest(out.read_text(encoding="utf8")),
             "minimal_states_sha256": digest(out_states.read_text(encoding="utf8")),
             "questions": len({i["input_index"] for i in mins}), "minimizations": len(mins),
             "minimal_states": len(exports), "classes": dict(Counter(i["class"] for i in mins)),
             "lengths": dict(sorted(Counter(str(i["minimal"]["length"]) for i in mins).items())),
             "recertified": sum(i["recertified"] for i in mins),
             "records_repeated": len(qmins), "records_same": sum(i["record_same"] for i in qmins),
             "seconds_this_run": round(time.time() - started, 1), "calls_this_run": model_oracle.calls,
             "model_seconds_this_run": round(model_oracle.model_seconds, 1)}
    if entry["records_same"] != entry["records_repeated"]:
        raise RuntimeError(f"{corpus} {model}: a repeated search differs from its record")
    protocol.add_addenda([entry], "Задача 19")
    model_oracle.unload()
    return entry


def registered(kind):
    document = json.loads(protocol.MANIFEST.read_text(encoding="utf8"))
    return {e["key"] for e in document["addenda"] if e.get("kind") == kind}


def minimize_all(corpora=EVAL, device="cuda"):
    for corpus in corpora:
        for model in SETTINGS["corpora"][corpus]["models"]:
            if f"{corpus}|{model}" in registered("minimization"):  # finished and registered before
                continue
            print(json.dumps(minimize_model(corpus, model, device), ensure_ascii=False), flush=True)


# ---- Задача 19: transfer of the minimal chains between models (Ц6) ------------------------------------------------

def minimal_states_of(corpus):
    """{state_id: (input_index, row)} and {state_id: {(model, combo)}} of the distinct minimal states of a corpus."""
    states, found = {}, defaultdict(set)
    for model in SETTINGS["corpora"][corpus]["models"]:
        path = RUNS / corpus / model / "minimal_states.jsonl"
        for line in path.read_text(encoding="utf8").splitlines():
            export = json.loads(line)
            state_id = export["chain"]["state_id"]
            row = {"context": export["context"], "question": export["question"], "answers": export["answers"]}
            states.setdefault(state_id, (export["input_index"], row))
            found[state_id].add((model, f"{export['chain']['mode']}|{export['chain']['profile']}"))
    return states, found


def transfer(corpus, device="cuda"):
    """Every distinct minimal state of the corpus asked of every admitted model (its excluded contexts skipped)
    -> outputs/nir3/eval/runs/<corpus>/transfer.jsonl; addenda kind "transfer"."""
    require_freeze()
    states, found = minimal_states_of(corpus)
    contexts = {i: row["context"] for i, row in enumerate(rows_of(corpus))}
    answers = defaultdict(dict)
    started, calls = time.time(), {}
    for model in SETTINGS["corpora"][corpus]["models"]:
        excluded = excluded_contexts(corpus, model)
        model_oracle = resources.TimedOracle(model, device)
        items = [(sid, row) for sid, (index, row) in sorted(states.items()) if digest(contexts[index]) not in excluded]
        for (sid, _), entry in zip(items, model_oracle.ask([row for _, row in items])):
            answers[sid][model] = {"correct": entry["correct"], "em": entry["em"], "f1": entry["f1"]}
        model_oracle.flush()
        calls[model] = model_oracle.calls
        model_oracle.unload()
    lines = []
    for sid, (index, _) in sorted(states.items()):
        own = {m for m, _ in found[sid]}
        if any(answers[sid][m]["correct"] for m in own if m in answers[sid]):
            raise RuntimeError(f"{corpus} {sid}: a minimal state does not violate its own model")
        lines.append(canonical({"state_id": sid, "input_index": index, "context_cluster": digest(contexts[index]),
                                "found_by": sorted(f"{m}|{c}" for m, c in found[sid]), "answers": answers[sid]}))
    path = RUNS / corpus / "transfer.jsonl"
    text = "".join(l + "\n" for l in lines)
    write_atomic(path, text)
    entry = {"kind": "transfer", "key": corpus, "sha256": digest(text), "minimal_states": len(lines),
             "calls": calls, "seconds_this_run": round(time.time() - started, 1)}
    protocol.add_addenda([entry], "Задача 19")
    return entry


# ---- Задача 19: the automatic reading (protocol §8; Ц3 waits for the review of Задача 20) --------------------------

def compact_runs(path):
    """{(combo, strategy): {index: run}} of a searches.jsonl; run — searched, source_correct, queries, query indices
    and depths of the violations, complete, depth_capped, queries_by_depth, divergences."""
    runs_ = defaultdict(dict)
    with path.open(encoding="utf8") as lines:
        for line in lines:
            r = json.loads(line)
            runs_[(f"{r['mode']}|{r['profile']}", r["strategy"])][r["input_index"]] = {
                "searched": r["searched"], "source_correct": r["source_correct"], "skip": r["skip_reason"],
                "queries": r["queries"], "q": [v["query_index"] for v in r["violations"]],
                "d": [v["depth"] for v in r["violations"]], "complete": r["space"]["complete"],
                "capped": r["space"].get("depth_capped"), "by_depth": r["queries_by_depth"],
                "divergence": [v["divergence"] for v in r["violations"]]}
    return runs_


def success(run, budget):
    return any(q <= budget for q in run["q"])


def first_query(run, budget):
    found = [q for q in run["q"] if q <= budget]
    return min(found) if found else budget + 1


def share_comparison(boot, questions, cluster, flag_a, flag_b):
    """Shares of questions with an event under a and b, their paired difference and the verdict."""
    den = boot.vector((cluster[i], 1.0) for i in questions)
    num_a = boot.vector((cluster[i], float(flag_a(i))) for i in questions)
    num_b = boot.vector((cluster[i], float(flag_b(i))) for i in questions)
    a, b = boot.ratio(num_a, den), boot.ratio(num_b, den)
    difference = boot.paired(num_a, num_b, den)
    return {"questions": len(questions), "a": a, "b": b, "difference": difference,
            "verdict": reading.share_verdict(a, b, difference, len(questions))}


def mean_comparison(boot, questions, cluster, value_a, value_b):
    den = boot.vector((cluster[i], 1.0) for i in questions)
    num_a = boot.vector((cluster[i], float(value_a(i))) for i in questions)
    num_b = boot.vector((cluster[i], float(value_b(i))) for i in questions)
    difference = boot.paired(num_a, num_b, den)
    return {"questions": len(questions), "mean_a": reading.value(num_a.sum(), den.sum()),
            "mean_b": reading.value(num_b.sum(), den.sum()), "difference": difference,
            "verdict": reading.mean_verdict(difference, len(questions))}


def corpus_data(corpus):
    rows = rows_of(corpus)
    cluster = {i: digest(row["context"]) for i, row in enumerate(rows)}
    spaces_ = {r["input_index"]: r["combos"] for r in done_of(OUTPUT / "spaces" / f"{corpus}.jsonl").values()}
    models_ = SETTINGS["corpora"][corpus]["models"]
    runs_ = {m: compact_runs(RUNS / corpus / m / "searches.jsonl") for m in models_}
    mins = {}
    for m in models_:
        for line in (RUNS / corpus / m / "minimizations.jsonl").read_text(encoding="utf8").splitlines():
            item = json.loads(line)
            if item["type"] in ("min", "qmin"):
                mins.setdefault(m, []).append(item)
    transfer_ = [json.loads(l) for l in (RUNS / corpus / "transfer.jsonl").read_text(encoding="utf8").splitlines()]
    return {"rows": rows, "cluster": cluster, "spaces": spaces_, "models": models_, "runs": runs_, "mins": mins,
            "transfer": transfer_, "boot": reading.Bootstrap(cluster.values())}


def read_c1(data, combo, budgets=BUDGETS):
    """Ц1 for one combo: the chain questions of each model, every chain strategy against S0 at every budget; the
    protocol comparison (the named best strategy at the budget of Ц1) per model and by the majority rule."""
    cluster, boot = data["cluster"], data["boot"]
    best = SETTINGS["reading"]["c1_best_chain_strategy"].get(combo)
    main_budget = SETTINGS["reading"]["c1_budget"]
    per_model = {}
    for m in data["models"]:
        runs_ = data["runs"][m]
        s0 = runs_[(combo, "S0")]
        chain_q = [i for i, r in s0.items() if r["searched"] and data["spaces"][i][combo]["layers"][1] > 0]
        searched = sum(r["searched"] for r in s0.values())
        part = {"searched": searched, "chain_questions": len(chain_q), "comparisons": {}}
        for strategy in ("S1", "S2", "S3", "S4"):
            other = runs_[(combo, strategy)]
            for budget in budgets:
                part["comparisons"][f"{strategy}|{budget}"] = {
                    **share_comparison(boot, chain_q, cluster, lambda i: success(s0[i], budget),
                                       lambda i, b=budget: success(other[i], b)),
                    "only_beyond_depth_1": sum(success(other[i], budget) and s0[i]["complete"] and not s0[i]["q"]
                                               for i in chain_q)}
        if best:
            part["protocol"] = {"strategy": best, "budget": main_budget,
                                **part["comparisons"][f"{best}|{main_budget}"]}
        per_model[m] = part
    result = {"combo": combo, "best_chain_strategy": best, "budget": main_budget, "per_model": per_model}
    if best:
        verdicts = {m: p["protocol"]["verdict"] for m, p in per_model.items()}
        result["verdicts"] = verdicts
        result["corpus_verdict"] = reading.majority(verdicts.values())
    return result


def read_c2(data, combo):
    """Ц2 for one combo: S4 and S3 against S1 on the questions whose space exceeds the budget (measure 1, verdict by the
    majority rule at the budget of Ц2) and the queries to the first violation where the full traversal finds one."""
    cluster, boot = data["cluster"], data["boot"]
    main_budget = SETTINGS["reading"]["c2_budget"]
    result = {"combo": combo, "budget": main_budget, "comparisons": {}}
    for directed, base in SETTINGS["reading"]["c2_comparisons"]:
        name = f"{directed} - {base}"
        per_model = {}
        for m in data["models"]:
            runs_ = data["runs"][m]
            a, b, s2 = runs_[(combo, base)], runs_[(combo, directed)], runs_[(combo, "S2")]
            size = {i: sum(data["spaces"][i][combo]["layers"]) for i in a}
            searched = [i for i, r in a.items() if r["searched"]]
            part = {"searched": len(searched), "budgets": {}}
            for budget in BUDGETS:
                over = [i for i in searched if size[i] > budget]
                within = [i for i in searched if size[i] <= budget and s2[i]["q"]]
                part["budgets"][str(budget)] = {
                    "over_budget": share_comparison(boot, over, cluster, lambda i, x=budget: success(a[i], x),
                                                    lambda i, x=budget: success(b[i], x)),
                    "over_budget_share": reading.value(len(over), len(searched)),
                    "queries_to_first": mean_comparison(boot, within, cluster,
                                                        lambda i, x=budget: first_query(b[i], x),
                                                        lambda i, x=budget: first_query(a[i], x))}
            part["verdict"] = part["budgets"][str(main_budget)]["over_budget"]["verdict"]
            per_model[m] = part
        result["comparisons"][name] = {"per_model": per_model,
                                       "corpus_verdict": reading.majority(p["verdict"] for p in per_model.values())}
    return result


def minimal_chains(data, combo=None):
    """Distinct minimal chains (by minimal state) of a corpus, optionally of one combo."""
    chains = {}
    for m, items in data["mins"].items():
        for item in items:
            if item["type"] != "min" or (combo and item["combo"] != combo):
                continue
            minimal = item["minimal"]
            entry = chains.setdefault(minimal["state_id"], {
                "state_id": minimal["state_id"], "input_index": item["input_index"],
                "context_cluster": item["context_cluster"], "length": minimal["length"], "class": item["class"],
                "fully_checked": item["fully_checked"], "families": minimal["families"],
                "positions": minimal["positions"], "divergence": minimal["divergence"], "recertified": item["recertified"],
                "found_by": set(), "combos": set()})
            entry["found_by"].add(m)
            entry["combos"].add(item["combo"])
    return chains


def read_c4(data, combo):
    boot = data["boot"]
    chains = minimal_chains(data, combo)
    chain_questions = {i for i, s in data["spaces"].items() if s[combo]["layers"][1] > 0}
    def describe(selected):
        den = boot.vector((c["context_cluster"], 1.0) for c in selected)
        num = boot.vector((c["context_cluster"], float(c["class"] == "interaction")) for c in selected)
        return {"chains": len(selected), "lengths": dict(sorted(Counter(str(c["length"]) for c in selected).items())),
                "interaction": sum(c["class"] == "interaction" for c in selected),
                "interaction_fully_checked": sum(c["class"] == "interaction" and bool(c["fully_checked"])
                                                 for c in selected),
                "interaction_share": boot.ratio(num, den) if selected else None,
                "families": dict(Counter("+".join(c["families"]) for c in selected).most_common(15))}
    every = list(chains.values())
    on_chain_questions = [c for c in every if c["input_index"] in chain_questions]
    per_model = {m: describe([c for c in every if m in c["found_by"]]) for m in data["models"]}
    found = sum(c["class"] == "interaction" for c in every)
    return {"combo": combo, "all": describe(every), "chain_questions": describe(on_chain_questions),
            "per_model": per_model,
            "automatic": "interaction chains found" if found else "no interaction chain found at the budgets",
            "verdict": "pending review (Задача 20)"}


def read_c6(data, combo):
    """Ц6 for one combo: per recipient model, the share of the minimal states found for other models in this combo
    that violate it (its source correct, context not excluded) against its violation share on the states of the same
    depth asked by its S2 at the run budget in this combo."""
    import numpy as np
    boot, models_ = data["boot"], data["models"]
    cluster = data["cluster"]
    chains = minimal_chains(data, combo)
    by_state = {t["state_id"]: t for t in data["transfer"]}
    per_model = {}
    for recipient in models_:
        s2 = data["runs"][recipient][(combo, "S2")]
        asked_depths = {int(d) for r in s2.values() if r["searched"] for d, k in r["by_depth"].items() if k}
        pairs = []  # (context, depth, violated); depths the recipient's S2 never asked have no baseline
        for chain_ in chains.values():
            sources = chain_["found_by"] - {recipient}
            answer = by_state[chain_["state_id"]]["answers"].get(recipient)
            run = s2.get(chain_["input_index"])
            if not sources or answer is None or run is None or not run["source_correct"]                     or chain_["length"] not in asked_depths:
                continue
            for _ in sources:
                pairs.append((chain_["context_cluster"], chain_["length"], not answer["correct"]))
        depths = sorted({d for _, d, _ in pairs})
        n = boot.vector((c, 1.0) for c, _, _ in pairs)
        t = boot.vector((c, float(v)) for c, _, v in pairs)
        rates, weights = {}, {}
        for d in depths:
            q = boot.vector((cluster[i], float(r["by_depth"].get(str(d), 0))) for i, r in s2.items() if r["searched"])
            v = boot.vector((cluster[i], float(sum(x == d for x in r["d"]))) for i, r in s2.items() if r["searched"])
            rates[d] = (q, v)
            weights[d] = boot.vector((c, 1.0) for c, dd, _ in pairs if dd == d)
        if not pairs:
            per_model[recipient] = {"pairs": 0, "verdict": "insufficient_data"}
            continue
        w = boot.weights
        with np.errstate(divide="ignore", invalid="ignore"):
            transfer_draws = (w @ t) / (w @ n)
            baseline_draws = sum(((w @ rates[d][1]) / (w @ rates[d][0])) * (w @ weights[d]) for d in depths) / (w @ n)
        point_t = t.sum() / n.sum()
        point_b = sum((rates[d][1].sum() / rates[d][0].sum()) * weights[d].sum() for d in depths
                      if rates[d][0].sum()) / n.sum()
        difference = {"value": round(float(point_t - point_b), reading.DIGITS),
                      "ci95": reading.interval(transfer_draws - baseline_draws)}
        transfers = int(t.sum())
        # the small-events rule of the protocol (§8, the rule of the extension of NIR-2; REVIEW.md, finding 10,
        # PLAN_REVIEW_FIXES.md Задача 18): a side with fewer than 5 events is read by its Wilson interval against the
        # bootstrap bound of the other side; the baseline side — the violations of the recipient's S2 on the states
        # it asked at the depths of the pairs, pooled over these depths
        baseline = {"events": float(sum(rates[d][1].sum() for d in depths)),
                    "n": int(sum(rates[d][0].sum() for d in depths)), "ci95": reading.interval(baseline_draws)}
        transfer = {"events": float(transfers), "n": int(n.sum()), "ci95": reading.interval(transfer_draws)}
        verdict = reading.share_verdict(baseline, transfer, difference, len(pairs))
        per_model[recipient] = {"pairs": len(pairs), "transfers": transfers,
                                "transfer_share": {"value": reading.value(t.sum(), n.sum()),
                                                   "ci95": reading.interval(transfer_draws)},
                                "baseline_share": round(float(point_b), reading.DIGITS),
                                "difference": difference, "verdict": verdict}
    return {"combo": combo, "per_model": per_model,
            "corpus_verdict": reading.majority(p["verdict"] for p in per_model.values())}


def read_c5(corpus):
    summary = json.loads((OUTPUT / "spaces" / f"{corpus}.json").read_text(encoding="utf8"))
    result, ok = {}, True
    for combo, part in summary["combos"].items():
        states = part["by_depth"][str(DEPTH)]["states"]["total"]
        if combo.startswith("R1"):
            naive_, admitted_ = part["naive_sequences"][DEPTH - 1], part["admitted_sequences"][DEPTH - 1]
            factors = {"admission": reading.value(naive_, admitted_), "canonicalization": reading.value(admitted_, states),
                       "total": reading.value(naive_, states)}
            entry = {"naive_sequences": naive_, "admitted_sequences": admitted_, "states": states, "factors": factors}
        else:
            paths = sum(part["by_depth"][str(d)]["sequences"] for d in range(1, DEPTH + 1))
            factors = {"admission": reading.value(part["candidates_with_answers"], part["admitted_candidates"]),
                       "canonicalization": reading.value(paths, states)}
            entry = {"candidates_with_answers": part["candidates_with_answers"],
                     "admitted_candidates": part["admitted_candidates"], "paths": paths, "states": states,
                     "merged": part["expansion_counts"].get("merged", 0), "factors": factors}
        ok = ok and all(f is not None and f > 1 for f in factors.values())
        result[combo] = entry
    return {"combos": result, "both_factors_above_1": ok}


def descriptive(data):
    """Counts without a verdict: searched questions, violations by strategy at every budget, depth 4 against 3, capped
    spaces, divergence types, Q_min and the full cost."""
    out = {}
    for m in data["models"]:
        runs_ = data["runs"][m]
        part = {}
        for (combo, strategy), by_index in sorted(runs_.items()):
            searched = [r for r in by_index.values() if r["searched"]]
            entry = {"searched": len(searched),
                     "with_violation": {str(b): sum(success(r, b) for r in searched) for b in BUDGETS},
                     "queries": {str(b): sum(min(b, r["queries"]) for r in searched) for b in BUDGETS},
                     "depth_capped": sum(r["capped"] is not None for r in searched)}
            if strategy == "S2":
                uncapped = [r for r in searched if r["capped"] is None]
                entry["only_at_depth_4"] = sum(bool(r["d"]) and min(r["d"]) == 4 for r in uncapped)
                entry["divergence"] = dict(Counter(x for r in searched for x in r["divergence"]))
            part[f"{combo}|{strategy}"] = entry
        qmin = Counter()
        for item in data["mins"].get(m, []):
            if item["type"] == "qmin":
                for b, v in item["q_min"].items():
                    qmin[f"{item['combo']}|{item['strategy']}|{b}"] += v
        out[m] = {"runs": part, "q_min": dict(sorted(qmin.items())),
                  "sources": sum(r["source_correct"] is not None for r in runs_[("R1|P-base", "S0")].values())}
    return out


def analysis(path_summary=ROOT / "outputs/nir3/summary.json", path_reading=ROOT / "outputs/nir3/reading.json",
             path_chains=ROOT / "outputs/nir3/critical_chains.json"):
    require_freeze()
    main_combo, second_combo = SETTINGS["main_combo"], SETTINGS["second_combo"]
    summary, readings, chains_out = {"schema": "nir3_summary", "corpora": {}}, {"schema": "nir3_reading", "corpora": {}}, []
    for corpus in EVAL:
        data = corpus_data(corpus)
        combos = [f"{m}|{p}" for m, p in COMBOS]
        readings["corpora"][corpus] = {
            "c1": {c: read_c1(data, c) for c in (main_combo, second_combo)},
            "c2": {c: read_c2(data, c) for c in (main_combo, second_combo)},
            "c3": "pending review (Задача 20)",
            "c4": {c: read_c4(data, c) for c in combos},
            "c5": read_c5(corpus),
            "c6": {c: read_c6(data, c) for c in (main_combo, second_combo)}}
        summary["corpora"][corpus] = {"descriptive": descriptive(data),
                                      "c1_other_combos": {c: read_c1(data, c, budgets=(16,)) for c in combos
                                                          if c not in (main_combo, second_combo)}}
        transfer_ = {t["state_id"]: t for t in data["transfer"]}
        for chain_ in minimal_chains(data).values():
            answers = transfer_[chain_["state_id"]]["answers"]
            chains_out.append({**chain_, "corpus": corpus, "found_by": sorted(chain_["found_by"]),
                               "combos": sorted(chain_["combos"]),
                               "violates": sorted(m for m, a in answers.items() if not a["correct"]),
                               "asked": sorted(answers)})
        print(corpus, "read", flush=True)
    main = readings["corpora"][SETTINGS["reading"]["main_corpus"]]
    readings["verdicts"] = {
        "c1": {"main": main["c1"][main_combo]["corpus_verdict"], "second": main["c1"][second_combo]["corpus_verdict"],
               "transfer_checks": {c: {k: v["corpus_verdict"] for k, v in r["c1"].items()}
                                   for c, r in readings["corpora"].items()}},
        "c2": {name: {"main": main["c2"][main_combo]["comparisons"][name]["corpus_verdict"],
                      "second": main["c2"][second_combo]["comparisons"][name]["corpus_verdict"]}
               for name in main["c2"][main_combo]["comparisons"]},
        "c3": "pending review (Задача 20)",
        "c4": "pending review (Задача 20)",
        "c5": all(r["c5"]["both_factors_above_1"] for r in readings["corpora"].values()),
        "c6": {"main": main["c6"][main_combo]["corpus_verdict"], "second": main["c6"][second_combo]["corpus_verdict"]}}
    chains_out.sort(key=lambda c: (c["corpus"], c["input_index"], c["state_id"]))
    for path, document in ((path_summary, summary), (path_reading, readings),
                           (path_chains, {"schema": "nir3_critical_chains", "chains": chains_out})):
        write_atomic(path, json.dumps(document, ensure_ascii=False, indent=1, default=sorted) + "\n")
    entry = {"kind": "analysis", "key": "Задача 19",
             **{name: digest(path.read_text(encoding="utf8")) for name, path in (
                 ("summary_sha256", path_summary), ("reading_sha256", path_reading), ("chains_sha256", path_chains))},
             "verdicts": readings["verdicts"], "critical_chains": len(chains_out)}
    protocol.add_addenda([entry], "Задача 19")
    return readings["verdicts"]


# ---- Задача 20: the review of the minimal chains (protocol §9) ------------------------------------------------------

REVIEW = OUTPUT / "review"
REVIEW_SEED = SETTINGS["review"]["order_seed"]
CAP_TOP, NEW_LIMIT = SETTINGS["review"]["cap_per_group"], SETTINGS["review"]["new_labels_limit"]
NIR2_REVIEWS = (ROOT / "outputs/nir2/eval/review", ROOT / "outputs/nir2/extension/review")
PRIOR_LABELS = {"model_error": ("sound", None), "transformation_defect": ("defective_move", 1),
                "source_defect": ("source_defect", None), "ambiguous": ("ambiguous", None)}
LABELS = ("sound", "defective_move", "source_defect", "ambiguous")
FALSE_ALARM = ("defective_move", "source_defect")


def review_items():
    """{(corpus, state_id): item} of the distinct minimal states with what the review and Ц3 need (no texts)."""
    items = {}
    for corpus in EVAL:
        for model in SETTINGS["corpora"][corpus]["models"]:
            directory = RUNS / corpus / model
            statuses = {}
            for line in (directory / "minimal_states.jsonl").read_text(encoding="utf8").splitlines():
                export = json.loads(line)
                statuses[export["chain"]["state_id"]] = [m.get("generator_status", m["status"])
                                                         for m in export["chain"]["moves"]]
            for line in (directory / "minimizations.jsonl").read_text(encoding="utf8").splitlines():
                record = json.loads(line)
                if record["type"] != "min":
                    continue
                minimal = record["minimal"]
                item = items.setdefault((corpus, minimal["state_id"]), {
                    "corpus": corpus, "state_id": minimal["state_id"], "input_index": record["input_index"],
                    "context_cluster": record["context_cluster"], "length": minimal["length"], "class": record["class"],
                    "fully_checked": record["fully_checked"], "families": minimal["families"],
                    "generator_statuses": statuses[minimal["state_id"]], "found": set(), "origin": None})
                item["found"].add((model, record["combo"]))
                origin = (model, record["combo"], record["violation_state_id"], tuple(minimal["indices"]))
                if item["origin"] is None or origin < item["origin"]:
                    item["origin"] = origin
    for item in items.values():
        item["defer_step"] = "DEFER" in item["generator_statuses"]
        item["group"] = f"{item['corpus']}|{min(item['length'], 3)}{'+' if item['length'] >= 3 else ''}|" \
                        f"{'defer' if item['defer_step'] else 'no_defer'}"
    return items


def prior_labels():
    """{state_id (= NIR-2 test_id): (label, move, source)} of the reviews of NIR-2 (main experiment and extension)."""
    prior = {}
    for directory in NIR2_REVIEWS:
        key = json.loads((directory / "key.json").read_text(encoding="utf8"))
        reviews = json.loads((directory / "reviews.json").read_text(encoding="utf8"))["reviews"]
        for test_id, test in key["tests"].items():
            if test["review_item"]:
                label, source = reviews[test["review_item"]]["label"], f"{directory.relative_to(ROOT).as_posix()}#{test['review_item']}"
            elif test["prior"]:
                label, source = test["prior"]["label"], test["prior"]["from"]
            else:
                continue
            prior.setdefault(test_id, (*PRIOR_LABELS[label], source))
    return prior


def selection(items, prior):
    """The cap of the protocol §9 and the selected items: the first c of every group in hash order, c the largest
    integer <= CAP_TOP with at most NEW_LIMIT selected items without a prior label."""
    groups = defaultdict(list)
    for key, item in items.items():
        groups[item["group"]].append(key)
    for keys in groups.values():
        keys.sort(key=lambda k: digest(REVIEW_SEED + "\n" + k[1]))
    new = lambda c: sum(items[k]["length"] > 1 or k[1] not in prior for keys in groups.values() for k in keys[:c])
    cap = max(c for c in range(CAP_TOP + 1) if new(c) <= NEW_LIMIT)
    chosen = {g: keys[:cap] for g, keys in groups.items()}
    return cap, groups, chosen, new(cap)


def changed_sentences(parse, before, after):
    """(sentences of `before`, sentences of `after`) that contain the changed region."""
    p = 0
    while p < min(len(before), len(after)) and before[p] == after[p]:
        p += 1
    s = 0
    while s < min(len(before), len(after)) - p and before[-1 - s] == after[-1 - s]:
        s += 1
    def around(text, start, end):
        spans = [(x["start"], x["stop"]) for x in parse.parse(text)["sentences"]]
        inside = [(a, b) for a, b in spans if a < max(end, start + 1) and b > start] or \
                 [min(spans, key=lambda ab: abs(ab[0] - start))]
        return text[inside[0][0]:inside[-1][1]]
    return around(before, p, len(before) - s), around(after, p, len(after) - s)


def answer_sentence(parse, text, start):
    for sentence in parse.parse(text)["sentences"]:
        if sentence["start"] <= start < sentence["stop"]:
            return text[sentence["start"]:sentence["stop"]]
    return None


def packet_item(item, number, parse, second):
    """The view of one minimal chain: question, answers, every step as the changed sentences before and after."""
    model, combo, violation_state, indices = item["origin"]
    mode, profile = combo.split("|")
    space = restore(load_spaces(item["corpus"], item["input_index"])[combo], profile, parse, second)
    chain_ = minimize.Chain(space, space.representative[violation_state])
    builder = minimize.Minimizer(space, None, set())
    states = [space.root] + [builder.build(chain_, list(indices[:j])) for j in range(1, len(indices) + 1)]
    assert states[-1].state_id == item["state_id"]
    steps = []
    for before, after in zip(states, states[1:]):
        b, a = changed_sentences(parse, before.context, after.context)
        steps.append({"before": b, "after": a})
    source, final = states[0], states[-1]
    return {"item": number, "question": source.source["question"],
            "gold_before": list(source.source["answers"]["text"]), "gold_after": final.answers()["text"],
            "answer_sentence_before": answer_sentence(parse, source.context, source.source["answers"]["answer_start"][0]),
            "answer_sentence_after": answer_sentence(parse, final.context, final.answers()["answer_start"][0]),
            "steps": steps}


def packet(directory=REVIEW):
    """The review packet of the protocol §9 -> review/packet.jsonl (texts, the hidden fields left out), key.json (the
    hidden part), labels.template.jsonl; addenda kind "review_packet"."""
    require_freeze()
    if (directory / "packet.jsonl").exists():
        raise SystemExit("the packet exists; it is built once")
    items, prior = review_items(), prior_labels()
    cap, groups, chosen, new = selection(items, prior)
    parse, second = mv.parser(), profiles.SecondParser()
    selected = [k for keys in chosen.values() for k in keys]
    to_label = sorted((k for k in selected if items[k]["length"] > 1 or k[1] not in prior),
                      key=lambda k: digest("nir3-review-packet\n" + k[0] + "\n" + k[1]))
    numbers = {k: f"N{n + 1:04d}" for n, k in enumerate(to_label)}
    lines = [canonical(packet_item(items[k], numbers[k], parse, second)) for k in to_label]
    directory.mkdir(parents=True, exist_ok=True)
    text = "".join(l + "\n" for l in lines)
    write_atomic(directory / "packet.jsonl", text)
    key = {"schema": "nir3_review_key", "protocol": "research/nir3_protocol.md §9", "seed": REVIEW_SEED, "cap": cap,
           "new_labels": new, "packet_sha256": digest(text),
           "groups": {g: {"items": len(keys), "selected": len(chosen[g]),
                          "inclusion_probability": round(len(chosen[g]) / len(keys), 6)} for g, keys in sorted(groups.items())},
           "items": [{**{k: v for k, v in items[key_].items() if k not in ("found", "origin")},
                      "found": sorted(f"{m}|{c}" for m, c in items[key_]["found"]),
                      "selected": key_ in set(selected), "review_item": numbers.get(key_),
                      "prior": (list(prior[key_[1]]) if items[key_]["length"] == 1 and key_[1] in prior
                                and key_ in set(selected) else None)}
                     for key_ in sorted(items)]}
    write_atomic(directory / "key.json", json.dumps(key, ensure_ascii=False, indent=1) + "\n")
    template = "".join(canonical({"item": numbers[k], "label": None, "move": None, "note": "", "independent": False,
                                  "packet_sha256": key["packet_sha256"]}) + "\n" for k in to_label)
    write_atomic(directory / "labels.template.jsonl", template)
    entry = {"kind": "review_packet", "key": "Задача 20", "cap": cap, "new_labels": new,
             "items": len(items), "selected": len(selected), "packet_sha256": key["packet_sha256"],
             "key_sha256": digest((directory / "key.json").read_text(encoding="utf8")),
             "groups": {g: v for g, v in key["groups"].items()}}
    protocol.add_addenda([entry], "Задача 20")
    return entry


def read_labels(directory, key):
    """{review item: (label, move)} of labels.jsonl, checked against the packet: every item once, a known label, the
    number of a step for a defective move, independent false, the packet hash."""
    packet_ = [json.loads(l) for l in (directory / "packet.jsonl").read_text(encoding="utf8").splitlines()]
    if digest((directory / "packet.jsonl").read_text(encoding="utf8")) != key["packet_sha256"]:
        raise SystemExit("the packet changed after the key")
    steps = {p["item"]: len(p["steps"]) for p in packet_}
    labels = {}
    for line in (directory / "labels.jsonl").read_text(encoding="utf8").splitlines():
        label = json.loads(line)
        item = label["item"]
        if item in labels or item not in steps:
            raise SystemExit(f"label of an unknown or repeated item {item}")
        if label["label"] not in LABELS or label["independent"] is not False or \
                label["packet_sha256"] != key["packet_sha256"]:
            raise SystemExit(f"bad label {item}")
        if label["label"] == "defective_move" and not (isinstance(label["move"], int) and 1 <= label["move"] <= steps[item]):
            raise SystemExit(f"a defective move needs the number of a step: {item}")
        labels[item] = (label["label"], label["move"])
    missing = set(steps) - set(labels)
    if missing:
        raise SystemExit(f"{len(missing)} items have no label")
    return labels


def fa_compare(boot, a, b):
    """Shares of false alarms (lower and upper bound) among observations a and b (weighted) and b − a."""
    import numpy as np
    out = {}
    for bound, labels_ in (("lower", FALSE_ALARM), ("upper", FALSE_ALARM + ("ambiguous",))):
        def vectors(obs):
            den = boot.vector((o["context"], o["weight"]) for o in obs)
            num = boot.vector((o["context"], o["weight"] * (o["label"] in labels_)) for o in obs)
            return num, den
        na, da = vectors(a)
        nb, db = vectors(b)
        w = boot.weights
        with np.errstate(divide="ignore", invalid="ignore"):
            draws = (w @ nb) / (w @ db) - (w @ na) / (w @ da)
        out[bound] = {"a": boot.ratio(na, da) if a else None, "b": boot.ratio(nb, db) if b else None,
                      "difference": {"value": (round(float(nb.sum() / db.sum() - na.sum() / da.sum()), reading.DIGITS)
                                               if a and b else None), "ci95": reading.interval(draws) if a and b else None}}
    out["observations"] = [len(a), len(b)]
    out["verdict"] = ("insufficient_data" if min(len(a), len(b)) < reading.LOW_DATA else
                      reading.sign(out["lower"]["difference"]["ci95"]))
    return out


def review(directory=REVIEW, confirmed_path=ROOT / "outputs/nir3/critical_chains_confirmed.json"):
    """Ц3 and the confirmation of Ц4 from the labels (protocol §8–9) -> review/summary.json, review/reading.json,
    outputs/nir3/critical_chains_confirmed.json; addenda kind "review"."""
    require_freeze()
    key = json.loads((directory / "key.json").read_text(encoding="utf8"))
    labels = read_labels(directory, key)
    probability = {g: v["inclusion_probability"] for g, v in key["groups"].items()}
    labelled = []
    for item in key["items"]:
        if not item["selected"]:
            continue
        label, move = labels[item["review_item"]] if item["review_item"] else tuple(item["prior"][:2])
        labelled.append({**item, "label": label, "move": move, "weight": 1 / probability[item["group"]],
                         "label_source": "new" if item["review_item"] else item["prior"][2]})
    observations = [{"context": i["context_cluster"], "corpus": i["corpus"], "length": i["length"],
                     "mode": f.split("|")[1], "profile": f.split("|")[2], "model": f.split("|")[0],
                     "defer": i["defer_step"], "label": i["label"], "weight": i["weight"]}
                    for i in labelled for f in i["found"]]
    boot = reading.Bootstrap([i["context_cluster"] for i in key["items"]])
    pick = lambda **want: [o for o in observations if all(o[k] == v if not callable(v) else v(o[k])
                                                           for k, v in want.items())]
    comparisons = {
        "length >= 2 - length 1": fa_compare(boot, pick(length=1), pick(length=lambda x: x >= 2)),
        "P-strict - P-base": fa_compare(boot, pick(profile="P-base"), pick(profile="P-strict")),
        "P-wide - P-base": fa_compare(boot, pick(profile="P-base"), pick(profile="P-wide")),
        "DEFER step - no DEFER step (P-wide)": fa_compare(boot, pick(profile="P-wide", defer=False),
                                                          pick(profile="P-wide", defer=True)),
        "R2 - R1": fa_compare(boot, pick(mode="R1"), pick(mode="R2"))}
    questions = sum(SETTINGS["corpora"][c]["questions"] for c in EVAL)
    def per_100(states):
        lower = sum(s["weight"] for s in states if s["label"] in FALSE_ALARM)
        upper = sum(s["weight"] for s in states if s["label"] in FALSE_ALARM + ("ambiguous",))
        return {"lower": round(100 * lower / questions, 3), "upper": round(100 * upper / questions, 3),
                "states": len(states)}
    in_combo = lambda s, mode=None, profile=None: any((mode is None or f.split("|")[1] == mode) and
                                                      (profile is None or f.split("|")[2] == profile) for f in s["found"])
    per100 = {"all": per_100(labelled),
              **{f"length {n}": per_100([s for s in labelled if min(s["length"], 3) == n]) for n in (1, 2, 3)},
              **{m: per_100([s for s in labelled if in_combo(s, mode=m)]) for m in chain.MODES},
              **{p: per_100([s for s in labelled if in_combo(s, profile=p)]) for p in profiles.PROFILES}}
    counts = {"labelled_states": len(labelled), "new_labels": len(labels),
              "prior_labels": sum(i["label_source"] != "new" for i in labelled),
              "labels": dict(Counter(i["label"] for i in labelled)),
              "labels_by_length": {str(n): dict(Counter(i["label"] for i in labelled if min(i["length"], 3) == n))
                                   for n in (1, 2, 3)},
              "defective_move_number": dict(Counter(str(i["move"]) for i in labelled if i["label"] == "defective_move"))}
    confirmed = [{k: v for k, v in i.items() if k not in ("move",)} for i in labelled if i["label"] == "sound"]
    interaction = [i for i in confirmed if i["class"] == "interaction" and i["fully_checked"]]
    c4 = {"interaction_chains_reviewed": sum(i["class"] == "interaction" for i in labelled),
          "interaction_fully_checked_sound": len(interaction),
          "verdict": "confirmed" if interaction else
          ("not_confirmed" if any(i["class"] == "interaction" for i in labelled) else "none_found")}
    c3 = {"comparisons": comparisons, "main": comparisons["length >= 2 - length 1"]["verdict"],
          "sentence_swap": "not applicable (sentence_swap is not in the experiment, Задача 14в)"}
    directory.mkdir(parents=True, exist_ok=True)
    summary = {"schema": "nir3_review_summary", "counts": counts, "false_alarms_per_100_questions": per100,
               "questions": questions}
    reading_ = {"schema": "nir3_review_reading", "c3": c3, "c4": c4}
    write_atomic(directory / "summary.json", json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    write_atomic(directory / "reading.json", json.dumps(reading_, ensure_ascii=False, indent=1) + "\n")
    write_atomic(confirmed_path, json.dumps({"schema": "nir3_critical_chains_confirmed", "independent": False,
                                             "chains": confirmed}, ensure_ascii=False, indent=1) + "\n")
    entry = {"kind": "review", "key": "Задача 20", "labels_sha256": digest((directory / "labels.jsonl").read_text(encoding="utf8")),
             "summary_sha256": digest((directory / "summary.json").read_text(encoding="utf8")),
             "reading_sha256": digest((directory / "reading.json").read_text(encoding="utf8")),
             "confirmed_sha256": digest(confirmed_path.read_text(encoding="utf8")), "confirmed": len(confirmed),
             "c3_main": c3["main"], "c4": c4["verdict"], "counts": counts}
    protocol.add_addenda([entry], "Задача 20")
    return {"c3": {k: v["verdict"] for k, v in comparisons.items()}, "c4": c4, "counts": counts}


# ---- Задача 21: the numbers of the conclusions (descriptive, no verdict) -------------------------------------------

ENDS = ("violation", "budget", "space", "strategy")


def stop_at(record, budget):
    """How a search ends at a budget, its run with the largest budget read as the prefix (checked in Задача 18):
    violation — a violation within the budget; budget — the budget spent without one; space — the whole space queried
    first; strategy — the strategy stopped first (S1 out of tries, S3 / S4 without a candidate)."""
    if any(v["query_index"] <= budget for v in record["violations"]):
        return "violation"
    if record["queries"] > budget or (record["queries"] == budget and record["stopped_by"] == "budget"):
        return "budget"
    return "space" if record["space"]["complete"] else "strategy"


def run_ends(pair):
    """Of one searches.jsonl: {(combo, strategy, budget): Counter of the ends}, {(combo, strategy): logical queries} and,
    for the main and the second combo, {(combo, strategy): {index: (queries, complete, [(query, violating state)])}}."""
    corpus, model = pair
    ends, queries, detail = defaultdict(Counter), Counter(), defaultdict(dict)
    read = (SETTINGS["main_combo"], SETTINGS["second_combo"])
    with (RUNS / corpus / model / "searches.jsonl").open(encoding="utf8") as lines:
        for line in lines:
            r = json.loads(line)
            if not r["searched"]:
                continue
            key = (f"{r['mode']}|{r['profile']}", r["strategy"])
            queries[key] += r["queries"]
            for b in BUDGETS:
                ends[key + (b,)][stop_at(r, b)] += 1
            if key[0] in read:
                detail[key][r["input_index"]] = (r["queries"], r["space"]["complete"],
                                                 [(v["query_index"], v["state_id"]) for v in r["violations"]])
    return corpus, model, ends, queries, detail


def review_weights(directory=REVIEW):
    """{(corpus, state_id): probability that the minimal chain is sound}: 1 or 0 for a labelled state (sound against
    the rest), the share of sound among the labelled states of its group for the others (selection by hash)."""
    key = json.loads((directory / "key.json").read_text(encoding="utf8"))
    labels = read_labels(directory, key)
    label = {}
    for item in key["items"]:
        if item["selected"]:
            label[(item["corpus"], item["state_id"])] = \
                labels[item["review_item"]][0] if item["review_item"] else item["prior"][0]
    groups = defaultdict(list)
    for item in key["items"]:
        if item["selected"]:
            groups[item["group"]].append(label[(item["corpus"], item["state_id"])] == "sound")
    share = {g: sum(v) / len(v) for g, v in groups.items()}
    return {(i["corpus"], i["state_id"]): (float(label[(i["corpus"], i["state_id"])] == "sound") if i["selected"]
                                           else share[i["group"]]) for i in key["items"]}, label


def chain_numbers(details):
    """Descriptive Ц1 and Ц2 with the review (protocol §8): the questions where the named best chain strategy found a
    violation at the budget of Ц1 and S(1), queried whole, has none — the review of their minimal chains; for every
    strategy and budget the violating states per 100 queries and the estimated confirmed ones (review_weights). The
    measure of the confirmed violations is defined after the review and is descriptive."""
    sound, label = review_weights()
    c1, c2 = {}, {}
    best_of, budget_c1 = SETTINGS["reading"]["c1_best_chain_strategy"], SETTINGS["reading"]["c1_budget"]
    for corpus in EVAL:
        spaces_ = {r["input_index"]: r["combos"] for r in done_of(OUTPUT / "spaces" / f"{corpus}.jsonl").values()}
        for combo in (SETTINGS["main_combo"], SETTINGS["second_combo"]):
            gain, gain_states, missing = [], set(), 0
            rates = defaultdict(lambda: {"queries": 0, "violating_states": 0, "confirmed_estimate": 0.0})
            for model in SETTINGS["corpora"][corpus]["models"]:
                runs_ = details[(corpus, model)]
                minimal = {}
                for line in (RUNS / corpus / model / "minimizations.jsonl").read_text(encoding="utf8").splitlines():
                    m = json.loads(line)
                    if m["type"] == "min" and m["combo"] == combo:
                        minimal[m["violation_state_id"]] = m["minimal"]["state_id"]
                s0, best = runs_[(combo, "S0")], runs_[(combo, best_of[combo])]
                for i, (q, complete, violations) in best.items():
                    if spaces_[i][combo]["layers"][1] == 0:  # not a chain question (protocol §6)
                        continue
                    s0_q, s0_complete, s0_v = s0[i]
                    found = [s for x, s in violations if x <= budget_c1]
                    if found and s0_complete and not s0_v:
                        gain.append({minimal[s] for s in found})
                        gain_states.update(gain[-1])
                for strategy in ("S0", "S1", "S2", "S3", "S4"):
                    for i, (q, complete, violations) in runs_[(combo, strategy)].items():
                        for b in BUDGETS:
                            part = rates[(strategy, b)]
                            part["queries"] += min(b, q)
                            for x, s in violations:
                                if x <= b:
                                    part["violating_states"] += 1
                                    if s in minimal:
                                        part["confirmed_estimate"] += sound[(corpus, minimal[s])]
                                    else:
                                        missing += 1
            labelled = [label[(corpus, s)] for s in gain_states if (corpus, s) in label]
            c1.setdefault(corpus, {})[combo] = {
                "strategy": best_of[combo], "budget": budget_c1, "questions": len(gain),
                "questions_with_sound": sum(any(label.get((corpus, s)) == "sound" for s in q) for q in gain),
                "questions_all_labelled_not_sound": sum(all((corpus, s) in label for s in q) and
                                                        not any(label[(corpus, s)] == "sound" for s in q) for q in gain),
                "distinct_minimal_states": len(gain_states), "labelled": len(labelled),
                "labels": dict(Counter(labelled)),
                "estimated_sound": round(sum(sound[(corpus, s)] for s in gain_states), 1)}
            c2.setdefault(corpus, {})[combo] = {
                f"{s}|{b}": {**v, "confirmed_estimate": round(v["confirmed_estimate"], 1),
                             "violating_per_100": reading.value(100 * v["violating_states"], v["queries"]),
                             "confirmed_per_100": reading.value(100 * v["confirmed_estimate"], v["queries"])}
                for (s, b), v in sorted(rates.items())}
            if missing:
                raise SystemExit(f"{corpus} {combo}: {missing} violating states without a minimization")
    return c1, c2


def confirmed_numbers(directory=REVIEW):
    """The labelled states of the review with their weights: the confirmed (sound) chains in the sample and their
    Horvitz–Thompson totals over the 2031 distinct minimal chains, by length, corpus and class."""
    key = json.loads((directory / "key.json").read_text(encoding="utf8"))
    labels = read_labels(directory, key)
    probability = {g: v["inclusion_probability"] for g, v in key["groups"].items()}
    states = []
    for item in key["items"]:
        if item["selected"]:
            label = labels[item["review_item"]][0] if item["review_item"] else item["prior"][0]
            states.append({**item, "label": label, "weight": 1 / probability[item["group"]]})
    def part(chosen):
        sound = [s for s in chosen if s["label"] == "sound"]
        alarms = [s for s in chosen if s["label"] in FALSE_ALARM]
        total = sum(s["weight"] for s in chosen)
        return {"labelled": len(chosen), "sound": len(sound), "estimated_states": round(total, 1),
                "estimated_sound": round(sum(s["weight"] for s in sound), 1),
                "false_alarm_share_lower": reading.value(sum(s["weight"] for s in alarms), total),
                "false_alarm_share_upper": reading.value(
                    sum(s["weight"] for s in chosen if s["label"] in FALSE_ALARM + ("ambiguous",)), total)}
    return {"all": part(states),
            "by_length": {str(n): part([s for s in states if s["length"] == n]) for n in sorted({s["length"] for s in states})},
            "by_corpus": {c: part([s for s in states if s["corpus"] == c]) for c in EVAL},
            "interaction_fully_checked": part([s for s in states if s["class"] == "interaction" and s["fully_checked"]])}


def conclusions(path=ROOT / "outputs/nir3/conclusions.json", workers=5):
    """Задача 21, descriptive: how the searches end at every budget (the budget spent without a violation), the cost in
    queries (logical by strategy, physical calls of the models, Q_min), the confirmed chains with the weights of the
    review, the review of the gains of Ц1 and the confirmed violations per budget of Ц2 (chain_numbers)
    -> outputs/nir3/conclusions.json; addenda kind "conclusions"."""
    require_freeze()
    pairs = [(c, m) for c in EVAL for m in SETTINGS["corpora"][c]["models"]]
    with multiprocessing.Pool(min(workers, len(pairs))) as pool:
        results = pool.map(run_ends, pairs)
    ends, by_model, logical = {}, {}, {}
    details = {(corpus, model): detail for corpus, model, _, _, detail in results}
    for corpus, model, ends_, queries, _ in results:
        for (combo, strategy, b), counter in ends_.items():
            entry = ends.setdefault(corpus, {}).setdefault(combo, {}).setdefault(strategy, {}).setdefault(
                str(b), {"searched": 0, **{e: 0 for e in ENDS}})
            entry["searched"] += sum(counter.values())
            for e in ENDS:
                entry[e] += counter[e]
            by_model.setdefault(corpus, {}).setdefault(model, {}).setdefault(combo, {}).setdefault(strategy, {})[str(b)] = \
                {"searched": sum(counter.values()), **{e: counter[e] for e in ENDS}}
        for (combo, strategy), n in queries.items():
            logical.setdefault(corpus, {}).setdefault(combo, {})[strategy] = \
                logical.get(corpus, {}).get(combo, {}).get(strategy, 0) + n
    addenda = json.loads(protocol.MANIFEST.read_text(encoding="utf8"))["addenda"]
    physical = {"search": next(e["physical_calls"] for e in addenda if e["kind"] == "gpu_budget"),
                "minimization": sum(e.get("calls_this_run", 0) for e in addenda if e["kind"] == "minimization"),
                "transfer": sum(sum(e["calls"].values()) for e in addenda if e["kind"] == "transfer")}
    summary = json.loads((ROOT / "outputs/nir3/summary.json").read_text(encoding="utf8"))
    q_min = Counter()
    for corpus, part in summary["corpora"].items():
        for model, d in part["descriptive"].items():
            for k, v in d["q_min"].items():
                q_min[k] += v
    document = {"schema": "nir3_conclusions", "budgets": list(BUDGETS), "ends": ends, "ends_by_model": by_model,
                "cost": {"logical_queries": logical,
                         "logical_total": sum(n for c in logical.values() for s in c.values() for n in s.values()),
                         "physical_calls": physical, "physical_total": sum(physical.values()),
                         "q_min": dict(sorted(q_min.items()))},
                "confirmed": confirmed_numbers()}
    document["c1_review"], document["c2_confirmed_per_budget"] = chain_numbers(details)
    text = json.dumps(document, ensure_ascii=False, indent=1) + "\n"
    write_atomic(path, text)
    code = digest(Path(__file__).read_bytes())  # one entry per revision of this file; the current one is valid
    protocol.add_addenda([{"kind": "conclusions", "key": f"Задача 21|{code}", "code_sha256": code,
                           "sha256": digest(text),
                           "logical_total": document["cost"]["logical_total"],
                           "physical_total": document["cost"]["physical_total"],
                           "estimated_sound": document["confirmed"]["all"]["estimated_sound"]}], "Задача 21")
    return document


# ---- Задача 23: the regression set of the casing rule for semester 4 -----------------------------------------------

CASING_NOTE = r"прописн|заглавн|строчн"
# defective chains of the review whose notes name another defect besides the casing one: item -> step of the casing
# error (research/NIR3.md §29, §32); in the other casing items the casing error is the labelled first defective step
CASING_WITH_OTHER = {"N0030": 2, "N0053": 3, "N0144": 1, "N0147": 1, "N0183": 1, "N0315": 1, "N0387": 1, "N0431": 1,
                     "N0532": 1, "N0534": 2, "N0552": 2, "N0599": 1}
RECASE = {
    "rule": "nir1/families.py::recase (frozen core of NIR-1; not changed in NIR-3, decision of 04.10.2026)",
    "cause": "the rule trusts the PROPN tag of the parser: a common noun tagged PROPN that leaves the start of the "
             "sentence keeps its capital letter; a name without the tag gets a lower-case letter",
    "fix": "check the tag against the pymorphy3 dictionary, as nir1/casing.py does but in the opposite direction (the "
           "--casing lexicon mode does not do it); when they disagree — DEFER",
    "acceptance": "the 41 labelled casing defects of the review of Задача 20 are fixed; the other 707 labelled "
                  "states do not change"}


def handoff(path=ROOT / "outputs/nir3/recase_regression.json", directory=REVIEW):
    """Задача 23: the 748 labelled states of the review as the regression set of the casing rule — the 41 with a
    casing error (from the notes of the labels; step, kind and generator decision of that step; whether another
    defect is noted) and the 707 that must not change -> outputs/nir3/recase_regression.json; addenda kind
    "recase_regression". The states themselves are the minimal-state exports of the runs (found: model|mode|profile;
    runs/<corpus>/<model>/minimal_states.jsonl, rebuilt by minimize)."""
    import re
    require_freeze()
    key = json.loads((directory / "key.json").read_text(encoding="utf8"))
    notes = {json.loads(l)["item"]: json.loads(l) for l in (directory / "labels.jsonl").read_text(encoding="utf8").splitlines()}
    labels = read_labels(directory, key)
    casing, unchanged = [], []
    for item in key["items"]:
        if not item["selected"]:
            continue
        name = item["review_item"]
        label, move = labels[name] if name else tuple(item["prior"][:2])
        entry = {"review_item": name, "label_source": "new" if name else item["prior"][2], "corpus": item["corpus"],
                 "input_index": item["input_index"], "state_id": item["state_id"], "length": item["length"],
                 "found": sorted(item["found"]), "label": label, "first_defective_move": move}
        note = notes[name]["note"] if name else ""
        if label == "defective_move" and re.search(CASING_NOTE, note):
            step = CASING_WITH_OTHER.get(name, move)
            entry.update(casing={"kind": "lower_name" if "строчн" in note else "capital_inside",
                                 "step": step, "family": item["families"][step - 1],
                                 "generator_status": item["generator_statuses"][step - 1]},
                         other_defect=name in CASING_WITH_OTHER, note=note,
                         expected="the casing error at its step is gone" +
                                  ("; another defect stays" if name in CASING_WITH_OTHER else "; sound expected"))
            casing.append(entry)
        else:
            unchanged.append({**entry, "expected": "unchanged"})
    unknown = set(CASING_WITH_OTHER) - {e["review_item"] for e in casing}
    if unknown:
        raise SystemExit(f"items of CASING_WITH_OTHER without a casing note: {sorted(unknown)}")
    counts = {"labelled": len(casing) + len(unchanged), "casing": len(casing),
              "casing_only": sum(not e["other_defect"] for e in casing),
              "casing_with_other": sum(e["other_defect"] for e in casing), "unchanged": len(unchanged),
              "casing_by_kind_and_status": dict(Counter(f"{e['casing']['kind']}|{e['casing']['generator_status']}"
                                                        for e in casing)),
              "casing_only_by_kind_and_status": dict(Counter(f"{e['casing']['kind']}|{e['casing']['generator_status']}"
                                                             for e in casing if not e["other_defect"]))}
    document = {"schema": "nir3_recase_regression", "task": "Задача 23", "independent": False, **RECASE,
                "counts": counts, "casing": casing, "unchanged": unchanged}
    text = json.dumps(document, ensure_ascii=False, indent=1) + "\n"
    write_atomic(path, text)
    protocol.add_addenda([{"kind": "recase_regression", "key": "Задача 23", "sha256": digest(text),
                           "labels_sha256": digest((directory / "labels.jsonl").read_text(encoding="utf8")),
                           "counts": counts}], "Задача 23")
    return counts


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["spaces", "warm", "forecast", "build", "runs", "minimize", "transfer",
                                        "analysis", "packet", "review", "conclusions", "handoff"])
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
    elif args.command == "minimize":
        minimize_all([args.corpus] if args.corpus else list(EVAL), models.pick_device(args.device))
    elif args.command == "transfer":
        for corpus in [args.corpus] if args.corpus else list(EVAL):
            if corpus not in registered("transfer"):
                print(json.dumps(transfer(corpus, models.pick_device(args.device)), ensure_ascii=False), flush=True)
    elif args.command == "analysis":
        print(json.dumps(analysis(), ensure_ascii=False, indent=1))
    elif args.command == "packet":
        print(json.dumps(packet(), ensure_ascii=False, indent=1))
    elif args.command == "review":
        print(json.dumps(review(), ensure_ascii=False, indent=1))
    elif args.command == "handoff":
        print(json.dumps(handoff(), ensure_ascii=False, indent=1))
    elif args.command == "conclusions":
        document = conclusions()
        print(json.dumps({"cost": {k: v for k, v in document["cost"].items() if k != "q_min" and k != "logical_queries"},
                          "confirmed": document["confirmed"]["all"]}, ensure_ascii=False, indent=1))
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
