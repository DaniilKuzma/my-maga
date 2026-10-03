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
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import multiprocessing
from pathlib import Path
import statistics
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir3 import chain, moves as mv, parse_cache, profiles, search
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


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["spaces", "warm", "forecast"])
    cli.add_argument("--corpus", choices=ORDER, default=None, help="spaces: one corpus (default: all, in ORDER)")
    cli.add_argument("--workers", type=int, default=WORKERS)
    cli.add_argument("--limit", type=int, default=None, help="spaces: the first questions only, nothing is summarized")
    args = cli.parse_args(argv)
    if args.command == "spaces":
        for corpus in [args.corpus] if args.corpus else ORDER:
            summary = spaces(corpus, args.workers, args.limit)
            print(json.dumps({k: summary[k] for k in ("corpus", "questions", "eligible", "records_sha256",
                                                      "seconds_this_run")}, ensure_ascii=False), flush=True)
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
