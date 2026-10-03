"""Minimization of the violating chains found on the dev part (PLAN_NIR3.md, Задача 14; nir3/minimize.py,
research/method.md §16.10).

dev [--device cuda] — the searches of scripts/nir3_search.py dev (mbert_squad1, P-base, modes R1 and R2, every
    configuration) are repeated from the cache, and every violation is minimized (K_int = 4). Per configuration:
    minimizations.jsonl and minimal_states.jsonl (research/NIR3.md §7.3; not committed, hashes in dev.json) under
    outputs/nir3/minimize/dev/<model>/<mode>-<profile>/<run name>; the full cost of the configuration (sources +
    search + minimization; transfer between models is Задача 19). Then the minimization again from the cache, in the
    reverse order of configurations: the files must be byte-identical and the model is not called.
    -> outputs/nir3/minimize/dev.json (counts only; the dev part is development data).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir2 import models, runner
from nir3 import chain, minimize, moves as mv, oracle, search
from scripts import nir3_search as searches
from scripts.audit_sberquad import canonical, digest, write_atomic

OUTPUT = ROOT / "outputs/nir3/minimize"
CODE = searches.CODE + ("nir3/minimize.py", "scripts/nir3_minimize.py")


def code_sha256():
    return {p: digest((ROOT / p).read_bytes()) for p in CODE}


def minimize_config(spaces, model, strategy, budget, excluded):
    """Search records, minimization records and minimal states of one configuration, and the queries."""
    calls, hits = model.calls, model.hits
    started = time.time()
    records, minimal, cost = [], {}, Counter()
    for space in spaces:
        record, _, queried = search.run(space, model, strategy, searches.params_of(strategy), budget,
                                        excluded=digest(space.source["context"]) in excluded)
        cost["source_queries"] += record["source_prediction"] is not None
        cost["search_queries"] += record["queries"]
        if not record["violations"]:
            continue
        found, exports, asked = minimize.minimize_search(space, model, record, queried)
        cost["minimization_queries"] += len(asked)
        records += found
        for state_id, export in exports.items():
            minimal.setdefault(state_id, export)
    model.flush()
    resources = {"seconds": round(time.time() - started, 2), "model_calls": model.calls - calls,
                 "cache_hits": model.hits - hits}
    return records, minimal, cost, resources


def write(directory, records, minimal):
    directory.mkdir(parents=True, exist_ok=True)
    text = "".join(canonical(r) + "\n" for r in records)
    states = "".join(canonical(s) + "\n" for s in minimal.values())
    write_atomic(directory / "minimizations.jsonl", text)
    write_atomic(directory / "minimal_states.jsonl", states)
    return {"minimizations_sha256": digest(text), "minimal_states_sha256": digest(states)}


def summary_of(records, cost, resources):
    lengths = Counter(r["minimal"]["length"] for r in records)
    by_depth = Counter(f"{r['violation_depth']}->{r['minimal']['length']}" for r in records)
    distinct = {}
    for r in records:
        distinct.setdefault(r["minimal"]["state_id"], r)
    tests = Counter()
    for r in records:
        tests.update(r["tests"])
    return {
        "violations": len(records), "questions": len({r["input_index"] for r in records}),
        "minimal_length": {str(k): v for k, v in sorted(lengths.items())},
        "violation_depth_to_minimal_length": dict(sorted(by_depth.items())),
        "classes": dict(Counter(r["class"] for r in records)),
        "fully_checked": {str(k): v for k, v in Counter(r["fully_checked"] for r in records).items()},
        "recertified": sum(r["recertified"] for r in records),
        "restarts": sum(r["restarts"] for r in records),
        "deletions_inapplicable": sum(r["deletions_inapplicable"] for r in records),
        "tests": dict(tests),
        "divergence": dict(Counter(r["minimal"]["divergence"] for r in records)),
        "distinct_minimal_states": len(distinct),
        "distinct_by_class": dict(Counter(r["class"] for r in distinct.values())),
        "distinct_by_length": {str(k): v for k, v in sorted(Counter(r["minimal"]["length"]
                                                                    for r in distinct.values()).items())},
        "queries_min": sum(r["queries_min"] for r in records),
        "queries_from_search": sum(r["queries_from_search"] for r in records),
        "cost": {**dict(cost), "transfer_queries": None,
                 "total_without_transfer": cost["source_queries"] + cost["search_queries"]
                 + cost["minimization_queries"]},
        **resources}


def dev(device="cuda", path=OUTPUT / "dev.json", limit=None, base=OUTPUT / "dev"):
    rows = searches.rows_of(searches.DEV)[:limit]
    parse = mv.parser()
    name = searches.MODEL
    excluded = set(models.spec_of(name)["excluded_contexts"].get(searches.CORPUS, []))
    info = models.device_info(device)
    model = oracle.Oracle(name, device)
    started = time.time()
    report = {"schema": "nir3_minimize_dev", "input": searches.DEV,
              "input_sha256": digest((ROOT / searches.DEV).read_bytes()), "model": name, "identity": model.identity,
              "profile": searches.PROFILE, "depth": searches.DEPTH, "k_int": minimize.K_INT,
              "configs": [searches.run_name(s, b) for s, b in searches.CONFIGS], "questions": len(rows),
              "code_sha256": code_sha256(), "device": info, "modes": {}}
    for mode in chain.MODES:
        spaces = searches.spaces_of(rows, mode, parse)
        part = {"runs": {}, "repeat": {}}
        hashes, union = {}, {}
        for strategy, budget in searches.CONFIGS:
            label = searches.run_name(strategy, budget)
            records, minimal, cost, resources = minimize_config(spaces, model, strategy, budget, excluded)
            hashes[label] = write(searches.run_dir(base, mode, strategy, budget), records, minimal)
            part["runs"][label] = {**summary_of(records, cost, resources), **hashes[label]}
            for r in records:
                union.setdefault(r["minimal"]["state_id"], {"class": r["class"], "length": r["minimal"]["length"],
                                                            "found_by": set()})["found_by"].add(label)
            print(mode, label, part["runs"][label]["classes"], part["runs"][label]["queries_min"], resources, flush=True)
        part["distinct_minimal_states"] = {
            "all": len(union), "by_class": dict(Counter(v["class"] for v in union.values())),
            "by_length": {str(k): v for k, v in sorted(Counter(v["length"] for v in union.values()).items())},
            "found_by_every_config": sum(len(v["found_by"]) == len(searches.CONFIGS) for v in union.values()),
            "found_by_one_config": sum(len(v["found_by"]) == 1 for v in union.values())}
        again = oracle.Oracle(name, device)
        for strategy, budget in reversed(searches.CONFIGS):
            label = searches.run_name(strategy, budget)
            records, minimal, _, resources = minimize_config(spaces, again, strategy, budget, excluded)
            text = "".join(canonical(r) + "\n" for r in records)
            states = "".join(canonical(s) + "\n" for s in minimal.values())
            part["repeat"][label] = {
                "minimizations_identical": digest(text) == hashes[label]["minimizations_sha256"],
                "minimal_states_identical": digest(states) == hashes[label]["minimal_states_sha256"],
                "model_calls": resources["model_calls"]}
        report["modes"][mode] = part
    report["seconds"] = round(time.time() - started, 1)
    report["peak_vram_mb"] = runner.vram_peak()
    if limit is None:
        write_atomic(path, json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return report


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["dev"])
    cli.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = cli.parse_args(argv)
    dev(models.pick_device(args.device))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
