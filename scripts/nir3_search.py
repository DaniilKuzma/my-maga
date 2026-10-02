"""Search strategies S0–S4 on the dev part (PLAN_NIR3.md, задачи 12–13; nir3/search.py, research/method.md §16.9).

nir2 — S0 against the test set of NIR-2 on the sentence of the answer. The generator of NIR-2 in the configuration
    S2 (scripts/generate_qa.py with the options of scripts/nir2_eval.py) on data/sberquad_val_dev.jsonl ->
    outputs/nir3/search/nir2_dev/gen (reproducible, not committed); the suite of NIR-2 (nir2.suite.build, corpus
    sberquad_val_dev) and its layer ALLOW by test_id, against the states that S0 queries (profile P-base, modes R1
    and R2) for a model that always answers the reference (every source is correct, every state is queried),
    restricted to moves in the sentence of the answer. The tests of the layer that S0 lacks must be exactly the
    states excluded by the checks of a state (research/method.md §16.3). -> outputs/nir3/search/nir2_dev.json
dev [--device cuda] — one model (mbert_squad1), profile P-base, modes R1 and R2, depth D = 3, seed 0: S0 without
    budget and at budget 16, S1, S2, S3 and S4 (beam 2) at budget 16, S2 without budget (full traversal of S(3));
    the size of S(3)
    by depth for every question against the count of Задача 10 (scripts/nir3_spaces.py, the same question
    recounted) and the totals of outputs/nir3/spaces/dev.json; runs written as searches.jsonl, states.jsonl and
    search_run.json (research/NIR3.md §7) under outputs/nir3/search/dev/<model>/<mode>-<profile>/<run name>;
    then every configuration again from the cache, in the reverse order of strategies on the same spaces: the files
    must be byte-identical and the model is not called. -> outputs/nir3/search/dev.json (counts only; dev part).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir2 import models, runner
from nir2 import suite as nir2_suite
from nir3 import adapter, chain, moves as mv, oracle, profiles, search
from scripts.audit_sberquad import canonical, digest, write_atomic
from scripts import nir3_spaces
from scripts.nir2_eval import GENERATOR

OUTPUT = ROOT / "outputs/nir3/search"
NIR2_DEV = OUTPUT / "nir2_dev"
DEV = "data/sberquad_val_dev.jsonl"
CORPUS = "sberquad_val_dev"
PROFILE = "P-base"
MODEL = "mbert_squad1"
DEPTH, SEED, BUDGET, BEAM = 3, 0, 16, 2
CONFIGS = (("S0", None), ("S0", BUDGET), ("S1", BUDGET), ("S2", BUDGET), ("S3", BUDGET), ("S4", BUDGET), ("S2", None))
CODE = ("nir3/search.py", "nir3/oracle.py", "nir3/signal.py", "nir3/adapter.py", "nir3/chain.py", "nir3/moves.py",
        "nir3/profiles.py", "scripts/nir3_search.py")


def rows_of(path):
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf8").splitlines() if line.strip()]


def code_sha256():
    return {p: digest((ROOT / p).read_bytes()) for p in CODE}


class ReferenceReader:
    """A model that answers the first reference annotation: every source is correct, nothing is violated."""

    def predict_with_signal(self, pairs, golds):
        result = []
        for (context, _), references in zip(pairs, golds):
            text, start = references[0]
            result.append(({"text": text, "start": start, "end": start + len(text), "score": 0.0, "empty": False},
                           {"gold": 0.0, "competitor": None, "abstain": None, "margin": None}))
        return result


def reference_oracle(directory):
    return oracle.Oracle("reference", cache_dir=directory, reader=ReferenceReader(),
                         identity={"model": "reference", "revision": "-", "settings_sha256": "-", "signal": "-"})


def spaces_of(rows, mode, parse, profile=PROFILE):
    return [search.Space(row, CORPUS, index, mode, profile, parse, [search.sentence_moves(profile)])
            for index, row in enumerate(rows)]


# ---- S0 against the set of NIR-2 ---------------------------------------------------------------------------

def generator_run():
    run = NIR2_DEV / "gen/run.jsonl"
    summary = run.with_suffix(".summary.json")
    if not (summary.exists() and json.loads(summary.read_text(encoding="utf8"))["complete"]):
        run.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "scripts/generate_qa.py", DEV, "--output", run.relative_to(ROOT).as_posix(),
                   *GENERATOR, *(["--resume"] if run.with_suffix(".manifest.json").exists() else [])]
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
        if result.returncode:
            raise SystemExit(f"generate_qa.py failed (exit {result.returncode}):\n{result.stderr[-2000:]}")
    return run


def excluded_answer_states(space):
    """{state id: failed checks} of the depth-1 states of admitted moves in the answer sentence that fail the checks."""
    result = {}
    for move in space.admitted_source_moves:
        if not move["answer_sentence"]:
            continue
        step = chain.apply_r1 if space.mode == "R1" else chain.apply_r2
        child = step(space.root, move)
        checks = chain.checks(child, space.parse)
        if not chain.admissible(checks):
            result[child.state_id] = sorted(k for k in ("steps_allowed", "export_checker", "answer_tokens",
                                                        "sentences_stable") if not checks[k])
    return result


def nir2(path=NIR2_DEV.parent / "nir2_dev.json", limit=None):
    rows = rows_of(DEV)[:limit]
    run = generator_run()
    tests, summary = nir2_suite.build(run, CORPUS)
    layer = {}
    for test in tests:
        if "ALLOW" in test["layers"]:
            layer.setdefault(test["input_index"], set()).add(test["test_id"])
    parse = mv.parser()
    started = time.time()
    report = {"schema": "nir3_search_nir2_dev", "input": DEV, "input_sha256": digest((ROOT / DEV).read_bytes()),
              "generator": {"options": GENERATOR, "manifest_sha256": digest(run.with_suffix(".manifest.json").read_bytes()),
                            "allowed_export_sha256": digest(run.with_suffix(".allowed.jsonl").read_bytes())},
              "suite": {"tests": len(tests), "allow_layer": sum(len(v) for v in layer.values()),
                        "build_errors": len(summary["build_errors"]), "layers": {k: v["tests"] for k, v in summary["layers"].items()},
                        "tests_sha256": digest("".join(canonical(t) + "\n" for t in tests))},
              "profile": PROFILE, "code_sha256": code_sha256(), "modes": {}}
    with tempfile.TemporaryDirectory() as directory:
        model = reference_oracle(directory)
        queried_by_mode = {}
        for mode in chain.MODES:
            counts, missing, extra, failures = Counter(), [], [], Counter()
            queried_by_mode[mode] = {}
            for space in spaces_of(rows, mode, parse):
                record, _, queried = search.run(space, model, "S0")
                queried_by_mode[mode][space.input_index] = queried
                expected = layer.get(space.input_index, set())
                answer = set()
                if space.root is not None:
                    kids = {c.state_id: c for c in space.children(space.root)[0]}
                    answer = {k for k in queried if kids[k].moves[0]["answer_sentence"]}
                    counts["states_other_sentences"] += sum(1 for k in queried if not kids[k].moves[0]["answer_sentence"])
                excluded = excluded_answer_states(space) if space.root is not None else {}
                counts["questions"] += 1
                counts["questions_searched"] += record["searched"]
                counts["nir2_allow_tests"] += len(expected)
                counts["s0_answer_sentence_states"] += len(answer)
                counts["excluded_by_checks"] += len(excluded)
                for checks in excluded.values():
                    failures.update(checks)
                counts["questions_equal"] += expected == answer
                counts["questions_equal_up_to_excluded"] += expected == answer | set(excluded) and not answer & set(excluded)
                missing += [(space.input_index, k, excluded.get(k)) for k in sorted(expected - answer)]
                extra += [(space.input_index, k) for k in sorted(answer - expected)]
            report["modes"][mode] = {
                **dict(counts), "failed_checks": dict(failures),
                "nir2_tests_missing_in_s0": [{"input_index": i, "test_id": k, "excluded_by": e} for i, k, e in missing],
                "s0_states_missing_in_nir2": [{"input_index": i, "state_id": k} for i, k in extra]}
        report["r1_r2_same_depth1_states"] = sum(
            sorted(queried_by_mode["R1"][i]) == sorted(queried_by_mode["R2"][i]) for i in queried_by_mode["R1"])
    report["seconds"] = round(time.time() - started, 1)
    if limit is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(path, json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return report


# ---- runs with a model -----------------------------------------------------------------------------------

def run_name(strategy, budget):
    width = f"-b{BEAM}" if strategy == "S4" else ""
    return f"{strategy}{width}-{'all' if budget is None else f'B{budget}'}"


def run_dir(base, mode, strategy, budget, model=MODEL, profile=PROFILE):
    return base / model / f"{mode}-{profile}" / run_name(strategy, budget)


def params_of(strategy):
    return {"S0": {"depth": 1, "seed": SEED},
            "S4": {"depth": DEPTH, "seed": SEED, "beam": BEAM}}.get(strategy, {"depth": DEPTH, "seed": SEED})


def write_run(directory, records, states, manifest):
    directory.mkdir(parents=True, exist_ok=True)
    searches = "".join(canonical(r) + "\n" for r in records)
    exports = "".join(canonical(s) + "\n" for s in states.values())
    write_atomic(directory / "searches.jsonl", searches)
    write_atomic(directory / "states.jsonl", exports)
    manifest = {**manifest, "searches_sha256": digest(searches), "states_sha256": digest(exports)}
    write_atomic(directory / "search_run.json", json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    return manifest


def search_all(spaces, model, strategy, budget, excluded):
    started, calls, hits = time.time(), model.calls, model.hits
    records, states = [], {}
    for space in spaces:
        record, exports, _ = search.run(space, model, strategy, params_of(strategy), budget,
                                        excluded=digest(space.source["context"]) in excluded)
        records.append(record)
        for state_id, export in exports.items():
            states.setdefault(state_id, export)
    model.flush()
    resources = {"seconds": round(time.time() - started, 2), "model_calls": model.calls - calls,
                 "cache_hits": model.hits - hits}
    return records, states, resources


def summary_of(records, resources):
    searched = [r for r in records if r["searched"]]
    found = [r for r in searched if r["violations"]]
    first_depth = Counter(r["first_violation"]["depth"] for r in found)
    by_depth = Counter(v["depth"] for r in searched for v in r["violations"])
    return {"questions": len(records), "searched": len(searched),
            "skipped": dict(Counter(r["skip_reason"] for r in records if not r["searched"])),
            "queries": sum(r["queries"] for r in searched), "max_queries": max((r["queries"] for r in searched), default=0),
            "queries_by_depth": dict(sum((Counter(r["queries_by_depth"]) for r in searched), Counter())),
            "questions_with_violation": len(found), "violations": sum(len(r["violations"]) for r in searched),
            "violations_by_depth": {str(k): v for k, v in sorted(by_depth.items())},
            "first_violation_depth": {str(k): v for k, v in sorted(first_depth.items())},
            "queries_to_first_violation": sum(r["queries_to_first_violation"] for r in found),
            "stopped_by": dict(Counter(r["stopped_by"] for r in records)),
            "budget_left": sum(r["budget"] - r["queries"] for r in searched if r["budget"] is not None),
            "complete": sum(r["space"]["complete"] for r in searched),
            "states_generated": sum(r["space"]["states_generated"] for r in searched),
            "merged": sum(r["space"]["merged"] for r in searched),
            "states_excluded": sum(r["space"]["states_excluded"] for r in searched),
            "to_source": sum(r["space"]["to_source"] for r in searched),
            "divergence": dict(Counter(v["divergence"] for r in searched for v in r["violations"])), **resources}


def task10_layers(space, row, parse):
    """The states of S(3) by depth as scripts/nir3_spaces.py (Задача 10) counts them for one question."""
    if space.mode == "R1":
        result = mv.enumerate_moves(row, parse)
        profiles.apply(result, row, parse, PROFILE)
        return nir3_spaces.r1_question(row, space.input_index, result["moves"], parse, PROFILE)["states_at_depth"][:DEPTH]
    return nir3_spaces.R2Space(row, space.input_index, parse, PROFILE, None).run()["states_at_depth"][:DEPTH]


def dev(device="cuda", path=OUTPUT / "dev.json", limit=None, base=OUTPUT / "dev"):
    rows = rows_of(DEV)[:limit]
    parse = mv.parser()
    excluded = set(models.spec_of(MODEL)["excluded_contexts"].get(CORPUS, []))
    info = models.device_info(device)
    model = oracle.Oracle(MODEL, device)
    started = time.time()
    model.ask([row for row in rows if digest(row["context"]) not in excluded])  # the sources, one batch
    model.flush()
    sizes_task10 = json.loads((ROOT / "outputs/nir3/spaces/dev.json").read_text(encoding="utf8"))["profiles"][PROFILE]
    report = {"schema": "nir3_search_dev", "input": DEV, "input_sha256": digest((ROOT / DEV).read_bytes()),
              "model": MODEL, "identity": model.identity, "profile": PROFILE, "depth": DEPTH, "seed": SEED,
              "questions": len(rows), "configs": [run_name(s, b) for s, b in CONFIGS], "code_sha256": code_sha256(),
              "device": info,
              "source_queries": len([r for r in rows if digest(r["context"]) not in excluded]), "modes": {}}
    for mode in chain.MODES:
        spaces = spaces_of(rows, mode, parse)
        layers = [s.layers(DEPTH) for s in spaces]
        same = sum(layer == (task10_layers(s, rows[s.input_index], parse) if s.admitted_source_moves else [0] * DEPTH)
                   for s, layer in zip(spaces, layers))
        part = {"space": {"states_at_depth": [sum(l[d] for l in layers) for d in range(DEPTH)],
                          "task10_states_at_depth": [sizes_task10[mode]["states_at_depth"][str(d + 1)]["total"]
                                                     for d in range(DEPTH)],
                          "questions_same_as_task10": same,
                          "questions_with_depth_2": sum(l[1] > 0 for l in layers),
                          "questions_over_budget": sum(sum(l) > BUDGET for l in layers),
                          "max_states": max(sum(l) for l in layers)},
                "runs": {}, "repeat": {}}
        results = {}
        for strategy, budget in CONFIGS:
            records, states, resources = search_all(spaces, model, strategy, budget, excluded)
            assert all(budget is None or r["queries"] <= budget for r in records)
            manifest = write_run(run_dir(base, mode, strategy, budget), records, states, {
                "schema": "nir3_search_run", "model": runner.model_identity(MODEL), "adapter_settings": adapter.SETTINGS,
                "adapter_settings_sha256": adapter.settings_sha256(), "device": info, "code_sha256": code_sha256(),
                "input": DEV, "input_sha256": report["input_sha256"], "corpus": CORPUS, "strategy": strategy,
                "params": params_of(strategy), "mode": mode, "profile": PROFILE, "budget": budget,
                "records": len(records), "searched": sum(r["searched"] for r in records),
                "queries": sum(r["queries"] for r in records), "source_queries": report["source_queries"],
                **resources, "peak_vram_mb": runner.vram_peak(), "status": "complete"})
            results[(strategy, budget)] = (records, manifest)
            part["runs"][run_name(strategy, budget)] = summary_of(records, resources)
            print(mode, run_name(strategy, budget), part["runs"][run_name(strategy, budget)]["questions_with_violation"],
                  resources, flush=True)
        # the same configurations again from the cache, strategies in the reverse order, on the same spaces
        again = oracle.Oracle(MODEL, device)
        with tempfile.TemporaryDirectory() as directory:
            for strategy, budget in reversed(CONFIGS):
                records, states, resources = search_all(spaces, again, strategy, budget, excluded)
                manifest = write_run(Path(directory) / run_name(strategy, budget), records, states, {})
                first = results[(strategy, budget)][1]
                part["repeat"][run_name(strategy, budget)] = {
                    "searches_identical": manifest["searches_sha256"] == first["searches_sha256"],
                    "states_identical": manifest["states_sha256"] == first["states_sha256"],
                    "model_calls": resources["model_calls"]}
        # chains on dev, descriptive: questions whose full traversal violates only at depth >= 2
        full = {r["input_index"]: r for r in results[("S2", None)][0] if r["searched"]}
        part["full_traversal"] = {
            "questions_with_violation": sum(bool(r["violations"]) for r in full.values()),
            "only_at_depth_2_plus": sum(bool(r["violations"]) and min(v["depth"] for v in r["violations"]) >= 2
                                        for r in full.values()),
            "with_depth_2_states_searched": sum(r["queries_by_depth"].get("2", 0) > 0 for r in full.values())}
        report["modes"][mode] = part
    report["seconds"] = round(time.time() - started, 1)
    report["peak_vram_mb"] = runner.vram_peak()
    if limit is None:
        write_atomic(path, json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return report


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["nir2", "dev"])
    cli.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = cli.parse_args(argv)
    if args.command == "nir2":
        result = nir2()
        print(json.dumps({m: {k: v for k, v in p.items() if not isinstance(v, list)} for m, p in result["modes"].items()},
                         ensure_ascii=False))
    else:
        dev(models.pick_device(args.device))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
