"""Chain states of NIR-3 on the dev part (PLAN_NIR3.md, Задача 9; nir3/chain.py, research/method.md §16.2–16.4).

dev — on every eligible question of data/sberquad_val_dev.jsonl (counts only -> outputs/nir3/chain/dev.json):
  r1        every R1 set of ALLOW moves (one per sentence) of size 1..3: all orders give the same state and
            certificate; the state passes the checker, the answer-token and sentence checks; every step equals
            the direct application of the move to the current text (the same move enumerated on the state);
  stress    R1 sets of size 2..3 over moves of any decision whose single-step export passes the checker: every set
            with a comma edit and a seeded sample of the others — the composite certificate passes the checker;
  r2        one seeded random walk per question in R2 (moves enumerated on the current state, ALLOW, at most
            chain.R2_MAX_PER_SENTENCE per sentence), depth up to 3: every state passes the checks;
  mutation  the 16 mutants of the NIR-1 mutation experiment (scripts/mutation_checker.py) on every composite export
            of depth >= 2: the checker must reject every applicable mutant.
"""
from __future__ import annotations

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir3 import chain, moves as mv
from scripts import check_qa_export, mutation_checker
from scripts.audit_sberquad import canonical, digest, write_atomic

OUTPUT = ROOT / "outputs/nir3/chain"
DEV = "data/sberquad_val_dev.jsonl"
CORPUS = "sberquad_val_dev"
SEED = "nir3-chain-dev-2026-10-02"
DEPTH = 3
STRESS_SAMPLE = 1500


def rows_of(path):
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf8").splitlines() if line.strip()]


def r1_sets(moves, sizes):
    for size in sizes:
        for combo in itertools.combinations(moves, size):
            if len({m["sentence_index"] for m in combo}) == size:
                yield combo


def apply_all(row, index, combo):
    state = chain.State.initial(row, CORPUS, index, "R1")
    for move in combo:
        state = chain.apply_r1(state, move)
    return state


def same_as_direct(state, move, parse):
    """The spliced step equals the move enumerated on the current state (text and step map); and its decision."""
    after = chain.apply_r1(state, move)
    direct = mv.enumerate_moves(state.row(), parse, sentences=[move["sentence_index"]], base=state.state_id)
    for candidate in direct["moves"]:
        if (candidate["family"], candidate["position"], candidate["group"]["text"]) == (
                move["family"], move["position"], move["group"]["text"]) and \
                candidate["group"]["start"] == state.mapping.get(move["group"]["start"]):
            same = (candidate["context"] == after.context and chain.positions_of(candidate["character_map"])
                    == chain.positions_of(after.moves[-1]["step_certificate"]["character_map"]))
            return ("same" if same else "different"), candidate["decision"]["status"]
    return "not_found", None


def checked(counter, prefix, result):
    for key in ("export_checker", "answer_tokens", "sentences_stable"):
        counter[f"{prefix}{key}_{'ok' if result[key] else 'failed'}"] += 1


def r1(rows, parse, exports):
    stats = Counter()
    for index, row in rows:
        result = mv.enumerate_moves(row, parse)
        allowed = [m for m in result["moves"] if m["decision"]["status"] == "ALLOW"]
        for combo in r1_sets(allowed, range(1, DEPTH + 1)):
            states = [apply_all(row, index, order) for order in itertools.permutations(combo)]
            stats[f"sets_size_{len(combo)}"] += 1
            stats["order_independent"] += (len({s.state_id for s in states}) == 1
                                           and len({canonical(s.certificate()) for s in states}) == 1)
            checked(stats, "", chain.checks(states[0], parse))
            state = chain.State.initial(row, CORPUS, index, "R1")
            for move in combo:
                outcome, status = same_as_direct(state, move, parse)
                stats[f"direct_{outcome}"] += 1
                stats[f"direct_decision_{status}"] += 1
                state = chain.apply_r1(state, move)
            if len(combo) >= 2:
                exports.append(states[0].export())
    return stats


def stress(rows, parse, exports):
    """Composite certificates over moves of any decision (the certificate does not depend on the decision)."""
    stats = Counter()
    rng = random.Random(f"{SEED}/stress")
    pool = []
    for index, row in rows:
        result = mv.enumerate_moves(row, parse)
        usable = []
        for move in result["moves"]:
            if move["answers"] is None:
                continue
            try:
                check_qa_export.validate(mv.export(row, move, index))
            except chain.CHECKER_ERRORS:
                stats["single_step_rejected_by_checker"] += 1
                continue
            usable.append(move)
        for combo in r1_sets(usable, (2, 3)):
            pool.append((index, row, combo))
    with_commas = [item for item in pool if any("punctuation_changes" in m for m in item[2])]
    others = [item for item in pool if not any("punctuation_changes" in m for m in item[2])]
    rng.shuffle(others)
    stats["sets_available"] = len(pool)
    for index, row, combo in with_commas + others[:STRESS_SAMPLE]:
        commas = any("punctuation_changes" in m for m in combo)
        try:
            states = [apply_all(row, index, order) for order in itertools.permutations(combo)]
        except chain.ChainError as error:
            stats[f"refused: {error}"] += 1
            continue
        stats["sets_with_commas" if commas else "sets_without_commas"] += 1
        stats["order_independent"] += (len({s.state_id for s in states}) == 1
                                       and len({canonical(s.certificate()) for s in states}) == 1)
        try:
            check_qa_export.validate(states[0].export())
            stats["checker_ok_with_commas" if commas else "checker_ok"] += 1
        except chain.CHECKER_ERRORS as error:
            stats[f"checker_failed: {error}"] += 1
        stats["composite_comma_edits"] += "punctuation_changes" in states[0].certificate()
        exports.append(states[0].export())
    return stats


def r2(rows, parse, exports):
    stats = Counter()
    for index, row in rows:
        rng = random.Random(f"{SEED}/r2/{index}")
        state = chain.State.initial(row, CORPUS, index, "R2")
        for depth in range(1, DEPTH + 1):
            result = mv.enumerate_moves(state.row(), parse, base=state.state_id)
            counts = state.sentence_counts()
            allowed = [m for m in result["moves"] if m["decision"]["status"] == "ALLOW" and m["answers"] is not None
                       and counts.get(m["sentence_index"], 0) < chain.R2_MAX_PER_SENTENCE]
            if not allowed:
                stats[f"stopped_before_depth_{depth}"] += 1
                break
            move = rng.choice(allowed)
            state = chain.apply_r2(state, move)
            stats[f"states_depth_{depth}"] += 1
            stats["two_moves_in_one_sentence"] += state.sentence_counts()[move["sentence_index"]] > 1
            stats["composite_comma_edits"] += "punctuation_changes" in state.certificate()
            checked(stats, "", chain.checks(state, parse))
            if depth >= 2:
                exports.append(state.export())
    return stats


def mutation(exports):
    """Every applicable mutant of a composite export must be rejected by the checker."""
    records = [{k: v for k, v in e.items()} for e in exports]
    neighbours = mutation_checker.swapped_questions(records)
    result = {}
    for name in mutation_checker.MUTANTS:
        counts = Counter()
        for record, neighbour in zip(records, neighbours):
            outcome, mutant = mutation_checker.mutate(name, record, neighbour)
            if outcome != "mutated":
                counts[outcome] += 1
                continue
            rejected, _ = mutation_checker.detected(check_qa_export.validate, mutant)
            counts["detected" if rejected else "missed"] += 1
        result[name] = dict(counts)
    return result


def dev(path=OUTPUT / "dev.json", limit=None):
    rows = [(i, row) for i, row in enumerate(rows_of(DEV)[:limit])]
    parse = mv.parser()
    eligible = [(i, row) for i, row in rows if mv.enumerate_moves(row, parse, sentences=[])["eligible"]]
    started = time.time()
    exports = {"r1": [], "stress": [], "r2": []}
    result = {"schema": "nir3_chain_dev", "input": DEV, "input_sha256": digest((ROOT / DEV).read_bytes()),
              "questions": len(rows), "eligible_questions": len(eligible), "depth": DEPTH, "seed": SEED,
              "r2_max_per_sentence": chain.R2_MAX_PER_SENTENCE, "stress_sample": STRESS_SAMPLE,
              "code_sha256": {p: digest((ROOT / p).read_bytes()) for p in ("nir3/chain.py", "nir3/moves.py",
                                                                         "scripts/check_qa_export.py")}}
    result["r1"] = dict(r1(eligible, parse, exports["r1"]))
    result["stress"] = dict(stress(eligible, parse, exports["stress"]))
    result["r2"] = dict(r2(eligible, parse, exports["r2"]))
    pooled = exports["r1"] + exports["stress"] + exports["r2"]
    result["mutation"] = {"composite_exports": len(pooled), "depth_ge_2": True, "mutants": mutation(pooled)}
    result["seconds"] = round(time.time() - started, 1)
    if limit is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(path, json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["dev"])
    args = cli.parse_args(argv)
    result = dev()
    print(json.dumps({k: result[k] for k in ("eligible_questions", "r1", "stress", "r2", "seconds")}, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
