"""The context-level move sentence_swap on the dev part (PLAN_NIR3.md, Задача 14б; nir3/context_moves.py,
research/method.md §16.12). Counts only, no models.

dev — on data/sberquad_val_dev.jsonl:
  pairs — adjacent sentence pairs of the 617 contexts; for every eligible question the swaps, their decisions and
          reason codes; questions with an ALLOW swap;
  checker — the single-step record of every ALLOW and DEFER swap with mapped answers through scripts/check_qa_export.py;
  walks — random chains with swaps (P-base moves inside sentences + swaps ALLOW and DEFER, R1 and R2, WALKS walks of
          depth 3 per question, seeded by the source): every child built on the way is checked, checker failures
          counted, every visited state validated again;
  order — R1: every set of 2 or 3 moves with at least one swap that the static rules of R1 allow (moves inside
          sentences in different sentences, swaps disjoint) applied in every order: the same state and certificate
          in every order, or refused in every order (an incompatible combination, counted), or order-dependent
          (expected 0);
  double — R2: every ALLOW and DEFER swap of a source followed by the swap of the same pair on the new state must
          return the source;
  mutation — the mutants of scripts/mutation_checker.py (Задача 9) on the exports of visited states with a swap;
  off — with the family off the counters of задачи 8–10 are reproduced: scripts/nir3_moves.py dev,
          scripts/nir3_chain.py dev and the counts of scripts/nir3_spaces.py dev, compared with the saved files.
  -> outputs/nir3/swaps/dev.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import random
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir3 import chain, context_moves as cm, moves as mv, profiles, search
from scripts import check_qa_export, nir3_chain, nir3_moves, nir3_spaces
from scripts.audit_sberquad import canonical, digest, write_atomic

OUTPUT = ROOT / "outputs/nir3/swaps"
DEV = "data/sberquad_val_dev.jsonl"
CORPUS = "sberquad_val_dev"
WALKS, WALK_DEPTH = 5, 3
STRESS = ("ALLOW", "DEFER")
VOLATILE = ("seconds", "code_sha256")


def rows_of(path):
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf8").splitlines() if line.strip()]


def checker_error(record):
    try:
        check_qa_export.validate(record)
        return None
    except chain.CHECKER_ERRORS as error:
        return str(error)


def pairs(rows, parse):
    contexts, per_context = {}, Counter()
    status, reasons, questions, checker = Counter(), Counter(), Counter(), Counter()
    errors = Counter()
    for index, row in rows:
        if row["context"] not in contexts:
            contexts[row["context"]] = max(len(parse.parse(row["context"])["sentences"]) - 1, 0)
        result = cm.enumerate_swaps(row, parse)
        if not result["eligible"]:
            questions["ineligible"] += 1
            continue
        questions["eligible"] += 1
        decisions = [m["decision"]["status"] for m in result["moves"]]
        questions["with_swap"] += bool(decisions)
        questions["with_allow_swap"] += "ALLOW" in decisions
        questions["with_allow_or_defer_swap"] += any(d in STRESS for d in decisions)
        for move in result["moves"]:
            status[move["decision"]["status"]] += 1
            reasons.update(move["decision"]["reason_codes"])
            if move["decision"]["status"] in STRESS:
                if move["answers"] is None:
                    checker["not_exportable"] += 1
                    continue
                error = checker_error(mv.export(row, move, index))
                checker["passed" if error is None else "failed"] += 1
                if error:
                    errors[error] += 1
    return {"contexts": len(contexts), "adjacent_pairs_in_contexts": sum(contexts.values()),
            "questions": dict(questions), "swaps_of_eligible_questions": dict(status),
            "reason_codes": dict(reasons.most_common()), "checker": dict(checker), "checker_errors": dict(errors)}


def enumerators():
    return [search.sentence_moves("P-base"), cm.swap_moves("P-base", STRESS)]


def walks(rows, parse, mode, exports):
    counts, visited = Counter(), set()
    for index, row in rows:
        space = search.Space(row, CORPUS, index, mode, "P-base", parse, enumerators())
        if not any(m["family"] == cm.FAMILY for m in space.admitted_source_moves):
            continue
        counts["questions"] += 1
        rng = random.Random(int(digest(canonical(["swap-walks", mode, space.source_sha256])), 16))
        expanded = set()
        for _ in range(WALKS):
            state = space.root
            for _ in range(WALK_DEPTH):
                kids, kid_counts = space.children(state)
                if state.state_id not in expanded:
                    expanded.add(state.state_id)
                    counts["expanded"] += 1
                    counts["children_built"] += len(kids) + kid_counts["excluded"]
                    for key in ("excluded", "checker_failures", "refused", "duplicates", "to_source"):
                        counts[key] += kid_counts[key]
                if not kids:
                    break
                state = rng.choice(kids)
                key = (index, state.state_id)
                if key in visited:
                    continue
                visited.add(key)
                counts[f"depth_{state.depth}"] += 1
                swaps = sum(m["family"] == cm.FAMILY for m in state.moves)
                counts["visited_with_swap"] += swaps > 0
                counts["visited_with_two_swaps"] += swaps > 1
                record = state.export(state.checks)
                error = checker_error(record)
                counts["visited_checker_passed" if error is None else "visited_checker_failed"] += 1
                if swaps:
                    exports.append(record)
    return {**dict(counts), "visited": len(visited)}


def outcome(root, combo):
    """The (state id, certificate hash) of every order, None where an order is refused."""
    results = []
    for order in itertools.permutations(combo):
        state = root
        try:
            for move in order:
                state = chain.apply(state, move)
            results.append((state.state_id, state.export()["chain"]["certificate_sha256"]))
        except chain.ChainError:
            results.append(None)
    return results


def static_ok(combo):
    inside = [m["sentence_index"] for m in combo if m["family"] != cm.FAMILY]
    swaps = [m["sentence_index"] for m in combo if m["family"] == cm.FAMILY]
    return (len(set(inside)) == len(inside) and bool(swaps)
            and all(abs(a - b) >= 2 for a, b in itertools.combinations(swaps, 2)))


def order(rows, parse):
    counts = Counter()
    for index, row in rows:
        space = search.Space(row, CORPUS, index, "R1", "P-base", parse, enumerators())
        moves = space.admitted_source_moves
        if not any(m["family"] == cm.FAMILY for m in moves):
            continue
        counts["questions"] += 1
        for size in (2, 3):
            for combo in itertools.combinations(moves, size):
                if not static_ok(combo):
                    continue
                results = outcome(space.root, combo)
                kind = ("independent" if None not in results and len(set(results)) == 1 else
                        "refused_in_every_order" if set(results) == {None} else "order_dependent")
                counts[f"size_{size}_{kind}"] += 1
                if kind == "refused_in_every_order":
                    counts["swap_conflicts"] += 1
    return dict(counts)


def double(rows, parse):
    counts = Counter()
    for index, row in rows:
        space = search.Space(row, CORPUS, index, "R2", "P-base", parse, enumerators())
        for move in space.admitted_source_moves:
            if move["family"] != cm.FAMILY:
                continue
            counts["swaps"] += 1
            first = chain.apply(space.root, move)
            parsed = parse.parse(first.context)
            checks = mv.source_checks(first.row(), parsed)
            back = cm.swap_move(first.row(), parsed, move["sentence_index"], first.state_id, parse,
                                {c["sentence_index"] for c in checks})
            back.update(profile="P-base", profile_status="ALLOW", profile_checks=None)
            second = chain.apply(first, back)
            counts["returned_to_source" if second.state_id == space.root.state_id else "other_state"] += 1
            space.grow(1)
            representative = space.representative.get(first.state_id)
            if representative is None:
                counts["first_state_not_in_space"] += 1
                continue
            kids, kid_counts = space.children(representative)
            counts["merged_by_canonicalization"] += kid_counts["to_source"] > 0
    return dict(counts)


def strip(document):
    if isinstance(document, dict):
        return {k: strip(v) for k, v in document.items() if k not in VOLATILE}
    return document


def off(rows, parse):
    """Задачи 8–10 with the family off: the saved counters are reproduced."""
    result = {}
    with tempfile.TemporaryDirectory() as directory:
        moves = nir3_moves.dev(path=Path(directory) / "moves.json")
        saved = json.loads((ROOT / "outputs/nir3/moves/dev.json").read_text(encoding="utf8"))
        result["task8_moves"] = strip(moves) == strip(saved)
        chains = nir3_chain.dev(path=Path(directory) / "chain.json")
        saved = json.loads((ROOT / "outputs/nir3/chain/dev.json").read_text(encoding="utf8"))
        result["task9_chain"] = strip(chains) == strip(saved)
    saved = json.loads((ROOT / "outputs/nir3/spaces/dev.json").read_text(encoding="utf8"))["profiles"]
    again = nir3_spaces.count_profiles(rows, nir3_spaces.TASK10_PROFILES, parse, profiles.SecondParser(), time.time())
    result["task10_spaces"] = {p: again[p] == saved[p] for p in nir3_spaces.TASK10_PROFILES}
    return result


def code_sha256():
    return {p: digest((ROOT / p).read_bytes()) for p in ("nir3/context_moves.py", "nir3/chain.py", "nir3/search.py",
                                                       "nir3/moves.py", "scripts/nir3_swaps.py")}


def dev(path=OUTPUT / "dev.json", limit=None, skip_off=False):
    rows = [(i, row) for i, row in enumerate(rows_of(DEV)[:limit])]
    parse = mv.parser()
    started = time.time()
    report = {"schema": "nir3_swaps_dev", "input": DEV, "input_sha256": digest((ROOT / DEV).read_bytes()),
              "walks": WALKS, "walk_depth": WALK_DEPTH, "stress_decisions": list(STRESS), "code_sha256": code_sha256()}
    report["pairs"] = pairs(rows, parse)
    print("pairs", report["pairs"], round(time.time() - started, 1), flush=True)
    exports = []
    report["walks_by_mode"] = {mode: walks(rows, parse, mode, exports) for mode in chain.MODES}
    print("walks", report["walks_by_mode"], round(time.time() - started, 1), flush=True)
    report["order_r1"] = order(rows, parse)
    print("order", report["order_r1"], round(time.time() - started, 1), flush=True)
    report["double_r2"] = double(rows, parse)
    print("double", report["double_r2"], round(time.time() - started, 1), flush=True)
    report["mutation"] = {"exports_with_swap": len(exports), "mutants": nir3_chain.mutation(exports)}
    print("mutation", round(time.time() - started, 1), flush=True)
    if not skip_off:
        report["family_off"] = off(rows, parse)
        print("off", report["family_off"], round(time.time() - started, 1), flush=True)
    report["seconds"] = round(time.time() - started, 1)
    if limit is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(path, json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return report


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["dev"])
    args = cli.parse_args(argv)
    dev()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
