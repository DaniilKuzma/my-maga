"""Sizes of the chain spaces on the dev part, without models (PLAN_NIR3.md, Задача 10; research/method.md §16.4).

dev — for every eligible question of data/sberquad_val_dev.jsonl, both profiles (nir3/profiles.py):
  R1 (depth D = 1..4): exact naive counts from the moves of each sentence (elementary symmetric polynomials e_k):
     sets and ordered sequences of all candidates with mapped answers (no admissibility), sets and sequences of
     admitted moves, and the canonical states actually built (nir3.chain, R1) that pass the state checks;
  R2 (depth D = 1..3, restriction of method.md §16.3): breadth-first layers of canonical states built from moves
     enumerated and admitted on the current state, the number of admitted move sequences of each length (with
     multiplicity, through states that pass the checks), and at every expansion the candidates with mapped
     answers against the admitted ones.
  -> outputs/nir3/spaces/dev.json (counts only). The profiles of Задача 10 only (P-base, P-strict).
wide — the profile P-wide on the dev part (Задача 14а; research/method.md §16.1), without models:
  moves of every eligible source under P-base and P-wide (P-base ⊆ P-wide for every question; P-wide = generator ALLOW
  or DEFER with mapped answers and a passing single-step record); random chains of P-wide (R1 and R2, WALKS walks of
  depth 3 per question, seeded by the source): every child built on the way is checked (nir3.chain.checks), the
  checker failures are counted and every visited state is validated again by scripts/check_qa_export.py; the counts of
  Задача 10 for P-base and P-strict recomputed and compared with outputs/nir3/spaces/dev.json.
  -> outputs/nir3/spaces/wide_dev.json (counts only).
recount — Задача 14г (research/NIR3.md §23), without models: for every eligible question of the dev part
  the counts of Задача 10 for the three profiles (P-base and P-strict compared with outputs/nir3/spaces/dev.json) and
  the space S(D) as the search builds it (nir3.search.Space; R1 D = 4, R2 D = 3) for the three profiles, both modes
  and two sets of moves: the five families (the experiment) and the five families with sentence_swap ALLOW (an option
  of the program after Задача 14в). Per profile, mode and set: questions with states of each depth, states per question
  (mean, median, p90, p95, max), questions whose S(d) has more states than the budgets 8, 16, 32, 64, sequences with
  multiplicity against canonical states (Ц5); S(D) against the states of Задача 10 question by question; the nesting
  of the state sets (P-strict ⊆ P-base ⊆ P-wide; without swaps ⊆ with swaps). Questions run in WORKERS processes;
  every count is a function of one question, so the result does not depend on their number.
  -> outputs/nir3/spaces/recount_dev.json (counts only).
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import itertools
import json
import math
import multiprocessing
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir3 import chain, context_moves, moves as mv, profiles, search
from scripts import check_qa_export
from scripts.audit_sberquad import canonical, digest, write_atomic

OUTPUT = ROOT / "outputs/nir3/spaces"
DEV = "data/sberquad_val_dev.jsonl"
CORPUS = "sberquad_val_dev"
R1_DEPTH, R2_DEPTH = 4, 3
TASK10_PROFILES = ("P-base", "P-strict")
WALKS, WALK_DEPTH = 5, 3


def rows_of(path):
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf8").splitlines() if line.strip()]


def elementary(counts, depth):
    """[e_0, e_1, ..., e_depth] of the per-sentence counts."""
    e = [1] + [0] * depth
    for n in counts:
        for k in range(depth, 0, -1):
            e[k] += e[k - 1] * n
    return e


def naive(counts, depth):
    """Cumulative sets and ordered sequences of length 1..D (one move per sentence)."""
    e = elementary(counts, depth)
    sets = [sum(e[1:d + 1]) for d in range(1, depth + 1)]
    sequences = [sum(math.factorial(k) * e[k] for k in range(1, d + 1)) for d in range(1, depth + 1)]
    return sets, sequences


def per_sentence(moves, admitted_only):
    counts = Counter()
    for move in moves:
        if move["answers"] is None:
            continue
        if admitted_only and move["profile_status"] != "ALLOW":
            continue
        counts[move["sentence_index"]] += 1
    return list(counts.values())


def r1_question(row, index, moves, parse, profile):
    admitted = [m for m in moves if m["profile_status"] == "ALLOW"]
    all_sets, all_sequences = naive(per_sentence(moves, False), R1_DEPTH)
    sets, sequences = naive(per_sentence(moves, True), R1_DEPTH)
    seen, by_depth, merged, excluded = set(), Counter(), 0, 0
    for size in range(1, R1_DEPTH + 1):
        for combo in itertools.combinations(admitted, size):
            if len({m["sentence_index"] for m in combo}) < size:
                continue
            state = chain.State.initial(row, CORPUS, index, "R1", profile)
            for move in combo:
                state = chain.apply_r1(state, move)
            if not chain.admissible(chain.checks(state, parse)):
                excluded += 1
                continue
            if state.state_id in seen:
                merged += 1
                continue
            seen.add(state.state_id)
            by_depth[size] += 1
    exact = [by_depth[d] for d in range(1, R1_DEPTH + 1)]
    return {"all_sets": all_sets, "all_sequences": all_sequences, "sets": sets, "sequences": sequences,
            "states": list(itertools.accumulate(exact)), "states_at_depth": exact, "merged": merged,
            "excluded_by_checks": excluded}


class R2Space:
    """Breadth-first R2 space of one question under one profile, with sequence counts (method.md §16.4)."""

    def __init__(self, row, index, parse, profile, second):
        self.row, self.index, self.parse, self.profile, self.second = row, index, parse, profile, second
        self.children_of = {}
        self.stats = Counter()

    def children(self, state):
        if state.state_id in self.children_of:
            return self.children_of[state.state_id]
        row = state.row()
        result = mv.enumerate_moves(row, self.parse, base=state.state_id)
        profiles.apply(result, row, self.parse, self.profile, self.second)
        counts = state.sentence_counts()
        self.stats["expansions"] += 1
        self.stats["candidates_with_answers"] += sum(m["answers"] is not None for m in result["moves"])
        admitted = [m for m in result["moves"] if m["profile_status"] == "ALLOW" and m["answers"] is not None]
        self.stats["admitted"] += len(admitted)
        allowed = [m for m in admitted if counts.get(m["sentence_index"], 0) < chain.R2_MAX_PER_SENTENCE]
        self.stats["blocked_by_sentence_limit"] += len(admitted) - len(allowed)
        kids = []
        for move in allowed:
            child = chain.apply_r2(state, move)
            if chain.admissible(chain.checks(child, self.parse)):
                kids.append(child)
            else:
                self.stats["children_failing_checks"] += 1
        self.children_of[state.state_id] = kids
        return kids

    def run(self):
        source = chain.State.initial(self.row, CORPUS, self.index, "R2", self.profile)
        seen = {source.state_id}
        frontier = {source.state_id: (source, 1)}
        new_states, sequences = [], []
        for _ in range(R2_DEPTH):
            following = {}
            for state, count in frontier.values():
                for child in self.children(state):
                    known = following.get(child.state_id)
                    following[child.state_id] = (child, count + (known[1] if known else 0))
            fresh = [sid for sid in following if sid not in seen]
            self.stats["merged_into_seen"] += len(following) - len(fresh)
            seen.update(fresh)
            new_states.append(len(fresh))
            sequences.append(sum(c for _, c in following.values()))
            frontier = following
        return {"states": list(itertools.accumulate(new_states)), "states_at_depth": new_states,
                "sequences": list(itertools.accumulate(sequences)), **dict(self.stats)}


def summarize(items, key, depth):
    """Totals, means and maxima over questions of a per-depth list field (cumulative or exact)."""
    result = {}
    for d in range(depth):
        values = [item[key][d] for item in items]
        result[str(d + 1)] = {"total": sum(values), "mean": round(statistics.mean(values), 3),
                              "median": statistics.median(values), "max": max(values),
                              "questions_nonzero": sum(v > 0 for v in values)}
    return result


def task10_items(row, index, result, parse, profile, second):
    """(R1 item, R2 item) of one eligible question under one profile; `result` — mv.enumerate_moves of the row."""
    result = copy.deepcopy(result)
    profiles.apply(result, row, parse, profile, second)
    return r1_question(row, index, result["moves"], parse, profile), R2Space(row, index, parse, profile, second).run()


def task10_aggregate(r1_items, r2_items, eligible):
    r1 = {key: summarize(r1_items, key, R1_DEPTH)
          for key in ("all_sets", "all_sequences", "sets", "sequences", "states", "states_at_depth")}
    r1["merged"] = sum(i["merged"] for i in r1_items)
    r1["excluded_by_checks"] = sum(i["excluded_by_checks"] for i in r1_items)
    r2 = {key: summarize(r2_items, key, R2_DEPTH) for key in ("states", "states_at_depth", "sequences")}
    for key in ("expansions", "candidates_with_answers", "admitted", "blocked_by_sentence_limit",
                "children_failing_checks", "merged_into_seen"):
        r2[key] = sum(i.get(key, 0) for i in r2_items)
    return {"eligible_questions": eligible, "R1": r1, "R2": r2}


def count_profiles(rows, names, parse, second, started):
    """{profile: {"eligible_questions", "R1", "R2"}} — the counts of Задача 10."""
    counted = {}
    for profile in names:
        r1_items, r2_items, eligible = [], [], 0
        for index, row in rows:
            result = mv.enumerate_moves(row, parse)
            if not result["eligible"]:
                continue
            eligible += 1
            r1, r2 = task10_items(row, index, result, parse, profile, second)
            r1_items.append(r1)
            r2_items.append(r2)
        counted[profile] = task10_aggregate(r1_items, r2_items, eligible)
        print(profile, "done", round(time.time() - started, 1), flush=True)
    return counted


def code_sha256():
    return {p: digest((ROOT / p).read_bytes()) for p in ("nir3/moves.py", "nir3/chain.py", "nir3/profiles.py",
                                                       "scripts/nir3_spaces.py")}


def dev(path=OUTPUT / "dev.json", limit=None):
    rows = [(i, row) for i, row in enumerate(rows_of(DEV)[:limit])]
    parse, second = mv.parser(), profiles.SecondParser()
    started = time.time()
    report = {"schema": "nir3_spaces_dev", "input": DEV, "input_sha256": digest((ROOT / DEV).read_bytes()),
              "r1_depth": R1_DEPTH, "r2_depth": R2_DEPTH, "r2_max_per_sentence": chain.R2_MAX_PER_SENTENCE,
              "code_sha256": code_sha256(), "profiles": count_profiles(rows, TASK10_PROFILES, parse, second, started)}
    report["seconds"] = round(time.time() - started, 1)
    if limit is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(path, json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return report


def source_moves(rows, parse):
    """Moves of the sources under P-base and P-wide (research/method.md §16.1)."""
    counts, questions = Counter(), Counter()
    for _, row in rows:
        result = mv.enumerate_moves(row, parse)
        if not result["eligible"]:
            continue
        questions["eligible"] += 1
        base, wide_ = copy.deepcopy(result), copy.deepcopy(result)
        profiles.apply(base, row, parse, "P-base")
        profiles.apply(wide_, row, parse, "P-wide")
        admitted_base = {m["move_id"] for m in profiles.admitted(base["moves"])}
        admitted_wide = {m["move_id"] for m in profiles.admitted(wide_["moves"])}
        questions["base_subset_of_wide"] += admitted_base <= admitted_wide
        questions["with_base_move"] += bool(admitted_base)
        questions["with_wide_move"] += bool(admitted_wide)
        for move in wide_["moves"]:
            generator, checks = move["decision"]["status"], move["profile_checks"]
            counts[f"generator_{generator}"] += 1
            if move["profile_status"] == "ALLOW":
                counts[f"admitted_{generator}"] += 1
            elif generator in profiles.WIDE:
                counts["refused_unmapped" if not checks["answers_mapped"] else "refused_checker"] += 1
        counts["admitted_base"] += len(admitted_base)
        counts["admitted_wide"] += len(admitted_wide)
    return {"questions": dict(questions), "moves": dict(counts)}


def walks(rows, parse, mode):
    """Random chains of P-wide: WALKS walks of depth WALK_DEPTH per question, seeded by the source."""
    counts, visited, deferred = Counter(), set(), set()
    for index, row in rows:
        space = search.Space(row, CORPUS, index, mode, "P-wide", parse, [search.sentence_moves("P-wide")])
        if not space.admitted_source_moves:
            continue
        counts["questions"] += 1
        rng = random.Random(int(digest(canonical(["walks", mode, space.source_sha256])), 16))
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
                try:
                    check_qa_export.validate(state.export(state.checks))
                    counts["visited_checker_passed"] += 1
                except chain.CHECKER_ERRORS:
                    counts["visited_checker_failed"] += 1
                if any(m["generator_status"] == "DEFER" for m in state.moves):
                    deferred.add(key)
    return {**dict(counts), "visited": len(visited), "visited_with_defer_step": len(deferred)}


def wide(path=OUTPUT / "wide_dev.json", limit=None):
    rows = [(i, row) for i, row in enumerate(rows_of(DEV)[:limit])]
    parse, second = mv.parser(), profiles.SecondParser()
    started = time.time()
    report = {"schema": "nir3_spaces_wide_dev", "input": DEV, "input_sha256": digest((ROOT / DEV).read_bytes()),
              "walks": WALKS, "walk_depth": WALK_DEPTH,
              "code_sha256": {**code_sha256(), "nir3/search.py": digest((ROOT / "nir3/search.py").read_bytes())},
              "sources": source_moves(rows, parse)}
    print("sources", report["sources"], round(time.time() - started, 1), flush=True)
    report["walks_by_mode"] = {mode: walks(rows, parse, mode) for mode in chain.MODES}
    print("walks", report["walks_by_mode"], round(time.time() - started, 1), flush=True)
    saved = json.loads((OUTPUT / "dev.json").read_text(encoding="utf8"))["profiles"] if limit is None else None
    again = count_profiles(rows, TASK10_PROFILES, parse, second, started)
    report["task10_reproduced"] = {p: saved is not None and again[p] == saved[p] for p in TASK10_PROFILES}
    report["seconds"] = round(time.time() - started, 1)
    if limit is None:
        write_atomic(path, json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return report


# ---- Задача 14г: the spaces of the three profiles, with and without sentence_swap ------------------------------

VARIANTS = ("moves", "moves+swaps")  # the five families (the experiment); + sentence_swap ALLOW (an option, Задача 14в)
DEPTHS = {"R1": R1_DEPTH, "R2": R2_DEPTH}
BUDGETS = (8, 16, 32, 64)
WORKERS = 6
WORKER = {}


def space_key(profile, mode, variant):
    return f"{profile}|{mode}|{variant}"


def enumerators(profile, variant, second):
    found = [search.sentence_moves(profile, second)]
    if variant == "moves+swaps":
        found.append(context_moves.swap_moves(profile))  # admitted: decision ALLOW and every annotation mapped
    return found


def space_item(row, index, mode, profile, variant, parse, second):
    """(counts of S(D) of one question as the search builds it (nir3.search.Space), the state ids of S(D))."""
    space = search.Space(row, CORPUS, index, mode, profile, parse, enumerators(profile, variant, second))
    depth = DEPTHS[mode]
    layers = space.layers(depth)
    ids = {s.state_id for layer in space.traverse(depth) for s in layer}
    item = {"states_at_depth": layers, "states": list(itertools.accumulate(layers)),
            "sequences": list(itertools.accumulate(space.sequences(depth))),
            "source_moves": len(space.admitted_source_moves),
            "source_swaps": sum(m["family"] == chain.SWAP for m in space.admitted_source_moves),
            "counts": space.expansion_counts(depth)}
    return item, ids


def init_worker():
    WORKER["parse"], WORKER["second"] = mv.parser(), profiles.SecondParser()


def recount_question(task):
    """Every space of one question: the counts of Задача 10 for the three profiles and S(D) of nir3.search for the
    profiles, modes and variants; the nesting of the state sets."""
    index, row = task
    parse, second = WORKER["parse"], WORKER["second"]
    result = mv.enumerate_moves(row, parse)
    if not result["eligible"]:
        return index, None
    item, ids = {"task10": {}, "spaces": {}}, {}
    for profile in profiles.PROFILES:
        r1, r2 = task10_items(row, index, result, parse, profile, second)
        item["task10"][profile] = {"R1": r1, "R2": r2}
        for mode in chain.MODES:
            for variant in VARIANTS:
                key = space_key(profile, mode, variant)
                item["spaces"][key], ids[key] = space_item(row, index, mode, profile, variant, parse, second)
    nested = {}
    for mode in chain.MODES:
        for variant in VARIANTS:
            strict, base, wide_ = (ids[space_key(p, mode, variant)] for p in ("P-strict", "P-base", "P-wide"))
            nested[f"{mode}|{variant}|strict_in_base_in_wide"] = strict <= base <= wide_
        for profile in profiles.PROFILES:
            nested[f"{mode}|{profile}|moves_in_moves+swaps"] = (ids[space_key(profile, mode, "moves")]
                                                                 <= ids[space_key(profile, mode, "moves+swaps")])
    item["nested"] = nested
    return index, item


def distribution(values):
    ordered = sorted(values)
    rank = lambda p: ordered[max(0, math.ceil(p * len(ordered)) - 1)]
    return {"total": sum(values), "mean": round(statistics.mean(values), 3), "median": statistics.median(values),
            "p90": rank(0.9), "p95": rank(0.95), "max": max(values)}


def share(count, total):
    return round(count / total, 4)


def space_summary(items, depth):
    """Over the eligible questions: states of S(d) per question, questions with states of each depth, questions whose
    space S(d) has more states than a budget, sequences with multiplicity (Ц5), the counts of the expansions."""
    n = len(items)
    by_depth = {}
    for d in range(1, depth + 1):
        states = [i["states"][d - 1] for i in items]
        with_depth = sum(i["states_at_depth"][d - 1] > 0 for i in items)
        over = {str(b): sum(s > b for s in states) for b in BUDGETS}
        by_depth[str(d)] = {"states": distribution(states), "sequences": sum(i["sequences"][d - 1] for i in items),
                            "questions_with_states_at_depth": with_depth,
                            "share_with_states_at_depth": share(with_depth, n),
                            "questions_over_budget": over, "share_over_budget": {b: share(c, n) for b, c in over.items()}}
    counts = Counter()
    for i in items:
        counts.update(i["counts"])
    return {"questions": n, "source_moves": sum(i["source_moves"] for i in items),
            "source_swaps": sum(i["source_swaps"] for i in items), "by_depth": by_depth,
            "expansion_counts": dict(sorted(counts.items()))}


def recount(path=OUTPUT / "recount_dev.json", limit=None, workers=WORKERS):
    rows = [(i, row) for i, row in enumerate(rows_of(DEV)[:limit])]
    started = time.time()
    items = {}
    with multiprocessing.Pool(workers, initializer=init_worker) as pool:
        for done, (index, item) in enumerate(pool.imap(recount_question, rows), 1):
            if item is not None:
                items[index] = item
            if done % 50 == 0:
                print(done, "questions", round(time.time() - started, 1), flush=True)
    ordered = [items[i] for i in sorted(items)]
    task10 = {p: task10_aggregate([i["task10"][p]["R1"] for i in ordered], [i["task10"][p]["R2"] for i in ordered],
                                  len(ordered)) for p in profiles.PROFILES}
    saved = json.loads((OUTPUT / "dev.json").read_text(encoding="utf8"))["profiles"] if limit is None else None
    spaces = {}
    for profile in profiles.PROFILES:
        for mode in chain.MODES:
            for variant in VARIANTS:
                key = space_key(profile, mode, variant)
                spaces[key] = space_summary([i["spaces"][key] for i in ordered], DEPTHS[mode])
    differ = {}  # S(D) of the search against the states of Задача 10, question by question
    for profile in profiles.PROFILES:
        for mode in chain.MODES:
            pairs = [(i["spaces"][space_key(profile, mode, "moves")]["states"], i["task10"][profile][mode]["states"])
                     for i in ordered]
            differ[f"{profile}|{mode}"] = {"questions": sum(a != b for a, b in pairs),
                                           "states": sum(abs(a[-1] - b[-1]) for a, b in pairs)}
    nested = Counter()
    for i in ordered:
        nested.update({k: int(not v) for k, v in i["nested"].items()})
    report = {"schema": "nir3_spaces_recount_dev", "input": DEV, "input_sha256": digest((ROOT / DEV).read_bytes()),
              "depths": DEPTHS, "r2_max_per_sentence": chain.R2_MAX_PER_SENTENCE, "budgets": list(BUDGETS),
              "variants": {"moves": "the five families of S2 (the experiment)",
                           "moves+swaps": "and sentence_swap with the decision ALLOW (an option of the program)"},
              "code_sha256": {**code_sha256(), **{p: digest((ROOT / p).read_bytes()) for p in (
                  "nir3/search.py", "nir3/context_moves.py", "nir3/parse_cache.py")}},
              "rows": len(rows), "eligible_questions": len(ordered),
              "task10": task10,
              "task10_reproduced": {p: saved is not None and task10[p] == saved[p] for p in TASK10_PROFILES},
              "search_space_differs_from_task10": differ,
              "nesting_violations": dict(sorted(nested.items())),
              "spaces": spaces}
    report["seconds"] = round(time.time() - started, 1)
    if limit is None:
        write_atomic(path, json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return report


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["dev", "wide", "recount"])
    cli.add_argument("--limit", type=int, default=None, help="recount: the first rows only, nothing is written")
    cli.add_argument("--workers", type=int, default=WORKERS)
    args = cli.parse_args(argv)
    if args.command == "recount":
        report = recount(limit=args.limit, workers=args.workers)
        if args.limit is not None:
            print(json.dumps(report, ensure_ascii=False, indent=1))
        return
    dev() if args.command == "dev" else wide()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
