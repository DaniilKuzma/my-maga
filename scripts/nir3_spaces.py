"""Sizes of the chain spaces on the dev part, without models (PLAN_NIR3.md, Задача 10; research/method.md §16.4).

dev — for every eligible question of data/sberquad_val_dev.jsonl, both profiles (nir3/profiles.py):
  R1 (depth D = 1..4): exact naive counts from the moves of each sentence (elementary symmetric polynomials e_k):
     sets and ordered sequences of all candidates with mapped answers (no admissibility), sets and sequences of
     admitted moves, and the canonical states actually built (nir3.chain, R1) that pass the state checks;
  R2 (depth D = 1..3, restriction of method.md §16.3): breadth-first layers of canonical states built from moves
     enumerated and admitted on the current state, the number of admitted move sequences of each length (with
     multiplicity, through states that pass the checks), and at every expansion the candidates with mapped
     answers against the admitted ones.
  -> outputs/nir3/spaces/dev.json (counts only).
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import itertools
import json
import math
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir3 import chain, moves as mv, profiles
from scripts.audit_sberquad import digest, write_atomic

OUTPUT = ROOT / "outputs/nir3/spaces"
DEV = "data/sberquad_val_dev.jsonl"
CORPUS = "sberquad_val_dev"
R1_DEPTH, R2_DEPTH = 4, 3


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


def dev(path=OUTPUT / "dev.json", limit=None):
    rows = [(i, row) for i, row in enumerate(rows_of(DEV)[:limit])]
    parse, second = mv.parser(), profiles.SecondParser()
    started = time.time()
    report = {"schema": "nir3_spaces_dev", "input": DEV, "input_sha256": digest((ROOT / DEV).read_bytes()),
              "r1_depth": R1_DEPTH, "r2_depth": R2_DEPTH, "r2_max_per_sentence": chain.R2_MAX_PER_SENTENCE,
              "code_sha256": {p: digest((ROOT / p).read_bytes()) for p in ("nir3/moves.py", "nir3/chain.py",
                                                                         "nir3/profiles.py", "scripts/nir3_spaces.py")},
              "profiles": {}}
    for profile in profiles.PROFILES:
        r1_items, r2_items, eligible = [], [], 0
        for index, row in rows:
            result = mv.enumerate_moves(row, parse)
            if not result["eligible"]:
                continue
            eligible += 1
            result = copy.deepcopy(result)
            profiles.apply(result, row, parse, profile, second)
            r1_items.append(r1_question(row, index, result["moves"], parse, profile))
            r2_items.append(R2Space(row, index, parse, profile, second).run())
        r1 = {key: summarize(r1_items, key, R1_DEPTH)
              for key in ("all_sets", "all_sequences", "sets", "sequences", "states", "states_at_depth")}
        r1["merged"] = sum(i["merged"] for i in r1_items)
        r1["excluded_by_checks"] = sum(i["excluded_by_checks"] for i in r1_items)
        r2 = {key: summarize(r2_items, key, R2_DEPTH) for key in ("states", "states_at_depth", "sequences")}
        for key in ("expansions", "candidates_with_answers", "admitted", "blocked_by_sentence_limit",
                    "children_failing_checks", "merged_into_seen"):
            r2[key] = sum(i.get(key, 0) for i in r2_items)
        report["profiles"][profile] = {"eligible_questions": eligible, "R1": r1, "R2": r2}
        print(profile, "done", round(time.time() - started, 1), flush=True)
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
