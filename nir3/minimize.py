"""Minimization of violating chains and their classes (PLAN_NIR3.md, Задача 14; research/method.md §16.6, §16.7,
§16.10).

A violating chain c = (m_1, ..., m_k) is the representative path of a violating state of a search (nir3.search). A
subchain keeps the order of the moves of c and is identified by the indices of the moves it keeps.
- R1: a subchain is a subset of the moves of c, enumerated on the source; it is applied by nir3.chain.apply_r1.
- R2: a subchain is a subsequence with re-derivation (method.md §16.6): the kept moves are applied in order, and for
  every kept move m_j the move applied to the current state is the first move of that state, in the order of its
  enumeration, that is admitted and has the signature of m_j — the same family, the same position label, the same set
  of source characters in the group, and the same source anchor of the insertion (the first character at or after
  the insertion offset that comes from the source; the end of the text if there is none). No such move, or a move
  that the restriction of R2 refuses (nir3.chain.apply_r2), makes the subchain inapplicable.
test(c') builds the state of c', checks it (nir3.chain.checks: the checker, I2(в), the sentence split, admitted
steps) and asks the model; an inapplicable subchain or a state failing the checks is INAPPLICABLE (a failure of the
checker itself is counted as an implementation error), a state equal to the source is NO (the source is correct).
ddmin is Zeller & Hildebrandt 2002, fig. 5, with consecutive parts; the result is 1-minimal relative to admissible
single-move deletions. interaction(c) tests the proper subchains of a result of length 2..K_INT in the order (length,
hash) and stops at the first violating one, from which the minimization starts again. Class: single_step (length 1)
or interaction (length >= 2, no tested proper subchain violates); fully_checked — every proper subchain tested and
applicable.

Queries (method.md §16.5): a Minimizer serves all violations of one search (one strategy, question and model); Q_min
is the number of distinct states it asked the model for that the search had not asked, attributed to the first
minimization that asked them. States the search had asked are served from the cache and counted separately.
"""
from __future__ import annotations

from collections import Counter
import itertools

from nir3 import chain, search
from scripts.audit_sberquad import canonical, digest

K_INT = 4  # preliminary; the protocol fixes K_int (Задача 16)
VIOLATION, NO, INAPPLICABLE = "violation", "no", "inapplicable"
CLASSES = ("single_step", "interaction")


def origin_of(state):
    return {p: i for i, p in state.mapping.items()}


def source_chars(state, start, end, origin=None):
    origin = origin if origin is not None else origin_of(state)
    return frozenset(origin[p] for p in range(start, end) if p in origin)


def anchor(state, offset, origin=None):
    """The source index of the first character at or after `offset` that comes from the source; None at the end."""
    origin = origin if origin is not None else origin_of(state)
    return next((origin[p] for p in range(offset, len(state.context)) if p in origin), None)


def signature(state, move):
    """(family, position, source characters of the group, source anchor of the insertion) of a move of `state` — a
    move record of a chain or a move of the enumeration (method.md §16.6)."""
    origin = origin_of(state)
    group = move["group"]
    insertion = move["insertion"] if "insertion" in move else move["destination_original_offset"]
    return (move["family"], move["position"], source_chars(state, group["start"], group["end"], origin),
            anchor(state, insertion, origin))


def path_of(space, state):
    """[S_0 = source, S_1, ..., S_k] of the representative path of a state."""
    path = [state]
    while path[-1].parent_state_id is not None:
        path.append(space.representative[path[-1].parent_state_id])
    return list(reversed(path))


class Chain:
    """The violating chain of a representative state: what a subchain needs to be rebuilt."""

    def __init__(self, space, state):
        self.space, self.state = space, state
        self.length = state.depth
        self.move_ids = [m["move_id"] for m in state.moves]
        if space.mode == "R1":
            by_id = {m["move_id"]: m for m in space.admitted_source_moves}
            self.moves = [by_id[i] for i in self.move_ids]
            self.signatures = None
        else:
            path = path_of(space, state)
            self.moves = None
            self.signatures = [signature(before, after.moves[-1]) for before, after in zip(path, path[1:])]

    def key(self, indices):
        return digest(canonical([self.state.state_id, [self.move_ids[i] for i in indices]]))


class Minimizer:
    def __init__(self, space, model_oracle, search_queried, k_int=K_INT):
        self.space, self.oracle, self.k_int = space, model_oracle, k_int
        self.search_queried = set(search_queried)
        self.asked = []  # Q_min: distinct states asked here and not by the search, in order
        self._asked = set()
        self.memo = {}

    # ---- one subchain ------------------------------------------------------------------------------------

    def build(self, chain_, indices):
        """The state of a subchain, or None if it is inapplicable (R2: re-derivation failed or the restriction
        refused the move)."""
        space = self.space
        state = space.root
        for i in indices:
            if space.mode == "R1":
                try:
                    state = chain.apply_r1(state, chain_.moves[i])
                except chain.ChainError:
                    return None
                continue
            wanted = chain_.signatures[i]
            move = next((m for m in space.moves_of(state) if search.admitted(m) and signature(state, m) == wanted),
                        None)
            if move is None:
                return None
            try:
                state = chain.apply_r2(state, move, space.max_per_sentence)
            except chain.ChainError:
                return None
        return state

    def query(self, state, counts):
        entry = self.oracle.ask([state.row()])[0]
        if state.state_id in self.search_queried:
            counts["queries_from_search"] += 1
        elif state.state_id not in self._asked:
            self._asked.add(state.state_id)
            self.asked.append(state.state_id)
            counts["queries_min"] += 1
        return entry

    def test(self, chain_, indices, counts):
        """(outcome, state, entry) of a subchain; memoized per chain."""
        key = (chain_.state.state_id, tuple(indices))
        if key in self.memo:
            return self.memo[key]
        counts["subchains"] += 1
        state, entry = self.build(chain_, indices), None
        if state is None:
            counts["not_derived"] += 1
            outcome = INAPPLICABLE
        elif state.state_id == self.space.root.state_id:
            counts["to_source"] += 1
            outcome = NO
        else:
            state.checks = chain.checks(state, self.space.parse)
            if not state.checks["export_checker"]:
                counts["certificate_failures"] += 1
                outcome = INAPPLICABLE
            elif not chain.admissible(state.checks):
                counts["failed_checks"] += 1
                outcome = INAPPLICABLE
            else:
                entry = self.query(state, counts)
                outcome = NO if entry["correct"] else VIOLATION
        counts[outcome] += 1
        self.memo[key] = (outcome, state, entry)
        return self.memo[key]

    # ---- ddmin and interaction ---------------------------------------------------------------------------

    def ddmin(self, chain_, indices, counts):
        """Zeller & Hildebrandt 2002, fig. 5 (method.md §16.10); `indices` is a violating subchain."""
        c, n = list(indices), 2
        while len(c) >= 2:
            parts = [c[i * len(c) // n:(i + 1) * len(c) // n] for i in range(n)]
            part = next((p for p in parts if self.test(chain_, p, counts)[0] == VIOLATION), None)
            if part is not None:
                c, n = part, 2
                continue
            rest = next((r for r in ([x for x in c if x not in p] for p in parts)
                         if self.test(chain_, r, counts)[0] == VIOLATION), None)
            if rest is not None:
                c, n = rest, max(n - 1, 2)
                continue
            if n < len(c):
                n = min(2 * n, len(c))
                continue
            break
        return c

    def proper_subchains(self, chain_, c):
        subs = [list(s) for size in range(1, len(c)) for s in itertools.combinations(c, size)]
        return sorted(subs, key=lambda s: (len(s), chain_.key(s)))

    def interaction(self, chain_, c, counts):
        """(first violating proper subchain or None, outcomes of the tested proper subchains)."""
        outcomes = []
        for sub in self.proper_subchains(chain_, c):
            outcome = self.test(chain_, sub, counts)[0]
            outcomes.append(outcome)
            if outcome == VIOLATION:
                return sub, outcomes
        return None, outcomes

    # ---- one violating chain -----------------------------------------------------------------------------

    def minimize(self, state):
        """The record of the minimization of the chain of a violating representative state."""
        chain_ = Chain(self.space, state)
        counts = Counter()
        full = list(range(chain_.length))
        start = self.test(chain_, full, counts)
        if start[0] != VIOLATION:
            raise ValueError(f"the chain of {state.state_id} does not violate: {start[0]}")
        c = self.ddmin(chain_, full, counts)
        restarts, outcomes = 0, None
        while 2 <= len(c) <= self.k_int:
            found, outcomes = self.interaction(chain_, c, counts)
            if found is None:
                break
            restarts += 1
            c = self.ddmin(chain_, found, counts)
            outcomes = None
        outcome, minimal, entry = self.test(chain_, c, counts)
        deletions = [self.test(chain_, [x for x in c if x != i], counts)[0] for i in c] if len(c) >= 2 else []
        if outcome != VIOLATION or VIOLATION in deletions:
            raise AssertionError("ddmin returned a chain that is not 1-minimal")
        checks = chain.checks(minimal, self.space.parse)
        export = minimal.export(checks)
        klass = "single_step" if len(c) == 1 else "interaction"
        if len(c) == 1:
            fully_checked = None  # not an interacting chain
        elif outcomes is None:  # longer than K_INT: only the deletions of ddmin are tested
            fully_checked = False
        else:
            fully_checked = INAPPLICABLE not in outcomes
        return {
            "violation_state_id": state.state_id, "violation_depth": state.depth,
            "violation_moves": chain_.move_ids,
            "minimal": {"indices": c, "length": len(c), "state_id": minimal.state_id,
                        "move_ids": [chain_.move_ids[i] for i in c],
                        "derived_move_ids": [m["move_id"] for m in minimal.moves],
                        "families": [m["family"] for m in minimal.moves],
                        "positions": [m["position"] for m in minimal.moves],
                        "prediction": search.prediction(entry), "em": entry["em"], "f1": entry["f1"],
                        "divergence": search.divergence(minimal, entry["answer"]),
                        "certificate_sha256": export["chain"]["certificate_sha256"], "checks": checks},
            "class": klass, "recertified": chain.admissible(checks), "fully_checked": fully_checked,
            "interaction_tested": len(outcomes) if outcomes is not None else 0, "restarts": restarts,
            "deletions_inapplicable": deletions.count(INAPPLICABLE),
            "tests": {k: counts[k] for k in ("subchains", VIOLATION, NO, INAPPLICABLE, "not_derived", "failed_checks",
                                             "certificate_failures", "to_source")},
            "queries_min": counts["queries_min"], "queries_from_search": counts["queries_from_search"]}, export


def minimize_search(space, model_oracle, record, queried, k_int=K_INT):
    """([nir3_minimization records], {state id: export of a minimal state}, [state ids of Q_min]) for every violation
    of a search record."""
    minimizer = Minimizer(space, model_oracle, queried, k_int)
    records, exports = [], {}
    for violation in record["violations"]:
        result, export = minimizer.minimize(space.representative[violation["state_id"]])
        records.append({"schema": "nir3_minimization", "search_id": record["search_id"], "corpus": record["corpus"],
                        "input_index": record["input_index"], "source_sha256": record["source_sha256"],
                        "model": record["model"], "strategy": record["strategy"], "params": record["params"],
                        "mode": record["mode"], "profile": record["profile"], "budget": record["budget"],
                        "k_int": k_int, **result})
        exports.setdefault(result["minimal"]["state_id"], export)
    return records, exports, minimizer.asked
