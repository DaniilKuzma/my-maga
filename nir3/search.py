"""Search strategies of NIR-3 (PLAN_NIR3.md, Задачи 12–13; research/method.md §16.9; record research/NIR3.md §7.1).

Space — the space S(D) of one source question in one mode under one profile (method.md §16.4), built only from a
generic enumeration of the moves of a state. `enumerators` are functions (row, parse, base) -> moves of the row; a
move carries profile_status (the decision of the profile) and answers (None if an annotation is not mapped), and it
is admitted if profile_status is ALLOW and every annotation is mapped. The children of a state are the canonical
states reachable by one admitted move under the rule of the mode (R1: moves enumerated once on the source, one per
sentence, nir3.chain.apply_r1; R2: moves enumerated on the state itself, the restriction of method.md §16.3,
nir3.chain.apply_r2) that pass the checks of a state (nir3.chain.checks); moves leading to one state id are one
child. A state that fails the checks is not in the space and is not expanded. Nothing below depends on the families
of moves or on the names of the profiles: other kinds of moves and profiles (Задачи 14а–14б) enter through the
enumerators.

Depth cap (research/nir3_protocol.md §4, user decision 03.10.2026): with `cap`, the layer of depth d is expanded into
depth d + 1 only if |S(d)| (the states of depth 1..d) is at most `cap`; otherwise the space of the question stays of
depth d (`depth_cap` = d) and its states of depth d have no children. Without `cap` (development runs) nothing changes.

Canonical representative (method.md §16.4, clarified in Задача 12). In R2 the children of a state depend on the path
that reached it: the limit of moves per sentence and the depth are counted along the path. The space therefore keeps
one path per state id — the first one found by its own breadth-first construction (layers in order, the states of a
layer in the order they were found, the children of a state in the order of its moves) — and every strategy works on
the graph of these representatives: S(D) is one set of states with one path each, whatever the strategy.

Strategies (method.md §16.9); the order of candidates is SHA-256(seed ‖ state id):
S0 — every state of depth 1;
S1 — random walks from the source to depth D (a generator seeded by the seed and the source state); a state not yet
     asked is queried; stops at the budget, when no state of S(D) is left unasked, or after `tries` consecutive walks
     without a new state;
S2 — breadth-first search to depth D: the layers in order, the children of each state in the hash order; stops at the
     budget or when S(D) is traversed;
S3 — greedy search by the margin of the reference answer (nir3/signal.py): the new children of the current state are
     queried in the hash order, the next current state is the first of them by the key (margin undefined, -margin,
     hash) — states with an undefined margin after all states with a defined one; stops at the budget, at depth D or
     without new children, the rest of the budget is not spent;
S4 — beam search of width b with the same key: the new children of the beam (the beam by rank, the children of each
     state in the hash order, no repeats) are queried, the new beam is the first b of them by the key.
The rule of S3 and S4 is method.md §16.9 «Правило направленных стратегий» (recorded before any query of S3 and S4).
S0–S2 do not depend on the answers of the model, so the states are planned first and queried in one ordered batch
up to the budget (the same states and order as querying one by one). S3 and S4 are adaptive: they query the
candidates of one step as one ordered batch and choose after the answers.

Every search queries the model through nir3.oracle.Session (the source outside the budget, the logical count of
distinct states) and returns the record nir3_search of research/NIR3.md §7.1 and the exports of the violating states.
"""
from __future__ import annotations

from collections import Counter
import random

from nir2 import oracle as nir2_oracle
from nir3 import chain, moves as mv, oracle, profiles
from scripts.audit_sberquad import canonical, digest

STRATEGIES = ("S0", "S1", "S2", "S3", "S4")
# Development defaults (method.md §16.9); the parameters of the protocol (D = 4, b = 4, budgets) are
# scripts/nir3_protocol.py::PROTOCOL_SETTINGS, chosen in Задача 15 (research/NIR3.md §24).
DEFAULTS = {"S0": {"depth": 1, "seed": 0}, "S1": {"depth": 3, "seed": 0, "tries": 32}, "S2": {"depth": 3, "seed": 0},
            "S3": {"depth": 3, "seed": 0}, "S4": {"depth": 3, "seed": 0, "beam": 2}}
PREDICTION_FIELDS = ("text", "start", "end", "score", "empty")
CAP = 1000  # states of S(d) above which a layer is not expanded in the protocol (research/nir3_protocol.md §4)
SKIP_REASONS = ("excluded_context", "source_incorrect", "no_moves")


def admitted(move):
    return move.get("profile_status") == "ALLOW" and move.get("answers") is not None


def sentence_moves(profile, second=None):
    """The enumerator of moves inside one sentence (nir3.moves: the five families of S2) under a profile of
    nir3.profiles; `second` is the second parser of P-strict."""
    def enumerate_(row, parse, base):
        result = mv.enumerate_moves(row, parse, base=base)
        profiles.apply(result, row, parse, profile, second)
        return result["moves"]
    enumerate_.name = f"sentence_moves:{profile}"
    return enumerate_


def order_key(seed, state):
    return digest(canonical([seed, state.state_id]))


def ordered(states, seed):
    return sorted(states, key=lambda s: order_key(seed, s))


class Space:
    def __init__(self, source, corpus, input_index, mode, profile, parse, enumerators,
                 max_per_sentence=chain.R2_MAX_PER_SENTENCE, cap=None):
        self.source, self.corpus, self.input_index = source, corpus, input_index
        self.cap, self.depth_cap = cap, None
        self.source_sha256 = digest(canonical(source))
        self.mode, self.profile, self.parse = mode, profile, parse
        self.enumerators = tuple(enumerators)
        self.max_per_sentence = max_per_sentence
        self._moves, self._edges, self._counts = {}, {}, {}
        try:
            self.root = chain.State.initial(source, corpus, input_index, mode, profile)
        except chain.ChainError:  # an annotation outside the context: the source has no moves (as ineligible)
            self.root = None
        self._layers = [[self.root]] if self.root is not None else []
        self.representative = {self.root.state_id: self.root} if self.root is not None else {}
        self.source_moves = self.moves_of(self.root) if self.root is not None else []
        self.admitted_source_moves = [m for m in self.source_moves if admitted(m)]

    def moves_of(self, state):
        """All moves of a state, any decision: R1 — of the source (also for deeper states); R2 — of the state. The
        moves of the source are enumerated on the source row, with the base of the mode."""
        if self.mode == "R1" or state.depth == 0:
            key, row = "source", state.source
            base = state.source_sha256 if self.mode == "R1" else state.state_id
        else:
            key, row, base = state.state_id, state.row(), state.state_id
        if key not in self._moves:
            self._moves[key] = [m for enumerate_ in self.enumerators for m in enumerate_(row, self.parse, base)]
        return self._moves[key]

    def successors(self, state):
        """(children, counts) of a representative by its own path, in the order of the moves, each passing the
        checks; counts — duplicates (moves to a state already among the children), to_source (R2: moves back to the
        source, which is not a state of the search), excluded (children failing the checks; checker_failures — of
        them, failing the checker itself), refused (moves the mode refuses: R1 same sentence or overlapping window, R2
        sentence limit)."""
        counts = Counter()
        if self.mode == "R1":
            used = {m["sentence_index"] for m in state.moves if m["family"] != chain.SWAP}
            applied = {m["move_id"] for m in state.moves}
            candidates = [m for m in self.admitted_source_moves if m["move_id"] not in applied
                          and (m["family"] == chain.SWAP or m["sentence_index"] not in used)]
            counts["refused"] += len(self.admitted_source_moves) - len(candidates)
        else:
            per_sentence = state.sentence_counts()
            moves = [m for m in self.moves_of(state) if admitted(m)]
            candidates = [m for m in moves if m["family"] == chain.SWAP
                          or per_sentence.get(state.source_sentence(m["sentence_index"]), 0) < self.max_per_sentence]
            counts["refused"] += len(moves) - len(candidates)
        step = lambda s, m: chain.apply(s, m, self.max_per_sentence)
        kids, seen = [], set()
        for move in candidates:
            try:
                child = step(state, move)
            except chain.ChainError:
                counts["refused"] += 1
                continue
            if child.state_id in seen:
                counts["duplicates"] += 1
                continue
            if child.state_id == self.root.state_id:  # R2: a move back to the source (method.md §16.3, item 4)
                counts["to_source"] += 1
                continue
            child.checks = chain.checks(child, self.parse)
            if not chain.admissible(child.checks):
                counts["excluded"] += 1
                counts["checker_failures"] += not child.checks["export_checker"]
                continue
            seen.add(child.state_id)
            kids.append(child)
        return kids, counts

    def grow(self, depth):
        """Extend the breadth-first construction of the representatives to `depth` (not beyond the depth cap)."""
        while self._layers and len(self._layers) <= depth and self.depth_cap is None:
            if self.cap is not None and sum(len(layer) for layer in self._layers[1:]) > self.cap:
                self.depth_cap = len(self._layers) - 1
                break
            following = []
            for state in self._layers[-1]:
                kids, counts = self.successors(state)
                self._edges[state.state_id], self._counts[state.state_id] = [c.state_id for c in kids], counts
                for child in kids:
                    if child.state_id not in self.representative:
                        self.representative[child.state_id] = child
                        following.append(child)
            self._layers.append(following)

    def children(self, state):
        """(children, counts) of a state of the space: the representatives of its children, in the order of its moves."""
        state = self.representative[state.state_id]
        self.grow(state.depth + 1)
        if state.state_id not in self._edges:  # a state of the last layer of a capped space
            return [], Counter()
        return [self.representative[i] for i in self._edges[state.state_id]], self._counts[state.state_id]

    def traverse(self, depth, asked=None):
        """The layers 1..depth of S(depth); with `asked`, None if some state of S(depth) is not in it."""
        if self.root is None:
            return [[] for _ in range(depth)]
        self.grow(depth)
        layers = self._layers[1:depth + 1]
        layers = layers + [[] for _ in range(depth - len(layers))]  # a capped space has no deeper layers
        if asked is not None and any(s.state_id not in asked for layer in layers for s in layer):
            return None
        return layers

    def unasked_exists(self, depth, asked):
        return self.traverse(depth, asked) is None

    def layers(self, depth):
        """Numbers of states of S(depth) by depth 1..depth."""
        return [len(layer) for layer in self.traverse(depth)]

    def sequences(self, depth):
        """Numbers of admitted move sequences of length 1..depth with multiplicity, along the children of the
        representatives (Задача 14г): moves back to the source and children failing the checks are not counted."""
        if self.root is None:
            return [0] * depth
        self.grow(depth)
        paths, numbers = {self.root.state_id: 1}, []
        for _ in range(depth):
            following = Counter()
            for state_id, count in paths.items():
                for child in self._edges.get(state_id, ()):  # no edges below a capped layer
                    following[child] += count
            numbers.append(sum(following.values()))
            paths = following
        return numbers

    def expansion_counts(self, depth):
        """The counts of `successors` summed over the states expanded to build S(depth); children — edges to the
        representatives, merged — of them, edges to a state built before (Задача 14г)."""
        self.grow(depth)
        expanded = [s.state_id for layer in self._layers[:depth] for s in layer if s.state_id in self._edges]
        total = Counter()
        for state_id in expanded:
            total.update(self._counts[state_id])
        total["children"] = sum(len(self._edges[state_id]) for state_id in expanded)
        total["merged"] = total["children"] - sum(len(layer) for layer in self._layers[1:depth + 1])
        return dict(total)


# ---- one search ------------------------------------------------------------------------------------------

def group_images(state):
    """[(start, end)] in the current text of the groups moved by the chain (method.md §16.6): the image of the group
    of move j — of the source characters under the composite map in R1 (groups in source coordinates), of the
    characters of x^{j-1} under the step maps j..k in R2."""
    spans = []
    steps = None if state.mode == "R1" else [chain.positions_of(m["step_certificate"]["character_map"])
                                             for m in state.moves]
    for j, move in enumerate(state.moves):
        indices = range(move["group"]["start"], move["group"]["end"])
        if steps is None:
            images = [state.mapping[i] for i in indices if i in state.mapping]
        else:
            images = list(indices)
            for step in steps[j:]:
                images = [step[i] for i in images if i in step]
        if images:
            spans.append((min(images), max(images) + 1))
    return spans


def divergence(state, answer):
    """Type of a violation on a chain state (research/NIR2.md §6.5, types 3–6; inside_moved_group — any moved group
    of the chain, method.md §16.6). For a state of depth 1 it equals nir2.oracle.divergence of the NIR-2 test."""
    if answer["empty"] or answer["start"] < 0:
        return "empty"
    start, end = answer["start"], answer["end"]
    golds = state.mapped_answers()
    hit = any(nir2_oracle.overlaps(start, end, a["start"], a["end"]) for a in golds)
    if hit and all(nir2_oracle.norm(answer["text"]) != nir2_oracle.norm(a["text"]) for a in golds):
        return "boundary_shift"
    if not hit and any(nir2_oracle.overlaps(start, end, *span) for span in group_images(state)):
        return "inside_moved_group"
    return "wrong_span"


def prediction(entry):
    return {k: entry["answer"][k] for k in PREDICTION_FIELDS}


class Search:
    """One strategy on one question and one model: the states it built, merges, queries and violations."""

    def __init__(self, space, session, depth):
        self.space, self.session, self.depth = space, session, depth
        self.built = {space.root.state_id: space.root}
        self.edges, self.expanded = set(), set()
        self.counts = Counter()
        self.violations, self.states = [], {}

    def expand(self, state):
        """The children of a built state not deeper than D, each as the state first built for its id."""
        if state.depth >= self.depth:
            return []
        kids, counts = self.space.children(state)
        if state.state_id not in self.expanded:
            self.expanded.add(state.state_id)
            self.counts.update(counts)
        result = []
        for child in kids:
            edge = (state.state_id, child.state_id)
            if child.state_id in self.built:
                if edge not in self.edges:
                    self.counts["merged"] += 1
            else:
                self.built[child.state_id] = child
            self.edges.add(edge)
            result.append(self.built[child.state_id])
        return result

    def ask(self, states):
        """Query the states in order (new ones, up to the budget) and record the violations; returns the given states
        that are queried now (new or before), in their order."""
        before = set(self.session.queried)
        items = [(s.state_id, s.row()) for s in states if s.state_id not in before]
        self.session.query_many(items)
        by_id = {s.state_id: s for s in states}
        for index, key in enumerate(self.session.order):
            if key in before or key not in by_id:
                continue
            entry = self.session.queried[key]
            if self.session.violation(entry):
                state = by_id[key]
                self.violations.append(self.violation(state, entry, index + 1))
                self.states[key] = state
        return [s for s in states if s.state_id in self.session.queried]

    def rank(self, seed):
        """The key of method.md §16.9 (S3, S4): margin undefined last, then larger margin first, then the hash order."""
        def key(state):
            margin = self.session.queried[state.state_id]["signal"]["margin"]
            return (margin is None, -margin if margin is not None else 0.0, order_key(seed, state))
        return key

    def fresh(self, states):
        return [s for s in states if s.state_id not in self.session.queried]

    def violation(self, state, entry, query_index):
        export = state.export(getattr(state, "checks", None))
        return {"state_id": state.state_id, "depth": state.depth, "query_index": query_index,
                "moves": [m["move_id"] for m in state.moves], "families": [m["family"] for m in state.moves],
                "positions": [m["position"] for m in state.moves], "prediction": prediction(entry),
                "em": entry["em"], "f1": entry["f1"], "divergence": divergence(state, entry["answer"]),
                "certificate_sha256": export["chain"]["certificate_sha256"]}


def plan_s0(search, params, budget):
    return ordered(search.expand(search.space.root), params["seed"]), None


def plan_s1(search, params, budget):
    """Random walks; the plan is the sequence of new states in the order the walks reach them."""
    root = search.space.root
    rng = random.Random(int(digest(canonical(["S1", params["seed"], root.state_id])), 16))
    plan, planned, misses = [], set(), 0
    stop = None
    while budget is None or len(plan) < budget:
        state, new = root, False
        for _ in range(params["depth"]):
            kids = ordered(search.expand(state), params["seed"])
            if not kids:
                break
            state = rng.choice(kids)
            if state.state_id not in planned:
                planned.add(state.state_id)
                plan.append(state)
                new = True
                if budget is not None and len(plan) >= budget:
                    break
        if new:
            misses = 0
            continue
        misses += 1
        if not search.space.unasked_exists(params["depth"], planned):
            stop = "space"
            break
        if misses >= params["tries"]:
            stop = "tries"
            break
    return plan, stop


def plan_s2(search, params, budget):
    plan, layer = [], [search.space.root]
    visited = {search.space.root.state_id}
    for _ in range(params["depth"]):
        following = []
        for state in layer:
            for child in ordered(search.expand(state), params["seed"]):
                if child.state_id in visited:
                    continue
                visited.add(child.state_id)
                plan.append(child)
                following.append(child)
                if budget is not None and len(plan) >= budget:
                    return plan, None
        layer = following
    return plan, None


def run_s3(search, params):
    """Greedy search (method.md §16.9): returns the stop reason, `budget` or `strategy`."""
    state = search.space.root
    for _ in range(params["depth"]):
        candidates = search.fresh(ordered(search.expand(state), params["seed"]))
        if not candidates:
            return "strategy"
        asked = search.ask(candidates)
        if len(asked) < len(candidates):
            return "budget"
        state = min(asked, key=search.rank(params["seed"]))
    return "strategy"


def run_s4(search, params):
    """Beam search of width params["beam"] (method.md §16.9): returns the stop reason, `budget` or `strategy`."""
    beam = [search.space.root]
    for _ in range(params["depth"]):
        candidates, seen = [], set()
        for state in beam:
            for child in search.fresh(ordered(search.expand(state), params["seed"])):
                if child.state_id not in seen:
                    seen.add(child.state_id)
                    candidates.append(child)
        if not candidates:
            return "strategy"
        asked = search.ask(candidates)
        if len(asked) < len(candidates):
            return "budget"
        beam = sorted(asked, key=search.rank(params["seed"]))[:params["beam"]]
    return "strategy"


PLANNED = {"S0": plan_s0, "S1": plan_s1, "S2": plan_s2}
DIRECTED = {"S3": run_s3, "S4": run_s4}


def search_id(corpus, source_sha256, model, strategy, params, mode, profile, budget):
    return digest(canonical({"corpus": corpus, "source_sha256": source_sha256, "model": model, "strategy": strategy,
                             "params": params, "mode": mode, "profile": profile, "budget": budget}))


def run(space, model_oracle, strategy, params=None, budget=None, excluded=False):
    """(record nir3_search, {state_id: export of a violating state}, [state ids queried, in order]) of one strategy
    on one question."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy}")
    params = {**DEFAULTS[strategy], **(params or {})}
    if strategy == "S0" and params["depth"] != 1:
        raise ValueError("S0 enumerates the states of depth 1")
    if strategy == "S4" and params["beam"] < 1:
        raise ValueError("S4 needs a beam width of at least 1")
    source = space.source
    identity = model_oracle.identity
    record = {"schema": "nir3_search",
              "search_id": search_id(space.corpus, space.source_sha256, identity["model"], strategy, params,
                                     space.mode, space.profile, budget),
              "corpus": space.corpus, "input_index": space.input_index, "source_id": source.get("id"),
              "source_sha256": space.source_sha256, "context_cluster": digest(source["context"]),
              "model": identity["model"], "revision": identity["revision"],
              "settings_sha256": identity["settings_sha256"], "strategy": strategy, "params": params,
              "mode": space.mode, "profile": space.profile, "budget": budget}
    admitted_moves = space.admitted_source_moves
    moves = {"moves": len(admitted_moves), "moves_rejected": len(space.source_moves) - len(admitted_moves),
             "moves_answer_sentence": sum(m["answer_sentence"] for m in admitted_moves)}
    if excluded:
        return {**record, **skipped(None, "excluded_context", moves)}, {}, []
    session = oracle.Session(model_oracle, source, budget)
    if not session.source_correct:
        return {**record, **skipped(session, "source_incorrect", moves)}, {}, []
    if not admitted_moves:
        return {**record, **skipped(session, "no_moves", moves)}, {}, []
    search = Search(space, session, params["depth"])
    if strategy in PLANNED:
        plan, stop = PLANNED[strategy](search, params, budget)
        search.ask(plan)
    else:
        stop = DIRECTED[strategy](search, params)
    complete = not space.unasked_exists(params["depth"], set(session.queried))
    stopped_by = "space" if complete else (stop if stop in ("tries", "strategy") else "budget")
    depth_of = {k: space.representative[k].depth for k in session.order}
    first = search.violations[0] if search.violations else None
    record.update(source_fields(session))
    if space.cap is not None:  # protocol runs: the depth at which the space of the question was capped, or None
        capped = space.depth_cap if space.depth_cap is not None and space.depth_cap < params["depth"] else None
        moves["depth_capped"] = capped
    record.update({
        "searched": True, "skip_reason": None,
        "space": {**moves, "states_generated": len(search.built) - 1, "states_excluded": search.counts["excluded"],
                  "moves_refused": search.counts["refused"], "duplicates": search.counts["duplicates"],
                  "to_source": search.counts["to_source"], "merged": search.counts["merged"], "complete": complete},
        "queries": session.queries,
        "queries_by_depth": {str(d): n for d, n in sorted(Counter(depth_of[k] for k in session.order).items())},
        "queried_sha256": session.queried_sha256(), "stopped_by": stopped_by,
        "first_violation": first, "queries_to_first_violation": first["query_index"] if first else None,
        "violations": search.violations})
    exports = {sid: state.export(getattr(state, "checks", None)) for sid, state in search.states.items()}
    return record, exports, session.order


def source_fields(session):
    source = session.source
    return {"source_prediction": {**prediction(source), "cache_key": source["key"]}, "source_em": source["em"],
            "source_f1": source["f1"], "source_correct": source["correct"], "source_signal": source["signal"]}


def skipped(session, reason, moves):
    fields = source_fields(session) if session is not None else {
        "source_prediction": None, "source_em": None, "source_f1": None, "source_correct": None, "source_signal": None}
    return {**fields, "searched": False, "skip_reason": reason,
            "space": {**moves, "states_generated": 0, "states_excluded": 0, "moves_refused": 0, "duplicates": 0,
                      "to_source": 0, "merged": 0, "complete": False},
            "queries": 0, "queries_by_depth": {}, "queried_sha256": digest(canonical([])), "stopped_by": "skipped",
            "first_violation": None, "queries_to_first_violation": None, "violations": []}
