"""Chains of the NER experiment (PLAN_NER.md, задачи 9 и 11; research/NER.md §10).

The method of NIR-3 in the reduced form: mode R1, profile P-base, strategies S0, S1, S2 (nir3/search.py), the
minimization with the check of every subchain (nir3/minimize.py) — the code of NIR-3 unchanged, the oracle by entities
nir_ner/chain_oracle.py.
- Space of a window: nir3.search.Space of the generator row of the window (id, context, question, answers), R1,
  P-base, moves of nir3/moves.py on every sentence (the configuration S2, as the single-step tests), the depth cap of
  NIR-3 (cap 1000 states, nir3/search.py::CAP). The checks of a state (both checkers with W1–W5, the tokens of the
  mentions, the stability of the sentences) are those of nir3/chain.py::checks.
- Depth: up to DEPTH = 4 and not more than the sentences of the window (R1: one move per sentence); S0 — depth 1.
- Budgets BUDGETS, seed 0 (the defaults of nir3/search.py for the other parameters: S1 tries 32).
- Records (no QA fields — the placeholders of the oracle are dropped): per search the window, model, strategy,
  budget, depth, the space counts, queries (logical, by depth), the stop, and every violating state with the violated
  mentions (type, transition of position in the carried sentences); per violation the minimal chain (length, class
  single_step / interaction, fully checked, recertified, Q_min) with its violated mentions.
"""
from __future__ import annotations

from collections import Counter

from nir3 import minimize, search
from nir_ner import definitions as d
from nir_ner.chain_oracle import ChainOracle, mentions
from nir_ner.suites import generator_row

DEPTH = 4
CAP = search.CAP
BUDGETS = (8, 16, 64)
STRATEGIES = ("S0", "S1", "S2")
MODE, PROFILE = "R1", "P-base"
SEED = 0
DROPPED = ("source_prediction", "source_em", "source_f1", "source_signal")
VIOLATION_DROPPED = ("prediction", "em", "f1", "divergence")


def depth_of(window):
    return min(DEPTH, len(window["sentence_ids"]))


def build_space(window, index, corpus, parse):
    return search.Space(generator_row(window), corpus, index, MODE, PROFILE, parse,
                        [search.sentence_moves(PROFILE)], cap=CAP)


def carried_sentences(window, state):
    """The sentences of the window in the text of a state, carried by its composite map."""
    result = []
    for start, end in window["sentences"]:
        images = [state.mapping[i] for i in range(start, end) if i in state.mapping]
        result.append([min(images), max(images) + 1])
    return result


def violated_mentions(window, state, entry):
    """[{type, transition}] of the mentions a state violates (entry of the chain oracle)."""
    gold_source = mentions(window, window)
    gold_state = mentions(window, state.row())
    sentences = carried_sentences(window, state)
    result = []
    for i in entry["ner"]["violated"]:
        before = d.position(window["context"], window["sentences"], *gold_source[i][1:])
        after = d.position(state.context, sentences, *gold_state[i][1:])
        result.append({"type": gold_source[i][0], "transition": d.transition(before, after)})
    return result


def clean(record, window, space, oracle):
    """The search record of NIR-3 without the QA placeholders, with the violated mentions of every violating state."""
    result = {k: v for k, v in record.items() if k not in DROPPED}
    result.update(window=window["id"], document=window["document"], sentences=len(window["sentence_ids"]))
    violations = []
    for violation in record["violations"]:
        state = space.representative[violation["state_id"]]
        entry = oracle.ask([state.row()])[0]
        violations.append({**{k: v for k, v in violation.items() if k not in VIOLATION_DROPPED},
                           "violated": violated_mentions(window, state, entry)})
    result["violations"] = violations
    result["first_violation"] = violations[0] if violations else None
    return result


def clean_minimization(record, window, space, oracle):
    minimal = record["minimal"]
    state = space.representative.get(minimal["state_id"])
    if state is None:  # a minimal state outside the representatives: rebuilt from its moves
        state = space.root
        for move_id in minimal["move_ids"]:
            move = next(m for m in space.admitted_source_moves if m["move_id"] == move_id)
            state = search.chain.apply(state, move)
    entry = oracle.ask([state.row()])[0]
    kept = {k: v for k, v in minimal.items() if k not in VIOLATION_DROPPED + ("checks",)}
    return {**record, "window": window["id"], "document": window["document"],
            "minimal": {**kept, "violated": violated_mentions(window, state, entry)}}


def run_window(window, index, corpus, parse, oracles, budgets=BUDGETS, strategies=STRATEGIES):
    """(search records, minimization records, space counts) of one window for every model of `oracles`
    ({model: ChainOracle})."""
    space = build_space(window, index, corpus, parse)
    depth = depth_of(window)
    counts = {"window": window["id"], "document": window["document"], "sentences": len(window["sentence_ids"]),
              "depth": depth, "moves_admitted": len(space.admitted_source_moves),
              "layers": space.layers(depth) if space.root is not None else [0] * depth,
              "depth_capped": space.depth_cap, "expansion": space.expansion_counts(depth) if space.root else {}}
    searches, minimizations = [], []
    for model, oracle in oracles.items():
        for strategy in strategies:
            params = {"depth": 1 if strategy == "S0" else depth, "seed": SEED}
            for budget in budgets:
                record, _, order = search.run(space, oracle, strategy, params, budget)
                searches.append(clean(record, window, space, oracle))
                if record["violations"]:
                    found, _, _ = minimize.minimize_search(space, oracle, record, order)
                    minimizations += [clean_minimization(m, window, space, oracle) for m in found]
    return searches, minimizations, counts


def summarize(searches, minimizations, spaces):
    """Counts of a part: the spaces, and per model, strategy and budget the windows searched, with a violation, the
    queries, the depth of the first violation, violating states by depth; minimal chains by length and class."""
    result = {"spaces": {
        "windows": len(spaces),
        "with_moves": sum(s["moves_admitted"] > 0 for s in spaces),
        "with_states_at_depth_2_or_more": sum(sum(s["layers"][1:]) > 0 for s in spaces),
        "depth_capped": sum(s["depth_capped"] is not None for s in spaces),
        "states_by_depth": {str(k + 1): sum(s["layers"][k] for s in spaces if len(s["layers"]) > k) for k in range(DEPTH)},
        "size_S_D": dict(sorted(Counter(_bucket(sum(s["layers"])) for s in spaces).items()))}, "searches": {}}
    groups = {}
    for r in searches:
        groups.setdefault((r["model"], r["strategy"], r["budget"]), []).append(r)
    for (model, strategy, budget), rows in sorted(groups.items()):
        searched = [r for r in rows if r["searched"]]
        violated = [r for r in searched if r["violations"]]
        key = f"{model}|{strategy}|{budget}"
        result["searches"][key] = {
            "windows": len(rows), "searched": len(searched),
            "skipped": dict(sorted(Counter(r["skip_reason"] for r in rows if not r["searched"]).items())),
            "windows_with_violation": len(violated),
            "windows_with_violation_only_at_depth_2_or_more": sum(min(v["depth"] for v in r["violations"]) >= 2
                                                                  for r in violated),
            "first_violation_depth": dict(sorted(Counter(str(r["first_violation"]["depth"]) for r in violated).items())),
            "queries": sum(r["queries"] for r in searched),
            "queries_by_depth": dict(sorted(sum((Counter(r["queries_by_depth"]) for r in searched), Counter()).items())),
            "violating_states_by_depth": dict(sorted(Counter(str(v["depth"]) for r in searched
                                                             for v in r["violations"]).items())),
            "stopped_by": dict(sorted(Counter(r["stopped_by"] for r in searched).items()))}
    by_model = {}
    for m in minimizations:
        entry = by_model.setdefault(f"{m['model']}|{m['strategy']}|{m['budget']}", Counter())
        entry["chains"] += 1
        entry[f"length_{m['minimal']['length']}"] += 1
        entry[m["class"]] += 1
        entry["fully_checked"] += m["fully_checked"] is True
        entry["recertified"] += m["recertified"] is True
        entry["queries_min"] += m["queries_min"]
    result["minimizations"] = {k: dict(sorted(v.items())) for k, v in sorted(by_model.items())}
    return result


def _bucket(size):
    for limit in (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000):
        if size <= limit:
            return f"<={limit}"
    return ">1000"


def minimal_state(space, minimal):
    """The minimal state of a minimization record: the representative, or the source with its moves applied."""
    space.grow(DEPTH)
    state = space.representative.get(minimal["state_id"])
    if state is None:
        state = space.root
        for move_id in minimal["move_ids"]:
            state = search.chain.apply(state, next(m for m in space.admitted_source_moves if m["move_id"] == move_id))
    if state.state_id != minimal["state_id"]:
        raise ValueError(f"the minimal state {minimal['state_id']} is not rebuilt")
    return state


def long_chain_packet(windows, long_states, corpus, parse):
    """(items, key) of the review of the distinct minimal states of length >= 2 (research/ner_protocol.md §7.4):
    items in the order SHA-256(state id) with the text of the window and of the state and the mentions; model,
    strategy and class only in the key."""
    from scripts.audit_sberquad import digest
    index = {w["id"]: (i, w) for i, w in enumerate(windows)}
    items, key = [], {"schema": "ner_chain_review_key", "items": {}}
    for number, entry in enumerate(sorted(long_states, key=lambda e: (digest(e["state_id"]), e["state_id"])), 1):
        position, window = index[entry["window"]]
        space = build_space(window, position, corpus, parse)
        state = minimal_state(space, {"state_id": entry["state_id"], "move_ids": entry.get("move_ids", [])})
        item = f"C{number:03d}"
        items.append({"item": item, "window_text": window["context"], "state_text": state.context,
                      "mentions": state.answers()["text"]})
        key["items"][item] = {**entry, "depth": state.depth, "families": [m["family"] for m in state.moves]}
    return items, key
