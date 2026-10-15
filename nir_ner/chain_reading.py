"""Reading of the chains of the NER experiment (PLAN_NER.md, задачи 10 и 11; research/ner_protocol.md §7).

НЦ1 (decision of the user 15.10.2026) — S1 against S0 at equal actual spend, the main budget MAIN_BUDGET: on every
window searched by both, S1 is cut to the number of queries S0 spent on that window, and S1 finds a violation there
when the query index of its first violating state is not above that number. A window is a win when the cut S1 finds a
violation and S0 does not, a loss in the other case. Per model: the exact two-sided sign test over the discordant
windows (nir_ner/reading.py::sign_test); «shown» — p < 0.05 and more wins than losses; «low data» — fewer than 6
discordant windows; the verdict by the majority of the models (nir_ner/reading.py::verdict), as Н1. S2 is left out:
cut to the spend of S0 it asks the same states of depth 1 in the same hash order, the difference is 0 by construction
(research/NIR4.md §32.5).
Descriptive — the share of the searched windows where the violation is found only at depth 2 or more by S2 with the
largest budget (it traverses the whole space), and the price in queries of every strategy.
НЦ2 — without a verdict: the minimal chains of the main budget by length and class, and the distinct minimal states
of length 2 or more (every one is reviewed).
"""
from __future__ import annotations

from collections import Counter

from nir_ner import reading

MAIN_BUDGET = 16
FULL_BUDGET = 64


def by_window(searches, model, strategy, budget):
    return {r["window"]: r for r in searches
            if r["model"] == model and r["strategy"] == strategy and r["budget"] == budget}


def first_index(record):
    return min(v["query_index"] for v in record["violations"]) if record["violations"] else None


def nc1(searches, model, budget=MAIN_BUDGET):
    """S1 cut to the spend of S0 against S0 on the windows searched by both."""
    s0, s1 = by_window(searches, model, "S0", budget), by_window(searches, model, "S1", budget)
    wins = losses = both = neither = 0
    windows = [w for w in sorted(s0) if s0[w]["searched"] and w in s1 and s1[w]["searched"]]
    for w in windows:
        found0 = bool(s0[w]["violations"])
        index = first_index(s1[w])
        found1 = index is not None and index <= s0[w]["queries"]
        wins += found1 and not found0
        losses += found0 and not found1
        both += found0 and found1
        neither += not found0 and not found1
    discordant = wins + losses
    p = reading.sign_test(wins, losses)
    result = reading.SHOWN if discordant >= reading.LOW_PAIRS and p < reading.ALPHA and wins > losses else \
        reading.LOW_DATA if discordant < reading.LOW_PAIRS else reading.NOT_SHOWN
    n = len(windows)
    return {"model": model, "budget": budget, "windows": n, "wins": wins, "losses": losses, "both": both,
            "neither": neither, "discordant": discordant, "p": round(p, 6), "reading": result,
            "share_s0": round((both + losses) / n, 4) if n else None,
            "share_s1_equal_spend": round((both + wins) / n, 4) if n else None,
            "share_s1_full": round(sum(bool(s1[w]["violations"]) for w in windows) / n, 4) if n else None}


def costs(searches, model, budgets=(MAIN_BUDGET, FULL_BUDGET)):
    """Mean logical queries per searched window by strategy and budget, and the queries to the first violation."""
    result = {}
    for strategy in ("S0", "S1", "S2"):
        for budget in budgets:
            rows = [r for r in by_window(searches, model, strategy, budget).values() if r["searched"]]
            firsts = [first_index(r) for r in rows if r["violations"]]
            result[f"{strategy}|{budget}"] = {
                "windows": len(rows), "queries": sum(r["queries"] for r in rows),
                "mean_queries": round(sum(r["queries"] for r in rows) / len(rows), 4) if rows else None,
                "queries_to_first_violation": dict(sorted(Counter(firsts).items()))}
    return result


def only_deep(searches, model, budget=FULL_BUDGET):
    """The searched windows where S2 with the largest budget finds violations only at depth 2 or more."""
    rows = [r for r in by_window(searches, model, "S2", budget).values() if r["searched"]]
    deep = [r["window"] for r in rows if r["violations"] and min(v["depth"] for v in r["violations"]) >= 2]
    with_violation = sum(bool(r["violations"]) for r in rows)
    return {"windows": len(rows), "with_violation": with_violation, "only_depth_2_or_more": len(deep),
            "share_of_windows": round(len(deep) / len(rows), 4) if rows else None,
            "share_of_windows_with_violation": round(len(deep) / with_violation, 4) if with_violation else None,
            "window_ids": deep}


def nc2(minimizations, budget=MAIN_BUDGET):
    """Minimal chains of the budget by model, strategy, length and class; the distinct minimal states of length >= 2
    of every budget (all of them are reviewed, research/ner_protocol.md §7.4)."""
    table, long = {}, {}
    for m in minimizations:
        if m["budget"] == budget:
            cell = table.setdefault(f"{m['model']}|{m['strategy']}", Counter())
            cell["chains"] += 1
            cell[f"length_{m['minimal']['length']}"] += 1
            cell[m["class"]] += 1
            cell["fully_checked"] += m["fully_checked"] is True
        if m["minimal"]["length"] >= 2:
            entry = long.setdefault(m["minimal"]["state_id"], {
                "state_id": m["minimal"]["state_id"], "window": m["window"], "length": m["minimal"]["length"],
                "move_ids": m["minimal"]["move_ids"],
                "class": m["class"], "fully_checked": m["fully_checked"], "models": [], "strategies": [], "budgets": []})
            for field, value in (("models", m["model"]), ("strategies", m["strategy"]), ("budgets", m["budget"])):
                if value not in entry[field]:
                    entry[field].append(value)
    return {"by_model_strategy": {k: dict(sorted(v.items())) for k, v in sorted(table.items())},
            "distinct_long_minimal_states": [long[k] for k in sorted(long)]}


def read(searches, minimizations, models):
    """НЦ1 (verdict), the descriptive parts and НЦ2 for the models."""
    per_model = {m: nc1(searches, m) for m in models}
    return {"nc1": {"models": per_model, "readings": {m: v["reading"] for m, v in per_model.items()},
                    "verdict": reading.verdict({m: v["reading"] for m, v in per_model.items()}),
                    "budgets_descriptive": {str(b): {m: nc1(searches, m, b) for m in models} for b in (8, FULL_BUDGET)}},
            "only_deep": {m: only_deep(searches, m) for m in models},
            "costs": {m: costs(searches, m) for m in models},
            "nc2": nc2(minimizations)}
