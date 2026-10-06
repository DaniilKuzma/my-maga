"""Minimization with the re-derivation of subchains by the current state (PLAN_NIR4.md, Задача 14; research/method.md
§19). The code of NIR-3 (nir3/minimize.py) is not changed: the Minimizer below inherits its ddmin, interaction check,
classes and records and replaces only how a subchain is built.

R2 (method.md §16.6 and §19): a kept move m_j of the violating chain has the signature (family f, position label l,
source characters of the group g, source anchor of the insertion a). On the current state of the subchain the moves
are enumerated anew (on the parse of that state) and, among the moves admitted by the profile with the family f and
the group g, in the order of the enumeration, the move applied is
  1 exact    — the first one with the whole signature (the rule of NIR-3);
  2 position — otherwise the first one with the position label l (the position is named on the current state);
  3 anchor   — otherwise the first one with the anchor a (the same place of the source under another label).
Otherwise the subchain is inapplicable for a reason: no_group (no move of f with g on the state), not_admitted (such
moves exist, the profile admits none), no_position (admitted moves of f with g, none with l or a); refused — the
restriction of R2 (nir3.chain.apply) refused the move. R1 is unchanged: any subset of the source moves, refused when
the restriction of R1 refuses it.

Every inapplicable subchain tested in a minimization is listed in its record with the reason and the move
(inapplicable_subchains); fully_checked keeps its definition (every proper subchain of a chain of length 2..K_int
tested and applicable), so it now follows the full check of the subchains that can be derived.
"""
from __future__ import annotations

from collections import Counter

from nir3 import chain, minimize as nir3_minimize, search
from nir3.minimize import Chain, K_INT, signature

REDERIVATION = "current_state"
RULES = ("exact", "position", "anchor")
REASONS = ("no_group", "not_admitted", "no_position", "refused")


def rederive(space, state, wanted):
    """(move, rule) of the move of `state` that re-derives a move with the signature `wanted`, or (None, reason)."""
    family, position, group, anchor = wanted
    same = [(m, s) for m in space.moves_of(state) for s in [signature(state, m)] if s[0] == family and s[2] == group]
    admitted = [(m, s) for m, s in same if search.admitted(m)]
    for rule, fits in (("exact", lambda s: s == wanted), ("position", lambda s: s[1] == position),
                       ("anchor", lambda s: s[3] == anchor)):
        move = next((m for m, s in admitted if fits(s)), None)
        if move is not None:
            return move, rule
    return None, "no_group" if not same else "not_admitted" if not admitted else "no_position"


class Minimizer(nir3_minimize.Minimizer):
    """nir3.minimize.Minimizer with the re-derivation of method.md §19 and the list of inapplicable subchains."""

    def __init__(self, space, model_oracle, search_queried, k_int=K_INT):
        super().__init__(space, model_oracle, search_queried, k_int)
        self.reasons = {}  # (violation state id, kept indices) -> (reason, index of the move)
        self.rules = Counter()  # how the moves of the derived subchains were found

    def build(self, chain_, indices):
        space = self.space
        state = space.root
        key = (chain_.state.state_id, tuple(indices))
        for i in indices:
            if space.mode == "R1":
                move = chain_.moves[i]
            else:
                move, how = rederive(space, state, chain_.signatures[i])
                if move is None:
                    self.reasons[key] = (how, i)
                    return None
                self.rules[how] += 1
            try:
                state = chain.apply(state, move, space.max_per_sentence)
            except chain.ChainError:
                self.reasons[key] = ("refused", i)
                return None
        return state

    def minimize(self, state):
        result, export = super().minimize(state)
        listed = sorted(({"indices": list(indices), "move": i, "reason": reason}
                         for (sid, indices), (reason, i) in self.reasons.items() if sid == state.state_id),
                        key=lambda x: (len(x["indices"]), x["indices"]))
        result["rederivation"] = REDERIVATION
        result["inapplicable_subchains"] = listed
        result["inapplicable_reasons"] = dict(sorted(Counter(x["reason"] for x in listed).items()))
        return result, export


def minimize_search(space, model_oracle, record, queried, k_int=K_INT):
    """nir3.minimize.minimize_search with the Minimizer of this module."""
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


__all__ = ["Chain", "Minimizer", "REASONS", "REDERIVATION", "RULES", "minimize_search", "rederive"]
