"""Admissibility profiles of a step (PLAN_NIR3.md, Задача 10; research/method.md §16.1).

P-base   — the decision of the generator in the configuration S2 (nir3.moves): a move is admitted if ALLOW.
P-strict — the decision of P-base, then the two optional conditions of NIR-1 in the order of the generator
           (nir1.generator.Generator.check_subtrees, then nir1.ext.locality.apply_locality):
           * the second parser (UDPipe, --parser-check subtree): ALLOW becomes DEFER if the group composition
             differs (subtree_disagreement);
           * locality of the insertion position (--locality boundary): REJECT if the insertion falls strictly
             inside a foreign constituent (inside_foreign_subtree); not applicable to adverbial_clause_swap.
Both conditions read the parse of the text the move is enumerated on (the source in R1, the current state in R2).
tests/test_nir3_profiles.py checks that on the sentence of the first annotation P-strict admits exactly what the
generator with --parser-check subtree and --locality boundary admits.

Every move gets profile, profile_checks ({"subtree", "boundary"} or None for P-base) and profile_status; the
generator's decision is kept as it is.
"""
from __future__ import annotations

from nir1.ext.locality import candidate_locality
from nir1.second_parser import compare_group

PROFILES = ("P-base", "P-strict")
FIELDS = ("id", "start", "stop", "text")


class SecondParser:
    """UDPipe on the shared Natasha segmentation (nir1.udpipe_adapter), loaded once."""

    def __init__(self):
        self._parser = None

    def parse(self, text):
        if self._parser is None:
            from nir1.udpipe_adapter import UDPipeParser
            self._parser = UDPipeParser()
        return self._parser.parse(text)


def strict_checks(parsed, secondary, move):
    """{"subtree": bool, "boundary": bool or None} of one move on the parses of its text."""
    ids = set(parsed["sentences"][move["sentence_index"]]["token_ids"])
    primary = [t for t in parsed["tokens"] if t["id"] in ids]
    second = [t for t in secondary["tokens"] if t["id"] in ids]
    comparison = compare_group(move, primary, second)
    locality = candidate_locality(parsed, move["sentence_index"], move)
    return {"subtree": comparison["subtree_agrees"],
            "boundary": None if locality is None else not locality["violations"]}


def apply(result, row, parse, profile, second=None):
    """Mark the moves of an enumerate_moves result of `row` with the decision of `profile`."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile}")
    moves = result["moves"]
    if profile == "P-base":
        for move in moves:
            move.update(profile=profile, profile_checks=None, profile_status=move["decision"]["status"])
        return moves
    if not moves:
        return moves
    parsed, secondary = parse.parse(row["context"]), second.parse(row["context"])
    if [tuple(t[f] for f in FIELDS) for t in parsed["tokens"]] != [tuple(t[f] for f in FIELDS) for t in secondary["tokens"]]:
        raise ValueError("Shared segmentation differs; subtree check aborted")
    for move in moves:
        checks = strict_checks(parsed, secondary, move)
        status = move["decision"]["status"]
        if status == "ALLOW" and not checks["subtree"]:
            status = "DEFER"
        if checks["boundary"] is False:
            status = "REJECT"
        move.update(profile=profile, profile_checks=checks, profile_status=status)
    return moves


def admitted(moves):
    return [m for m in moves if m["profile_status"] == "ALLOW"]
