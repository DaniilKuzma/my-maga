"""Risk detectors of semester 4 for the defect classes of the review of NIR-3 (PLAN_NIR4.md, block 3;
research/method.md §18), the guards focus and boundaries of the second review (PLAN_SECOND_REVIEW.md, Задача 11;
research/method.md §21) and the guard case of the finishing of the complex (PLAN_NIR4_FINISH.md, Задача 1; research/
method.md §22), which work the same way.

A detector reads the parses of the text a move is enumerated on (the source in R1, the current state in R2) — the
first parser (Natasha, the parser of the generator) and the second one (UDPipe on the shared segmentation, the
parser of P-strict) — and the group, the insertion position and the family of the move. It returns the codes of its
conditions that hold (method.md §18.2). apply() marks the moves of a text after the profile (as nir3/profiles.py):
a move with the profile status ALLOW becomes DEFER if a detector fires, DEFER and REJECT do not change, and the
codes are written to every move. The decision of the generator (move["decision"]) is kept.

The notation of method.md §18.2 is the attribute names of Context: sigma (the sentence; its record — sentence), group
(G), head (h), parent (p), destination (t), block (B(p)), crossed, main (M of adverbial_clause_swap),
previous/following (prev, next), second_head (U-head), chain_up, nonfinite, time words.
"""
from __future__ import annotations

from functools import lru_cache

from nir1.placement import predicate_members

CLAUSE_SWAP = "adverbial_clause_swap"
NONFINITE = {"Part", "Conv", "Inf"}
FIELDS = ("id", "start", "stop", "text")


def nonfinite(token):
    """A non-finite verb form: VERB or AUX with VerbForm Part, Conv or Inf (method.md §18.2)."""
    return token["pos"] in {"VERB", "AUX"} and token["feats"].get("VerbForm") in NONFINITE


def punctuation(token):
    return token is not None and token["pos"] == "PUNCT"


@lru_cache(maxsize=65536)
def noun_normal_form(word):
    """The normal form of the first pymorphy3 parse with the part of speech NOUN, or None."""
    from nir1.quality import analyzer
    return next((p.normal_form for p in analyzer().parse(word) if p.tag.POS == "NOUN"), None)


class Context:
    """One move on the parses of the text it is enumerated on (method.md §18.2)."""

    def __init__(self, parsed, secondary, move):
        sentence = parsed["sentences"][move["sentence_index"]]
        self.sentence = sentence
        ids = set(sentence["token_ids"])
        self.sigma = [t for t in parsed["tokens"] if t["id"] in ids]
        self.lookup = {t["id"]: t for t in self.sigma}
        self.second = {t["id"]: t for t in secondary["tokens"] if t["id"] in ids}
        self.index = {t["id"]: i for i, t in enumerate(self.sigma)}
        self.move, self.family, self.position = move, move["family"], move.get("position")
        group = move["group"]
        self.ids = set(group["token_ids"])
        self.group = [t for t in self.sigma if t["id"] in self.ids]
        self.head, self.parent = self.lookup.get(group["head_id"]), self.lookup.get(group["parent_id"])
        self.destination = move["destination_original_offset"]
        self.block = ({t["id"] for t in predicate_members(self.sigma, self.parent["id"])}
                      if self.parent is not None else set())

    # ---- neighbours -------------------------------------------------------------------------------------------

    def previous(self, token):
        """prev(x): the token of sigma right before x, punctuation included; None at the start of sigma."""
        i = self.index[token["id"]]
        return self.sigma[i - 1] if i > 0 else None

    def following(self, token):
        """next(x): the token of sigma right after x, punctuation included; None at the end of sigma."""
        i = self.index[token["id"]]
        return self.sigma[i + 1] if i + 1 < len(self.sigma) else None

    @property
    def first(self):
        return self.group[0] if self.group else None

    @property
    def last(self):
        return self.group[-1] if self.group else None

    # ---- the move ---------------------------------------------------------------------------------------------

    def crossed(self):
        """The tokens of sigma outside G between G and t (method.md §18.2)."""
        if not self.group:
            return []
        begin, end, t = self.group[0]["start"], self.group[-1]["stop"], self.destination
        if t <= begin:
            return [x for x in self.sigma if x["id"] not in self.ids and t <= x["start"] < begin]
        return [x for x in self.sigma if x["id"] not in self.ids and end <= x["start"] < t]

    def main(self):
        """M of adverbial_clause_swap: the tokens of the main part — sigma without the clause, the comma between the
        parts and the final punctuation (the layout of nir1/families.py::propose_clause)."""
        if not self.group:
            return []
        begin, end = self.group[0]["start"], self.group[-1]["stop"]
        final = self.sigma[-1]["start"]
        layout = (self.move.get("family_check") or {}).get("layout")
        if layout == "clause_first":
            return [x for x in self.sigma if end + 2 <= x["start"] < final]
        if layout == "clause_last":
            return [x for x in self.sigma if x["start"] < begin - 2]
        return [x for x in self.sigma if x["id"] not in self.ids and x["pos"] != "PUNCT"]

    # ---- the trees --------------------------------------------------------------------------------------------

    def second_head(self, token):
        """U-head(x): the head of x by the second parser, a token of sigma or None (the root of the second tree)."""
        second = self.second.get(token["id"])
        return self.lookup.get(second["head_id"]) if second is not None else None

    def chain_up(self, token):
        """x and its heads by the first parser up to p, p excluded (to the root if p is not an ancestor)."""
        chain, seen = [], set()
        parent = self.parent["id"] if self.parent is not None else None
        while token is not None and token["id"] != parent and token["id"] not in seen:
            seen.add(token["id"])
            chain.append(token)
            token = self.lookup.get(token["head_id"])
        return chain

    def subtree(self, token):
        """The tokens of the subtree of x by the first parser, in order."""
        ids, frontier = {token["id"]}, [token["id"]]
        while frontier:
            current = frontier.pop()
            for x in self.sigma:
                if x["head_id"] == current and x["id"] not in ids:
                    ids.add(x["id"])
                    frontier.append(x["id"])
        return [x for x in self.sigma if x["id"] in ids]


def shared_segmentation(parsed, secondary):
    return ([tuple(t[f] for f in FIELDS) for t in parsed["tokens"]]
            == [tuple(t[f] for f in FIELDS) for t in secondary["tokens"]])


def detectors():
    """name -> check(context) -> list of codes. The detectors of задачи 10–12 (method.md §18.3–18.5), the guards
    focus and boundaries of the second review (PLAN_SECOND_REVIEW.md, Задача 11; method.md §21) and the guard case
    (PLAN_NIR4_FINISH.md, Задача 1; method.md §22), the guard verb_final (the blind review, 17.12.2026;
    method.md §23) and the guard object_fronting (the relabelling, 18.12.2026; method.md §24.18). The checks are named
    one by one: the analysis of the code of the stages (tests/test_nir4_stage_code.py) follows module attributes."""
    from nir4.detectors import (boundaries, case, coordination, focus, group_integrity, object_fronting,
                                predicate_attachment, verb_final)
    return {predicate_attachment.NAME: predicate_attachment.check, group_integrity.NAME: group_integrity.check,
            coordination.NAME: coordination.check, focus.NAME: focus.check, boundaries.NAME: boundaries.check,
            case.NAME: case.check, verb_final.NAME: verb_final.check, object_fronting.NAME: object_fronting.check}


def modules():
    """The modules of the detectors and guards in the order of detectors(); each has NAME, CODES and check."""
    from nir4.detectors import (boundaries, case, coordination, focus, group_integrity, object_fronting,
                                predicate_attachment, verb_final)
    return (predicate_attachment, group_integrity, coordination, focus, boundaries, case, verb_final, object_fronting)


def check_move(parsed, secondary, move, names):
    """{name: [codes]} of the detectors `names` on one move."""
    registry = detectors()
    context = Context(parsed, secondary, move)
    return {name: registry[name](context) for name in names}


def apply(moves, row, parse, second, names):
    """Mark the moves of one text (all enumerated on row["context"]) after the profile: ALLOW → DEFER if a detector
    fires; codes on every move (guard_checks), the status before the detectors in guard_status_before."""
    names = tuple(names)
    unknown = [n for n in names if n not in detectors()]
    if unknown:
        raise ValueError(f"unknown detectors {unknown}")
    if not moves or not names:
        return moves
    parsed, secondary = parse.parse(row["context"]), second.parse(row["context"])
    if not shared_segmentation(parsed, secondary):
        raise ValueError("Shared segmentation differs; detectors aborted")
    for move in moves:
        codes = check_move(parsed, secondary, move, names)
        status = move.get("profile_status", move["decision"]["status"])
        move["guard_status_before"] = status
        move["guards"] = list(names)
        move["guard_checks"] = codes
        if status == "ALLOW" and any(codes.values()):
            status = "DEFER"
        move["profile_status"] = status
    return moves
