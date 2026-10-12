"""Chain states of NIR-3 (PLAN_NIR3.md, Задача 9; research/method.md §16.2–16.4; contract research/NIR3.md §6).

A state is the source QA row, the current context, the composite character map μ (source index -> current
index), the source commas deleted and the current commas inserted along the chain, and the history of moves.
Case changes and mapped answers are derived from the map: κ(i) = (x⁰[i], x^k[μ(i)]) where they differ
(method.md §8, §16.2). The export of a state is a qa_handoff record that scripts/check_qa_export.py accepts
without changes; the chain lies in the additional field `chain` (nir3_chain), which the checker does not read. With
the second review (PLAN_SECOND_REVIEW.md, Задача 10) the export check of a state applies beside it the integrity of
words scripts/check_word_integrity.py (research/method.md §20, the composite and every step); a failure of either is
export_checker False with the error.

Modes (method.md §16.3):
- R1 — moves come from the enumeration on the source (nir3.moves.enumerate_moves); at most one move per sentence.
  A move is applied by splicing: its window [L, R) of the source — the characters it reads or changes; the map
  of the single step is the identity left of L and a shift by the length change right of R — must be untouched
  in the current text, and is replaced by the window of the single-step text. Overlapping windows are refused.
- R2 — moves come from the enumeration on the current state (row of the state, base = state id); several moves in
  one sentence, at most R2_MAX_PER_SENTENCE (the restriction of method.md §16.3, recorded before Задача 10).
The decision of a move under the profile of the state (nir3.profiles) is its profile_status; without it, the
generator's decision (P-base).

Swaps of adjacent sentences (nir3.context_moves, method.md §16.12) are applied through apply(); the state keeps the
order of the source sentences in the current text (order(), from the swaps of the chain), the limits of R2 count
moves per source sentence, and the sentence check compares the split with the source split in that order. An R1
move inside a sentence records its window (source coordinates) for the compatibility rule of §16.12.
"""
from __future__ import annotations

from nir1.generator import compact_mapping
from nir2.suite import certificate_sha256
from scripts import audit_sberquad as engine
from scripts import check_qa_export, check_word_integrity
from scripts.audit_sberquad import canonical, digest

MODES = ("R1", "R2")
SWAP = "sentence_swap"  # nir3.context_moves.FAMILY
PROFILES = ("P-base", "P-strict", "P-wide")  # = nir3.profiles.PROFILES (tested)
R2_MAX_PER_SENTENCE = 2  # method.md §16.3, restriction of R2 (recorded 02.10.2026 before the space counts)
MOVE_FIELDS = ("text", "start", "end", "relation", "token_ids")
CHECKER_ERRORS = (ValueError, KeyError, TypeError, IndexError)


class ChainError(ValueError):
    """A move cannot be applied to the state (mode rule, overlapping window, unmapped answer)."""


def positions_of(character_map):
    """{old index: new index} of a character map written as runs."""
    mapping = {}
    for run in character_map["runs"]:
        for old in range(run["source_start"], run["source_end"]):
            mapping[old] = run["target_start"] + old - run["source_start"]
    return mapping


def edits(punctuation_changes):
    deleted = [e["source_index"] for e in punctuation_changes or [] if e["change"] == "deleted"]
    inserted = [e["target_index"] for e in punctuation_changes or [] if e["change"] == "inserted"]
    return deleted, inserted


def step_certificate(step, case, deleted, inserted, before, after):
    """The certificate of one step relative to the text it was applied to."""
    certificate = {"character_map": compact_mapping(step), "capitalization_changes": case}
    if deleted or inserted:
        certificate["punctuation_changes"] = (
            [{"change": "deleted", "source_index": i, "char": before[i]} for i in sorted(deleted)]
            + [{"change": "inserted", "target_index": j, "char": after[j]} for j in sorted(inserted)])
    return certificate


class State:
    def __init__(self, source, corpus, input_index, mode, profile, context, mapping, deleted, inserted, moves,
                 parent_state_id=None):
        if mode not in MODES or profile not in PROFILES:
            raise ValueError(f"unknown mode {mode} or profile {profile}")
        self.source, self.corpus, self.input_index = source, corpus, input_index
        self.mode, self.profile = mode, profile
        self.context, self.mapping = context, mapping
        self.deleted, self.inserted = frozenset(deleted), frozenset(inserted)
        self.moves, self.parent_state_id = tuple(moves), parent_state_id
        self.source_sha256 = digest(canonical(source))
        starts = []
        for text, start in zip(source["answers"]["text"], source["answers"]["answer_start"]):
            mapped = [mapping.get(i) for i in range(start, start + len(text))]
            if not mapped or None in mapped or mapped != list(range(mapped[0], mapped[0] + len(mapped))):
                raise ChainError("an annotation is not mapped contiguously")
            starts.append(mapped[0])
        self.starts = starts

    @classmethod
    def initial(cls, source, corpus, input_index=0, mode="R1", profile="P-base"):
        n = len(source["context"])
        return cls(source, corpus, input_index, mode, profile, source["context"], {i: i for i in range(n)}, (), (), ())

    # ---- derived fields ----------------------------------------------------------------------------------

    @property
    def depth(self):
        return len(self.moves)

    @property
    def state_id(self):
        """research/NIR3.md §6.2: the formula of the NIR-2 test_id (nir2/suite.py)."""
        return digest(canonical([self.corpus, self.source_sha256, self.context, self.starts]))

    def mapped_answers(self):
        answers = self.source["answers"]
        return [{"source_answer_index": k, "status": "MAPPED", "source_text": text, "source_start": start,
                 "text": self.context[new:new + len(text)], "start": new, "end": new + len(text)}
                for k, (text, start, new) in enumerate(zip(answers["text"], answers["answer_start"], self.starts))]

    def answers(self):
        mapped = self.mapped_answers()
        return {"text": [a["text"] for a in mapped], "answer_start": [a["start"] for a in mapped]}

    def capitalization_changes(self):
        source = self.source["context"]
        return [{"source_index": i, "from": source[i], "to": self.context[j]}
                for i, j in sorted(self.mapping.items()) if self.context[j] != source[i]]

    def punctuation_changes(self):
        source = self.source["context"]
        return ([{"change": "deleted", "source_index": i, "char": source[i]} for i in sorted(self.deleted)]
                + [{"change": "inserted", "target_index": j, "char": self.context[j]} for j in sorted(self.inserted)])

    def certificate(self):
        certificate = {"character_map": compact_mapping(self.mapping),
                       "capitalization_changes": self.capitalization_changes()}
        punctuation = self.punctuation_changes()
        if punctuation:
            certificate["punctuation_changes"] = punctuation
        return certificate

    def single_step_check(self, move):
        """method.md §16.11, always checked by apply_r1 on a state of one R1 move: its text is the text of the move and
        its answers start where the move puts them, so its state_id is the test_id of NIR-2 (PLAN_REVIEW_FIXES.md,
        Задача 2)."""
        if self.context != move["context"]:
            raise ChainError("R1: the state of one move differs from the single-step text")
        if move.get("answers") is not None and self.starts != list(move["answers"]["answer_start"]):
            raise ChainError("R1: the answers of the state of one move differ from the single-step test")

    def row(self):
        """The QA row of the state: what the model is asked and what the generator enumerates moves on in R2."""
        return {"context": self.context, "question": self.source["question"], "answers": self.answers()}

    def order(self):
        """{position: source sentence} where the swaps of the chain moved sentences (identity elsewhere)."""
        order = {}
        for move in self.moves:
            if move.get("family") == SWAP:
                k = move["sentence_index"]
                first, second = order.get(k, k), order.get(k + 1, k + 1)
                order[k], order[k + 1] = second, first
        return order

    def source_sentence(self, position):
        return self.order().get(position, position)

    def sentence_counts(self):
        """Moves inside sentences per source sentence (swaps are not counted)."""
        counts = {}
        for move in self.moves:
            if move.get("family") != SWAP:
                key = move.get("source_sentence", move["sentence_index"])
                counts[key] = counts.get(key, 0) + 1
        return counts

    def swap_counts(self):
        counts = {}
        for move in self.moves:
            for key in move.get("source_sentences", []) if move.get("family") == SWAP else []:
                counts[key] = counts.get(key, 0) + 1
        return counts

    # ---- export ------------------------------------------------------------------------------------------

    def export(self, checks=None):
        """qa_handoff + chain (research/NIR3.md §6.2)."""
        certificate = self.certificate()
        mapped = self.mapped_answers()
        record = {"schema": "qa_handoff", "id": f"{self.input_index}:chain:{self.state_id}",
                  "input_index": self.input_index, "source": self.source, "source_sha256": self.source_sha256,
                  "context": self.context, "question": self.source["question"], "answers": self.answers(),
                  "mapped_answers": mapped, "status": "AUTOMATIC_ALLOW_NOT_SEMANTICALLY_VERIFIED", **certificate}
        record["chain"] = {
            "schema": "nir3_chain", "corpus": self.corpus, "state_id": self.state_id,
            "context_cluster": digest(self.source["context"]), "mode": self.mode, "profile": self.profile,
            "depth": self.depth, "moves": list(self.moves),
            "move_set": sorted(m["move_id"] for m in self.moves) if self.mode == "R1" else None,
            "parent_state_id": self.parent_state_id,
            "certificate_sha256": certificate_sha256(self.source_sha256, self.source["question"], certificate, mapped),
            "checks": checks}
        return record


# ---- applying a move -----------------------------------------------------------------------------------

def compose(state, context, step, deleted, inserted, record):
    """The state after a step: step = {index in state.context: index in context}; deleted — positions of
    state.context whose comma the step removed; inserted — positions of context of commas the step added."""
    mapping = {i: step[p] for i, p in state.mapping.items() if p in step}
    origin = {p: i for i, p in state.mapping.items()}
    deleted_source = set(state.deleted) | {origin[p] for p in deleted if p in origin}
    inserted_now = set(inserted) | {step[j] for j in state.inserted if j in step}
    return State(state.source, state.corpus, state.input_index, state.mode, state.profile, context, mapping,
                 deleted_source, inserted_now, state.moves + (record,), state.state_id)


def move_record(move, step, certificate):
    """research/NIR3.md §6.1; group and insertion in the coordinates the move was enumerated on."""
    return {"move_id": move["move_id"], "step": step, "sentence_index": move["sentence_index"],
            "answer_sentence": move["answer_sentence"], "family": move["family"], "position": move["position"],
            "group": {k: move["group"][k] for k in MOVE_FIELDS}, "insertion": move["destination_original_offset"],
            "status": move.get("profile_status", move["decision"]["status"]),
            "generator_status": move["decision"]["status"], "reason_codes": move["decision"]["reason_codes"],
            "profile_checks": move.get("profile_checks"), "step_certificate": certificate,
            "step_certificate_sha256": digest(canonical(certificate)),
            **({"swap": move["swap"]} if "swap" in move else {})}


def window(move, source):
    """[L, R) of the source: the characters a single-step move reads or changes, and the length change. A character
    that keeps its place but changes (the case of the first letter of a sentence that began with a lower-case one)
    belongs to the window as well (REVIEW.md, finding 1; PLAN_REVIEW_FIXES.md, Задача 2)."""
    step = positions_of(move["character_map"])
    after = move["context"]
    delta = len(after) - len(source)
    changed = {i for i, j in step.items() if after[j] != source[i]}
    left = [i for i in range(len(source)) if step.get(i) != i or i in changed]
    right = [i for i in range(len(source)) if step.get(i) != i + delta or i in changed]
    if not left:
        raise ChainError("the move does not change the text")
    begin, end = left[0], right[-1] + 1
    image = set(step.values())
    if any(j not in image and not begin <= j < end + delta for j in range(len(after))):
        raise ChainError("an inserted character lies outside the window")
    return begin, end, delta, step


def same_profile(state, move):
    if move.get("profile", state.profile) != state.profile:
        raise ChainError("the move was decided under another profile")


def apply_r1(state, move):
    """R1: a move enumerated on the source, spliced into the current text (research/method.md §16.3)."""
    if state.mode != "R1":
        raise ChainError("apply_r1 needs an R1 state")
    same_profile(state, move)
    if move["base"] != state.source_sha256:
        raise ChainError("an R1 move must be enumerated on the source")
    sentence = move["sentence_index"]
    if any(m["sentence_index"] == sentence for m in state.moves if m.get("family") != SWAP):
        raise ChainError("R1 allows one move per sentence")
    source = state.source["context"]
    begin, end, delta, single = window(move, source)
    for record in state.moves:  # compatibility with a swap of the sentence (method.md §16.12)
        if record.get("family") == SWAP and sentence in (record["sentence_index"], record["sentence_index"] + 1):
            span = record["swap"]["a"] if sentence == record["sentence_index"] else record["swap"]["b"]
            if not (span[0] <= begin and end <= span[1]):
                raise ChainError("R1: a move whose window leaves its sentence cannot meet a swap of it")
    at = state.mapping.get(begin)
    if (at is None or any(state.mapping.get(i) != at + i - begin or i in state.deleted for i in range(begin, end))
            or any(at <= j < at + end - begin for j in state.inserted)
            or state.context[at:at + end - begin] != source[begin:end]):
        raise ChainError("the window of the move was changed by another move")
    current, after = state.context, move["context"]
    context = current[:at] + after[begin:end + delta] + current[at + end - begin:]
    step = {}
    for p in range(len(current)):
        if p < at:
            step[p] = p
        elif p < at + end - begin:
            q = single.get(begin + p - at)
            if q is not None:
                step[p] = at + q - begin
        else:
            step[p] = p + delta
    removed, added = edits(move.get("punctuation_changes"))
    if (any(not begin <= c["source_index"] < end for c in move["capitalization_changes"])
            or any(not begin <= i < end for i in removed) or any(not begin <= j < end + delta for j in added)):
        raise ChainError("a case or comma change of the move lies outside the window")
    removed = [at + i - begin for i in removed]
    added = [at + j - begin for j in added]
    case = [{"source_index": at + c["source_index"] - begin, "from": c["from"], "to": c["to"]}
            for c in move["capitalization_changes"]]
    certificate = step_certificate(step, case, removed, added, current, context)
    record = move_record(move, state.depth + 1, certificate)
    record.update(window=[begin, end], source_sentence=sentence)
    result = compose(state, context, step, removed, added, record)
    if not state.moves:
        result.single_step_check(move)
    return result


def apply(state, move, max_per_sentence=R2_MAX_PER_SENTENCE):
    """Apply a move of any kind by the rules of the mode of the state."""
    if move.get("family") == SWAP:
        from nir3 import context_moves
        return context_moves.apply_swap(state, move)
    return apply_r1(state, move) if state.mode == "R1" else apply_r2(state, move, max_per_sentence)


def apply_r2(state, move, max_per_sentence=R2_MAX_PER_SENTENCE):
    """R2: a move enumerated on the current state (nir3.moves.enumerate_moves(state.row(), base=state.state_id))."""
    if state.mode != "R2":
        raise ChainError("apply_r2 needs an R2 state")
    same_profile(state, move)
    if move["base"] != state.state_id:
        raise ChainError("an R2 move must be enumerated on the current state")
    source_sentence = state.source_sentence(move["sentence_index"])
    if state.sentence_counts().get(source_sentence, 0) >= max_per_sentence:
        raise ChainError("too many moves in one sentence")
    if move["answers"] is None:
        raise ChainError("the move does not map every annotation")
    step = positions_of(move["character_map"])
    removed, added = edits(move.get("punctuation_changes"))
    certificate = step_certificate(step, move["capitalization_changes"], removed, added, state.context, move["context"])
    record = move_record(move, state.depth + 1, certificate)
    record["source_sentence"] = source_sentence
    return compose(state, move["context"], step, removed, added, record)


# ---- checks of a state ---------------------------------------------------------------------------------

def sentence_index_map(parsed):
    owner = {}
    for index, sentence in enumerate(parsed["sentences"]):
        for i in range(sentence["start"], sentence["stop"]):
            owner[i] = index
    return owner


def sentences_stable(state, source_parsed, parsed):
    """Every non-space source character mapped by μ lies in the sentence whose position is that of its source sentence
    in the order of the chain (method.md §16.3; with swaps §16.12; without swaps the same index)."""
    if len(source_parsed["sentences"]) != len(parsed["sentences"]):
        return False
    before, now = sentence_index_map(source_parsed), sentence_index_map(parsed)
    position_of = {source: position for position, source in state.order().items()}
    source = state.source["context"]
    return all(now.get(j) == position_of.get(before[i], before[i])
               for i, j in state.mapping.items() if i in before and not source[i].isspace())


def checks(state, parse):
    """research/NIR3.md §6.2: export_checker, answer_tokens, steps_allowed, sentences_stable (+ the checker's error);
    export_checker — scripts/check_qa_export.py and the integrity of words (Задача 10 of the second review)."""
    result = {"steps_allowed": all(m["status"] == "ALLOW" for m in state.moves)}
    try:
        record = state.export()
        check_qa_export.validate(record)
        check_word_integrity.validate(record)
        result["export_checker"], result["checker_error"] = True, None
    except CHECKER_ERRORS as error:
        result["export_checker"], result["checker_error"] = False, str(error)
    parsed = parse.parse(state.context)
    result["answer_tokens"] = all(
        engine.validate_answer(state.context, a["text"], a["start"], parsed["tokens"], parsed["sentences"])["status"]
        == "ELIGIBLE" for a in state.mapped_answers())
    result["sentences_stable"] = sentences_stable(state, parse.parse(state.source["context"]), parsed)
    return result


def admissible(result):
    return all(result[k] for k in ("steps_allowed", "export_checker", "answer_tokens", "sentences_stable"))
