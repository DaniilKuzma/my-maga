"""Standalone stdlib check of the integrity of words in qa_handoff JSONL (research/method.md §20).

scripts/check_qa_export.py checks that the transfer of the annotation is consistent with the character map; this check
adds that the text is a rearrangement of whole words: W1 — every word of the new text is the image of exactly one whole
word of the source, in order, and every word of the source is mapped whole; W2 — a case change only at the first
letter of a word; W3 — no more comma edits than steps of the families that edit commas (source_group_move); W4 — the
text changed; W5 (third review, finding 13; research/method.md §20.3) — the words of the new text are those of the
source with one contiguous block of words moved (two adjacent blocks swapped), checked on a one-step export and on
every step of a chain, not on the composite certificate of a chain. A state of a chain (field "chain") is checked as a
whole and step by step; its intermediate texts are rebuilt from the certificates of the steps (W0 — the chain is not
rebuilt into its text). A word is a maximal run of characters with str.isalnum().

Copy this file outside the project and run: python -I -S check_word_integrity.py run.allowed.jsonl
--without-w5 checks W0–W4 only: the checker as it was before W5 (the build of the EDA swap of the second review, Задача
20, whose protocol fixed that checker; decision of the user 14.10.2026).
Prints a JSON summary (counts and line numbers only, no text); the exit code is 1 when a record fails, with the counts
of the failed rules on stderr. validate(record) raises ValueError as scripts/check_qa_export.py::validate does: the
pipeline of the complex calls it beside that checker (PLAN_SECOND_REVIEW.md, Задача 10).
"""
import argparse
import json
import sys
from pathlib import Path

COMMA_FAMILIES = {"source_group_move"}  # nir1/families.py: deletes or inserts a comma
RULES = ("W0", "W1", "W2", "W3", "W4", "W5")
FIRST = 20  # line numbers of the first failures in the summary


def words(text):
    """[start, end) of every maximal run of alphanumeric characters."""
    found, start = [], None
    for i, ch in enumerate(text):
        if ch.isalnum():
            if start is None:
                start = i
        elif start is not None:
            found.append((start, i))
            start = None
    if start is not None:
        found.append((start, len(text)))
    return found


def mapping_of(character_map):
    """{source position: target position} of the runs of a character map."""
    mapping = {}
    for run in character_map["runs"]:
        begin, end, at = run["source_start"], run["source_end"], run["target_start"]
        for i in range(begin, end):
            mapping[i] = at + i - begin
    return mapping


def one_block(order):
    """W5: `order` — the numbers of the source words in the order of the new words — is 0 … n−1 with two adjacent blocks
    swapped: (0 … a−1, b … c−1, a … b−1, c … n−1) for some a ≤ b ≤ c (research/method.md §20.3)."""
    n = len(order)
    a = next((i for i in range(n) if order[i] != i), n)
    if a == n:
        return True
    b, k = order[a], a
    while k < n and order[k] == b + (k - a):
        k += 1
    c = b + (k - a)
    return b > a and order == list(range(a)) + list(range(b, c)) + list(range(a, b)) + list(range(c, n))


def certificate_failures(before, after, certificate, families, block=True):
    """The rules W1–W5 broken by one certificate of before -> after; families — the families of the steps it covers
    (None when unknown: one comma edit at most); block — whether W5 applies (not to the composite certificate of a
    chain: several steps make several moves)."""
    failed = []
    mapping = mapping_of(certificate["character_map"])
    inverse = {j: i for i, j in mapping.items()}
    source_words = words(before)
    whole = set(source_words)
    number = {start: k for k, (start, _) in enumerate(source_words)}
    order = []
    w1 = all(i in mapping for a, b in source_words for i in range(a, b))
    for a, b in words(after) if w1 else ():
        origin = [inverse.get(j) for j in range(a, b)]
        if None in origin or origin != list(range(origin[0], origin[0] + len(origin))) \
                or (origin[0], origin[-1] + 1) not in whole:
            w1 = False
            break
        order.append(number[origin[0]])
    if not w1:
        failed.append("W1")
    starts = {a for a, _ in source_words}
    if any(c["source_index"] not in starts or not before[c["source_index"]].isalpha()
           for c in certificate.get("capitalization_changes", [])):
        failed.append("W2")
    edits = len(certificate.get("punctuation_changes", []))
    allowed = 1 if families is None else sum(f in COMMA_FAMILIES for f in families)
    if edits > allowed:
        failed.append("W3")
    if before == after:
        failed.append("W4")
    if block and w1 and not one_block(order):
        failed.append("W5")
    return failed


def rebuild(source, moves, final):
    """The texts after every step of a chain, rebuilt forward from the source by the step certificates."""
    texts = [source]
    for k, move in enumerate(moves):
        certificate, previous = move["step_certificate"], texts[-1]
        mapping = mapping_of(certificate["character_map"])
        case = {c["source_index"]: c["to"] for c in certificate.get("capitalization_changes", [])}
        inserted = {e["target_index"] for e in certificate.get("punctuation_changes", []) if e["change"] == "inserted"}
        occupied = list(mapping.values()) + list(inserted)
        length = len(final) if k == len(moves) - 1 else (max(occupied) + 1 if occupied else 0)
        chars = [" "] * length
        for i, j in mapping.items():
            if j < length:
                chars[j] = case.get(i, previous[i])
        for j in inserted:
            if j < length:
                chars[j] = ","
        texts.append("".join(chars))
    return texts


def record_failures(record, block=True):
    """[(rule, where)] of one qa_handoff record: where — "composite" or "step N"; block — whether W5 applies."""
    source, context = record["source"]["context"], record["context"]
    chain = record.get("chain")
    certificate = {k: record[k] for k in ("character_map", "capitalization_changes", "punctuation_changes")
                   if k in record}
    if not chain:
        family = record.get("family")
        return [(rule, "composite") for rule in
                certificate_failures(source, context, certificate, [family] if family else None, block)]
    moves = sorted(chain["moves"], key=lambda m: m["step"])
    failed = [(rule, "composite") for rule in
              certificate_failures(source, context, certificate, [m["family"] for m in moves], block=False)]
    texts = rebuild(source, moves, context)
    if texts[-1] != context:
        failed.append(("W0", "composite"))
        return failed
    for k, move in enumerate(moves):
        failed += [(rule, f"step {move['step']}") for rule in
                   certificate_failures(texts[k], texts[k + 1], move["step_certificate"], [move["family"]], block)]
    return failed


def validate(record):
    """ValueError when a qa_handoff record breaks a rule, naming the rules and where."""
    if not isinstance(record, dict) or record.get("schema") != "qa_handoff":
        raise ValueError("unsupported export schema")
    failed = record_failures(record)
    if failed:
        raise ValueError("word integrity: " + ", ".join(f"{rule} {where}" for rule, where in failed))


def consume(path, block=True):
    summary = {"records": 0, "chain_states": 0, "certificates": {"composite": 0, "steps": 0},
               "failures": {rule: 0 for rule in RULES}, "records_failed": 0, "first_failures": []}
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict) or record.get("schema") != "qa_handoff":
                raise ValueError(f"Line {number}: unsupported export schema")  # as scripts/check_qa_export.py
            summary["records"] += 1
            summary["certificates"]["composite"] += 1
            if record.get("chain"):
                summary["chain_states"] += 1
                summary["certificates"]["steps"] += len(record["chain"]["moves"])
            failed = record_failures(record, block)
            if failed:
                summary["records_failed"] += 1
                for rule, where in failed:
                    summary["failures"][rule] += 1
                    if len(summary["first_failures"]) < FIRST:
                        summary["first_failures"].append({"line": number, "rule": rule, "where": where})
    summary["word_integrity_passed"] = summary["records_failed"] == 0
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("--without-w5", action="store_true", help="W0-W4 only: the checker before W5")
    args = cli.parse_args()
    try:
        result = consume(args.input, block=not args.without_w5)
    except (ValueError, OSError, KeyError, TypeError, IndexError) as error:
        cli.error(str(error))
    print(json.dumps(result))
    if not result["word_integrity_passed"]:
        rules = ", ".join(f"{rule}: {n}" for rule, n in result["failures"].items() if n)
        print(f"word integrity failed: {result['records_failed']} of {result['records']} records ({rules})",
              file=sys.stderr)
    sys.exit(0 if result["word_integrity_passed"] else 1)
