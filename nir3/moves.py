"""Moves of NIR-3 (PLAN_NIR3.md, Задача 8; research/method.md §16.1).

A move is a single-step transformation of one sentence of the context with the decision of the generator of
NIR-1 in the configuration S2 of NIR-2 (candidates all, positions clause, the five families, casing strict, no
second parser, no locality: research/NIR2.md §12) — applied to every sentence σ, not only to the sentence of
the first annotation. The frozen core is called unchanged: every enumeration and check function reads the
sentence from check["sentence_index"], so a copy of the first-annotation check with another sentence index
selects σ. The decision loop repeats nir1/generator.py::Generator.generate step by step (base decision,
additional conditions, position and family checks, output annotation, character map, all annotations,
quality checks); tests/test_nir3_moves.py checks that on the sentence of the first annotation the moves equal
the candidates of the generator. In a sentence without an answer the transfer of the answers by the map is a
shift: their characters do not change.

Every move keeps the generator's candidate fields and adds sentence_index, answer_sentence, base and move_id
(research/NIR3.md §6.1). The decision is the decision of the profile P-base; P-strict is Задача 10.
"""
from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

from nir1.candidates import add_positions, propose_all
from nir1 import families as extra_families
from nir1.generator import (CachedParser, HISTORICAL_FAMILIES, KNOWN_FAMILIES, additional_conditions,
                            compact_mapping, decision, input_schema_ok)
from nir1.quality import apply_checks
from scripts import audit_sberquad as engine
from scripts.audit_sberquad import canonical, digest

ROOT = Path(__file__).resolve().parents[1]
PARSE_CACHE = ROOT / ".cache/parses"
# The generator configuration S2 of NIR-2 (profile P-base): families in the order of the NIR-2 command line.
CONFIG = {"candidates": "all", "positions": "clause", "families": list(KNOWN_FAMILIES), "casing": "strict",
          "parser_check": "none", "locality": "none"}
EXTRA = {"source_group_move": extra_families.propose_source, "place_group_move": extra_families.propose_place,
         "adverbial_clause_swap": extra_families.propose_clause}
NIR3_FIELDS = ("sentence_index", "answer_sentence", "base", "move_id")


def parser(disk=True):
    """The parser of the generator; with disk=True the persistent parse cache of generate_qa.py --parse-cache
    .cache/parses (same fingerprint), which saves time and cannot change results (nir1/parse_cache.py)."""
    if not disk:
        return CachedParser()
    from natasha.data import NEWS_EMBEDDING, NEWS_MORPH, NEWS_SYNTAX
    from nir1.parse_cache import DiskParseCache, parse_fingerprint
    packages = {p: version(p) for p in ["natasha", "navec", "slovnet", "razdel", "numpy"]}
    models = {Path(p).name: digest(Path(p).read_bytes()) for p in [NEWS_EMBEDDING, NEWS_MORPH, NEWS_SYNTAX]}
    return CachedParser(disk=DiskParseCache(PARSE_CACHE, parse_fingerprint(packages, models)))


def move_id(base, sentence_index, candidate):
    """research/NIR3.md §6.1: base is the source hash (moves on the source parse) or the state id (R2)."""
    g = candidate["group"]
    return digest(canonical([base, sentence_index, candidate["family"], candidate["position"], g["start"], g["end"],
                             candidate["destination_original_offset"]]))


def source_checks(row, parsed):
    """validate_answer of every annotation on the parse of the context (research/method.md §7)."""
    return [engine.validate_answer(row["context"], text, start, parsed["tokens"], parsed["sentences"])
            for text, start in zip(row["answers"]["text"], row["answers"]["answer_start"])]


def propose(row, parsed, check, parse):
    """Candidates of the five families for the sentence check["sentence_index"], as Generator.generate builds them
    with candidates=all, positions=clause and the S2 families (dedup by text across families as there)."""
    candidates, _ = propose_all(row, parsed, check, parse)
    for family in CONFIG["families"]:
        if family in HISTORICAL_FAMILIES:
            continue
        extra, _ = EXTRA[family](row, parsed, check, parse, CONFIG["candidates"])
        known = {c["context_sha256"] for c in candidates}
        candidates = candidates + [c for c in extra if c["context_sha256"] not in known]
    candidates, _ = add_positions(row, parsed, check, parse, candidates)
    return candidates


def decide(row, parsed, check, checks, candidates, parse):
    """The decision loop of nir1/generator.py::Generator.generate for casing strict and parser_check none."""
    for candidate in candidates:
        base = candidate["decisions"]["local"]
        hard, uncertain = additional_conditions(row, parsed, check, candidate)
        hard = list(candidate.get("position_check", {}).get("hard_reasons", [])) + hard
        uncertain = uncertain + list(candidate.get("position_check", {}).get("risk_reasons", []))
        hard = hard + list(candidate.get("family_check", {}).get("hard_reasons", []))
        uncertain = uncertain + list(candidate.get("family_check", {}).get("risk_reasons", []))
        reasons = list(base["reasons"]) + hard + uncertain
        output_check = None
        if candidate["answer"]["status"] == "MAPPED":
            new = parse.parse(candidate["context"])
            a = candidate["answer"]
            output_check = engine.validate_answer(candidate["context"], a["text"], a["start"], new["tokens"], new["sentences"])
            if output_check["status"] != "ELIGIBLE":
                hard.append("output_annotation")
                reasons.append("output_annotation")
        status = ("REJECT" if base["status"] == "REJECT" or hard else
                  "DEFER" if base["status"] == "REVIEW" or uncertain else "ALLOW")
        candidate["origin"] = "restricted_generator"
        candidate["decision"] = decision(status, reasons)
        candidate["output_check"] = output_check
        candidate["semantic_validation"] = "NOT_INDEPENDENTLY_VALIDATED"
        sent = parsed["sentences"][check["sentence_index"]]
        tokens = [t for t in parsed["tokens"] if t["id"] in sent["token_ids"]]
        g = candidate["group"]
        positions = candidate.pop("_positions", None)
        if positions is None:
            moved = engine.move_with_map(row["context"], g["start"], g["end"], candidate["destination_original_offset"],
                                         sent["start"], tokens)
            positions = moved[1]
        candidate["character_map"] = compact_mapping(positions)
        candidate["mapped_answers"] = []
        for i, (text, start) in enumerate(zip(row["answers"]["text"], row["answers"]["answer_start"])):
            mapped = engine.transfer_answer(candidate["context"], positions, start, text)
            item = dict(mapped, source_answer_index=i, source_text=text, source_start=start)
            if mapped["status"] == "MAPPED":
                transformed = parse.parse(candidate["context"])
                item["output_check"] = engine.validate_answer(candidate["context"], mapped["text"], mapped["start"],
                                                              transformed["tokens"], transformed["sentences"])
            candidate["mapped_answers"].append(item)
        annotation_reasons = []
        if any(a["status"] != "MAPPED" for a in candidate["mapped_answers"]):
            annotation_reasons.append("alternative_answer_unmappable")
        if any(a.get("output_check", {}).get("status") == "DEFER" for a in candidate["mapped_answers"]):
            annotation_reasons.append("output_annotation")
        if len(checks) > 1 and annotation_reasons:
            candidate["decision"] = decision("REJECT", candidate["decision"]["reason_codes"] + annotation_reasons)
        candidate["answers"] = ({"text": [a["text"] for a in candidate["mapped_answers"]],
                                 "answer_start": [a["start"] for a in candidate["mapped_answers"]]}
                                if all(a["status"] == "MAPPED" for a in candidate["mapped_answers"]) else None)
        candidate["source_sentence"] = sent
        apply_checks(candidate, parsed, check)
    return candidates


def enumerate_moves(row, parse, sentences=None, base=None):
    """All moves of a QA row (a source, or the row of a chain state: context, question, mapped answers).

    Returns {"eligible", "reasons", "sentences", "answer_sentences", "moves"}. An ineligible row (an annotation
    fails validate_answer, as Generator.generate defers it) has no moves. sentences restricts σ; base is the
    move-id base (default: SHA-256 of the canonical row, the source hash of the generator)."""
    base = base or digest(canonical(row))
    if not input_schema_ok(row) or row.get("is_impossible") is True:
        return {"eligible": False, "reasons": ["invalid_schema"], "sentences": 0, "answer_sentences": [], "moves": []}
    parsed = parse.parse(row["context"])
    checks = source_checks(row, parsed)
    if any(c["status"] != "ELIGIBLE" for c in checks):
        reasons = list(dict.fromkeys(r for c in checks for r in c["reasons"]))
        return {"eligible": False, "reasons": reasons, "sentences": len(parsed["sentences"]), "answer_sentences": [],
                "moves": []}
    answer_sentences = sorted({c["sentence_index"] for c in checks})
    moves = []
    for index in range(len(parsed["sentences"])) if sentences is None else sentences:
        check = dict(checks[0], sentence_index=index)
        for candidate in decide(row, parsed, check, checks, propose(row, parsed, check, parse), parse):
            candidate.update(sentence_index=index, answer_sentence=index in answer_sentences, base=base,
                             move_id=move_id(base, index, candidate))
            moves.append(candidate)
    return {"eligible": True, "reasons": [], "sentences": len(parsed["sentences"]), "answer_sentences": answer_sentences,
            "moves": moves}


def export(row, move, input_index=0):
    """The qa_handoff record of a move with mapped answers, as generate_qa.py exports an ALLOW candidate; the
    checker (scripts/check_qa_export.py) requires the export status, which is set for any decision here so that
    every move can be checked (as nir2/suite.py does for DEFER and REJECT)."""
    record = {"schema": "qa_handoff", "id": f"{input_index}:{move['family']}:{move['context_sha256']}",
              "input_index": input_index, "source": row, "source_sha256": digest(canonical(row)),
              "context": move["context"], "question": row["question"], "answers": move["answers"],
              "mapped_answers": move["mapped_answers"], "character_map": move["character_map"],
              "capitalization_changes": move["capitalization_changes"], "family": move["family"],
              "parser_check": "none", "status": "AUTOMATIC_ALLOW_NOT_SEMANTICALLY_VERIFIED"}
    if "punctuation_changes" in move:
        record["punctuation_changes"] = move["punctuation_changes"]
    return record
