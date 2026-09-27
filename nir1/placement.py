"""Experimental insertion-position selection on the SAME groups as Generator.

Keeps clause membership and auxiliary/predicate blocks; does not repair parses.
No claim of semantic equivalence or scientific novelty is made by a certificate.
"""
from copy import deepcopy

from nir1.generator import Generator, additional_conditions, compact_mapping, MESSAGES
from nir1.quality import apply_checks
from scripts import audit_sberquad as engine

SCOPE_WORDS = engine.FOCUS | {"уже", "ещё", "еще", "действительно"}
MESSAGES_EXTRA = {
    "invalid_dependency_tree": "Разбор не образует дерево с одним корнем",
    "clause_membership": "Перенос пересекает принадлежность токенов разным клаузам",
    "predicate_block": "Позиция вставки разрывает сказуемое и его вспомогательные части",
    "scope_marker": "Перенос пересекает ограничитель или слово с чувствительной областью действия",
}


def clause_owners(tokens):
    lookup = {t["id"]: t for t in tokens}
    roots = [t for t in tokens if t["rel"] == "root"]
    if len(roots) != 1 or len(lookup) != len(tokens):
        return None
    owners = {}
    for token in tokens:
        current, visited, owner = token, set(), None
        while True:
            if current["id"] in visited:
                return None
            visited.add(current["id"])
            boundary = current["rel"] in engine.CLAUSE_RELS | {"root"} or (
                current["rel"] == "conj" and current["pos"] in {"VERB", "AUX", "ADJ"})
            if owner is None and boundary:
                owner = current["id"]
            if current["rel"] == "root":
                break
            current = lookup.get(current["head_id"])
            if current is None:
                return None
        owners[token["id"]] = owner
    return owners


def predicate_members(tokens, predicate_id):
    members = {predicate_id}
    while True:
        updated = members | {t["id"] for t in tokens if t["head_id"] in members
                             and (t["rel"] in {"aux", "aux:pass", "cop"}
                                  or t["text"].lower() == "не" and t["rel"] == "advmod")}
        if updated == members:
            return [t for t in tokens if t["id"] in members]
        members = updated


def position_options(tokens, candidate, owners):
    g = candidate["group"]
    if owners is None:
        return [candidate["destination_original_offset"]]
    owner = owners[g["parent_id"]]
    body = [t for t in tokens if owners[t["id"]] == owner and t["pos"] != "PUNCT"
            and t["rel"] not in {"mark", "cc"}]
    positions = [body[0]["start"]] if body else []
    if candidate["family"] == "time_group_move":
        block = predicate_members(tokens, g["parent_id"])
        positions.append(min(t["start"] for t in block))
        end = max(t["stop"] for t in block)
        following = next((t for t in tokens if t["start"] >= end), None)
        # Inserting at sentence-final punctuation needs a separate spacing rule.
        if following and following["pos"] != "PUNCT":
            positions.append(following["start"])
    positions.append(candidate["destination_original_offset"])
    return list(dict.fromkeys(positions))


def at_position(source, parsed, check, template, destination, parser, owners):
    sent = parsed["sentences"][check["sentence_index"]]
    tokens = [t for t in parsed["tokens"] if t["id"] in sent["token_ids"]]
    lookup = {t["id"]: t for t in tokens}
    g = template["group"]
    moved = engine.move_with_map(source["context"], g["start"], g["end"], destination, sent["start"], tokens)
    if moved is None:
        return None
    text, mapping, capitalization = moved
    candidate = deepcopy(template)
    candidate.update(context=text, context_sha256=engine.digest(text), destination_original_offset=destination,
                     capitalization_changes=capitalization, origin="clause_aware_placement")
    candidate["answer"] = engine.transfer_answer(text, mapping, source["answers"]["answer_start"][0], source["answers"]["text"][0])
    candidate["character_map"] = compact_mapping(mapping)
    candidate["group_token_mapping"] = [{"id": i, "original_start": lookup[i]["start"], "new_start": mapping.get(lookup[i]["start"])} for i in g["token_ids"]]
    group = [lookup[i] for i in g["token_ids"]]
    crossed = [t for t in tokens if min(g["start"], destination) <= t["start"] < max(g["end"], destination)]
    block = predicate_members(tokens, g["parent_id"])
    hard, uncertain = additional_conditions(source, parsed, check, candidate)
    if owners is None:
        uncertain.append("invalid_dependency_tree")
    elif any(owners[t["id"]] != owners[g["parent_id"]] for t in crossed + group):
        hard.append("clause_membership")
    if min(t["start"] for t in block) < destination < max(t["stop"] for t in block):
        hard.append("predicate_block")
    if any(t["pos"] == "PUNCT" for t in group):
        hard.append("group_punctuation")
    if any(t["text"] in {",", ";", ":", "—", "(", ")", "«", "»", '"', ".", "!", "?"} and t not in group for t in crossed):
        hard.append("crossed_boundary")
    if any(t["text"].lower() in SCOPE_WORDS for t in crossed):
        uncertain.append("scope_marker")
    if candidate["family"] == "argument_group_move" and lookup[g["head_id"]]["feats"].get("Case") != {"nsubj": "Nom", "obj": "Acc"}[g["relation"]]:
        hard.append("morphology")
    if candidate["answer"]["status"] != "MAPPED":
        hard.append("answer_transfer")
    reparsed = parser.parse(text)
    by_start = {t["start"]: t for t in reparsed["tokens"]}
    head = by_start.get(mapping.get(lookup[g["head_id"]]["start"]))
    parent = by_start.get(mapping.get(lookup[g["parent_id"]]["start"]))
    agrees = bool(head and parent and head["head_id"] == parent["id"] and head["rel"] == g["relation"])
    candidate["reparse"] = {"group_attachment_agrees": agrees, "group_head": head, "expected_parent": parent}
    if not agrees:
        uncertain.append("parser_disagreement")
    candidate["output_check"] = None
    if candidate["answer"]["status"] == "MAPPED":
        a = candidate["answer"]
        candidate["output_check"] = engine.validate_answer(text, a["text"], a["start"], reparsed["tokens"], reparsed["sentences"])
        if candidate["output_check"]["status"] != "ELIGIBLE":
            hard.append("output_annotation")
    reasons = list(dict.fromkeys(hard + uncertain))
    messages = MESSAGES | MESSAGES_EXTRA
    candidate["decision"] = {"status": "REJECT" if hard else "DEFER" if uncertain else "ALLOW",
                             "reason_codes": reasons, "explanations": [messages[r] for r in reasons]}
    candidate["placement_certificate"] = {
        "clause_owner": owners.get(g["parent_id"]) if owners else None,
        "predicate_token_ids": [t["id"] for t in block],
        "crossed_token_ids": [t["id"] for t in crossed],
        "semantic_guarantee": False,
    }
    # The old baseline decisions are invalid for a newly positioned text.
    candidate.pop("decisions", None)
    apply_checks(candidate, parsed, check)
    return candidate


class PlacementGenerator(Generator):
    def generate(self, source):
        result = super().generate(source)
        baseline = deepcopy(result["candidates"])
        result["baseline_candidates"] = baseline
        if not baseline:
            return result
        parsed = self.parser.parse(source["context"])
        check = result["input_check"]
        sent = parsed["sentences"][check["sentence_index"]]
        tokens = [t for t in parsed["tokens"] if t["id"] in sent["token_ids"]]
        owners = clause_owners(tokens)
        selected, seen = [], set()
        for template in baseline:
            attempts = [at_position(source, parsed, check, template, d, self.parser, owners)
                        for d in position_options(tokens, template, owners)]
            attempts = [a for a in attempts if a is not None]
            if not attempts:
                continue
            choice = min(attempts, key=lambda a: {"ALLOW": 0, "DEFER": 1, "REJECT": 2}[a["decision"]["status"]])
            choice["position_attempts"] = [{"destination": a["destination_original_offset"], "context_sha256": a["context_sha256"], "decision": a["decision"]} for a in attempts]
            if choice["context_sha256"] not in seen:
                selected.append(choice)
                seen.add(choice["context_sha256"])
        result["candidates"] = selected
        states = {c["decision"]["status"] for c in selected}
        status = "ALLOW" if "ALLOW" in states else "DEFER" if "DEFER" in states else "REJECT" if selected else "NO_CANDIDATE"
        result["decision"] = {"status": status, "reason_codes": [], "explanations": []}
        return result
