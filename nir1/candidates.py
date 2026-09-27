"""Candidate enumeration modes beyond the frozen defaults.

--candidates all: every movable group of each family (propose_all).
--positions clause: extra insertion positions for each proposed group (add_positions).

scripts/audit_sberquad.py is frozen (its hash is pinned by historical manifests), so
its propose() keeps the historical first-candidate, sentence-start policy. This module
repeats the same pool construction and per-candidate checks (build_proposal) and differs
only in selection and destinations. tests/test_candidates_mode.py checks that rank-0
proposals of propose_all equal propose() on the pilot and validation corpora.
"""
from nir1.placement import clause_owners, predicate_members
from scripts import audit_sberquad as engine

# Clause-initial relative words stay first in their clause (found on ranks 1-500, З8).
RELATIVE_WORDS = {"где", "куда", "откуда", "когда", "что", "кто", "как", "чей", "чья", "чьё", "чье", "чьи"}


def relative_word(token):
    word = token["text"].lower()
    return word in RELATIVE_WORDS or word.startswith(("котор", "чь"))

def sentence_tokens(parsed, check):
    sent = parsed["sentences"][check["sentence_index"]]
    return sent, [t for t in parsed["tokens"] if t["id"] in sent["token_ids"]]


def build_proposal(row, tokens, root, complex_sentence, parser, family, item, root_clause_only=True):
    """Same fields and checks as the frozen propose() for one (group, destination)."""
    begin, _, end, dest, token, parent, group, (text, mapping, capitalization) = item
    common = []
    if any(t["pos"] == "PUNCT" for t in group):
        common.append("group_punctuation")
    if root_clause_only and parent["id"] != root["id"]:
        common.append("different_clause")
    crossed = [t for t in tokens if min(begin, dest) <= t["start"] < max(end, dest)]
    if any(t["text"] in {",", ";", ":", "—", "(", ")", "«", "»", '"'} and t not in group for t in crossed):
        common.append("crossed_boundary")
    if any(t["text"].lower() in engine.FOCUS for t in crossed):
        common.append("focus_scope")
    if family == "argument_group_move" and token["feats"].get("Case") != {"nsubj": "Nom", "obj": "Acc"}[token["rel"]]:
        common.append("morphology")
    answer = engine.transfer_answer(text, mapping, int(row["answers"]["answer_start"][0]), row["answers"]["text"][0])
    if answer["status"] != "MAPPED":
        common.append("answer_transfer")
    reparsed = parser.parse(text)
    by_start = {t["start"]: t for t in reparsed["tokens"]}
    new_head = by_start.get(mapping.get(token["start"]))
    new_parent = by_start.get(mapping.get(parent["start"]))
    agrees = bool(new_head and new_parent and new_head["head_id"] == new_parent["id"] and new_head["rel"] == token["rel"])
    return {"family": family, "origin": "automatic_exploratory_proposal_not_validated_test",
            "group": {"head_id": token["id"], "text": row["context"][begin:end], "start": begin, "end": end,
                      "token_ids": [t["id"] for t in group], "relation": token["rel"], "parent_id": parent["id"]},
            "destination_original_offset": dest, "context": text, "context_sha256": engine.digest(text),
            "answer": answer, "capitalization_changes": capitalization,
            "group_token_mapping": [{"id": t["id"], "original_start": t["start"], "new_start": mapping.get(t["start"])}
                                    for t in group],
            "reparse": {"group_attachment_agrees": agrees,
                        "group_head": new_head, "expected_parent": new_parent},
            "decisions": engine.decisions(common, complex_sentence, agrees)}


def sentence_structure(tokens):
    root = next((t for t in tokens if t["rel"] == "root"), None)
    clause_heads = [t for t in tokens if t["rel"] in engine.CLAUSE_RELS or (
        t["rel"] == "conj" and t["pos"] in {"VERB", "AUX", "ADJ"})]
    complex_sentence = bool(clause_heads) or any(t["text"] == ";" for t in tokens)
    return root, clause_heads, complex_sentence


def propose_all(row, parsed, check, parser):
    sent, tokens = sentence_tokens(parsed, check)
    lookup = {t["id"]: t for t in tokens}
    root, clause_heads, complex_sentence = sentence_structure(tokens)
    if root is None:
        return [], {"parse_error": "missing_root"}
    pools = {"time_group_move": [], "argument_group_move": []}
    blocked = []
    for token in tokens:
        family = ("argument_group_move" if token["rel"] in {"nsubj", "obj"}
                  else "time_group_move" if token["rel"] in {"obl", "advmod"} else None)
        if family is None or token["head_id"] not in lookup:
            continue
        parent = lookup[token["head_id"]]
        if parent["pos"] not in {"VERB", "AUX", "ADJ"}:
            continue
        group = engine.subtree(tokens, token["id"])
        if family == "time_group_move" and not engine.temporal_group(group, token):
            continue
        begin, end = group[0]["start"], group[-1]["stop"]
        inside = [t for t in tokens if begin <= t["start"] < end]
        if {t["id"] for t in inside} != {t["id"] for t in group}:
            blocked.append({"family": family, "head": token["id"], "reason": "noncontiguous_group"})
            continue
        destinations = [sent["start"]] + ([parent["start"]] if family == "time_group_move" else [])
        for dest in destinations:
            moved = engine.move_with_map(row["context"], begin, end, dest, sent["start"], tokens)
            if moved is not None:
                pools[family].append((begin, token["start"], end, dest, token, parent, group, moved))
                break
    proposals, counts, seen = [], {}, set()
    for family, pool in pools.items():
        pool.sort(key=lambda item: (item[0], item[1]))
        counts[family] = {"movable_groups": len(pool), "not_selected": 0, "duplicates": 0}
        for rank, item in enumerate(pool):
            text_hash = engine.digest(item[7][0])
            if text_hash in seen:
                counts[family]["duplicates"] += 1
                continue
            seen.add(text_hash)
            proposal = build_proposal(row, tokens, root, complex_sentence, parser, family, item)
            proposal["family_rank"] = rank
            proposals.append(proposal)
    return proposals, {"complex_sentence_proxy": complex_sentence, "clause_heads": [t["id"] for t in clause_heads],
                       "counts": counts, "blocked_groups": blocked}


def position_options(tokens, proposal, owners):
    """Extra destinations of research/method.md §10: clause start; for time groups, around the predicate block."""
    g = proposal["group"]
    owner = owners[g["parent_id"]]
    body = [t for t in tokens if owners[t["id"]] == owner and t["pos"] != "PUNCT" and t["rel"] not in {"mark", "cc"}]
    # Skip a leading relative word, also inside a preposition group: "над которой".
    while body:
        if relative_word(body[0]):
            body = body[1:]
        elif body[0]["pos"] == "ADP" and len(body) > 1 and relative_word(body[1]):
            body = body[2:]
        else:
            break
    options = [("clause_start", body[0]["start"])] if body else []
    if proposal["family"] in {"time_group_move", "place_group_move"}:
        block = predicate_members(tokens, g["parent_id"])
        options.append(("before_predicate_block", min(t["start"] for t in block)))
        end = max(t["stop"] for t in block)
        following = next((t for t in tokens if t["start"] >= end), None)
        # Inserting at sentence-final punctuation would need a separate spacing rule.
        if following and following["pos"] != "PUNCT":
            options.append(("after_predicate_block", following["start"]))
    return options


def add_positions(row, parsed, check, parser, proposals):
    """Each proposal keeps its default destination; extra positions become separate candidates.

    Extra candidates use the checks of build_proposal except the root-clause proxy
    different_clause, which is replaced by direct locality checks: clause_membership
    (group, parent and every crossed token share one clause) and predicate_block
    (no insertion inside the predicate with its auxiliaries/negation). Both are hard.
    """
    sent, tokens = sentence_tokens(parsed, check)
    lookup = {t["id"]: t for t in tokens}
    root, _, complex_sentence = sentence_structure(tokens)
    owners = clause_owners(tokens)
    stats = {"extra_candidates": 0, "duplicates": 0, "empty_moves": 0, "tree_not_certified": owners is None}
    seen = {p["context_sha256"] for p in proposals}
    result = []
    for proposal in proposals:
        g = proposal["group"]
        if proposal["family"] == "adverbial_clause_swap":
            default = "clause_swap"  # whole clauses change places; there is no single insertion point
        else:
            default = "sentence_start" if proposal["destination_original_offset"] == sent["start"] else "before_head"
        base = dict(proposal, position=default)
        result.append(base)
        # Extra positions are defined for the two historical families and the place family.
        if owners is None or proposal["family"] not in {"time_group_move", "argument_group_move", "place_group_move"}:
            continue
        used = {proposal["destination_original_offset"]}
        group = [lookup[i] for i in g["token_ids"]]
        token, parent = lookup[g["head_id"]], lookup[g["parent_id"]]
        block = predicate_members(tokens, g["parent_id"])
        for label, dest in position_options(tokens, proposal, owners):
            if dest in used:
                continue
            used.add(dest)
            moved = engine.move_with_map(row["context"], g["start"], g["end"], dest, sent["start"], tokens)
            if moved is None:
                stats["empty_moves"] += 1
                continue
            text_hash = engine.digest(moved[0])
            if text_hash in seen:
                stats["duplicates"] += 1
                continue
            seen.add(text_hash)
            item = (g["start"], token["start"], g["end"], dest, token, parent, group, moved)
            extra = build_proposal(row, tokens, root, complex_sentence, parser, proposal["family"], item,
                                   root_clause_only=False)
            crossed = [t for t in tokens if min(g["start"], dest) <= t["start"] < max(g["end"], dest)]
            hard = []
            if any(owners[t["id"]] != owners[g["parent_id"]] for t in crossed + group):
                hard.append("clause_membership")
            if min(t["start"] for t in block) < dest < max(t["stop"] for t in block):
                hard.append("predicate_block")
            risks = []
            owner = lookup[owners[g["parent_id"]]]
            if proposal["family"] == "argument_group_move" and owner["feats"].get("VerbForm") in {"Part", "Conv", "Inf"}:
                risks.append("nonfinite_clause")
            following = [t for t in tokens if t["start"] >= g["end"]]
            if len(following) > 1 and following[0]["text"] == "," and relative_word(following[1]):
                risks.append("relative_clause_left_behind")
            text, mapping = moved[0], moved[1]
            start, end = mapping[g["start"]], mapping[g["end"] - 1] + 1
            before = text[start - 2] if start >= 2 and text[start - 1] == " " else ""
            after = text[end + 1] if end + 1 < len(text) and text[end] == " " else ""
            if (before.isdigit() and text[start].isdigit()) or (after.isdigit() and text[end - 1].isdigit()):
                risks.append("numeral_adjacency")
            extra["position"] = label
            extra["position_check"] = {"hard_reasons": hard, "risk_reasons": risks, "clause_owner": owners[g["parent_id"]],
                                       "predicate_token_ids": [t["id"] for t in block],
                                       "crossed_token_ids": [t["id"] for t in crossed]}
            if "family_rank" in proposal:
                extra["family_rank"] = proposal["family_rank"]
            if "family_check" in proposal:  # family-level risks (e.g. motion verbs) hold at every position
                extra["family_check"] = proposal["family_check"]
            result.append(extra)
            stats["extra_candidates"] += 1
    return result, stats
