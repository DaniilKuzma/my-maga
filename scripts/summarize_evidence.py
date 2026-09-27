"""Recompute study evidence without pooling changing generators into one score."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_sberquad as audit

SAMPLES = [
    (1, "data/sberquad_pilot.jsonl"), (51, "data/sberquad_validation.jsonl"),
    (101, "outputs/generator/holdout.jsonl"), (151, "outputs/placement/comparison.jsonl"),
    (201, "outputs/quality/run.jsonl"), (251, "outputs/parser_evaluation/run.jsonl")]
REVIEW_FILES = {101: "research/generator_holdout_reviews.json", 151: "outputs/placement/reviews.json",
                201: "outputs/quality/reviews.json", 251: "outputs/parser_evaluation/reviews.json"}


def source_checks(records):
    checks = [(r.get("natasha", r))["input_check"] for r in records]
    return {"contexts": len(records), "eligible": sum(c["status"] == "ELIGIBLE" for c in checks),
            "deferred": sum(c["status"] != "ELIGIBLE" for c in checks),
            "exact_substring": sum(c["exact_match"] for c in checks),
            "negative_offset": sum(r["source"]["answers"]["answer_start"][0] < 0 for r in records),
            "repeated_answer": sum(c["exact_occurrences"] > 1 for c in checks),
            "edge_whitespace": sum(c["surrounding_whitespace"] for c in checks),
            "reason_counts_nonexclusive": dict(Counter(x for c in checks for x in c["reasons"]))}


def method_summary(pairs, judgments, context_count):
    allowed = [(r, c) for r, c, state in pairs if state in {"ALLOW", "ELIGIBLE"}]
    labels, keys, contexts = Counter(), set(), set()
    separate = Counter()
    for r, c in allowed:
        key = (r["source_sha256"], c["context_sha256"])
        if key in keys:
            raise ValueError("Duplicate allowed text within one method")
        keys.add(key)
        judgment = judgments[key]
        labels[judgment["status"]] += 1
        separate[judgment.get("transformation_status", "NOT_SEPARATELY_REVIEWED")] += 1
        if judgment["status"] == "PLAUSIBLE":
            contexts.add(r["source_sha256"])
        a = c["answer"]
        if a["status"] != "MAPPED" or c["context"][a["start"]:a["end"]] != a["text"]:
            raise ValueError("Allowed answer coordinates do not match text")
    return {"candidates": len(pairs), "automatic_states": dict(Counter(s for _, _, s in pairs)),
            "allowed_unique_texts": len(keys), "accepted_recorded_judgments": dict(labels),
            "accepted_transformation_judgments": dict(separate),
            "contexts_with_plausible_allowed_text": len(contexts), "source_denominator": context_count}


def build():
    all_records, blocks, provenance = [], [], {}
    for start, path in SAMPLES:
        content = (ROOT / path).read_bytes()
        provenance[path] = audit.digest(content)
        records = [json.loads(l) for l in content.decode("utf8").splitlines()]
        if len(records) != 50:
            raise ValueError("Each original block must contain exactly 50 sources")
        all_records.extend(records)
        block = {"ranks": [start, start + 49], "source": path, "input": source_checks(records), "methods": {}}
        if start in REVIEW_FILES:
            review_path = REVIEW_FILES[start]
            review_bytes = (ROOT / review_path).read_bytes()
            provenance[review_path] = audit.digest(review_bytes)
            reviews = json.loads(review_bytes)["reviews"]
        judgments, methods = {}, {}
        for r in records:
            if r["source_sha256"] != audit.digest(audit.canonical(r["source"])):
                raise ValueError("Source identity mismatch")
            if start <= 51:
                arms = {"local_exploratory": r["candidates"]} if start == 1 else {k: r["candidates"] for k in ["W", "L0", "O", "S", "F"]}
                for c in r["candidates"]:
                    judgments[r["source_sha256"], c["context_sha256"]] = c["analytical_review"]
            elif start == 151:
                arms = {"fixed": r["baseline_candidates"], "placement": r["candidates"]}
            elif start == 201:
                arms = {"before_quality": r["candidates"], "after_quality": r["candidates"]}
            elif start == 251:
                arms = {"natasha": r["natasha"]["candidates"], "subtree": r["natasha"]["candidates"],
                        "subtree_and_attachment": r["natasha"]["candidates"], "udpipe": r["udpipe"]["candidates"]}
            else:
                arms = {"generator": r["candidates"]}
            for method, candidates in arms.items():
                for c in candidates:
                    if audit.digest(c["context"]) != c["context_sha256"]:
                        raise ValueError("Candidate text checksum mismatch")
                    if start == 1:
                        state = c["decisions"]["local"]["status"]
                    elif start == 51:
                        state = c["comparison"][method]["status"]
                    elif method == "before_quality":
                        state = c["pre_quality_decision"]["status"]
                    elif method in {"subtree", "subtree_and_attachment"}:
                        state = c["agreement_decisions"][method]["status"]
                    else:
                        state = c["decision"]["status"]
                    methods.setdefault(method, []).append((r, c, state))
                    if start == 101:
                        review = reviews[str(r["source"]["id"])]
                        if review["source_sha256"] != r["source_sha256"]:
                            raise ValueError("Review source mismatch")
                        judgment = review["candidates"].get(c["context_sha256"])
                    elif start in {151, 201, 251}:
                        key = r["source_sha256"] + ":" + c["context_sha256"] if start == 251 else c["context_sha256"]
                        judgment = reviews.get(key)
                        if judgment and judgment["source_sha256"] != r["source_sha256"]:
                            raise ValueError("Review source mismatch")
                    else:
                        judgment = c["analytical_review"]
                    if judgment:
                        judgments[r["source_sha256"], c["context_sha256"]] = judgment
        block["methods"] = {name: method_summary(pairs, judgments, len(records)) for name, pairs in methods.items()}
        blocks.append(block)
    sources = [r["source"] for r in all_records]
    if len({s["context"] for s in sources}) != len(sources):
        raise ValueError("Overlapping source contexts across blocks")
    # No new examples are selected or parsed. Only verify the saved ordering.
    order = [(audit.digest(audit.SEED + "\n" + s["context"]), s["context"]) for s in sources]
    if order != sorted(order):
        raise ValueError("Saved blocks do not follow the common selection order")
    result = {"sample": {"revision": audit.REVISION, "seed": audit.SEED, "sort_key": "SHA256(seed + newline + exact context), then context", "question_selection": "minimum numeric ID per exact context",
                          "ranks": [1, 300], "input_checks": source_checks(all_records)},
              "blocks": blocks, "evidence_sha256": provenance,
              "independent_semantic_validation": False, "pooled_generator_precision": None,
              "limitations": ["Generators and inclusion rules changed between blocks; no pooled model-quality estimate or across-block causal comparison",
                              "These are 300 context groups with minimum-ID questions, not 300 random QA rows",
                              "Counts of formal input issues concern this pinned distribution; input validity does not establish semantic correctness",
                              "Historical judgments are retained, not retrospectively re-labelled; source versus transformation quality was separated explicitly only in the latest block",
                              "All admitted outputs covered, but rejected pools not comprehensively reviewed in later blocks; recall unavailable",
                              "No target-QA inference has run: observed invalid transformations are not measured false-positive bug reports"],
              "scientific_novelty_confirmed": False}
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=ROOT / "outputs/evidence/summary.json")
    args = cli.parse_args()
    result = build()
    audit.write_atomic(args.output, json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["sample"]["input_checks"]))
