"""Fixed confirmation protocol, deterministic review controls and paired analysis."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_sberquad as audit
from scripts import evaluate_parsers as experiment

PROTOCOL = {
    "ranks": [301, 500], "contexts": 200,
    "methods": experiment.DESIGN["methods"],
    "review_all": "All unique texts allowed by any method, with full original context, question and answer",
    "controls": {"count": 20, "seed": "nir1-confirmation-controls-2026-09-22",
                 "unit": "Distinct source contexts having at least one proposed text allowed by no method",
                 "selection": "Sort eligible contexts by SHA256(seed + newline + source_sha256); first 20. Within each choose first candidate by SHA256(seed + newline + review_key). No replacement after semantic review."},
    "presentation": "Mix admitted and control examples by SHA256(nir1-review-order + newline + review_key); hide method/status in packet. Assistant is not independent or fully blinded.",
    "rubric": {"fields": ["source_status", "meaning_status", "answer_status", "grammar_status"],
               "values": ["PLAUSIBLE", "REVIEW", "REJECT"],
               "source_status": "Original question and gold answer supported by full context; unrelated factual-world verification not required",
               "meaning_status": "Relevant entities, relations, time, reference and scope preserved",
               "answer_status": "Specific mapped answer remains supported for the same question and coordinates match; source uncertainty remains separately recorded",
               "grammar_status": "No introduced grammatical defect; marked but defensible word order can be PLAUSIBLE; uncertain naturalness REVIEW",
               "overall": "REJECT if any field REJECT, otherwise REVIEW if any field REVIEW, otherwise PLAUSIBLE"},
    "analysis": "Compare retained plausible texts and context yield out of all 200; losses relative to Natasha on identical texts; separate source vs transformation defects. Controls are exploratory, no population recall or false-positive QA-bug rate.",
    "stop": "Exactly 200 contexts. Do not change transformations/filters or replace disputed sources during this run. No target-QA inference or training.",
    "independent": False,
}


def overall(review, fields=None):
    fields = fields or PROTOCOL["rubric"]["fields"]
    values = [review[f] for f in fields]
    if any(v not in PROTOCOL["rubric"]["values"] for v in values):
        raise ValueError("Unknown review label")
    return "REJECT" if "REJECT" in values else "REVIEW" if "REVIEW" in values else "PLAUSIBLE"


def collect(records):
    pool = {}
    for r in records:
        for method in PROTOCOL["methods"]:
            for c, status in experiment.method_candidates(r, method):
                key = experiment.review_key(r, c)
                entry = pool.setdefault(key, {"record": r, "candidate": c, "allowed_by": []})
                if entry["candidate"]["answer"] != c["answer"]:
                    raise ValueError("Same text has different answer mappings")
                if status == "ALLOW":
                    entry["allowed_by"].append(method)
    return pool


def select_review(pool):
    selected = {k: "admitted" for k, value in pool.items() if value["allowed_by"]}
    groups = defaultdict(list)
    for key, value in pool.items():
        if not value["allowed_by"]:
            groups[value["record"]["source_sha256"]].append(key)
    seed = PROTOCOL["controls"]["seed"]
    order = sorted(groups, key=lambda k: (audit.digest(seed + "\n" + k), k))
    for source in order[:PROTOCOL["controls"]["count"]]:
        key = min(groups[source], key=lambda k: (audit.digest(seed + "\n" + k), k))
        selected[key] = "control"
    return selected


def load(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
    sources = [json.loads(l) for l in (directory / "input.jsonl").read_text(encoding="utf8").splitlines()]
    if audit.digest((directory / "input.jsonl").read_bytes()) != manifest["identity"]["input_sha256"]:
        raise ValueError("Input checksum mismatch")
    if manifest["confirmation_protocol"] != PROTOCOL:
        raise ValueError("Confirmation protocol changed")
    records = experiment.load_prefix(directory / "run.jsonl", manifest, sources)
    if len(records) != PROTOCOL["contexts"]:
        raise ValueError("Review requires all 200 records, not an interrupted prefix")
    return manifest, records


def packet(directory):
    manifest, records = load(directory)
    pool = collect(records)
    selected = select_review(pool)
    order = sorted(selected, key=lambda k: (audit.digest("nir1-review-order\n" + k), k))
    rows, selection = [], {}
    for index, key in enumerate(order, 1):
        entry = pool[key]
        case_id = f"R{index:03d}"
        rows.append({"case_id": case_id, "review_key": key, "source": entry["record"]["source"],
                     "transformed_context": entry["candidate"]["context"], "transformed_answer": entry["candidate"]["answer"]})
        selection[case_id] = {"key": key, "stratum": selected[key]}
    audit.write_atomic(directory / "review_packet.jsonl", "".join(audit.canonical(r) + "\n" for r in rows))
    audit.write_atomic(directory / "review_selection.json", audit.canonical({"experiment_sha256": audit.digest(audit.canonical(manifest)), "cases": selection}) + "\n")
    print(audit.canonical({"review_cases": len(rows), "strata": dict(Counter(selected.values())), "unique_proposed_texts": len(pool)}))


def report(directory):
    manifest, records = load(directory)
    pool, reviews = collect(records), json.loads((directory / "reviews.json").read_text(encoding="utf8"))
    selected = select_review(pool)
    labels = reviews["reviews"]
    if set(labels) != set(selected) or reviews["independent"] is not False:
        raise ValueError("Incomplete or misattributed review set")
    for key, value in labels.items():
        if value["status"] != overall(value):
            raise ValueError("Overall review inconsistent with rubric")
        if value["transformation_status"] != overall(value, ["meaning_status", "answer_status", "grammar_status"]):
            raise ValueError("Transformation review inconsistent with rubric")
        if not value["note"].strip():
            raise ValueError("Review needs an explanation")
    experiment.summarize(directory, records, len(records), directory / "reviews.json")
    summary = json.loads((directory / "summary.json").read_text(encoding="utf8"))
    allowed = {method: {k for k, value in pool.items() if method in value["allowed_by"]} for method in PROTOCOL["methods"]}
    for method, keys in allowed.items():
        summary["methods"][method]["transformation_judgments"] = dict(Counter(labels[k]["transformation_status"] for k in keys))
        summary["methods"][method]["source_judgments"] = dict(Counter(labels[k]["source_status"] for k in keys))
        summary["methods"][method]["dropped_relative_to_natasha"] = dict(Counter(labels[k]["status"] for k in allowed["natasha"] - keys))
        summary["methods"][method]["new_relative_to_natasha"] = dict(Counter(labels[k]["status"] for k in keys - allowed["natasha"]))
    summary["review"] = {"coverage": dict(Counter(selected.values())), "independent": False, "blind": False,
                         "control_judgments": dict(Counter(labels[k]["status"] for k in selected if selected[k] == "control")),
                         "population_recall": None, "source_denominator": 200}
    summary["experiment_sha256"] = audit.digest(audit.canonical(manifest))
    summary["reviews_sha256"] = audit.digest((directory / "reviews.json").read_bytes())
    audit.write_atomic(directory / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(audit.canonical(summary))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["prepare", "run", "packet", "report"])
    cli.add_argument("--directory", type=Path, default=ROOT / "outputs/confirmation")
    args = cli.parse_args()
    if args.stage == "prepare":
        experiment.prepare(args.directory, 301, 200)
        path = args.directory / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf8"))
        manifest["confirmation_protocol"] = PROTOCOL
        manifest["confirmation_code_sha256"] = audit.digest(Path(__file__).read_bytes())
        audit.write_atomic(path, audit.canonical(manifest) + "\n")
    elif args.stage == "run":
        manifest = json.loads((args.directory / "manifest.json").read_text(encoding="utf8"))
        if manifest["confirmation_code_sha256"] != audit.digest(Path(__file__).read_bytes()) or manifest["confirmation_protocol"] != PROTOCOL:
            raise ValueError("Confirmation code/protocol changed")
        experiment.run(args.directory)
    elif args.stage == "packet":
        packet(args.directory)
    else:
        report(args.directory)
