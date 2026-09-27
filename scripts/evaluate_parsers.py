"""Frozen fresh-corpus comparison of parser substitution and agreement filters."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_sberquad as audit
from scripts.generate_qa import fingerprint
from nir1.generator import Generator
from nir1.second_parser import compare_group, MODEL_SHA256, MODEL_URL
from nir1.udpipe_adapter import UDPipeParser

CODE = ["nir1/second_parser.py", "nir1/udpipe_adapter.py", "scripts/evaluate_parsers.py"]
DESIGN = {
    "selection": "Exact context groups, seeded SHA256 order, minimum numeric question ID; no replacement or normalization",
    "methods": ["natasha", "subtree", "subtree_and_attachment", "udpipe"],
    "subtree": "Natasha candidates with current ordinary checks; turn ALLOW into DEFER when lexical subtree memberships disagree on the original sentence. Other decisions unchanged.",
    "subtree_and_attachment": "Additionally require identical external parent and relation of group head. Other decisions unchanged.",
    "udpipe": "Same Generator, own UDPipe morphology/dependencies including transformed-text reparse; same segmentation, rules, first group per family. Different proposed texts reported separately, not paired quality gains.",
    "tree_validity": "Recorded diagnostically; no extra primary-tree veto in agreement arms",
    "review": "Assistant inspects full source context, question, answer and all unique texts allowed by any method. Preliminary, nonblind, nonindependent. No comprehensive recall estimate for rejected pool.",
    "success": "Compare plausible retained and bad/uncertain admitted on same texts. Do not claim novelty or population precision from this small sample. No rule changes after inspecting it.",
    "failures": "Abort with saved prefix on technical errors, never replace sources or silently skip parser failures",
    "main_generator_changed": False,
}


def identity(input_path):
    value = fingerprint(input_path, [])
    value["comparison_code_sha256"] = {p: audit.digest((ROOT / p).read_bytes()) for p in CODE}
    value["udpipe"] = {"package": version("ufal.udpipe"), "model_sha256": MODEL_SHA256, "url": MODEL_URL}
    return value


def prepare(directory, start, count):
    import pyarrow.parquet as pq
    if start < 251 or count < 1:
        raise ValueError("Fresh comparison must start at rank 251 or later, with positive count")
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("Output directory is not empty")
    cache = ROOT / f".cache/sberquad-audit/train-{audit.REVISION}.parquet"
    if audit.digest(cache.read_bytes()) != cache.with_suffix(".sha256").read_text().strip():
        raise ValueError("Dataset checksum mismatch")
    selected, _ = audit.select_rows(pq.read_table(cache).to_pylist(), start + count - 1)
    sources = selected[start - 1:start + count - 1]
    if len(sources) != count:
        raise ValueError("Not enough sources")
    input_path = directory / "input.jsonl"
    audit.write_atomic(input_path, "".join(audit.canonical(s) + "\n" for s in sources))
    manifest = {"prepared_utc": datetime.now(timezone.utc).isoformat(), "identity": identity(input_path),
                "selection": {"start_rank": start, "count": count, "seed": audit.SEED, "revision": audit.REVISION},
                "design": DESIGN}
    audit.write_atomic(directory / "manifest.json", audit.canonical(manifest) + "\n")
    print(audit.canonical({"prepared": count, "start_rank": start, "manifest_sha256": audit.digest(audit.canonical(manifest))}))


def filtered_decision(candidate, fields):
    before = candidate["decision"]["status"]
    failed = [f for f in fields if not candidate["parser_comparison"][f]]
    return {"status": "DEFER" if before == "ALLOW" and failed else before,
            "disagreement_fields": failed, "before_status": before}


def method_candidates(record, method):
    base = "udpipe" if method == "udpipe" else "natasha"
    for candidate in record[base]["candidates"]:
        status = candidate["decision"]["status"] if method in {"natasha", "udpipe"} else candidate["agreement_decisions"][method]["status"]
        yield candidate, status


def review_key(record, candidate):
    return record["source_sha256"] + ":" + candidate["context_sha256"]


def load_prefix(path, manifest, sources):
    records = []
    if path.exists():
        records = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    for index, record in enumerate(records):
        if (index >= len(sources) or record["input_index"] != index or record["source"] != sources[index]
                or record["experiment_sha256"] != audit.digest(audit.canonical(manifest))
                or record["record_sha256"] != audit.digest(audit.canonical({k: v for k, v in record.items() if k != "record_sha256"}))):
            raise ValueError("Invalid saved result prefix")
    return records


def summarize(directory, records, total, reviews_path=None):
    summary = {"processed": len(records), "total": total, "complete": len(records) == total,
               "independent_semantic_validation": False, "methods": {}}
    reviews = json.loads(reviews_path.read_text(encoding="utf8"))["reviews"] if reviews_path else None
    for method in DESIGN["methods"]:
        pairs = [(r, c, status) for r in records for c, status in method_candidates(r, method)]
        allowed = [(r, c) for r, c, status in pairs if status == "ALLOW"]
        entry = {"candidate_states": dict(Counter(status for _, _, status in pairs)),
                 "allowed_contexts": len({r["source_sha256"] for r, c in allowed})}
        if reviews is not None:
            entry["accepted_judgments"] = dict(Counter(reviews[review_key(r, c)]["status"] for r, c in allowed))
            entry["plausible_contexts"] = len({r["source_sha256"] for r, c in allowed if reviews[review_key(r, c)]["status"] == "PLAUSIBLE"})
        summary["methods"][method] = entry
    for method in ["natasha", "udpipe"]:
        summary[method + "_input_states"] = dict(Counter(r[method]["input_check"]["status"] for r in records))
    audit.write_atomic(directory / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(audit.canonical(summary))


def run(directory, max_records=None, reviews_path=None, summary_only=False):
    input_path = directory / "input.jsonl"
    sources = [json.loads(l) for l in input_path.read_text(encoding="utf8").splitlines()]
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
    records = load_prefix(directory / "run.jsonl", manifest, sources)
    if not summary_only:
        if identity(input_path) != manifest["identity"] or DESIGN != manifest["design"]:
            raise ValueError("Code, input, model or environment changed since preparation")
        secondary = UDPipeParser()
        generators = {"natasha": Generator(), "udpipe": Generator(parser=secondary)}
        stop = len(sources) if max_records is None else min(len(sources), len(records) + max_records)
        for index in range(len(records), stop):
            source = sources[index]
            results = {name: generator.generate(source) for name, generator in generators.items()}
            n = results["natasha"]
            if n["candidates"]:
                primary = generators["natasha"].parser.parse(source["context"])
                second = secondary.parse(source["context"])
                if [(t["id"], t["start"], t["stop"], t["text"]) for t in primary["tokens"]] != [(t["id"], t["start"], t["stop"], t["text"]) for t in second["tokens"]]:
                    raise ValueError("Shared segmentation differs")
                sentence = primary["sentences"][n["input_check"]["sentence_index"]]
                p = [t for t in primary["tokens"] if t["id"] in sentence["token_ids"]]
                s = [t for t in second["tokens"] if t["id"] in sentence["token_ids"]]
                n["comparison_tokens"] = {"natasha": p, "udpipe": s}
                for c in n["candidates"]:
                    c["parser_comparison"] = compare_group(c, p, s)
                    c["agreement_decisions"] = {
                        "subtree": filtered_decision(c, ["subtree_agrees"]),
                        "subtree_and_attachment": filtered_decision(c, ["subtree_agrees", "attachment_agrees"])}
            record = {"source": source, "source_sha256": audit.digest(audit.canonical(source)), "input_index": index,
                      "rank": manifest["selection"]["start_rank"] + index,
                      "experiment_sha256": audit.digest(audit.canonical(manifest)), **results}
            record["record_sha256"] = audit.digest(audit.canonical(record))
            records.append(record)
            audit.write_atomic(directory / "run.jsonl", "".join(audit.canonical(r) + "\n" for r in records))
    summarize(directory, records, len(sources), reviews_path)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, default=ROOT / "outputs/parser_evaluation")
    cli.add_argument("--prepare", action="store_true")
    cli.add_argument("--start-rank", type=int, default=251)
    cli.add_argument("--count", type=int, default=50)
    cli.add_argument("--max-records", type=int)
    cli.add_argument("--summary-only", action="store_true")
    cli.add_argument("--reviews", type=Path)
    args = cli.parse_args()
    if args.max_records is not None and args.max_records < 1:
        cli.error("max-records must be positive")
    if args.prepare:
        prepare(args.directory, args.start_rank, args.count)
    else:
        run(args.directory, args.max_records, args.reviews, args.summary_only)
