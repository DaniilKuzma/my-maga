"""Compare fixed and clause-aware placement on the same first group per family."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_sberquad as audit
from scripts.generate_qa import fingerprint
from nir1.placement import PlacementGenerator


def run(start, count, output):
    import pyarrow.parquet as pq
    cache = ROOT / f".cache/sberquad-audit/train-{audit.REVISION}.parquet"
    if audit.digest(cache.read_bytes()) != cache.with_suffix(".sha256").read_text().strip():
        raise ValueError("Dataset checksum mismatch")
    selected, _ = audit.select_rows(pq.read_table(cache).to_pylist(), start + count - 1)
    sources = selected[start - 1:start + count - 1]
    if len(sources) != count:
        raise ValueError("Not enough contexts")
    input_path = output.with_suffix(".input.jsonl")
    manifest_path = output.with_suffix(".manifest.json")
    if any(p.exists() for p in [output, input_path, manifest_path]):
        raise ValueError("Comparison exists; use its saved result, do not silently overwrite")
    audit.write_atomic(input_path, "".join(audit.canonical(s) + "\n" for s in sources))
    identity = fingerprint(input_path, [])
    identity["placement_code"] = {p: audit.digest((ROOT / p).read_bytes()) for p in ["nir1/placement.py", "scripts/compare_placement.py"]}
    identity["selection"] = {"start_rank": start, "count": count, "seed": audit.SEED, "revision": audit.REVISION}
    identity["design"] = "Same source and first group/family; fixed versus clause front/before whole predicate/after whole predicate; all other additional conditions retained. Scope markers and tree validity added; effects must be separated before novelty claims."
    audit.write_atomic(manifest_path, audit.canonical(identity) + "\n")
    generator = PlacementGenerator()
    records = []
    for rank, source in enumerate(sources, start):
        result = generator.generate(source)
        result["rank"] = rank
        result["experiment_sha256"] = audit.digest(audit.canonical(identity))
        records.append(result)
        # Small experiments: atomic prefix enables inspection if interrupted.
        audit.write_atomic(output, "".join(audit.canonical(r) + "\n" for r in records))
    summary = {"contexts": count, "start_rank": start,
               "source_eligible": sum(r["input_check"]["status"] == "ELIGIBLE" for r in records),
               "independent_semantic_validation": False}
    for key, label in [("baseline_candidates", "fixed"), ("candidates", "placement")]:
        summary[label] = dict(Counter(c["decision"]["status"] for r in records for c in r[key]))
    summary["new_allow"] = [{"id": r["source"]["id"], "family": c["family"], "hash": c["context_sha256"]}
                            for r in records for c in r["candidates"] if c["decision"]["status"] == "ALLOW"
                            and not any(b["context_sha256"] == c["context_sha256"] and b["decision"]["status"] == "ALLOW" for b in r["baseline_candidates"])]
    audit.write_atomic(output.with_suffix(".summary.json"), json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(audit.canonical(summary))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--start-rank", type=int, required=True)
    cli.add_argument("--count", type=int, default=50)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.start_rank < 1 or args.count < 1:
        cli.error("start-rank and count must be positive")
    run(args.start_rank, args.count, args.output)
