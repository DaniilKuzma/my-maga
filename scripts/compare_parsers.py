"""Reproduce second-parser diagnostics on already inspected development cases."""
import argparse
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_sberquad as audit
from scripts.generate_qa import fingerprint
from nir1.generator import Generator
from nir1.second_parser import SecondParser, compare_group, MODEL_SHA256, MODEL_URL

IDS = [2571, 22868, 57412, 35286, 52394, 23811, 64978, 9349, 1060, 3025]


def run(output):
    paths = [ROOT / "outputs/placement/comparison.jsonl", ROOT / "outputs/quality/run.jsonl"]
    sources = {r["source"]["id"]: r["source"] for p in paths for line in p.read_text(encoding="utf8").splitlines()
               for r in [json.loads(line)]}
    inputs = [sources[i] for i in IDS]
    input_path = output.with_suffix(".input.jsonl")
    manifest_path = output.with_suffix(".manifest.json")
    if any(p.exists() for p in [output, input_path, manifest_path]):
        raise ValueError("Experiment already exists; do not overwrite saved evidence")
    audit.write_atomic(input_path, "".join(audit.canonical(s) + "\n" for s in inputs))
    manifest = fingerprint(input_path, [])
    manifest.update({"development_only": True, "ids_fixed_before_execution": IDS,
                     "second_parser": {"package": importlib.metadata.version("ufal.udpipe"),
                                       "model_sha256": MODEL_SHA256, "model_url": MODEL_URL},
                     "code": {p: audit.digest((ROOT / p).read_bytes()) for p in ["nir1/second_parser.py", "scripts/compare_parsers.py"]},
                     "design": "Same sentence tokens, own UDPipe morphology and dependencies. Compare lexical subtree membership and head attachment separately, with original/current ordinary decisions on unchanged candidate text. Diagnostic development set, not a held-out quality estimate. No rule integrated into Generator."})
    audit.write_atomic(manifest_path, audit.canonical(manifest) + "\n")
    generator, parser = Generator(), SecondParser()
    records, seconds = [], 0
    for source in inputs:
        record = generator.generate(source)
        parsed = generator.parser.parse(source["context"])
        sentence = parsed["sentences"][record["input_check"]["sentence_index"]]
        tokens = [t for t in parsed["tokens"] if t["id"] in sentence["token_ids"]]
        start = time.perf_counter()
        secondary = parser.parse_tokens(source["context"], tokens)
        seconds += time.perf_counter() - start
        record["primary_tokens"] = tokens
        record["secondary_tokens"] = secondary
        for candidate in record["candidates"]:
            candidate["parser_comparison"] = compare_group(candidate, tokens, secondary)
        record["experiment_sha256"] = audit.digest(audit.canonical(manifest))
        record["record_sha256"] = audit.digest(audit.canonical(record))
        records.append(record)
        audit.write_atomic(output, "".join(audit.canonical(r) + "\n" for r in records))
    summary = {"contexts": len(records), "second_parser_seconds_excluding_load": seconds,
               "development_only": True, "independent_semantic_validation": False,
               "current": dict(Counter(c["decision"]["status"] for r in records for c in r["candidates"]))}
    audit.write_atomic(output.with_suffix(".summary.json"), json.dumps(summary, indent=2) + "\n")
    print(audit.canonical(summary))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=ROOT / "outputs/second_parser/diagnostic.jsonl")
    run(cli.parse_args().output)
