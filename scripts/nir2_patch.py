"""Post-freeze patches of the NIR-1 core (PLAN_NIR2.md, Задача 9а; research/NIR2.md §18).

Two edge-case bugs of the frozen core are fixed minimally: scripts/generate_qa.py::load_checkpoints used None both
as a record and as the end of the input (a JSONL line `null` broke --resume); nir1/inputs.py::jsonl_lines split
records at every str.splitlines() boundary (a raw U+2028, U+2029 or U+0085 inside a JSON string broke a record).
The state before the patch is the git tag nir1-frozen.

regression — the three demos (outputs/generator/{demo,checked_demo,annotations_demo}) and train ranks 1-100 in the
             NIR-2 configuration (reference: outputs/nir2/smoke/gen/S2, made before the patch) are generated again
             with the patched core and compared with the stored records, which must be byte-identical except the
             fields that hold hashes of the code (run_sha256, record_sha256) -> outputs/nir2/patch/regression.json.
register   — once: the patches (frozen and patched SHA-256 of each file, the reason, the tag, the regression file)
             go to the addenda of research/main_experiment_manifest.json as `post_freeze_patches`;
             scripts/main_experiment.py verify accepts exactly these replacements.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.audit_sberquad import canonical, digest, write_atomic

OUTPUT = ROOT / "outputs/nir2/patch"
MANIFEST = ROOT / "research/main_experiment_manifest.json"
TAG = "nir1-frozen"
PATCHED = {
    "scripts/generate_qa.py": "load_checkpoints used None both as a record and as the end of the input: after a JSONL "
                              "line `null` (kept as a DEFER record) --resume failed; a separate end-of-input sentinel",
    "nir1/inputs.py": "jsonl_lines split records at every str.splitlines() boundary: a raw U+2028, U+2029 or U+0085 "
                      "inside a JSON string broke the record; lines are split only at \\n (\\r\\n)",
}
VERIFIER = ("scripts/main_experiment.py", "verify() accepts the documented post-freeze patches of the addenda "
                                          "(code hashes and the expected run identities of the methods)")
REVIEWS = ["research/sberquad_reviews.json", "research/admissibility_reviews.json"]
FIVE = "time_group_move,argument_group_move,source_group_move,place_group_move,adverbial_clause_swap"
CASES = {
    "demo": ("data/generator_demo.jsonl", "outputs/generator/demo.jsonl", ["--source-reviews", *REVIEWS]),
    "checked_demo": ("data/generator_demo.jsonl", "outputs/generator/checked_demo.jsonl",
                     ["--source-reviews", *REVIEWS, "--parser-check", "subtree"]),
    "annotations_demo": ("data/qa_annotations_demo.json", "outputs/generator/annotations_demo.jsonl", []),
    "train_ranks_1_100_S2": ("outputs/nir2/smoke/input.jsonl", "outputs/nir2/smoke/gen/S2/run.jsonl",
                             ["--candidates", "all", "--positions", "clause", "--families", FIVE]),
}
CODE_HASH_FIELDS = {"run_sha256", "record_sha256"}


def lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines() if line.strip()]


def stripped(record):
    return canonical({k: v for k, v in record.items() if k not in CODE_HASH_FIELDS})


def compare(name, source, reference, extra, directory):
    output = directory / name / "run.jsonl"
    output.parent.mkdir(parents=True)
    done = subprocess.run([sys.executable, str(ROOT / "scripts/generate_qa.py"), str(ROOT / source), "--output",
                           str(output), "--parse-cache", str(ROOT / ".cache/parses"), *extra],
                          capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    if done.returncode:
        raise SystemExit(f"{name}: {done.stderr[-2000:]}")
    reference = ROOT / reference
    saved, fresh = lines(reference), lines(output)
    result = {"source": source, "reference": reference.relative_to(ROOT).as_posix(), "options": extra,
              "records": len(saved), "records_equal_except_code_hashes":
                  len(saved) == len(fresh) and all(stripped(a) == stripped(b) for a, b in zip(saved, fresh)),
              "differing_records": [i for i, (a, b) in enumerate(zip(saved, fresh)) if stripped(a) != stripped(b)][:10]}
    for suffix in (".allowed.jsonl", ".review-template.jsonl"):
        saved_path = reference.with_suffix(suffix)
        if saved_path.exists():
            result[f"{suffix[1:]}_byte_identical"] = saved_path.read_bytes() == output.with_suffix(suffix).read_bytes()
    saved_manifest = json.loads(reference.with_suffix(".manifest.json").read_text(encoding="utf8"))
    fresh_manifest = json.loads(output.with_suffix(".manifest.json").read_text(encoding="utf8"))
    changed = sorted(k for k in set(saved_manifest) | set(fresh_manifest) if saved_manifest.get(k) != fresh_manifest.get(k))
    code = saved_manifest.get("code_sha256", {}), fresh_manifest.get("code_sha256", {})
    result["manifest_keys_changed"] = changed
    result["manifest_code_files_changed"] = sorted(p for p in set(code[0]) | set(code[1]) if code[0].get(p) != code[1].get(p))
    return result


def regression():
    with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as name:
        cases = {case: compare(case, *spec, Path(name)) for case, spec in CASES.items()}
    reference_run = cases["train_ranks_1_100_S2"]
    document = {
        "schema": "nir2_patch_regression", "tag": TAG, "tag_commit": tag_commit(),
        "patched_files": {p: digest((ROOT / p).read_bytes()) for p in PATCHED},
        "compared_without": sorted(CODE_HASH_FIELDS), "cases": cases,
        "all_records_equal": all(c["records_equal_except_code_hashes"] for c in cases.values()),
        "all_exports_equal": all(v for c in cases.values() for k, v in c.items() if k.endswith("_byte_identical")),
        "ranks_1_100_manifest_differs_only_in_patched_code": reference_run["manifest_keys_changed"] == ["code_sha256"]
        and reference_run["manifest_code_files_changed"] == sorted(PATCHED),
        "note": "the demos were made in NIR-1 by an earlier code version and Python 3.12.14, so their manifests differ "
                "in more keys; their records and exports are compared. Train ranks 1-100 were generated on 28.09.2026 "
                "with the frozen core and the same interpreter, so their manifest must differ only in the hashes of "
                "the patched files."}
    write_atomic(OUTPUT / "regression.json", json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return document


def tag_commit():
    return subprocess.run(["git", "rev-list", "-n", "1", TAG], capture_output=True, text=True, cwd=ROOT).stdout.strip()


def frozen_file(path):
    return subprocess.run(["git", "show", f"{TAG}:{path}"], capture_output=True, cwd=ROOT, check=True).stdout


def register():
    document = json.loads(MANIFEST.read_text(encoding="utf8"))
    if any(a.get("kind") == "post_freeze_patches" for a in document["addenda"]):
        raise SystemExit("post_freeze_patches are registered once")
    frozen = document["frozen"]["code_sha256"]
    regression_file = OUTPUT / "regression.json"
    result = json.loads(regression_file.read_text(encoding="utf8"))
    if not (result["all_records_equal"] and result["all_exports_equal"]
            and result["ranks_1_100_manifest_differs_only_in_patched_code"]):
        raise SystemExit("the regression is not clean; nothing is registered")
    patches = []
    for path, reason in PATCHED.items():
        before = digest(frozen_file(path))
        if before != frozen[path]:
            raise SystemExit(f"{path}: the file at {TAG} is not the frozen one")
        patches.append({"path": path, "frozen_sha256": before, "patched_sha256": digest((ROOT / path).read_bytes()),
                        "reason": reason})
    entry = {"kind": "post_freeze_patches", "task": "НИР-2, Задача 9а",
             "written_at_utc": datetime.now(timezone.utc).isoformat(), "tag": TAG, "tag_commit": tag_commit(),
             "patches": patches,
             "verifier": {"path": VERIFIER[0], "frozen_sha256": digest(frozen_file(VERIFIER[0])),
                          "patched_sha256": digest((ROOT / VERIFIER[0]).read_bytes()), "reason": VERIFIER[1]},
             "regression": {"path": regression_file.relative_to(ROOT).as_posix(),
                            "sha256": digest(regression_file.read_bytes())},
             "effect": "no data file of NIR-1 or NIR-2 holds such lines or characters (checked 28.09.2026); the demos "
                       "and train ranks 1-100 are regenerated equal except the code hashes"}
    document["addenda"].append(entry)
    write_atomic(MANIFEST, json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return entry


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["regression", "register"])
    command = cli.parse_args().command
    result = regression() if command == "regression" else register()
    print(json.dumps({k: v for k, v in result.items() if k != "cases"} if command == "regression" else result,
                     ensure_ascii=False, indent=1))
    if command == "regression":
        for case, entry in result["cases"].items():
            print(case, entry["records"], entry["records_equal_except_code_hashes"], entry["manifest_keys_changed"],
                  entry["manifest_code_files_changed"], entry["differing_records"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
