"""Equivalence of the pipeline with the records of NIR-2 and NIR-3 on the untouched core (PLAN_NIR4.md, Задача 6).

One run of the pipeline (nir4/pipeline.py) up to the stage minimize, mbert_squad1 on sberquad_val_eval:
- (a) the stage test in the configuration S2 of NIR-2 with the reader of NIR-2 against outputs/nir2/eval/ (generator
  records, suite, predictions, violation rates of the summary);
- (b) the stages search and minimize in the settings of the NIR-3 protocol (R1 / P-base, S1, D = 4, cap 1000, the
  run with the budget 64 read at 8, 16, 32, 64; research/nir3_protocol.md §4–5) against outputs/nir3/eval/runs/
  (search records, violating states, minimizations, minimal states).
The answers come from the prediction caches of NIR-2 and NIR-3: `prepare` copies the chunks of mbert_squad1 into the
cache of the complex (outputs/nir4/cache/equivalence/), the directories of NIR-2 and NIR-3 are only read. A model is
loaded only if an answer is missing from them (nir4/registry.py::LazyReader).

  python scripts/nir4_equivalence.py prepare    copy the cache chunks -> outputs/nir4/equivalence/cache.json
  python scripts/nir4_equivalence.py run        the pipeline up to minimize -> outputs/nir4/equivalence/run/
  python scripts/nir4_equivalence.py compare    -> outputs/nir4/equivalence.json

Only counts and identifiers are printed and written, never the texts of the corpus.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir4 import pipeline, settings  # noqa: E402
from scripts.audit_sberquad import canonical, digest, write_atomic  # noqa: E402

MODEL, CORPUS = "mbert_squad1", "sberquad_val_eval"
OUTPUT = ROOT / "outputs/nir4/equivalence"
CACHE = "outputs/nir4/cache/equivalence"
SETTINGS = {"schema": "nir4_settings", "name": "equivalence", "model": MODEL, "corpus": CORPUS, "kind": "chains",
            "chain_mode": "R1", "profile": "P-base", "strategies": ["S1"], "budgets": [8, 16, 32, 64], "depth": 4,
            "depth_cap": 1000, "reader": "nir2", "device": "cuda", "prediction_cache": CACHE,
            "output": "outputs/nir4/equivalence/run"}
SOURCES = {"nir2": ROOT / "outputs/nir2/cache" / MODEL, "nir3": ROOT / "outputs/nir3/cache" / MODEL}
NIR2 = {"generator": ROOT / f"outputs/nir2/eval/gen/{CORPUS}/S2", "suite": ROOT / f"outputs/nir2/eval/suites/{CORPUS}/S2",
        "run": ROOT / f"outputs/nir2/eval/runs/{CORPUS}/{MODEL}/S2", "summary": ROOT / "outputs/nir2/eval/summary.json"}
NIR3 = ROOT / f"outputs/nir3/eval/runs/{CORPUS}/{MODEL}"
COMBO = "R1|P-base"
CODE_FIELDS = ("run_sha256", "record_sha256")  # generator fields that hash the code (research/NIR2.md §18)
EXAMPLES = 5


def normalized():
    return settings.normalize(SETTINGS)


def prepare():
    """Copy the cache chunks of the model from NIR-2 (runner) and NIR-3 (oracle, regression runner) into the cache of
    the complex; the identity directories have different names, so nothing is merged or overwritten."""
    target = ROOT / CACHE / MODEL
    document = {"schema": "nir4_equivalence_cache", "target": f"{CACHE}/{MODEL}", "sources": {}}
    for source in SOURCES.values():
        for directory in sorted(p for p in source.iterdir() if p.is_dir()):
            if directory.name in document["sources"]:
                raise SystemExit(f"two caches have the identity directory {directory.name}")
            destination = target / directory.name
            files = sorted(directory.glob("chunk-*.jsonl"))
            destination.mkdir(parents=True, exist_ok=True)
            for file in files:
                if not (destination / file.name).exists():
                    shutil.copy2(file, destination / file.name)
                elif digest((destination / file.name).read_bytes()) != digest(file.read_bytes()):
                    raise SystemExit(f"{destination / file.name} differs from its source")
            entries = sum(1 for f in files for line in f.read_text(encoding="utf8").splitlines() if line.strip())
            document["sources"][directory.name] = {"from": directory.relative_to(ROOT).as_posix(), "files": len(files),
                                                   "entries": entries,
                                                   "sha256": digest("".join(digest(f.read_bytes()) for f in files))}
    write_atomic(OUTPUT / "cache.json", json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return document


def run():
    s = normalized()
    target = pipeline.Run(s).open()
    for name in pipeline.IMPLEMENTED[:pipeline.IMPLEMENTED.index("minimize") + 1]:
        manifest = pipeline.STAGES[name](target)
        print(f"{name}: {manifest['status']} {json.dumps(manifest['progress'])} {manifest['seconds']} с", flush=True)


# ---- comparison --------------------------------------------------------------------------------------------

def lines_of(path):
    with Path(path).open(encoding="utf8") as stream:
        return [line.rstrip("\n") for line in stream if line.strip()]


def differing_fields(ours, theirs, prefix=""):
    """Dotted names of the fields where two JSON values differ."""
    if isinstance(ours, dict) and isinstance(theirs, dict):
        names = []
        for key in sorted(set(ours) | set(theirs)):
            names += differing_fields(ours.get(key), theirs.get(key), f"{prefix}{key}.")
        return names
    return [] if ours == theirs else [prefix.rstrip(".")]


def same_records(ours, theirs, key, ignore=()):
    """Records matched by `key`: counts on both sides, missing ones, the records and fields that differ (examples)."""
    a, b = {key(r): r for r in ours}, {key(r): r for r in theirs}
    fields, examples, differing = Counter(), [], 0
    for k in sorted(set(a) & set(b), key=str):
        x = {f: v for f, v in a[k].items() if f not in ignore}
        y = {f: v for f, v in b[k].items() if f not in ignore}
        if x != y:
            differing += 1
            names = differing_fields(x, y)
            fields.update(names)
            if len(examples) < EXAMPLES:
                examples.append({"key": str(k), "fields": names})
    result = {"ours": len(a), "theirs": len(b), "matched": len(set(a) & set(b)), "only_ours": len(set(a) - set(b)),
              "only_theirs": len(set(b) - set(a)), "differing": differing, "fields": dict(sorted(fields.items())),
              "examples": examples}
    result["equal"] = result["only_ours"] == result["only_theirs"] == differing == 0
    return result


def generator_records(path):
    return [json.loads(line) for line in lines_of(path)]


def nir2_part(directory):
    generate, test = directory / "generate", directory / "test"
    part = {}
    part["generator_log"] = same_records(generator_records(generate / "run.jsonl"),
                                         generator_records(NIR2["generator"] / "run.jsonl"),
                                         lambda r: r["input_index"], ignore=CODE_FIELDS)
    part["generator_export_bytes_equal"] = (generate / "run.allowed.jsonl").read_bytes() == \
        (NIR2["generator"] / "run.allowed.jsonl").read_bytes()
    ours_manifest = json.loads((generate / "run.manifest.json").read_text(encoding="utf8"))
    theirs_manifest = json.loads((NIR2["generator"] / "run.manifest.json").read_text(encoding="utf8"))
    part["generator_manifest_fields_differing"] = differing_fields(ours_manifest, theirs_manifest)
    ours_suite = [json.loads(l) for l in lines_of(test / "suite.jsonl")]
    theirs_suite = [json.loads(l) for l in lines_of(NIR2["suite"] / "suite.jsonl")]
    part["test_ids_in_order_equal"] = [t["test_id"] for t in ours_suite] == [t["test_id"] for t in theirs_suite]
    part["suite_records"] = same_records(ours_suite, theirs_suite, lambda t: t["test_id"], ignore=("generator",))
    part["suite_generator_fields_differing"] = sorted(Counter(
        name for a, b in zip(ours_suite, theirs_suite) for name in differing_fields(a["generator"], b["generator"])))
    ours_built = json.loads((test / "suite.json").read_text(encoding="utf8"))
    theirs_built = json.loads((NIR2["suite"] / "suite.json").read_text(encoding="utf8"))
    part["suite_layers_equal"] = ours_built["layers"] == theirs_built["layers"]
    part["suite_summary_fields_differing"] = differing_fields(
        {k: v for k, v in ours_built.items() if k not in ("log", "export")},
        {k: v for k, v in theirs_built.items() if k not in ("log", "export")})
    ours_predictions, theirs_predictions = test / "run/predictions.jsonl", NIR2["run"] / "predictions.jsonl"
    part["predictions_bytes_equal"] = ours_predictions.read_bytes() == theirs_predictions.read_bytes()
    part["predictions"] = same_records([json.loads(l) for l in lines_of(ours_predictions)],
                                       [json.loads(l) for l in lines_of(theirs_predictions)], lambda r: r["test_id"])
    metrics = json.loads((test / "metrics.json").read_text(encoding="utf8"))
    summary = json.loads(NIR2["summary"].read_text(encoding="utf8"))["corpora"][CORPUS]["suites"]["S2"]["layers"]
    part["violation_rates"] = {}
    for layer, data in summary.items():
        theirs_group = data["models"][MODEL]
        ours_group = metrics["layers"].get(layer)
        part["violation_rates"][layer] = {
            "ours": ours_group and ours_group["violation_rate"], "theirs": theirs_group["violation_rate"],
            "violations": [ours_group and ours_group["violations"], theirs_group["violations"]],
            "group_equal": ours_group == theirs_group,
            "fields_differing": differing_fields(ours_group or {}, theirs_group)}
    run_manifest = json.loads((test / "run/run.json").read_text(encoding="utf8"))
    part["model_calls"] = sum(i["model_calls"] for i in run_manifest["invocations"])
    part["fingerprint_fields_differing"] = differing_fields(
        run_manifest["fingerprint"], json.loads((NIR2["run"] / "run.json").read_text(encoding="utf8"))["fingerprint"])
    return part


def nir3_part(directory):
    search, minimize = directory / "search", directory / "minimize"
    part = {}
    ours = lines_of(search / "searches.jsonl")
    theirs = []
    with (NIR3 / "searches.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            record = json.loads(line)
            if f"{record['mode']}|{record['profile']}" == COMBO and record["strategy"] == "S1":
                theirs.append(line.rstrip("\n"))
    part["searches"] = {"ours": len(ours), "theirs": len(theirs), "lines_equal_in_order": ours == theirs,
                        "differing_lines": sum(a != b for a, b in zip(ours, theirs))}
    if ours != theirs:
        part["searches"]["records"] = same_records([json.loads(l) for l in ours], [json.loads(l) for l in theirs],
                                                   lambda r: r["input_index"])
    theirs_states = set(lines_of(NIR3 / "states.jsonl"))
    ours_states = lines_of(search / "states.jsonl")
    part["states"] = {"ours": len(ours_states), "found_in_nir3": sum(l in theirs_states for l in ours_states)}
    ours_min = [json.loads(l) for l in lines_of(minimize / "minimizations.jsonl")]
    theirs_min = [json.loads(l) for l in lines_of(NIR3 / "minimizations.jsonl")]
    theirs_min = [m for m in theirs_min if m.get("combo", COMBO) == COMBO or m["type"] == "done"]
    by_type = lambda items, kind: [m for m in items if m["type"] == kind]  # noqa: E731
    # the fields added by the minimization of Задача 14 (nir4/minimize.py, research/method.md §19); in R1 it equals
    # the minimization of NIR-3, so the records are compared without them
    part["min"] = same_records(by_type(ours_min, "min"), by_type(theirs_min, "min"),
                               lambda m: (m["input_index"], m["violation_state_id"]),
                               ignore=("rederivation", "inapplicable_subchains", "inapplicable_reasons"))
    part["min"]["note"] = "NIR-3 minimized the violations of S0–S4; ours are those of S1: only_theirs is expected"
    part["qmin"] = same_records(by_type(ours_min, "qmin"),
                                [m for m in by_type(theirs_min, "qmin") if m["strategy"] == "S1"],
                                lambda m: (m["input_index"], m["strategy"]))
    done_ours = {m["input_index"] for m in by_type(ours_min, "done")}
    done_theirs = {m["input_index"] for m in by_type(theirs_min, "done")}
    part["done"] = {"ours": len(done_ours), "within_nir3": len(done_ours & done_theirs)}
    theirs_minimal = set(lines_of(NIR3 / "minimal_states.jsonl"))
    ours_minimal = lines_of(minimize / "minimal_states.jsonl")
    part["minimal_states"] = {"ours": len(ours_minimal), "found_in_nir3": sum(l in theirs_minimal for l in ours_minimal)}
    manifest = json.loads((search / "stage.json").read_text(encoding="utf8"))
    part["model_calls"] = {"search": manifest["counts"]["model_calls"],
                           "minimize": json.loads((minimize / "stage.json").read_text(encoding="utf8"))["counts"]
                           ["model_calls"]}
    return part


def explanations(nir2):
    """Why the fields outside the records differ: the paths of the generator run kept by the suite (and what hashes
    them), and the code of nir2/ revised after the runs of NIR-2 through code_revision entries of its manifest."""
    found = []
    if nir2["suite_generator_fields_differing"] == ["export", "log"]:
        found.append({"difference": "suite records: generator.log, generator.export",
                      "reason": "paths of the generator run: outputs/nir4/equivalence/run/generate/ against "
                                "outputs/nir2/eval/gen/; the rest of every test record is equal"})
    if nir2["suite_summary_fields_differing"] == ["suite_sha256"]:
        found.append({"difference": "suite.json: suite_sha256", "reason": "hash of suite.jsonl, which holds the paths"})
    revisions = {e["path"]: e for e in json.loads((ROOT / "research/nir2_manifest.json").read_text(encoding="utf8"))
                 ["addenda"] if e.get("kind") == "code_revision"}
    run_code = json.loads((NIR2["run"] / "run.json").read_text(encoding="utf8"))["fingerprint"]["code"]
    for field in nir2["fingerprint_fields_differing"]:
        if field == "input_sha256":
            found.append({"difference": "run.json fingerprint: input_sha256", "reason": "hash of suite.jsonl (paths)"})
        elif field.startswith("code."):
            path = field[len("code."):]
            entry = revisions.get(path)
            now = digest((ROOT / path).read_bytes())
            documented = entry is not None and entry["frozen_sha256"] == run_code[path] and entry["revised_sha256"] == now
            found.append({"difference": f"run.json fingerprint: code {path}", "documented": documented,
                          "reason": f"code_revision of research/nir2_manifest.json ({entry['task']}): "
                                    f"{run_code[path][:12]} -> {now[:12]}" if documented else "not documented"})
    return found


def mismatches(nir2, nir3):
    found = []
    if not nir2["generator_log"]["equal"]:
        found.append("НИР-2: записи генератора (без полей хешей кода)")
    if not nir2["generator_export_bytes_equal"]:
        found.append("НИР-2: экспорт ALLOW генератора")
    if not nir2["test_ids_in_order_equal"] or not nir2["suite_records"]["equal"]:
        found.append("НИР-2: тесты набора (без полей путей генератора)")
    if not nir2["predictions_bytes_equal"]:
        found.append("НИР-2: предсказания")
    for layer, entry in nir2["violation_rates"].items():
        if not entry["group_equal"]:
            found.append(f"НИР-2: метрики слоя {layer}")
    if not nir3["searches"]["lines_equal_in_order"]:
        found.append("НИР-3: записи поиска")
    if nir3["states"]["found_in_nir3"] != nir3["states"]["ours"]:
        found.append("НИР-3: нарушающие состояния")
    if nir3["min"]["differing"] or nir3["min"]["only_ours"]:
        found.append("НИР-3: минимизации")
    if not nir3["qmin"]["equal"]:
        found.append("НИР-3: Q_min и повторы поиска")
    if nir3["minimal_states"]["found_in_nir3"] != nir3["minimal_states"]["ours"]:
        found.append("НИР-3: минимальные состояния")
    return found


def compare():
    s = normalized()
    directory = ROOT / s["output"]
    stages = {name: json.loads((directory / name / "stage.json").read_text(encoding="utf8"))
              for name in ("generate", "test", "search", "minimize")}
    if any(m["status"] != "complete" for m in stages.values()):
        raise SystemExit("the run is not complete: python scripts/nir4_equivalence.py run")
    nir2, nir3 = nir2_part(directory), nir3_part(directory)
    found = mismatches(nir2, nir3)
    explained = explanations(nir2)
    found += [f"не объяснено: {e['difference']}" for e in explained if e.get("documented") is False]
    document = {"schema": "nir4_equivalence", "task": "Задача 6", "model": MODEL, "corpus": CORPUS,
                "core": "untouched: the frozen core of the tag nir3-frozen (main_experiment.py verify intact)",
                "settings": s, "settings_sha256": settings.settings_sha256(s), "run": s["output"],
                "stages": {name: {"outputs": m["outputs"], "seconds": m["seconds"]} for name, m in stages.items()},
                "cache": json.loads((OUTPUT / "cache.json").read_text(encoding="utf8")),
                "nir2": nir2, "nir3": nir3, "explained_differences": explained, "mismatches": found,
                "equal": not found}
    write_atomic(ROOT / "outputs/nir4/equivalence.json", json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return document


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=("prepare", "run", "compare"))
    args = cli.parse_args()
    if args.command == "prepare":
        print(json.dumps({k: {"files": v["files"], "entries": v["entries"]} for k, v in prepare()["sources"].items()}))
    elif args.command == "run":
        run()
    else:
        document = compare()
        print(json.dumps({"equal": document["equal"], "mismatches": document["mismatches"]}, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
