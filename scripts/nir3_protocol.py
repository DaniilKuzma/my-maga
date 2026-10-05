"""Freeze of the NIR-3 main experiment (PLAN_NIR3.md, Задача 16; research/nir3_protocol.md).

freeze             — once, before any space or model run on the evaluation corpora: hashes of the protocol, code,
                     models, data, the dev files the parameters were chosen on, settings and environment
                     -> research/nir3_manifest.json (frozen part sealed by frozen_sha256; addenda for later records).
verify [--weights] — differences between the frozen part and the project; prints "intact" when there are none.
revise --path P --task T --reason R — record a code revision of P (a changed or a new code file) in the addenda.
                     Code may change after the freeze only as a documented revision (kind "code_revision": path,
                     frozen and revised SHA-256, reason); definitions and reading rules of the protocol do not change.
--weights also hashes the model weight files (several GB). The NIR-2 manifests must stay as they are (their frozen
parts); the NIR-1 manifest may change only by the documented patches of the NIR-1 core registered in the code_revision
entries (semester 4, PLAN_NIR4.md Задача 8; scripts/nir2_protocol.py::nir1_manifest_problems).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.audit_sberquad import canonical, digest, write_atomic
from scripts import nir2_protocol as nir2

MANIFEST = ROOT / "research/nir3_manifest.json"
PROTOCOL = ROOT / "research/nir3_protocol.md"
NIR1_MANIFEST = "research/main_experiment_manifest.json"
E_A = "outputs/nir2/extension/suites/sberquad_train_free_a/sources.jsonl"
DATA = ["data/sberquad_val_eval.jsonl", "data/xquad_ru.jsonl", E_A, "data/sberquad_val_dev.jsonl",
        "outputs/nir2/data/manifest.json", "outputs/nir2/extension/data_manifest.json"]
# The dev files the parameters and decisions of the protocol rest on (research/NIR3.md §15, §22–24).
BASIS = ["outputs/nir3/resources/spaces_dev.json", "outputs/nir3/resources/search_dev.json",
         "outputs/nir3/resources/choice.json", "outputs/nir3/spaces/recount_dev.json",
         "outputs/nir3/swaps/quality/odd/result.json", "outputs/nir3/swaps/quality/even/result.json"]
FIVE = ["mbert_squad1", "xlmr_large_squad2", "mdeberta_squad2", "mbert_tydiqa", "mdeberta_ctrl"]
MODELS = ["mbert_squad1", "xlmr_large_squad2", "mdeberta_squad2", "mbert_tydiqa", "xlmr_large_sberquad",
          "mdeberta_ctrl"]
COMBOS = ["R1|P-base", "R1|P-strict", "R1|P-wide", "R2|P-base", "R2|P-strict", "R2|P-wide"]
# Protocol parameters (research/nir3_protocol.md §2–9).
PROTOCOL_SETTINGS = {
    "corpora": {
        "sberquad_val_eval": {"file": "data/sberquad_val_eval.jsonl", "questions": 3139, "contexts": 2468,
                              "models": FIVE, "role": "main"},
        "xquad_ru": {"file": "data/xquad_ru.jsonl", "questions": 1190, "contexts": 240,
                     "models": ["mbert_squad1", "xlmr_large_squad2", "mdeberta_squad2", "xlmr_large_sberquad",
                                "mdeberta_ctrl"], "role": "transfer"},
        "sberquad_train_free": {"file": E_A, "questions": 10428, "contexts": 1978, "models": FIVE,
                                "role": "transfer", "name": "E_A",
                                "excluded_for_mbert_tydiqa": "outputs/nir2/extension/data_manifest.json: tydiqa_on_E"}},
    "sample": {"fraction": 1.0, "seed": "nir3-sample", "unit": "context"},
    "moves": {"families": "the five families of the configuration S2", "sentence_swap": False},
    "combos": COMBOS, "main_combo": "R1|P-base", "second_combo": "R2|P-wide",
    "depth": 4, "depth_cap_states": 1000,
    "strategies": {"S0": {"depth": 1, "seed": 0}, "S1": {"depth": 4, "seed": 0, "tries": 32},
                   "S2": {"depth": 4, "seed": 0}, "S3": {"depth": 4, "seed": 0},
                   "S4": {"depth": 4, "seed": 0, "beam": 4}},
    "budgets": [8, 16, 32, 64], "run_budget": 64,
    "segments_check": {"share": 0.01, "seed": "nir3-segments", "budgets": [8, 16]},
    "k_int": 4,
    "reading": {"main_corpus": "sberquad_val_eval", "c1_budget": 16,
                "c1_best_chain_strategy": {"R1|P-base": "S1", "R2|P-wide": "S4"}, "c2_budget": 8,
                "c2_comparisons": [["S4", "S1"], ["S3", "S1"]], "majority": "at least 3 of 5 admitted models",
                "low_data": 20, "small_events": 5,
                "c3_comparisons": ["length >= 2 - length 1", "P-strict - P-base", "P-wide - P-base",
                                   "DEFER step - no DEFER step (P-wide)", "R2 - R1"]},
    "review": {"cap_per_group": 100, "new_labels_limit": 600, "order_seed": "nir3-review",
               "groups": "corpus, length class (1, 2, >= 3), DEFER step"},
    "gpu_budget_hours": 12, "reduction": ["D = 3", "fraction 1/2, 1/4, 1/8"], "min_free_disk_gb": 20,
    "forecast": "research/NIR3.md §24.1, 6.2 h for the choice of Задача 15"}


def code_files():
    paths = {p.relative_to(ROOT).as_posix() for pattern in ("nir3/*.py", "scripts/nir3_*.py") for p in ROOT.glob(pattern)}
    return sorted(paths | set(nir2.code_files()))


def code_hashes():
    return {path: digest((ROOT / path).read_bytes()) for path in code_files()}


def model_records():
    from nir2 import models
    result = {}
    for name in MODELS:
        path = models.record_path(name)
        record = json.loads(path.read_text(encoding="utf8"))
        result[name] = {"record": path.relative_to(ROOT).as_posix(), "record_sha256": digest(path.read_bytes()),
                        "revision": record["revision"],
                        "files_sha256": {f: v["sha256"] for f, v in record["files"].items()},
                        "sberquad_metrics": record["sberquad_metrics"], "xquad_metrics": record["xquad_metrics"],
                        "excluded_contexts": record["excluded_contexts"]}
    return result


def settings():
    from nir2 import metrics
    from nir3 import adapter, chain, minimize, moves, oracle, parse_cache, search
    return {"protocol": PROTOCOL_SETTINGS, "adapter": adapter.SETTINGS, "adapter_sha256": adapter.settings_sha256(),
            "generator": moves.CONFIG, "r2_max_per_sentence": chain.R2_MAX_PER_SENTENCE, "depth_cap": search.CAP,
            "k_int": minimize.K_INT, "signal": oracle.SIGNAL, "oracle_chunk": oracle.CHUNK,
            "pairs_per_call": oracle.PAIRS_PER_CALL,
            "bootstrap": {"seed": metrics.SEED, "resamples": metrics.RESAMPLES, "low_data": metrics.LOW_DATA},
            "parse_cache": {"suffix": parse_cache.SUFFIX, "level": parse_cache.LEVEL,
                            "min_free_gb": parse_cache.MIN_FREE_GB}}


def manifests():
    return {"nir1_manifest_sha256": digest((ROOT / NIR1_MANIFEST).read_bytes()),
            "nir2_frozen_sha256": json.loads(nir2.MANIFEST.read_text(encoding="utf8"))["frozen_sha256"],
            "nir2_extension_frozen_sha256": json.loads(nir2.EXT_MANIFEST.read_text(encoding="utf8"))["frozen_sha256"]}


def frozen_part():
    return {"protocol_sha256": digest(PROTOCOL.read_bytes()), "code_sha256": code_hashes(), "models": model_records(),
            "data_sha256": {p: digest((ROOT / p).read_bytes()) for p in DATA},
            "basis_sha256": {p: digest((ROOT / p).read_bytes()) for p in BASIS},
            "settings": settings(), "environment": nir2.environment(), "manifests": manifests()}


def freeze(path=MANIFEST):
    if Path(path).exists():
        raise SystemExit(f"{Path(path).name} exists; it is frozen once")
    frozen = frozen_part()
    document = {"schema": "nir3_manifest", "task": "Задача 16", "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                "frozen": frozen, "frozen_sha256": digest(canonical(frozen)), "addenda": []}
    write_atomic(Path(path), json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return document


def revise(path, task, reason, manifest=MANIFEST):
    """Record a documented code revision of `path` (relative to the project; a new file has frozen_sha256 None)."""
    document = json.loads(Path(manifest).read_text(encoding="utf8"))
    entry = {"kind": "code_revision", "task": task, "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
             "path": path, "frozen_sha256": document["frozen"]["code_sha256"].get(path),
             "revised_sha256": digest((ROOT / path).read_bytes()), "reason": reason}
    document["addenda"].append(entry)
    write_atomic(Path(manifest), json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return entry


def add_addenda(entries, task, manifest=MANIFEST):
    """Append entries (each with "kind" and "key") unless an entry with that kind and key exists; an existing entry
    with other content stops the step: a result is registered once."""
    document = json.loads(Path(manifest).read_text(encoding="utf8"))
    index = {(e.get("kind"), e.get("key")): e for e in document["addenda"]}
    added = []
    for entry in entries:
        old = index.get((entry["kind"], entry["key"]))
        if old is not None:
            if {k: old.get(k) for k in entry} != entry:
                raise SystemExit(f"the addenda already hold a different {entry['kind']} entry {entry['key']}")
            continue
        added.append({**entry, "task": task, "recorded_at_utc": datetime.now(timezone.utc).isoformat()})
    if added:
        document["addenda"].extend(added)
        write_atomic(Path(manifest), json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return added


def verify(manifest=MANIFEST, weights=False):
    document = json.loads(Path(manifest).read_text(encoding="utf8"))
    frozen, problems = document["frozen"], []
    if digest(canonical(frozen)) != document["frozen_sha256"]:
        problems.append("frozen part edited after freezing")
    if digest(PROTOCOL.read_bytes()) != frozen["protocol_sha256"]:
        problems.append("protocol changed")
    current, revised = code_hashes(), nir2.revisions(document)
    for path in sorted(set(current) | set(frozen["code_sha256"])):
        if current.get(path) == frozen["code_sha256"].get(path):
            continue
        revision = revised.get(path)
        if revision and revision["revised_sha256"] == current.get(path) and \
                revision["frozen_sha256"] in (frozen["code_sha256"].get(path), None):
            continue
        problems.append(f"code changed: {path}")
    for kind, files in (("data", frozen["data_sha256"]), ("basis", frozen["basis_sha256"])):
        for path, value in files.items():
            if not (ROOT / path).exists() or digest((ROOT / path).read_bytes()) != value:
                problems.append(f"{kind} changed: {path}")
    models_now = model_records()
    for name, record in frozen["models"].items():
        if models_now.get(name) != record:
            problems.append(f"model record changed: {name}")
    if weights:
        from nir2 import models
        for name in frozen["models"]:
            problems.extend(f"model file changed: {name}/{f}" for f in models.verify_files(name))
    if settings() != frozen["settings"]:
        problems.append("settings changed")
    now = nir2.environment()
    for key in ("python", "requirements_lock_sha256", "requirements_qa_sha256", "generator_models"):
        if now[key] != frozen["environment"][key]:
            problems.append(f"environment changed: {key}")
    for name, value in frozen["environment"]["packages"].items():
        if now["packages"].get(name) != value:
            problems.append(f"package changed: {name}")
    for key, value in manifests().items():
        if key == "nir1_manifest_sha256":  # documented patches of the NIR-1 core only (nir2.nir1_manifest_problems)
            problems.extend(nir2.nir1_manifest_problems(document, frozen["manifests"][key]))
        elif frozen["manifests"][key] != value:
            problems.append(f"manifest changed: {key}")
    return problems


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["freeze", "verify", "revise"])
    cli.add_argument("--weights", action="store_true")
    cli.add_argument("--path", help="revise: the changed code file, relative to the project")
    cli.add_argument("--task", help="revise: the task of the change")
    cli.add_argument("--reason", help="revise: why the code changed")
    args = cli.parse_args()
    if args.command == "freeze":
        document = freeze()
        print(json.dumps({"frozen_sha256": document["frozen_sha256"], "code_files": len(document["frozen"]["code_sha256"]),
                          "models": sorted(document["frozen"]["models"]),
                          "protocol_sha256": document["frozen"]["protocol_sha256"]}, ensure_ascii=False, indent=1))
    elif args.command == "revise":
        if not (args.path and args.task and args.reason):
            cli.error("revise needs --path, --task and --reason")
        print(json.dumps(revise(args.path, args.task, args.reason), ensure_ascii=False))
    else:
        problems = verify(weights=args.weights)
        print("intact" if not problems else "\n".join(problems))
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
