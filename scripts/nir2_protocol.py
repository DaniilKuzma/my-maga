"""Freeze of the NIR-2 main experiment (PLAN_NIR2.md, Задача 10; research/nir2_protocol.md).

freeze            — once, before any eval run: hashes of the protocol, code, models, data, settings and environment
                    -> research/nir2_manifest.json (frozen part sealed by frozen_sha256; addenda for later records).
verify [--weights] — differences between the frozen part and the project; prints "intact" when there are none.
freeze --extension / verify --extension — the same for the extension of PLAN_NIR2.md block 6
                    (research/nir2_extension_protocol.md -> research/nir2_extension_manifest.json).
revise --path P --task T --reason R — record a code revision of P in both manifests.
                    Code may change after the freeze only as a documented revision in the addenda
                    (kind "code_revision": path, frozen and revised SHA-256, reason); definitions and reading rules
                    of the protocol do not change. --weights also hashes the model weight files (several GB).
Models trained after the freeze (addenda kind "trained_model", Задача 21) are verified by their model.json hash
and, with --weights, by their weight files.
The manifest of NIR-1 is pinned by its file hash; it may change after the freeze only by documented patches of the
NIR-1 core (semester 4, PLAN_NIR4.md Задача 8): see nir1_manifest_problems, also used by scripts/nir3_protocol.py.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.audit_sberquad import canonical, digest, write_atomic

MANIFEST = ROOT / "research/nir2_manifest.json"
PROTOCOL = ROOT / "research/nir2_protocol.md"
EXT_MANIFEST = ROOT / "research/nir2_extension_manifest.json"
EXT_PROTOCOL = ROOT / "research/nir2_extension_protocol.md"
NIR1_MANIFEST = ROOT / "research/main_experiment_manifest.json"
DATA = ["data/sberquad_val_eval.jsonl", "data/xquad_ru.jsonl", "data/sberquad_val_dev.jsonl",
        "outputs/nir2/data/manifest.json"]
CORE = ["scripts/generate_qa.py", "scripts/generate_ext.py", "scripts/check_qa_export.py", "scripts/audit_sberquad.py",
        "scripts/qa_pilot.py", "scripts/main_experiment.py", "scripts/review_selection.py",
        "scripts/baseline_answer_check.py"]
PACKAGES = ["torch", "transformers", "tokenizers", "safetensors", "sentencepiece", "protobuf", "huggingface_hub",
            "numpy", "natasha", "razdel", "navec", "slovnet", "pymorphy3", "pyarrow"]
# Protocol parameters that are not constants of the code (research/nir2_protocol.md §3, §6, §7).
PROTOCOL_SETTINGS = {"layer_B_sample_threshold": 50000, "layer_B_sample_seed": "nir2-protocol-B",
                     "review_cap_per_group": 100, "review_new_items_limit": 600, "gpu_budget_hours": 6,
                     "coverage_margin_S3": 0.10, "reading_family_majority": "at least 3 of 4 admitted models",
                     "corpora": ["sberquad_val_eval", "xquad_ru"]}


def code_files():
    paths = sorted({p.relative_to(ROOT).as_posix() for pattern in ("nir2/*.py", "nir1/*.py", "nir1/ext/*.py",
                                                                    "scripts/nir2_*.py") for p in ROOT.glob(pattern)})
    return sorted(set(paths) | set(CORE))


def code_hashes():
    return {path: digest((ROOT / path).read_bytes()) for path in code_files()}


def model_records():
    from nir2 import models
    result = {}
    for name in sorted({**models.MODELS, **models.DIAGNOSTIC}):
        path = models.record_path(name)
        record = json.loads(path.read_text(encoding="utf8"))
        result[name] = {"record": path.relative_to(ROOT).as_posix(), "record_sha256": digest(path.read_bytes()),
                        "hf_id": record["hf_id"], "revision": record["revision"],
                        "files_sha256": {f: v["sha256"] for f, v in record["files"].items()},
                        "sberquad_metrics": record["sberquad_metrics"], "xquad_metrics": record["xquad_metrics"],
                        "excluded_contexts": record["excluded_contexts"],
                        "diagnostic_only": record.get("diagnostic_only", False)}
    return result


def settings():
    from nir2 import metrics, models, oracle, runner, suite, triage
    return {"extraction": models.SETTINGS, "extraction_sha256": models.settings_sha256(),
            "generator": suite.CONFIG, "attachment_guards": "tree",
            "correct_f1": oracle.CORRECT_F1, "bootstrap": {"seed": metrics.SEED, "resamples": metrics.RESAMPLES,
                                                           "low_data": metrics.LOW_DATA},
            "review_seed": triage.SEED, "cache_chunk": runner.CHUNK, "protocol": PROTOCOL_SETTINGS}


def environment():
    from scripts import main_experiment as nir1
    return {"python": sys.version.split()[0], "packages": {p: version(p) for p in PACKAGES},
            "requirements_lock_sha256": digest((ROOT / "requirements-lock.txt").read_bytes()),
            "requirements_qa_sha256": digest((ROOT / "requirements-qa.txt").read_bytes()),
            "generator_models": nir1.environment()["models"]}


def frozen_part():
    nir1_manifest = ROOT / "research/main_experiment_manifest.json"
    return {"protocol_sha256": digest(PROTOCOL.read_bytes()), "code_sha256": code_hashes(),
            "models": model_records(), "data_sha256": {p: digest((ROOT / p).read_bytes()) for p in DATA},
            "settings": settings(), "environment": environment(),
            "nir1_manifest_sha256": digest(nir1_manifest.read_bytes())}


def extension_settings():
    from nir2 import extension
    return {"main": settings(), "extension": extension.SETTINGS}


def extension_data():
    from nir2 import extension
    return DATA + [extension.FILES[k] for k in ("E", "ctrl_train", "ctrl_sanity")] + \
        [extension.DATA_MANIFEST.relative_to(ROOT).as_posix()]


def frozen_extension_part():
    """The frozen part of the extension (PLAN_NIR2.md, block 6; research/nir2_extension_protocol.md)."""
    main = json.loads(MANIFEST.read_text(encoding="utf8"))
    return {"protocol_sha256": digest(EXT_PROTOCOL.read_bytes()), "code_sha256": code_hashes(),
            "models": model_records(), "data_sha256": {p: digest((ROOT / p).read_bytes()) for p in extension_data()},
            "settings": extension_settings(), "environment": environment(),
            "nir2_manifest_frozen_sha256": main["frozen_sha256"],
            "nir1_manifest_sha256": digest((ROOT / "research/main_experiment_manifest.json").read_bytes())}


def freeze(extension=False):
    path = EXT_MANIFEST if extension else MANIFEST
    if path.exists():
        raise SystemExit(f"{path.name} exists; it is frozen once")
    frozen = frozen_extension_part() if extension else frozen_part()
    document = {"schema": "nir2_extension_manifest" if extension else "nir2_manifest",
                "task": "Задача 20" if extension else "Задача 10",
                "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                "frozen": frozen, "frozen_sha256": digest(canonical(frozen)), "addenda": []}
    write_atomic(path, json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return document


def revise(path, task, reason, manifests=None):
    """Record a documented code revision of `path` (relative to the project) in the NIR-2 manifest and, once it is
    frozen, in the extension manifest: both verify the same code files."""
    entries = []
    for manifest in manifests or (MANIFEST, EXT_MANIFEST):
        if not Path(manifest).exists():
            continue
        document = json.loads(Path(manifest).read_text(encoding="utf8"))
        entry = {"kind": "code_revision", "task": task, "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                 "path": path, "frozen_sha256": document["frozen"]["code_sha256"].get(path),
                 "revised_sha256": digest((ROOT / path).read_bytes()), "reason": reason}
        document["addenda"].append(entry)
        write_atomic(Path(manifest), json.dumps(document, ensure_ascii=False, indent=1) + "\n")
        entries.append(Path(manifest).name)
    return entries


def add_addenda(manifest, entries, task):
    """Append entries (each with "kind" and "key") to the addenda of `manifest` unless an entry with that kind and
    key exists; an existing entry with other content stops the step: a result is registered once."""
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


def trained_models(document, weights=False):
    """Problems of the models trained after the freeze (addenda kind "trained_model": record and weight hashes)."""
    from nir2 import models
    problems = []
    for entry in document["addenda"]:
        if entry.get("kind") != "trained_model":
            continue
        path = ROOT / entry["record"]
        if not path.exists() or digest(path.read_bytes()) != entry["record_sha256"]:
            problems.append(f"trained model record changed: {entry['key']}")
        elif weights:
            problems.extend(f"model file changed: {entry['key']}/{f}" for f in models.verify_files(entry["key"]))
    return problems


def nir1_patches(document):
    """{patch id: patch} of the patches of the NIR-1 core registered in the code_revision entries of a manifest (field
    nir1_patch: id, tag, tag commit, the frozen and patched hash of the file, the NIR-1 manifest hash before and after
    the patch was written into it), in the order of the addenda."""
    patches = {}
    for entry in document["addenda"]:
        patch = entry.get("nir1_patch") if entry.get("kind") == "code_revision" else None
        if patch:
            item = patches.setdefault(patch["id"], {key: patch[key] for key in (
                "tag", "tag_commit", "nir1_manifest_sha256_before", "nir1_manifest_sha256_after")} | {"files": {}})
            item["files"][entry["path"]] = [patch["frozen_sha256"], patch["patched_sha256"]]
    return patches


def nir1_manifest_problems(document, frozen_sha256, text=None):
    """Problems of the NIR-1 manifest against its file hash frozen in `document` (the manifest of NIR-2, of its
    extension or of NIR-3). An unchanged file has none. A changed one is accepted only as exactly the registered
    patches, as Задача 9а accepted exactly its replacements: the registered patches chain from the frozen hash to the
    hash of the file; the last addenda of the file are their post_freeze_patches entries, one per patch, with the same
    id, tag, tag commit and files (frozen and patched hashes); without those entries, written as the patches write it
    (JSON, indent 1), the file has the frozen hash — its frozen part and earlier addenda are byte for byte the same."""
    text = NIR1_MANIFEST.read_bytes().decode("utf-8") if text is None else text
    current = digest(text.encode("utf-8"))
    if current == frozen_sha256:
        return []
    patches = nir1_patches(document)
    if not patches:
        return ["NIR-1 manifest changed"]
    chain = [frozen_sha256] + [p["nir1_manifest_sha256_after"] for p in patches.values()]
    befores = [p["nir1_manifest_sha256_before"] for p in patches.values()]
    if befores != chain[:-1] or chain[-1] != current:
        return ["NIR-1 manifest changed: not the chain of the registered patches"]
    parsed = json.loads(text)
    added = parsed["addenda"][-len(patches):]
    for (patch_id, patch), entry in zip(patches.items(), added):
        files = {p["path"]: [p["frozen_sha256"], p["patched_sha256"]] for p in entry.get("patches", [])}
        if entry.get("kind") != "post_freeze_patches" or entry.get("patch_id") != patch_id or \
                entry.get("tag") != patch["tag"] or entry.get("tag_commit") != patch["tag_commit"] or \
                files != patch["files"]:
            return [f"NIR-1 manifest changed: its entry does not match the registered patch {patch_id}"]
    base = {**parsed, "addenda": parsed["addenda"][:-len(patches)]}
    if digest((json.dumps(base, ensure_ascii=False, indent=1) + "\n").encode("utf-8")) != frozen_sha256:
        return ["NIR-1 manifest changed: more than the registered patch entries"]
    return []


def revisions(document):
    """{path: revision} of documented code revisions after the freeze (the last one per path counts)."""
    result = {}
    for entry in document["addenda"]:
        if entry.get("kind") == "code_revision":
            result[entry["path"]] = entry
    return result


def verify(manifest=MANIFEST, weights=False):
    document = json.loads(Path(manifest).read_text(encoding="utf8"))
    frozen, problems = document["frozen"], []
    extension = document.get("schema") == "nir2_extension_manifest"
    if digest(canonical(frozen)) != document["frozen_sha256"]:
        problems.append("frozen part edited after freezing")
    if digest((EXT_PROTOCOL if extension else PROTOCOL).read_bytes()) != frozen["protocol_sha256"]:
        problems.append("protocol changed")
    if extension and json.loads(MANIFEST.read_text(encoding="utf8"))["frozen_sha256"] != \
            frozen["nir2_manifest_frozen_sha256"]:
        problems.append("NIR-2 manifest changed")
    current, revised = code_hashes(), revisions(document)
    for path in sorted(set(current) | set(frozen["code_sha256"])):
        if current.get(path) == frozen["code_sha256"].get(path):
            continue
        revision = revised.get(path)
        if revision and revision["revised_sha256"] == current.get(path) and \
                revision["frozen_sha256"] in (frozen["code_sha256"].get(path), None):
            continue
        problems.append(f"code changed: {path}")
    for path, value in frozen["data_sha256"].items():
        if digest((ROOT / path).read_bytes()) != value:
            problems.append(f"data changed: {path}")
    models_now = model_records()
    for name, record in frozen["models"].items():
        if models_now.get(name) != record:
            problems.append(f"model record changed: {name}")
    if weights:
        from nir2 import models
        for name in frozen["models"]:
            for path in models.verify_files(name):
                problems.append(f"model file changed: {name}/{path}")
    problems.extend(trained_models(document, weights))
    if (extension_settings() if extension else settings()) != frozen["settings"]:
        problems.append("settings changed")
    now = environment()
    for key in ("python", "requirements_lock_sha256", "requirements_qa_sha256", "generator_models"):
        if now[key] != frozen["environment"][key]:
            problems.append(f"environment changed: {key}")
    for name, value in frozen["environment"]["packages"].items():
        if now["packages"].get(name) != value:
            problems.append(f"package changed: {name}")
    problems.extend(nir1_manifest_problems(document, frozen["nir1_manifest_sha256"]))
    return problems


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["freeze", "verify", "revise"])
    cli.add_argument("--weights", action="store_true")
    cli.add_argument("--extension", action="store_true", help="the extension manifest (PLAN_NIR2.md, block 6)")
    cli.add_argument("--path", help="revise: the changed code file, relative to the project")
    cli.add_argument("--task", help="revise: the task of the change")
    cli.add_argument("--reason", help="revise: why the code changed")
    args = cli.parse_args()
    if args.command == "freeze":
        document = freeze(extension=args.extension)
        print(json.dumps({"frozen_sha256": document["frozen_sha256"], "code_files": len(document["frozen"]["code_sha256"]),
                          "models": sorted(document["frozen"]["models"]),
                          "protocol_sha256": document["frozen"]["protocol_sha256"]}, ensure_ascii=False, indent=1))
    elif args.command == "revise":
        if not (args.path and args.task and args.reason):
            cli.error("revise needs --path, --task and --reason")
        print(json.dumps(revise(args.path, args.task, args.reason), ensure_ascii=False))
    else:
        problems = verify(EXT_MANIFEST if args.extension else MANIFEST, weights=args.weights)
        print("intact" if not problems else "\n".join(problems))
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
