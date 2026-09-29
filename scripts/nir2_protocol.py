"""Freeze of the NIR-2 main experiment (PLAN_NIR2.md, Задача 10; research/nir2_protocol.md).

freeze            — once, before any eval run: hashes of the protocol, code, models, data, settings and environment
                    -> research/nir2_manifest.json (frozen part sealed by frozen_sha256; addenda for later records).
verify [--weights] — differences between the frozen part and the project; prints "intact" when there are none.
                    Code may change after the freeze only as a documented revision in the addenda
                    (kind "code_revision": path, frozen and revised SHA-256, reason); definitions and reading rules
                    of the protocol do not change. --weights also hashes the model weight files (several GB).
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


def freeze():
    if MANIFEST.exists():
        raise SystemExit("the NIR-2 manifest exists; it is frozen once")
    frozen = frozen_part()
    document = {"schema": "nir2_manifest", "task": "Задача 10", "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                "frozen": frozen, "frozen_sha256": digest(canonical(frozen)), "addenda": []}
    write_atomic(MANIFEST, json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return document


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
    if digest(canonical(frozen)) != document["frozen_sha256"]:
        problems.append("frozen part edited after freezing")
    if digest(PROTOCOL.read_bytes()) != frozen["protocol_sha256"]:
        problems.append("protocol changed")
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
    if settings() != frozen["settings"]:
        problems.append("settings changed")
    now = environment()
    for key in ("python", "requirements_lock_sha256", "requirements_qa_sha256", "generator_models"):
        if now[key] != frozen["environment"][key]:
            problems.append(f"environment changed: {key}")
    for name, value in frozen["environment"]["packages"].items():
        if now["packages"].get(name) != value:
            problems.append(f"package changed: {name}")
    if digest((ROOT / "research/main_experiment_manifest.json").read_bytes()) != frozen["nir1_manifest_sha256"]:
        problems.append("NIR-1 manifest changed")
    return problems


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["freeze", "verify"])
    cli.add_argument("--weights", action="store_true")
    args = cli.parse_args()
    if args.command == "freeze":
        document = freeze()
        print(json.dumps({"frozen_sha256": document["frozen_sha256"], "code_files": len(document["frozen"]["code_sha256"]),
                          "models": sorted(document["frozen"]["models"]),
                          "protocol_sha256": document["frozen"]["protocol_sha256"]}, ensure_ascii=False, indent=1))
    else:
        problems = verify(weights=args.weights)
        print("intact" if not problems else "\n".join(problems))
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
