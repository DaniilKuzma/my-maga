"""Fixes of the independent review of the project (REVIEW.md, 08.10.2026; PLAN_REVIEW_FIXES.md).

revise --path P --task T --reason R — record a code revision of P (relative to the project) in every manifest that
           freezes it: the manifests of semester 4, of NIR-2 and of its extension, of NIR-3 — those whose frozen code
           holds P, or whose code list holds it as a new file. The manifest of semester 4 is written first, so the
           entries of the earlier manifests always have their match there (scripts/nir4_protocol.py::
           earlier_manifest_problems). The core of NIR-1 does not change: a path frozen by the manifest of its main
           experiment, or under nir1/, is refused.
Only paths and hashes are printed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import nir2_protocol, nir3_protocol, nir4_protocol  # noqa: E402

TASK = "Исправления по ревью"
# manifest -> its code list (a new file of the list is frozen by the manifest as well); semester 4 first
MANIFESTS = {"research/nir4_manifest.json": nir4_protocol.code_files,
             "research/nir2_manifest.json": nir2_protocol.code_files,
             "research/nir2_extension_manifest.json": nir2_protocol.code_files,
             "research/nir3_manifest.json": nir3_protocol.code_files}
NIR1_MANIFEST = "research/main_experiment_manifest.json"
CORE = ("nir1/", "scripts/generate_qa.py", "scripts/check_qa_export.py", "scripts/audit_sberquad.py")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def freezing(path, root=ROOT):
    """The manifests under `root` that freeze `path`, in the order of MANIFESTS."""
    found = []
    for manifest, listed in MANIFESTS.items():
        file = Path(root) / manifest
        if file.exists() and (path in load(file)["frozen"]["code_sha256"] or path in listed()):
            found.append(manifest)
    return found


def revise(path, task, reason, root=ROOT):
    """The code revision of `path` (its current hash in the project) in every manifest under `root` that freezes it."""
    path = Path(path).as_posix()
    if path in load(Path(root) / NIR1_MANIFEST)["frozen"]["code_sha256"] or path.startswith(CORE):
        raise SystemExit(f"{path}: the core of NIR-1 does not change (PLAN_REVIEW_FIXES.md, rule 3)")
    if not (ROOT / path).is_file():
        raise SystemExit(f"{path}: no such file in the project")
    manifests = freezing(path, root)
    if not manifests:
        raise SystemExit(f"{path}: frozen by no manifest, there is no revision to record")
    entries = {m: nir3_protocol.revise(path, task, reason, manifest=Path(root) / m) for m in manifests}
    revised = {e["revised_sha256"] for e in entries.values()}
    return {"path": path, "revised_sha256": revised.pop(),
            "manifests": {m: {"frozen_sha256": e["frozen_sha256"]} for m, e in entries.items()}}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest="command", required=True)
    command = commands.add_parser("revise", help="записать ревизию кода во все манифесты, которые его замораживают")
    command.add_argument("--path", required=True, help="изменённый файл кода относительно проекта")
    command.add_argument("--task", required=True, help="задача плана исправлений, например «Задача 2»")
    command.add_argument("--reason", required=True, help="почему изменён код")
    args = cli.parse_args(argv)
    if args.command == "revise":
        print(json.dumps(revise(args.path, f"{TASK}, {args.task}", args.reason), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
