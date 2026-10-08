"""Fixes of the independent review of the project (REVIEW.md, 08.10.2026; PLAN_REVIEW_FIXES.md).

revise --path P --task T --reason R — record a code revision of P (relative to the project) in every manifest that
           freezes it: the manifests of semester 4, of NIR-2 and of its extension, of NIR-3 — those whose frozen code
           holds P, or whose code list holds it as a new file. The manifest of semester 4 is written first, so the
           entries of the earlier manifests always have their match there (scripts/nir4_protocol.py::
           earlier_manifest_problems). The core of NIR-1 does not change: a path frozen by the manifest of its main
           experiment, or under nir1/, is refused. A file of nir4/data/ (the demonstration corpus, its settings and
           reference — code for the test of the snapshot, scripts/nir4_snapshot.py::code_files, outside the code of the
           protocol) is recorded in the manifest of semester 4.
reference --task T — the reference of the demonstration run made again (scripts/nir4_install_check.py reference)
           after a change of the code of the stages (decision of the user 08.10.2026): the outputs of every stage must
           be byte for byte those of the former reference, else the former file is put back and the command stops; the
           new file is recorded by `revise` with the task and the stages whose code hash changed.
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
NIR4_MANIFEST = "research/nir4_manifest.json"
NIR1_MANIFEST = "research/main_experiment_manifest.json"
CORE = ("nir1/", "scripts/generate_qa.py", "scripts/check_qa_export.py", "scripts/audit_sberquad.py")
SNAPSHOT_CODE = "nir4/data/"  # code for the test of the snapshot only: recorded in the manifest of semester 4
REFERENCE = "nir4/data/demo_reference.json"  # = scripts/nir4_install_check.py::REFERENCE (tested)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def freezing(path, root=ROOT):
    """The manifests under `root` that freeze `path`, in the order of MANIFESTS."""
    found = []
    for manifest, listed in MANIFESTS.items():
        file = Path(root) / manifest
        if file.exists() and (path in load(file)["frozen"]["code_sha256"] or path in listed()
                              or (manifest == NIR4_MANIFEST and path.startswith(SNAPSHOT_CODE))):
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


def compare_references(old, new):
    """(stages whose code changed: {stage: [files]}, outputs that differ: {stage: [files]}) of two references."""
    code, outputs = {}, {}
    for stage in sorted(set(old["stages"]) | set(new["stages"])):
        a, b = old["stages"].get(stage) or {}, new["stages"].get(stage) or {}
        for key, found in (("code", code), ("outputs", outputs)):
            x, y = a.get(key) or {}, b.get(key) or {}
            differ = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))
            if differ or (key == "outputs" and (not a or not b)):
                found[stage] = differ
    return code, outputs


def reference(task):
    """The reference of the demonstration run made again, its outputs equal to the former ones, recorded."""
    from scripts import nir4_install_check
    path = ROOT / REFERENCE
    before = path.read_bytes()
    old = json.loads(before.decode("utf-8"))
    nir4_install_check.make_reference()
    new = load(path)
    code, outputs = compare_references(old, new)
    if outputs or old["settings_sha256"] != new["settings_sha256"]:
        path.write_bytes(before)
        raise SystemExit(f"outputs of the demonstration differ from the former reference: {outputs}; "
                         "the former reference is put back")
    if not code:
        path.write_bytes(before)
        return {"reference": REFERENCE, "code_changed": {}, "recorded": False}
    changed = "; ".join(f"{stage}: {', '.join(files)}" for stage, files in code.items())
    entry = revise(REFERENCE, task, f"{task}: эталон демонстрационного прогона снят заново после правки кода этапов "
                   f"(scripts/review_fixes.py reference); сменился хеш кода этапов — {changed}; выходы всех "
                   f"{len(new['stages'])} этапов байт в байт равны прежнему эталону")
    return {"reference": REFERENCE, "code_changed": code, "outputs_equal": True,
            "revised_sha256": entry["revised_sha256"], "manifests": list(entry["manifests"])}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest="command", required=True)
    command = commands.add_parser("revise", help="записать ревизию кода во все манифесты, которые его замораживают")
    command.add_argument("--path", required=True, help="изменённый файл кода относительно проекта")
    command.add_argument("--task", required=True, help="задача плана исправлений, например «Задача 2»")
    command.add_argument("--reason", required=True, help="почему изменён код")
    command = commands.add_parser("reference", help="переснять эталон демонстрации после правки кода этапов: выходы "
                                                    "должны совпасть с прежними; запись code_revision")
    command.add_argument("--task", required=True, help="задача плана исправлений, например «Задача 2»")
    args = cli.parse_args(argv)
    if args.command == "revise":
        print(json.dumps(revise(args.path, f"{TASK}, {args.task}", args.reason), ensure_ascii=False, indent=1))
    elif args.command == "reference":
        print(json.dumps(reference(f"{TASK}, {args.task}"), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
