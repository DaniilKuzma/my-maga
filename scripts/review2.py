"""The second review of the project (SECOND_REVIEW.md, 11.10.2026; PLAN_SECOND_REVIEW.md).

The commands of registration wrap those of scripts/review_fixes.py (unchanged) with the task prefixed by «Второе ревью»:
revise --path P --task T --reason R — a code revision of P in every manifest that freezes it (review_fixes.revise).
reference --task T — the reference of the demonstration made again after a change of the code of the stages; the
           outputs of every stage must be byte for byte those of the former reference (review_fixes.reference).
documents --task T --reason R — one addenda entry of kind "documents" per task: the documents of the snapshot and the
           tests changed after it, with their SHA-256 and the number of tests discovered (review_fixes.register_documents).
definitions --task T --reason R — an addenda entry of kind "definitions" with the SHA-256 of research/method.md and
           research/NIR2.md (scripts/nir4_protocol.py::record_definitions).
addendum --kind K --key KEY --task T --reason R [--file F …] [--fields JSON] — an addenda entry of the manifest of
           semester 4 with files_sha256 of the files F (scripts/nir4_protocol.py::add_addenda): the definitions of an
           analysis before it is counted (kind protocol_addendum), a result file of a task (kind correction), … An entry
           with the same kind and key and other content is refused: a changed file is registered under a new key.
The later tasks of the plan add the commands of their analyses here. Only paths, hashes and counts are printed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import nir4_protocol, review_fixes  # noqa: E402
from scripts.audit_sberquad import digest  # noqa: E402

TASK = "Второе ревью"
OUTPUT = ROOT / "outputs/nir4/review2"  # the new results of the plan (PLAN_SECOND_REVIEW.md, rule 5)
DEFINITIONS = "research/second_review_definitions.md"  # the definitions of the analyses, before they are counted
DEFINITIONS_KEY = "second_review_definitions"
KINDS = ("correction", "review_fix", "protocol_addendum", "llm_run")  # the kinds this plan records with `addendum`


def task_of(task):
    """«Второе ревью, Задача N» — the task as it is recorded."""
    return f"{TASK}, {task}"


def files_sha256(files, root=ROOT):
    """{path relative to the project: SHA-256} of the files; a missing file or a file outside the project is refused."""
    found = {}
    for file in files:
        path = Path(file)
        path = (path if path.is_absolute() else Path(root) / path).resolve()
        try:
            relative = path.relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            raise SystemExit(f"{file}: outside the project") from None
        if not path.is_file():
            raise SystemExit(f"{file}: no such file")
        found[relative] = digest(path.read_bytes())
    return found


def addendum(kind, key, task, reason, files=(), fields=None, manifest=nir4_protocol.MANIFEST, root=ROOT):
    """An addenda entry {kind, key, reason, **fields, files_sha256} of the manifest of semester 4; [] when the same
    entry is there already, SystemExit when an entry of that kind and key differs."""
    if kind not in KINDS:
        raise SystemExit(f"{kind}: not a kind of this plan ({', '.join(KINDS)}); code_revision — `revise`, documents — "
                         "`documents`, definitions — `definitions`")
    fields = dict(fields or {})
    clash = {"kind", "key", "reason", "files_sha256", "task", "recorded_at_utc"} & set(fields)
    if clash:
        raise SystemExit(f"--fields may not set {sorted(clash)}")
    entry = {"kind": kind, "key": key, "reason": f"{task_of(task)}: {reason}", **fields}
    if files:
        entry["files_sha256"] = files_sha256(files, root)
    return nir4_protocol.add_addenda([entry], task_of(task), manifest=manifest)


def last_entry(key, document=None, manifest=nir4_protocol.MANIFEST):
    """The last addenda entry whose key is `key` or `key`-N."""
    document = document or json.loads(Path(manifest).read_text(encoding="utf8"))
    found = [e for e in document["addenda"] if e.get("key") == key or str(e.get("key", "")).startswith(f"{key}-")]
    return found[-1] if found else None


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest="command", required=True)
    command = commands.add_parser("revise", help="записать ревизию кода во все манифесты, которые его замораживают")
    command.add_argument("--path", required=True, help="изменённый или новый файл кода относительно проекта")
    command.add_argument("--task", required=True, help="задача плана второго ревью, например «Задача 1»")
    command.add_argument("--reason", required=True, help="почему изменён код")
    command = commands.add_parser("reference", help="переснять эталон демонстрации после правки кода этапов: выходы "
                                                    "должны совпасть с прежними байт в байт")
    command.add_argument("--task", required=True, help="задача плана второго ревью, например «Задача 10»")
    command = commands.add_parser("documents", help="запись addenda с документами и тестами, изменёнными после снимка")
    command.add_argument("--task", required=True, help="задача плана второго ревью, например «Задача 1»")
    command.add_argument("--reason", required=True, help="что изменено в документах и тестах")
    command = commands.add_parser("definitions", help="записать хеши определений (research/method.md, NIR2.md)")
    command.add_argument("--task", required=True, help="задача плана второго ревью, например «Задача 9»")
    command.add_argument("--reason", required=True, help="почему записываются (или изменены) определения")
    command = commands.add_parser("addendum", help="запись addenda манифеста семестра 4 с files_sha256")
    command.add_argument("--kind", required=True, choices=KINDS, help="вид записи")
    command.add_argument("--key", required=True, help="ключ записи, например second_review_definitions")
    command.add_argument("--task", required=True, help="задача плана второго ревью, например «Задача 1»")
    command.add_argument("--reason", required=True, help="что записывается и почему")
    command.add_argument("--file", action="append", default=[], help="файл, чей SHA-256 входит в запись (несколько)")
    command.add_argument("--fields", default=None, help="дополнительные поля записи — объект JSON")
    args = cli.parse_args(argv)
    if args.command == "revise":
        result = review_fixes.revise(args.path, task_of(args.task), args.reason)
    elif args.command == "reference":
        result = review_fixes.reference(task_of(args.task))
    elif args.command == "documents":
        result = review_fixes.register_documents(task_of(args.task), args.reason)
    elif args.command == "definitions":
        added = nir4_protocol.record_definitions(f"{args.task}: {args.reason}", task_of(args.task))
        result = [{k: e[k] for k in ("key", "definitions_sha256")} for e in added]
    else:
        fields = json.loads(args.fields) if args.fields else None
        if fields is not None and not isinstance(fields, dict):
            raise SystemExit("--fields: an object JSON")
        added = addendum(args.kind, args.key, args.task, args.reason, args.file, fields)
        result = [{k: e.get(k) for k in ("kind", "key", "files_sha256")} for e in added] or "the same entry is there"
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
