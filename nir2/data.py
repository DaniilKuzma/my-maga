"""NIR-2 data (PLAN_NIR2.md, Задача 2): SberQuAD validation, its dev/eval split and overlap exclusions.

Sources are the Parquet files of the same SberQuAD revision as NIR-1, pinned by SHA-256 in the frozen
main-experiment manifest (`sberquad_other_splits`), and the pinned XQuAD ru file. Only counts are printed:
texts of the eval part are not to be read by hand before Задача 15.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import unicodedata

from scripts.audit_sberquad import canonical, digest, write_atomic
from scripts import main_experiment as nir1

ROOT = nir1.ROOT
CACHE = ROOT / ".cache/sberquad-audit"
OUTPUT = ROOT / "outputs/nir2/data"
MANIFEST = OUTPUT / "manifest.json"
ORDER_SEED = "nir2-val-order-2026-09-27"
SPLIT_SEED = "nir2-val-split-2026-09-27"
DEV_SHARE = 0.2
FILES = {"all": "data/sberquad_val.jsonl", "dev": "data/sberquad_val_dev.jsonl", "eval": "data/sberquad_val_eval.jsonl"}
# SberQuAD data files of NIR-1 (train ranks 1-2000 of the project order) and the XQuAD input of the main experiment.
NIR1_FILES = ["data/sberquad_pilot.jsonl", "data/sberquad_validation.jsonl", "data/sberquad_holdout.jsonl",
              "data/sberquad_main.jsonl", "data/sberquad_locality.jsonl", "data/xquad_ru.jsonl"]
TRAIN_RANKS = 2000


def normalized(text):
    """NFC and collapsed whitespace — the same near-duplicate rule as the NIR-1 overlap check."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def part_of(context):
    """'dev' or 'eval' by the hash of the normalised context; near-duplicates stay in one part."""
    value = int(digest(SPLIT_SEED + "\n" + normalized(context))[:16], 16) / 2 ** 64
    return "dev" if value < DEV_SHARE else "eval"


def sources():
    """{name: {url, sha256, path}} of the pinned source files."""
    s, other, x = nir1.DATA["sberquad"], nir1.DATA["sberquad_other_splits"], nir1.DATA["xquad"]
    result = {"train": (s["file"], s["sha256"]), "validation": ("sberquad/validation-00000-of-00001.parquet",
                                                                other["validation_sha256"]),
              "test": ("sberquad/test-00000-of-00001.parquet", other["test_sha256"])}
    specs = {name: {"dataset": s["dataset"], "revision": s["revision"], "file": file, "sha256": sha256,
                    "path": CACHE / f"{name}-{s['revision']}.parquet"} for name, (file, sha256) in result.items()}
    specs["xquad"] = {"dataset": x["dataset"], "revision": x["revision"], "file": x["file"], "sha256": x["sha256"],
                      "path": nir1.XQUAD_CACHE / f"xquad.ru-validation-{x['revision']}.parquet"}
    for spec in specs.values():
        spec["url"] = f"https://huggingface.co/datasets/{spec['dataset']}/resolve/{spec['revision']}/{spec['file']}"
    return specs


def load(specs):
    """Rows of every source; each file is downloaded once and must match its pinned SHA-256."""
    return {name: nir1.read_parquet(nir1.fetch(spec["dataset"], spec["revision"], spec["file"], spec["sha256"],
                                               spec["path"]))
            for name, spec in specs.items()}


def file_contexts(path):
    contexts = set()
    for line in (ROOT / path).read_text(encoding="utf8").splitlines():
        if line.strip():
            record = json.loads(line)
            contexts.add(record.get("source", record)["context"])
    return contexts


def has_answer(row):
    return any(text.strip() for text in row["answers"]["text"])


def row_checks(rows):
    """Automatic counts only; no text is shown."""
    answers = Counter(len(r["answers"]["text"]) for r in rows)
    exact = sum(1 for r in rows if all(s >= 0 and r["context"][s:s + len(t)] == t
                                       for t, s in zip(r["answers"]["text"], r["answers"]["answer_start"])))
    return {"questions": len(rows), "contexts": len({r["context"] for r in rows}),
            "unique_ids": len({str(r["id"]) for r in rows}), "questions_with_answer": sum(map(has_answer, rows)),
            "answers_per_question": {str(k): v for k, v in sorted(answers.items())},
            "questions_with_all_answers_exact": exact}


def references(tables):
    """Named context sets that validation contexts must not share (exactly or after normalisation).

    The whole SberQuAD train is not among them: the dataset is split by question, and every validation context
    also occurs in train (Задача 2 finding). It is reported separately, and (context, question) pairs of train
    are excluded instead (pair_overlap)."""
    _, order = nir1.sberquad_order(tables["train"])
    return {"sberquad_train_ranks_1_2000": set(order[:TRAIN_RANKS]),
            "nir1_data_files": set().union(*(file_contexts(p) for p in NIR1_FILES)),
            "xquad_ru": {r["context"] for r in tables["xquad"]}}


def pair_key(row, normalise=False):
    step = normalized if normalise else (lambda text: text)
    return step(row["context"]), step(row["question"])


def pair_overlap(rows, train):
    """Validation questions whose (context, question) pair occurs in train, exactly or after normalisation."""
    exact = {pair_key(r) for r in train}
    near = {pair_key(r, True) for r in train}
    same = {str(r["id"]) for r in rows if pair_key(r) in exact}
    similar = {str(r["id"]) for r in rows if str(r["id"]) not in same and pair_key(r, True) in near}
    return {"questions_exact": len(same), "questions_normalized_only": len(similar)}, same | similar


def overlaps(contexts, refs):
    """{reference: {exact, normalized_only}} and the set of contexts to exclude (any overlap)."""
    report, excluded = {}, set()
    for name, ref in refs.items():
        near = {normalized(c) for c in ref}
        exact = {c for c in contexts if c in ref}
        similar = {c for c in contexts if c not in exact and normalized(c) in near}
        report[name] = {"contexts_exact": len(exact), "contexts_normalized_only": len(similar)}
        excluded |= exact | similar
    return report, excluded


def build_rows(tables):
    """Kept validation rows in the NIR-2 order, the split, and the accounting (no texts)."""
    validation = tables["validation"]
    contexts = {r["context"] for r in validation}
    refs = references(tables)
    report, excluded = overlaps(contexts, refs)
    train_contexts, _ = overlaps(contexts, {"sberquad_train_all": {r["context"] for r in tables["train"]}})
    pairs, seen_pairs = pair_overlap(validation, tables["train"])
    groups = {}
    for row in validation:
        if row["context"] not in excluded and str(row["id"]) not in seen_pairs:
            groups.setdefault(row["context"], []).append(row)
    order = sorted(groups, key=lambda c: (digest(ORDER_SEED + "\n" + c), c))
    rows = [r for c in order for r in sorted(groups[c], key=lambda r: (int(r["id"]), canonical(r)))]
    parts = {"all": rows, "dev": [r for r in rows if part_of(r["context"]) == "dev"],
             "eval": [r for r in rows if part_of(r["context"]) == "eval"]}
    test_contexts = {r["context"] for r in tables["test"]}
    accounting = {
        "validation_source": row_checks(validation),
        "test_source": row_checks(tables["test"]),
        "test_has_answers": any(map(has_answer, tables["test"])),
        "overlap": report,
        "excluded": {"contexts": len(excluded),
                     "questions": sum(1 for r in validation if r["context"] in excluded),
                     "questions_of_train_pairs_in_other_contexts": sum(1 for r in validation if r["context"] not in excluded
                                                                       and str(r["id"]) in seen_pairs),
                     "contexts_left_without_questions": len({r["context"] for r in validation}) - len(excluded)
                                                        - len(groups)},
        "not_excluded_overlap_with_whole_train": {**train_contexts["sberquad_train_all"], "pairs": pairs},
        "validation_contexts_also_in_test": len(contexts & test_contexts),
        "normalized_collisions_within_kept": len(order) - len({normalized(c) for c in order}),
    }
    return parts, accounting


def jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def code_sha256():
    return digest(Path(__file__).read_bytes())


def build():
    """Write the data files once; later calls only verify them."""
    if MANIFEST.exists():
        raise SystemExit("NIR-2 data exist; use verify")
    specs = sources()
    parts, accounting = build_rows(load(specs))
    files = {}
    for name, rows in parts.items():
        path = ROOT / FILES[name]
        write_atomic(path, jsonl(rows))
        files[name] = {"path": FILES[name], "sha256": digest(path.read_bytes()), "checks": row_checks(rows)}
    document = {
        "schema": "nir2_data", "task": "Задача 2",
        "sources": {n: {k: v for k, v in s.items() if k != "path"} for n, s in specs.items()},
        "order": {"seed": ORDER_SEED, "rule": "contexts by SHA-256(seed + '\\n' + context), then context; "
                                              "questions by int(id)"},
        "split": {"seed": SPLIT_SEED, "dev_share": DEV_SHARE,
                  "rule": "dev if int(SHA-256(seed + '\\n' + NFC-and-collapsed-whitespace context)[:16], 16) / 2^64 "
                          "< dev_share, else eval"},
        "exclusion": "validation contexts equal to a reference context exactly or after NFC and whitespace "
                     "collapsing (references: " + ", ".join(references_names()) + "); validation questions whose "
                     "(context, question) pair occurs in SberQuAD train, exactly or after the same normalisation. "
                     "Contexts shared with the rest of train are kept and counted: SberQuAD is split by question",
        "nir1_files": {p: digest((ROOT / p).read_bytes()) for p in NIR1_FILES},
        "accounting": accounting, "files": files, "code_sha256": code_sha256(),
    }
    write_atomic(MANIFEST, json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return summary(document)


def references_names():
    return ["sberquad_train_ranks_1_2000", "nir1_data_files", "xquad_ru"]


def verify():
    """Problems (empty list = intact): file hashes, and a rebuild from the pinned sources when they are cached."""
    document = json.loads(MANIFEST.read_text(encoding="utf8"))
    problems = [f"{f['path']}: changed" for f in document["files"].values()
                if digest((ROOT / f["path"]).read_bytes()) != f["sha256"]]
    problems += [f"{p}: NIR-1 file changed" for p, h in document["nir1_files"].items()
                 if digest((ROOT / p).read_bytes()) != h]
    specs = sources()
    if all(s["path"].exists() for s in specs.values()):
        parts, accounting = build_rows(load(specs))
        if accounting != document["accounting"]:
            problems.append("accounting differs on rebuild")
        for name, rows in parts.items():
            if digest(jsonl(rows)) != document["files"][name]["sha256"]:
                problems.append(f"{FILES[name]}: differs on rebuild")
    return problems


def summary(document):
    a = document["accounting"]
    return {"validation": a["validation_source"]["questions"], "test_has_answers": a["test_has_answers"],
            "excluded": a["excluded"], "overlap": a["overlap"],
            "whole_train": a["not_excluded_overlap_with_whole_train"],
            "files": {n: {k: f["checks"][k] for k in ("questions", "contexts")} for n, f in document["files"].items()}}
