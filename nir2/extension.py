"""Extension of NIR-2: the free part of SberQuAD train and the data of the control model (PLAN_NIR2.md, block 6,
Задача 20; research/nir2_extension_protocol.md).

- Corpus E: contexts of SberQuAD train at ranks 2001+ of the NIR-1 project order that are not validation
  contexts and share no context with ranks 1–2000, the NIR-1 data files or XQuAD ru (exactly or after NFC and
  whitespace collapsing); all their train questions -> data/sberquad_train_free.jsonl, in the rank order.
- E_A / E_B: E split by a hash of the normalised context (seed SPLIT_SEED), about half each.
- Control model data: train questions whose contexts are at ranks 1–2000, in the dev part of validation or in E_B;
  contexts equal (exactly or normalised) to a context of sberquad_val_eval, E_A or XQuAD are removed; 5% of the
  contexts by hash (SANITY_SEED) -> data/ctrl_sanity.jsonl (quality check only), the rest -> data/ctrl_train.jsonl.
- mbert_tydiqa on E: contexts equal to a Russian TyDi QA GoldP passage, inside one or containing one are excluded.
Only counts are printed: the texts of E are not read before the review (Задача 23).
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from nir2 import data
from scripts import main_experiment as nir1
from scripts.audit_sberquad import canonical, digest, write_atomic

ROOT = nir1.ROOT
OUTPUT = ROOT / "outputs/nir2/extension"
DATA_MANIFEST = OUTPUT / "data_manifest.json"
SPLIT_SEED = "nir2-ext-split-2026-10-01"
SANITY_SEED = "nir2-ctrl-sanity-2026-10-01"
A_SHARE = 0.5
SANITY_SHARE = 0.05
FILES = {"E": "data/sberquad_train_free.jsonl", "ctrl_train": "data/ctrl_train.jsonl",
         "ctrl_sanity": "data/ctrl_sanity.jsonl"}
CORPUS = "sberquad_train_free"          # E
CORPUS_A = "sberquad_train_free_a"      # E_A, a subset of E by contexts
TRAIN_RANKS = data.TRAIN_RANKS

# Protocol settings of the extension (research/nir2_extension_protocol.md); frozen by scripts/nir2_protocol.py.
TRAINING = {
    "base_model": "microsoft/mdeberta-v3-base", "revision": "a0484667b22365f84929a935b5e50a51f71f159d",
    "weights_sha256": {"pytorch_model.bin": "6f89419baf0f1aaad5cab7d53901e36a8c1af8f6b4ab58b15db9af32df656ead",
                       "spm.model": "13c8d666d62a7bc4ac8f040aab68e942c861f93303156cc28f5c7e885d86d6e3"},
    "name": "mdeberta_ctrl", "pair": "mdeberta_squad2",
    "max_length": 384, "stride": 128, "labels": "start and end token of the first answer; a window without the "
                                                 "whole answer is labelled with the CLS position (index 0)",
    "learning_rate": 3e-5, "epochs": 2, "micro_batch": 8, "gradient_accumulation": 2, "effective_batch": 16,
    "optimizer": "AdamW", "weight_decay": 0.01, "schedule": "linear", "warmup_ratio": 0.1, "max_grad_norm": 1.0,
    "precision": "fp32", "gradient_checkpointing": True, "seed": 20261001, "shuffle": "every epoch, by the seed",
    "evaluation_during_training": None, "sanity_threshold_f1": 0.70,
    "sanity_metric": "mean F1 by norm §6.2 over ctrl_sanity questions, extraction settings of nir2/models.py, "
                     "no abstention",
    "answer_alignment": ["the answer at its offset", "the exact occurrence nearest to the offset",
                         "the case-insensitive occurrence nearest to the offset (labels on the context characters)",
                         "otherwise the question is left out of training"],
    "divergence": "NaN or infinite loss at any step, or the mean loss of the last 10% of steps not lower than the "
                  "mean loss of the first 10%",
    "fallback": {"base_model": "FacebookAI/xlm-roberta-base", "revision": "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
                 "name": "xlmr_base_ctrl", "pair": "xlmr_base_squad2", "pair_hf_id": "deepset/xlm-roberta-base-squad2",
                 "pair_revision": "a5fab9908c8d856e8c583fd41ba6d92444e46477"},
    "weights_dir": ".cache/qa_model/ctrl"}
SETTINGS = {
    "split": {"seed": SPLIT_SEED, "share_A": A_SHARE},
    "sanity": {"seed": SANITY_SEED, "share": SANITY_SHARE},
    "admission": {CORPUS: ["mbert_squad1", "xlmr_large_squad2", "mdeberta_squad2", "mbert_tydiqa"],
                  "not_on_E": ["xlmr_large_sberquad"],
                  "control": {"corpora": ["sberquad_val_eval", CORPUS_A, "xquad_ru"]}},
    "suites": {"configuration": "S2 only", "layers": ["ALLOW", "DEFER", "B"], "S3": None},
    "small_events": {"threshold": 5, "interval": "Wilson 95% for violations / tests with a correct source",
                     "applies_to": "differences of violation rates in the extension"},
    "review": {"cap_per_group": 100, "new_tests_limit_for_the_extension": 600},
    "gpu_budget_hours": 4, "training": TRAINING}


def fraction(seed, context):
    return int(digest(seed + "\n" + data.normalized(context))[:16], 16) / 2 ** 64


def part_of(context):
    """'A' or 'B' by the hash of the normalised context; near-duplicates stay in one part."""
    return "A" if fraction(SPLIT_SEED, context) < A_SHARE else "B"


def in_sanity(context):
    return fraction(SANITY_SEED, context) < SANITY_SHARE


def file_rows(path):
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf8").splitlines() if line.strip()]


def near(contexts):
    return {data.normalized(c) for c in contexts}


def overlap(contexts, reference):
    """Exact and normalised-only overlaps of a context set with a reference set."""
    exact = {c for c in contexts if c in reference}
    ref = near(reference)
    return {"exact": len(exact), "normalized_only": len({c for c in contexts - exact if data.normalized(c) in ref})}


def corpus_rows(tables):
    """Rows of E in the rank order and the accounting (counts only)."""
    groups, order = nir1.sberquad_order(tables["train"])
    references = {"validation": {r["context"] for r in tables["validation"]},
                  "sberquad_train_ranks_1_2000": set(order[:TRAIN_RANKS]),
                  "nir1_data_files": set().union(*(data.file_contexts(p) for p in data.NIR1_FILES)),
                  "xquad_ru": {r["context"] for r in tables["xquad"]}}
    rest = order[TRAIN_RANKS:]
    excluded, report = set(), {}
    for name, reference in references.items():
        reference_near = near(reference)
        hit = {c for c in rest if c in reference or data.normalized(c) in reference_near}
        report[name] = {"exact": sum(c in reference for c in hit), "normalized_only": sum(c not in reference for c in hit)}
        excluded |= hit
    contexts = [c for c in rest if c not in excluded]
    rows = [r for c in contexts for r in sorted(groups[c], key=lambda r: (int(r["id"]), canonical(r)))]
    accounting = {"train": {"questions": len(tables["train"]), "contexts": len(order)},
                  "ranks_2001_plus": len(rest), "excluded_by_reference": report, "excluded_contexts": len(excluded),
                  "contexts": len(contexts), "questions": len(rows),
                  "overlap_with_sberquad_test": overlap(set(contexts), {r["context"] for r in tables["test"]}),
                  "normalized_duplicates_inside": len(contexts) - len(near(contexts)),
                  "validation_contexts_not_in_validation_files": len(
                      references["validation"] - data.file_contexts(data.FILES["all"]))}
    return rows, groups, order, accounting


def ctrl_rows(groups, order, e_rows):
    """Training and sanity rows of the control model and the accounting."""
    e_b = {r["context"] for r in e_rows if part_of(r["context"]) == "B"}
    e_a = {r["context"] for r in e_rows if part_of(r["context"]) == "A"}
    dev = data.file_contexts(data.FILES["dev"])
    sources = {"ranks_1_2000": set(order[:TRAIN_RANKS]), "validation_dev": dev, "E_B": e_b}
    chosen = set().union(*sources.values())
    banned = data.file_contexts(data.FILES["eval"]) | e_a | data.file_contexts("data/xquad_ru.jsonl")
    banned_near = near(banned)
    removed = {c for c in chosen if c in banned or data.normalized(c) in banned_near}
    rank = {c: i for i, c in enumerate(order)}
    kept = sorted((c for c in chosen - removed if c in groups), key=lambda c: rank[c])
    rows = {"ctrl_train": [], "ctrl_sanity": []}
    for context in kept:
        name = "ctrl_sanity" if in_sanity(context) else "ctrl_train"
        rows[name].extend(sorted(groups[context], key=lambda r: (int(r["id"]), canonical(r))))
    accounting = {"contexts_by_source": {k: len(v) for k, v in sources.items()},
                  "contexts_without_train_questions": len(chosen - removed) - len(kept),
                  "removed_close_to_evaluation": len(removed), "contexts": len(kept),
                  "train": {"contexts": len({r["context"] for r in rows["ctrl_train"]}), "questions": len(rows["ctrl_train"])},
                  "sanity": {"contexts": len({r["context"] for r in rows["ctrl_sanity"]}),
                             "questions": len(rows["ctrl_sanity"])}}
    return rows, accounting


def tydiqa_matches(contexts):
    """{context sha256} of E contexts equal to a Russian TyDi QA GoldP passage, inside one or containing one."""
    from scripts.nir2_models import TYDIQA
    passages = set()
    for split, (file, sha256) in TYDIQA["files"].items():
        path = nir1.fetch(TYDIQA["dataset"], TYDIQA["revision"], file, sha256,
                          ROOT / ".cache/tydiqa" / f"secondary_task-{split}-{TYDIQA['revision'][:12]}.parquet")
        passages |= {data.normalized(r["context"]) for r in nir1.read_parquet(path) if str(r["id"]).startswith("russian")}
    joined = "\n".join(passages)
    long = [p for p in passages if len(p) >= 100]
    counts, matched = Counter(), set()
    for context in contexts:
        key = data.normalized(context)
        kind = "exact" if key in passages else "context_inside_passage" if key in joined else \
            "passage_inside_context" if any(p in key for p in long) else None
        if kind:
            counts[kind] += 1
            matched.add(digest(context))
    return {"source": TYDIQA, "russian_passages": len(passages), "matches": dict(counts),
            "excluded_contexts_sha256": sorted(matched)}


def build():
    """Write E and the control model data once; later calls only verify them."""
    if DATA_MANIFEST.exists():
        raise SystemExit("the extension data exist; use verify")
    specs = data.sources()
    tables = data.load(specs)
    e_rows, groups, order, corpus = corpus_rows(tables)
    parts = Counter(part_of(r["context"]) for r in {r["context"]: r for r in e_rows}.values())
    ctrl, training = ctrl_rows(groups, order, e_rows)
    files = {}
    for name, rows in (("E", e_rows), ("ctrl_train", ctrl["ctrl_train"]), ("ctrl_sanity", ctrl["ctrl_sanity"])):
        path = ROOT / FILES[name]
        write_atomic(path, data.jsonl(rows))
        files[name] = {"path": FILES[name], "sha256": digest(path.read_bytes()), "checks": data.row_checks(rows)}
    e_a = {r["context"] for r in e_rows if part_of(r["context"]) == "A"}
    document = {
        "schema": "nir2_extension_data", "task": "Задача 20",
        "sources": {n: {k: v for k, v in s.items() if k != "path"} for n, s in specs.items()},
        "corpus_E": {**corpus, "rule": "train contexts at ranks 2001+ of the NIR-1 order, not equal (exactly or after "
                                       "NFC and whitespace collapsing) to a validation context, a context of ranks "
                                       "1–2000, of the NIR-1 data files or of XQuAD ru; all their train questions"},
        "split": {**SETTINGS["split"], "contexts": {"A": parts["A"], "B": parts["B"]},
                  "questions": {k: sum(1 for r in e_rows if part_of(r["context"]) == k) for k in ("A", "B")},
                  "rule": "A if int(SHA-256(seed + '\\n' + normalised context)[:16], 16) / 2^64 < share_A"},
        "control_data": {**training, "sanity": {**training["sanity"], **SETTINGS["sanity"]},
                         "rule": "train questions of contexts at ranks 1–2000, in the dev part of validation or in "
                                 "E_B, without contexts equal (exactly or normalised) to sberquad_val_eval, E_A or "
                                 "XQuAD contexts; sanity if the hash fraction < share"},
        "tydiqa_on_E": tydiqa_matches({r["context"] for r in e_rows}),
        "checks": checks(e_rows, ctrl["ctrl_train"], ctrl["ctrl_sanity"], e_a),
        "files": files, "code_sha256": digest(Path(__file__).read_bytes())}
    write_atomic(DATA_MANIFEST, json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return document


def checks(e_rows, train_rows, sanity_rows, e_a):
    """Overlaps that must be 0 (counts only)."""
    e = {r["context"] for r in e_rows}
    train, sanity = {r["context"] for r in train_rows}, {r["context"] for r in sanity_rows}
    references = {"sberquad_val": data.file_contexts(data.FILES["all"]), "xquad_ru": data.file_contexts("data/xquad_ru.jsonl"),
                  "nir1_data_files": set().union(*(data.file_contexts(p) for p in data.NIR1_FILES))}
    evaluation = {"sberquad_val_eval": data.file_contexts(data.FILES["eval"]), "E_A": e_a,
                  "xquad_ru": references["xquad_ru"]}
    return {"E": {name: overlap(e, ref) for name, ref in references.items()},
            "ctrl_train": {name: overlap(train, ref) for name, ref in evaluation.items()},
            "ctrl_sanity": {name: overlap(sanity, ref) for name, ref in evaluation.items()},
            "ctrl_train_vs_sanity": overlap(train, sanity)}


def verify():
    """Problems of the written data: hashes, the split rule and the zero overlaps (no source download)."""
    document = json.loads(DATA_MANIFEST.read_text(encoding="utf8"))
    problems = []
    for name, entry in document["files"].items():
        if digest((ROOT / entry["path"]).read_bytes()) != entry["sha256"]:
            problems.append(f"data changed: {entry['path']}")
    e_rows = file_rows(FILES["E"])
    e_a = {r["context"] for r in e_rows if part_of(r["context"]) == "A"}
    result = checks(e_rows, file_rows(FILES["ctrl_train"]), file_rows(FILES["ctrl_sanity"]), e_a)
    if result != document["checks"]:
        problems.append("overlap checks differ from the manifest")
    flat = [v for group in result.values() for v in (group.values() if "exact" not in group else [group])]
    if any(v["exact"] or v["normalized_only"] for v in flat):
        problems.append("a non-zero overlap")
    return problems
