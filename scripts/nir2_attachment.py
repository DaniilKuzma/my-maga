"""Attachment guards: development evaluation (PLAN_NIR2.md, Задача 8; research/method.md §15).

labelled — every guard (the eight of mode `tree` and the two evaluated but not included) on the ALLOW tests of
           NIR-1 method M2 that have a rubric review (main experiment, both corpora; locality check): how many
           unsuitable (REJECT) the guard removes and how many suitable (PLAUSIBLE) it loses, with contexts
           -> outputs/nir2/attachment/development.json. These data were used to design the guards: the counts
           are in-sample, not an estimate of the effect.
dev      — the dev part of SberQuAD validation (data/sberquad_val_dev.jsonl): the generator in the NIR-2
           configuration (S2, scripts/generate_qa.py) and with --attachment-guards tree (S3,
           scripts/generate_ext.py); checks that S3 equals the guards applied to the stored S2 run; counts the
           removed ALLOW by guard, family and position -> outputs/nir2/attachment/dev.json. Runs are written
           under outputs/nir2/attachment/dev/ (run.jsonl files are not in git).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir1.ext import attachment
from scripts import locality_experiment as loc
from scripts import review_selection as selection
from scripts.audit_sberquad import canonical, digest, write_atomic

OUTPUT = ROOT / "outputs/nir2/attachment"
LABELLED_RUNS = {"sberquad": "outputs/main_experiment/sberquad/M2/run.jsonl",
                 "xquad": "outputs/main_experiment/xquad/M2/run.jsonl",
                 "locality_fresh": "outputs/locality/fresh/M2/run.jsonl"}
FIVE = "time_group_move,argument_group_move,source_group_move,place_group_move,adverbial_clause_swap"
S2 = ["--candidates", "all", "--positions", "clause", "--families", FIVE, "--parse-cache", ".cache/parses"]
DEV_INPUT = "data/sberquad_val_dev.jsonl"
# Development view of every ALLOW removed on the dev part (assistant, independent: false; not a measurement).
# Key: input_index and the first 12 hex digits of the transformed context hash.
DEV_VIEW = {
    "29:593e5ba5d7c0": ("suitable", "«Диаметр блюда-копии составлял с 1949 по 2006 год 8 дюймов, с 2007 года — 14 "
                                    "дюймов»: смысл и ответ сохранены; «блюда-копии» — не определение группы"),
    "403:f4019f19e598": ("defect", "группа вставлена внутрь «то есть»: «(то доход есть имеют ниже …)»"),
    "442:2da6d54105f3": ("suitable", "«Крестьянскую Россию Герцен противопоставлял буржуазной Западной Европе»: "
                                     "«буржуазной» — дательный падеж, разобран как родительный"),
    "542:a336b22571e5": ("source_defect", "эталон называет датой основания союза дату матча (5 апреля 1908 года); "
                                          "перестановка сама смысл не портит"),
    "542:b35efe527478": ("source_defect", "тот же исходник, что предыдущий"),
    "580:d5397b173c64": ("defect", "«Такое решение но вызывает …»: подлежащее вынесено перед союзом"),
}


def labels():
    """{test key: review} for the rubric reviews of NIR-1 (main experiment, locality check)."""
    result = {}
    for corpus in ("sberquad", "xquad"):
        chosen = json.loads((ROOT / f"outputs/main_experiment/{corpus}/selection.json").read_text(encoding="utf8"))
        reviews = json.loads((ROOT / f"outputs/main_experiment/{corpus}/reviews.json").read_text(encoding="utf8"))
        for item in chosen["items"]:
            review = reviews["reviews"][item["item"]]
            result[item["key"]] = {"from": f"{corpus}#{item['item']}", "overall": review["overall_status"],
                                   "errors": review["error_types"]}
    items, _, document = loc.fresh_reviews()
    for item in items:
        result[item["key"]] = {"from": f"locality_fresh#{item['item']}", "overall": item["overall"],
                               "errors": item["errors"]}
    return result


def labelled():
    reviewed = labels()
    parse = loc.parser().parse
    rows = []
    for corpus, path in LABELLED_RUNS.items():
        for record in loc.read_jsonl(path):
            allowed = [c for c in record.get("candidates") or [] if c["decision"]["status"] == "ALLOW"
                       and selection.test_key(record, c) in reviewed]
            if not allowed:
                continue
            parsed = parse(record["source"]["context"])
            for candidate in allowed:
                check = attachment.candidate_attachment(parsed, record["input_check"]["sentence_index"], candidate,
                                                        tuple(attachment.ALL_GUARDS))
                review = reviewed[selection.test_key(record, candidate)]
                rows.append({"from": review["from"], "overall": review["overall"],
                             "attachment_error": "attachment" in review["errors"],
                             "context": digest(record["source"]["context"]), "family": candidate["family"],
                             "position": candidate["position"], "codes": check["hard_reasons"] if check else []})
    rows.sort(key=lambda r: r["from"])

    def tally(members):
        return {"tests": len(members), "by_overall": dict(sorted(Counter(r["overall"] for r in members).items())),
                "reject_contexts": len({r["context"] for r in members if r["overall"] == "REJECT"}),
                "plausible_contexts": len({r["context"] for r in members if r["overall"] == "PLAUSIBLE"}),
                "with_attachment_error": sum(r["attachment_error"] for r in members)}

    included = [r for r in rows if set(r["codes"]) & set(attachment.GUARDS)]
    document = {
        "schema": "nir2_attachment_development", "note": "in-sample: these reviews were used to design the guards",
        "rule": "a guard enters mode `tree` if on these data it removes more REJECT than PLAUSIBLE tests",
        "reviewed_allow": tally(rows),
        "guards": {code: {"included": code in attachment.GUARDS, **tally([r for r in rows if code in r["codes"]])}
                   for code in attachment.ALL_GUARDS},
        "mode_tree_removes": tally(included),
        "mode_tree_keeps": tally([r for r in rows if not set(r["codes"]) & set(attachment.GUARDS)]),
        "code_sha256": digest((ROOT / "nir1/ext/attachment.py").read_bytes()),
        "tests": rows}
    write_atomic(OUTPUT / "development.json", json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return document


def run_generator(script, output, extra):
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(ROOT / script), str(ROOT / DEV_INPUT), "--output", str(output), *S2, *extra]
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    if done.returncode:
        raise SystemExit(done.stderr[-3000:])


def candidate_key(record, candidate):
    return f"{record['input_index']}:{candidate['family']}:{candidate['position']}:{candidate['context_sha256']}"


def dev():
    base, guarded = OUTPUT / "dev/S2/run.jsonl", OUTPUT / "dev/S3/run.jsonl"
    if not base.exists():
        run_generator("scripts/generate_qa.py", base, [])
    if not guarded.exists():
        run_generator("scripts/generate_ext.py", guarded, ["--attachment-guards", "tree"])
    parse = loc.parser().parse
    applied, stored = {}, {}
    for record in loc.read_jsonl(base.relative_to(ROOT)):
        if record.get("candidates"):
            attachment.apply_attachment(record, parse(record["source"]["context"]))
        for candidate in record.get("candidates") or []:
            applied[candidate_key(record, candidate)] = (candidate, record)
    for record in loc.read_jsonl(guarded.relative_to(ROOT)):
        for candidate in record.get("candidates") or []:
            stored[candidate_key(record, candidate)] = candidate
    equal = set(applied) == set(stored) and all(
        canonical(applied[k][0]["decision"]) == canonical(stored[k]["decision"]) for k in applied)
    removed = [(c, r) for c, r in applied.values()
               if c["pre_attachment_decision"]["status"] == "ALLOW" and c["decision"]["status"] != "ALLOW"]
    allow_before = [c for c, _ in applied.values() if c["pre_attachment_decision"]["status"] == "ALLOW"]
    fired = Counter(code for c, _ in applied.values() for code in c["attachment_check"]["hard_reasons"])
    by = defaultdict(Counter)
    for c, _ in removed:
        by["family"][c["family"]] += 1
        by["position"][c["position"]] += 1
        for code in c["attachment_check"]["hard_reasons"]:
            by["guard"][code] += 1
    manifests = {name: json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf8"))
                 for name, path in (("S2", base), ("S3", guarded))}
    document = {
        "schema": "nir2_attachment_dev", "input": DEV_INPUT, "input_sha256": digest((ROOT / DEV_INPUT).read_bytes()),
        "s3_equals_guards_applied_to_s2": equal,
        "manifest_keys": {k: {"attachment_guards": m.get("attachment_guards"), "candidates": m["candidates"],
                              "positions": m["positions"]} for k, m in manifests.items()},
        "candidates": len(applied), "allow_S2": len(allow_before), "allow_S3": len(allow_before) - len(removed),
        "removed_allow": len(removed),
        "contexts_with_allow": {"S2": len({r["source"]["context"] for c, r in applied.values()
                                           if c["pre_attachment_decision"]["status"] == "ALLOW"}),
                                "S3": len({r["source"]["context"] for c, r in applied.values()
                                           if c["decision"]["status"] == "ALLOW"})},
        "guards_fired_on_all_candidates": dict(sorted(fired.items())),
        "removed_by": {k: dict(sorted(v.items())) for k, v in sorted(by.items())},
        "removed_tests": sorted(({"input_index": r["input_index"], "family": c["family"], "position": c["position"],
                                  "group": c["group"]["text"], "codes": c["attachment_check"]["hard_reasons"],
                                  "context_sha256": c["context_sha256"]} for c, r in removed),
                                key=lambda x: (x["input_index"], x["context_sha256"])),
        "code_sha256": digest((ROOT / "nir1/ext/attachment.py").read_bytes())}
    view = []
    for test in document["removed_tests"]:
        verdict, note = DEV_VIEW.get(f"{test['input_index']}:{test['context_sha256'][:12]}", (None, None))
        view.append({"input_index": test["input_index"], "context_sha256": test["context_sha256"], "verdict": verdict,
                     "note": note, "independent": False})
    document["development_view"] = {"reviewer": "assistant", "independent": False, "items": view,
                                    "verdicts": dict(sorted(Counter(v["verdict"] for v in view).items()))}
    write_atomic(OUTPUT / "dev.json", json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return document


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["labelled", "dev"])
    document = {"labelled": labelled, "dev": dev}[cli.parse_args().command]()
    print(json.dumps({k: v for k, v in document.items() if k not in ("tests", "removed_tests")}, ensure_ascii=False,
                     indent=1)[:4000])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
