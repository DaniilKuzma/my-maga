"""NER — the second task (PLAN_NER.md; definitions, course and results research/NER.md).

Subcommands by the tasks of the plan; a subcommand not done yet stops with the task that brings it.
data        — Задача 2: windows of up to 4 sentences of FactRuEval-2016 (.cache/ner/factRuEval-2016 at the commit of the
              pilot): dev (devset), eval (testset without the 300 sentences of the pilot) -> outputs/ner/data/.
models      — Задача 3: candidates by the rule of research/NER.md §3, the chosen models with pinned versions and SHA-256
              of their files in .cache/ner_models/, their records -> outputs/ner/models/; the check on dev.
suites      — задачи 4 и 6: single-step tests of a window (moves of nir3/moves.py, the configuration S2), both checkers,
              the layers ALLOW, DEFER, B.
runs        — задачи 4 и 6: the models on the sources and the tests, the prediction cache outputs/ner/cache/.
analysis    — Задача 7: Н1 and Н3 by research/ner_protocol.md.
packet      — Задача 8: the review packet with hidden fields.
review      — Задача 8: the labels of the assistant (independent: false) -> Н2.
chains      — задачи 9 и 11: R1, profile P-base, strategies S0–S2 through the search of NIR-3.
minimize    — задачи 9 и 11: minimization of the violating chains (nir3/minimize.py).
conclusions — Задача 12: the verdicts of research/ner_protocol.md -> research/NER.md §12.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.audit_sberquad import digest, write_atomic

OUTPUT = ROOT / "outputs/ner"
DATA = OUTPUT / "data"
PILOT_INPUT = ROOT / "outputs/nir2/ner/input.jsonl"

# subcommand -> (the task of PLAN_NER.md that brings it, its help)
COMMANDS = {
    "data": ("Задача 2", "windows dev and eval of FactRuEval-2016 -> outputs/ner/data/"),
    "models": ("Задача 3", "candidates, chosen models, their records and the check on dev -> outputs/ner/models/"),
    "suites": ("задачи 4 и 6", "single-step tests of the windows, both checkers, layers ALLOW / DEFER / B"),
    "runs": ("задачи 4 и 6", "the models on the sources and the tests (prediction cache outputs/ner/cache/)"),
    "analysis": ("Задача 7", "Н1 and Н3 by the protocol research/ner_protocol.md"),
    "packet": ("Задача 8", "the review packet with hidden fields"),
    "review": ("Задача 8", "the labels of the assistant -> Н2"),
    "chains": ("задачи 9 и 11", "chains: R1, P-base, strategies S0–S2"),
    "minimize": ("задачи 9 и 11", "minimization of the violating chains"),
    "conclusions": ("Задача 12", "the verdicts of the protocol"),
}


def build_data(parse=None):
    """Задача 2: windows dev and eval -> outputs/ner/data/ (dev.jsonl, eval.jsonl, manifest.json). `parse` — the
    parser of the generator (nir3/moves.py::parser) for the comparison of the sentence splits."""
    from nir_ner import data
    from scripts import nir2_ner
    commit = nir2_ner.corpus_commit()
    pilot = data.pilot_ids(PILOT_INPUT)
    if parse is None:
        from nir3 import moves
        parse = moves.parser()
    parts, counts, docs_of = {}, {}, {}
    for name, folder in data.PARTS.items():
        docs, incomplete = data.documents(nir2_ner.CORPUS, folder)
        base = frozenset(pilot) if name == "eval" else frozenset()
        first, raw = data.windows(docs, base)
        if raw["mentions_across_sentences"] or any(d["token_mismatches"] for d in docs):
            raise SystemExit(f"{name}: tokens or mentions disagree with the text")
        differ = [r["id"] for r in first if data.disagreeing(r, parse.parse(r["context"]))]
        rows, raw, split, history = data.agreeing_windows(docs, base, parse)
        parts[name], docs_of[name] = rows, docs
        counts[name] = data.counts_of(rows, docs, incomplete, raw)
        counts[name]["sentences_excluded_pilot"] = sum(data.sentence_id(d["name"], i) in base
                                                       for d in docs for i in range(len(d["sentences"])))
        counts[name]["sentences_excluded_split"] = len(split)
        variants = {"none": data.counts_of(first, docs, [], raw),
                    "exclude_windows": data.counts_of(data.without(first, differ), docs, [], raw),
                    "exclude_sentences": counts[name]}
        counts[name]["parser_split"] = {
            "rule": "a sentence of FactRuEval that is not a sentence of the parse of its window is excluded and ends "
                    "the window; the windows are cut and checked again until none disagrees (decision 15.10.2026)",
            "windows_differ_before": len(differ), "share_before": round(len(differ) / len(first), 4),
            "window_ids_before": differ, "passes": history, "sentences_excluded": split,
            "variants": {v: {k: c[k] for k in data.EXCLUSION_FIELDS} for v, c in variants.items()}}
    pilot_documents = {i.split("#")[0] for i in pilot}
    counts["eval"]["windows_from_pilot_documents"] = sum(r["document"] in pilot_documents for r in parts["eval"])
    counts["eval"]["documents_with_pilot_sentences"] = len(pilot_documents & {d["name"] for d in docs_of["eval"]})
    DATA.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in parts.items():
        path = DATA / f"{name}.jsonl"
        write_atomic(path, data.jsonl(rows))
        files[name] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path.read_bytes()), "rows": len(rows)}
    manifest = {
        "schema": "ner_data", "corpus": "FactRuEval-2016", "repository": nir2_ner.REPOSITORY, "commit": commit,
        "license": nir2_ner.LICENSE, "definitions": "research/NER.md §2, §4", "code_sha256": {
            p: digest((ROOT / p).read_bytes()) for p in ("nir_ner/data.py", "nir_ner/definitions.py", "nir2/ner.py")},
        "rule": {"window": "up to 4 consecutive sentences of one paragraph of one document; no overlap; cut in the "
                           "order of the sentences; a paragraph break and an excluded sentence end a window; kept with "
                           "at least one gold mention PER / ORG / LOC; a sentence of FactRuEval that the parser of the generator "
                           "does not split the same way is excluded and ends the window (clarifications of 15.10.2026)",
                 "parts": {"dev": "devset", "eval": "testset without the sentences of the pilot"},
                 "pilot": {"input": PILOT_INPUT.relative_to(ROOT).as_posix(), "sha256": digest(PILOT_INPUT.read_bytes()),
                           "sentences": len(pilot), "by_part": dict(sorted(Counter(i.split("/")[0] for i in pilot).items())),
                           "excluded_from": "eval"}},
        "files": files, "counts": counts,
        "overlap_dev_eval": data.overlap(docs_of["dev"], docs_of["eval"], parts["dev"], parts["eval"]),
        "corpus_files_sha256": {d["name"]: d["files_sha256"] for name in parts for d in docs_of[name]}}
    write_atomic(DATA / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    return manifest


def parser():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest="command", required=True, metavar="command")
    for name, (task, text) in COMMANDS.items():
        commands.add_parser(name, help=f"{text} ({task})", description=f"{text} (PLAN_NER.md, {task}).")
    return cli


def main(argv=None):
    arguments = parser().parse_args(argv)
    if arguments.command == "data":
        manifest = build_data()
        summary = {k: {f: v[f] for f in ("windows", "windows_by_sentences", "sentences_excluded_pilot",
                                          "sentences_excluded_split", "initial_by_type")} for k, v in manifest["counts"].items()}
        for k, entry in summary.items():
            split = manifest["counts"][k]["parser_split"]
            entry["passes"] = split["passes"]
            entry["variants"] = {v: (c["windows"], c["initial_by_type"].get("PER", 0)) for v, c in split["variants"].items()}
        print(json.dumps({"counts": summary, "overlap": manifest["overlap_dev_eval"]}, ensure_ascii=False, indent=1))
        return
    task, _ = COMMANDS[arguments.command]
    raise SystemExit(f"{arguments.command}: not done yet — PLAN_NER.md, {task}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
