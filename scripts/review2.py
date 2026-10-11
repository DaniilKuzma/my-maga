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
from collections import Counter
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


# ---- Задача 2: the measure of violation of NIR-2 (research/second_review_definitions.md (а), (б)) -------------------

MEASURE_NIR2 = OUTPUT / "measure_nir2.json"
VARIANTS = ("V0", "V1", "V2", "V3", "V4", "V5", "V6")
SMALL_DROP = 0.34  # V1
FAR = 0.5  # V3 (the threshold), V6 (the test far from the gold)
PREPOSITIONS = frozenset(
    "в во на о об обо от ото до по под подо при про с со у к ко за из изо над надо перед передо через без безо для "
    "между около после среди вокруг возле против сквозь вдоль вместо внутри кроме мимо ради".split())
YEAR = frozenset("год года году годом годе годы годов годам годами годах".split())
CENTURY = frozenset("век века веку веком веке веков векам веками веках вв".split())
SOFT_STOP = PREPOSITIONS | YEAR | CENTURY | {"г", "гг"}
DROP_BINS = (("(-0.2, 0)", lambda d: -0.2 < d < 0), ("[-0.34, -0.2]", lambda d: -0.34 <= d <= -0.2),
             ("(-0.5, -0.34)", lambda d: -0.5 < d < -0.34), ("[-0.8, -0.5]", lambda d: -0.8 <= d <= -0.5),
             ("(-1, -0.8)", lambda d: -1 < d < -0.8), ("-1", lambda d: d == -1))
LENGTHS = ("1", "2", "3", "4-5", "6+")
NIR2_LAYERS = ("ALLOW", "DEFER", "B")
EXTENSION_LAYER = {"ALLOW": "S2", "DEFER": "D", "B": "B"}  # nir2/reading.py::LAYERS


def edge(ch):
    import unicodedata
    return ch.isspace() or unicodedata.category(ch).startswith("P")


def trimmed(text, start, end):
    """[start, end) of `text` (= the context from start to end) without the spaces and P* characters at its edges."""
    if end - start != len(text):
        raise ValueError("the span and its text differ in length")
    left, right = 0, len(text)
    while left < right and edge(text[left]):
        left += 1
    while right > left and edge(text[right - 1]):
        right -= 1
    return start + left, start + right


def nested(prediction, golds):
    """V2: the trimmed span of the test answer lies inside the trimmed span of one gold or contains it."""
    s, e = trimmed(prediction["text"], prediction["start"], prediction["end"])
    for gold in golds:
        a, b = trimmed(gold["text"], gold["start"], gold["end"])
        if (a <= s and e <= b) or (s <= a and b <= e):
            return True
    return False


def soft_tokens(text):
    from nir2.oracle import norm
    return [t for t in norm(text).split() if t not in SOFT_STOP]


def soft_score(prediction, golds):
    """V5: (EM, F1) as nir2/oracle.py::score over the soft tokens; a gold left without them keeps its norm tokens."""
    from collections import Counter as Count
    from nir2.oracle import norm
    predicted = soft_tokens(prediction)
    em = f1 = 0.0
    for gold in golds:
        expected = soft_tokens(gold) or norm(gold).split()
        em = max(em, float(predicted == expected))
        if not predicted or not expected:
            score = float(predicted == expected)
        else:
            common = sum((Count(predicted) & Count(expected)).values())
            score = 0.0 if not common else 2 * (common / len(predicted)) * (common / len(expected)) / (
                common / len(predicted) + common / len(expected))
        f1 = max(f1, score)
    return em, round(f1, 6)


def correct_at(em, f1, threshold):
    return em == 1.0 or f1 >= threshold


def variants(record, item):
    """{Vk: (source correct by the rule of Vk, violation by Vk)} of one prediction record and its test item."""
    from nir2.oracle import correct
    s_em, s_f1, t_em, t_f1 = record["source_em"], record["source_f1"], record["test_em"], record["test_f1"]
    ok, v0 = correct(s_em, s_f1), correct(s_em, s_f1) and not correct(t_em, t_f1)
    shifted = v0 and record["divergence"] == "boundary_shift" and \
        nested(record["test_prediction"], item["mapped"])
    ok3 = correct_at(s_em, s_f1, FAR)
    soft_s = correct(*soft_score(record["source_prediction"]["text"], item["source_golds"]))
    soft_t = correct(*soft_score(record["test_prediction"]["text"], [g["text"] for g in item["mapped"]]))
    return {"V0": (ok, v0), "V1": (ok, v0 and round(s_f1 - t_f1, 6) >= SMALL_DROP), "V2": (ok, v0 and not shifted),
            "V3": (ok3, ok3 and not correct_at(t_em, t_f1, FAR)), "V4": (s_em == 1.0, s_em == 1.0 and t_em == 0.0),
            "V5": (soft_s, soft_s and not soft_t), "V6": (ok, v0 and t_f1 < FAR)}


def length_class(golds):
    from nir2.oracle import norm
    n = len(norm(golds[0]).split()) if golds else 0
    return "0" if n < 1 else "1" if n == 1 else "2" if n == 2 else "3" if n == 3 else "4-5" if n <= 5 else "6+"


def date_pattern(source_text, test_text):
    """(б): the source answer holds «3–4 digits, a form of «год»» and the test answer is exactly that number."""
    from nir2.oracle import norm
    tokens, test = norm(source_text).split(), norm(test_text)
    return any(a.isdigit() and 3 <= len(a) <= 4 and b in YEAR and test == a for a, b in zip(tokens, tokens[1:]))


def gold_index(paths):
    """{test_id: {source_golds, mapped}} of the suites (only the golds and the spans of the transferred golds)."""
    index = {}
    for path in paths:
        with open(ROOT / path, encoding="utf8") as handle:
            for line in handle:
                item = json.loads(line)
                index[item["test_id"]] = {"source_golds": list(item["source"]["answers"]["text"]),
                                          "mapped": [{k: a[k] for k in ("text", "start", "end")}
                                                     for a in item["mapped_answers"]]}
    return index


def rate(corpus, rows, num, den):
    """The ratio sum(num) / sum(den) with the bootstrap of nir2/metrics.py (the same matrix and interval)."""
    import numpy as np
    from nir2 import metrics
    numerator, denominator = corpus.vector(rows, num), corpus.vector(rows, den)
    total = denominator.sum()
    if not total:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = (corpus.weights @ numerator) / (corpus.weights @ denominator)
    entry = {"value": round(float(numerator.sum() / total), metrics.DIGITS), "ci95": metrics.interval(draws)}
    if total < metrics.LOW_DATA:
        entry["low_data"] = True
    return entry


def measure_rows(records, golds):
    """Slim rows of the records with the fields of the variants (ok_Vk, v_Vk) and the descriptive ones."""
    from nir2.oracle import pair_events
    rows, problems = [], Counter()
    for record in records:
        item = golds[record["test_id"]]
        again = pair_events(record["source_prediction"]["text"], item["source_golds"],
                            record["test_prediction"]["text"], [g["text"] for g in item["mapped"]])
        if any(again[k] != record[k] for k in ("source_em", "source_f1", "test_em", "test_f1", "violation",
                                               "source_correct", "consistent")):
            problems["scores_differ_from_the_record"] += 1
        row = {k: record[k] for k in ("context_cluster", "family", "position", "layers", "divergence", "source_em",
                                      "source_f1", "test_em", "test_f1", "violation", "source_correct",
                                      "consistent", "degradation")}
        for name, (ok, violation) in variants(record, item).items():
            row[f"ok_{name}"], row[f"v_{name}"] = ok, violation
        if row["v_V0"] != record["violation"] or row["ok_V0"] != record["source_correct"]:
            problems["V0_differs_from_the_record"] += 1
        row.update(length=length_class(item["source_golds"]), golds=len(item["source_golds"]),
                   date=row["v_V0"] and date_pattern(record["source_prediction"]["text"],
                                                     record["test_prediction"]["text"]))
        rows.append(row)
    return rows, problems


def counts_of(rows, field):
    out = {}
    for value in sorted({r[field] for r in rows}):
        part = [r for r in rows if r[field] == value]
        out[value] = {name: {"violations": sum(r[f"v_{name}"] for r in part),
                             "source_correct": sum(r[f"ok_{name}"] for r in part)} for name in VARIANTS}
    return out


def layer_measure(corpus, rows):
    """The numbers of research/second_review_definitions.md (а), (б) for the rows of one layer of one pair."""
    from nir2 import metrics
    group = metrics.group(corpus, rows)[0]
    violations = [r for r in rows if r["v_V0"]]
    drops = [round(r["test_f1"] - r["source_f1"], 6) for r in violations]
    empty = sum(r["divergence"] == "empty" for r in violations)
    source_correct = sum(r["ok_V0"] for r in rows)
    by_length = {}
    for length in ("0",) + LENGTHS:
        part = [r for r in rows if r["length"] == length]
        if part or length != "0":
            by_length[length] = {"tests": len(part), "source_correct": sum(r["ok_V0"] for r in part),
                                 **{name: sum(r[f"v_{name}"] for r in part) for name in VARIANTS}}
    by_divergence = {}
    for kind in metrics.DIVERGENCES[2:]:
        part = [r for r in violations if r["divergence"] == kind]
        by_divergence[kind] = {name: sum(r[f"v_{name}"] for r in part) for name in VARIANTS}
    return {
        "tests": len(rows), "contexts": group["contexts"], "tests_with_several_golds": sum(r["golds"] > 1 for r in rows),
        "variants": {name: {"source_correct": sum(r[f"ok_{name}"] for r in rows),
                            "violations": sum(r[f"v_{name}"] for r in rows),
                            "violation_rate": rate(corpus, rows, f"v_{name}", f"ok_{name}")} for name in VARIANTS},
        "by_family": counts_of(rows, "family"), "by_position": counts_of(rows, "position"),
        "transitions": {"down": len(violations), "up": group["improved"], "improved_rate": group["improved_rate"],
                        "changed_answers": group["inconsistent"],
                        "changed_answer_share": {"value": round(group["inconsistent"] / len(rows), metrics.DIGITS)},
                        "consistency_rate": group["consistency_rate"], "delta_f1": group["degradation"]},
        "drop_bins": {name: sum(test(d) for d in drops) for name, test in DROP_BINS},
        "drop_exactly_0_34": sum(d == -0.34 for d in drops),
        "small_drops": sum(not r["v_V1"] for r in violations),
        "source_em_1": sum(r["source_em"] == 1.0 for r in violations),
        "test_f1_0": sum(r["test_f1"] == 0.0 for r in violations),
        "by_gold_length": by_length, "by_divergence": by_divergence,
        "date_pattern": sum(r["date"] for r in violations),
        "date_pattern_by_family": dict(sorted(Counter(r["family"] for r in violations if r["date"]).items())),
        "empty": {"violations": empty,
                  "violation_rate_without_empty": {"value": round((len(violations) - empty) / source_correct,
                                                                  metrics.DIGITS) if source_correct else None}}}


def nir2_pairs():
    """[(group, corpus, model, records, Corpus, published {layer: violation_rate}, run)] of the records of NIR-2: the
    main experiment (summary.json; the resampling matrix of a corpus — the contexts of every run of the summary, S2 and
    S3, as nir2/metrics.py::summarize builds it), the extension and the descriptive rubert_sberquad
    (nir2/extension_reading.py::load and its reading.json)."""
    from nir2 import extension_reading as ext, metrics
    summary = json.loads((ROOT / "outputs/nir2/eval/summary.json").read_text(encoding="utf8"))
    runs = [metrics.read_run(ROOT / r["path"]) for r in summary["runs"]]
    pairs = []
    for corpus_name in sorted({r["corpus"] for r in runs}):
        kept = {(r["suite"], r["model"]): metrics.admitted(r["records"], r["model"], corpus_name)[0]
                for r in runs if r["corpus"] == corpus_name}
        corpus = metrics.Corpus({x["context_cluster"] for rs in kept.values() for x in rs})
        layers = summary["corpora"][corpus_name]["suites"]["S2"]["layers"]
        for (suite, model), records in sorted(kept.items()):
            if suite == "S2":
                pairs.append(("main", corpus_name, model, records, corpus,
                              {l: layers[l]["models"][model]["violation_rate"] for l in NIR2_LAYERS},
                              f"outputs/nir2/eval/runs/{corpus_name}/{model}/S2"))
    reading_ = json.loads((ROOT / "outputs/nir2/extension/reading.json").read_text(encoding="utf8"))
    loaded = ext.load()
    for label, names in ext.plan().items():
        corpus, kept, _ = loaded[label]
        for model in names:
            if label in (ext.MAIN, ext.TRANSFER) and model == ext.PAIR:
                continue  # the run of the main experiment, measured above
            if model == ext.DESCRIPTIVE:
                stored, group = reading_["rubert_sberquad_descriptive"]["corpora"][label]["layers"], "descriptive"
            elif model == ext.CONTROL:
                stored, group = reading_["control_descriptive"][label]["layers"], "extension"
            elif label == ext.E:
                stored, group = reading_[ext.E]["layers"][model], "extension"
            else:  # E_A, the pair of the control model: only S2 is published (В2′)
                stored, group = {"S2": reading_["B2_prime"]["corpora"][label]["models"][model]}, "extension"
            published = {l: stored[EXTENSION_LAYER[l]]["violation_rate"] for l in NIR2_LAYERS
                         if EXTENSION_LAYER[l] in stored}
            pairs.append((group, label, model, kept[("S2", model)], corpus, published,
                          ext.run_path(label, model).relative_to(ROOT).as_posix()))
    return pairs


def suite_paths(pairs):
    return sorted({json.loads((ROOT / run / "run.json").read_text(encoding="utf8"))["input_path"]
                   for *_, run in pairs} | {"outputs/nir2/extension/suites/sberquad_train_free/S2/suite.jsonl"})


def sum_layer(entries):
    """Totals over the pairs of a corpus: the counts of the review (SECOND_REVIEW.md §1, §15) to compare with."""
    keys = ("small_drops", "source_em_1", "test_f1_0", "date_pattern")
    total = {k: sum(e[k] for e in entries) for k in keys}
    total.update(violations=sum(e["transitions"]["down"] for e in entries),
                 up=sum(e["transitions"]["up"] for e in entries),
                 empty=sum(e["empty"]["violations"] for e in entries),
                 variants={n: sum(e["variants"][n]["violations"] for e in entries) for n in VARIANTS})
    return total


def measure_nir2(output=MEASURE_NIR2):
    """measure_nir2.json: every pair, every layer, the variants V0–V6 and the descriptive numbers; V0 must reproduce
    the published violation rates (value and interval) of every pair and layer, else SystemExit."""
    pairs = nir2_pairs()
    golds = gold_index(suite_paths(pairs))
    document = {"schema": "review2_measure_nir2", "task": task_of("Задача 2"),
                "definitions": {DEFINITIONS: digest((ROOT / DEFINITIONS).read_bytes())}, "pairs": [], "problems": {},
                "suites": {"tests": len(golds),  # V5: a gold without soft tokens keeps its norm tokens, the answer not
                           "tests_with_a_gold_without_soft_tokens": sum(
                               any(not soft_tokens(g) for g in v["source_golds"] + [m["text"] for m in v["mapped"]])
                               for v in golds.values())}}
    mismatches = []
    for group, corpus_name, model, records, corpus, published, run in pairs:
        rows, problems = measure_rows(records, golds)
        manifest = json.loads((ROOT / run / "run.json").read_text(encoding="utf8"))
        entry = {"group": group, "corpus": corpus_name, "model": model, "run": run,
                 "predictions_sha256": manifest["predictions_sha256"], "layers": {}, "reproduced": {}}
        for layer in NIR2_LAYERS:
            part = [r for r in rows if layer in r["layers"]]
            if not part:
                continue
            entry["layers"][layer] = layer_measure(corpus, part)
            if layer in published:
                ours = entry["layers"][layer]["variants"]["V0"]["violation_rate"]
                same = {k: ours.get(k) for k in ("value", "ci95")} == \
                    {k: published[layer].get(k) for k in ("value", "ci95")}
                entry["reproduced"][layer] = same
                if not same:
                    mismatches.append(f"{corpus_name}/{model}/{layer}")
        document["problems"][f"{corpus_name}/{model}"] = dict(problems)
        document["pairs"].append(entry)
    totals = {}
    for corpus_name in sorted({p["corpus"] for p in document["pairs"]}):
        main = [p for p in document["pairs"] if p["corpus"] == corpus_name and
                (p["group"] == "main" or corpus_name == "sberquad_train_free")]
        if main:
            totals[corpus_name] = {"models": [p["model"] for p in main],
                                   **sum_layer([p["layers"]["ALLOW"] for p in main])}
    document["totals_allow"] = totals
    document["reproduced"] = not mismatches and not any(document["problems"].values())
    if mismatches or any(document["problems"].values()):
        raise SystemExit(f"V0 does not reproduce the records: {mismatches} {document['problems']}")
    output.parent.mkdir(parents=True, exist_ok=True)
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def register_result(key, task, output, totals, reason):
    """The entry kind "correction" of a result file of a task, with its totals and files_sha256."""
    return addendum("correction", key, task, reason, [Path(output).relative_to(ROOT).as_posix()],
                    {"finding": "SECOND_REVIEW.md", "totals": totals})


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
    command = commands.add_parser("measure-nir2", help="Задача 2: мера нарушения НИР-2 по V0–V6 (только счётчики)")
    command.add_argument("--register", action="store_true", help="запись addenda violation_measure_nir2 с хешем файла")
    args = cli.parse_args(argv)
    if args.command == "measure-nir2":
        document = measure_nir2()
        if args.register:
            register_result("violation_measure_nir2", "Задача 2", MEASURE_NIR2, document["totals_allow"],
                            "мера нарушения НИР-2 по V0–V6 (research/second_review_definitions.md (а), (б)): "
                            "S2, слои ALLOW, DEFER, B; главный эксперимент, дополнение, rubert_sberquad описательно")
        print(json.dumps({"reproduced": document["reproduced"], "totals_allow": document["totals_allow"]},
                         ensure_ascii=False, indent=1))
        return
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
