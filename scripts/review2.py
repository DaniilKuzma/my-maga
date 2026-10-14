"""The second review of the project (SECOND_REVIEW.md, 11.10.2026; PLAN_SECOND_REVIEW.md).

The commands of registration wrap those of scripts/review_fixes.py (unchanged) with the task prefixed by its series —
«Второе ревью» by default; --series "Доработка комплекса" for the plan PLAN_NIR4_FINISH.md (its rule 1):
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
The later tasks of the plan add the commands of their analyses here, among them:
word-integrity-equivalence [--run] [--no-spaces] [--register] — Задача 10: the equivalence run of Задача 6 of semester 4
           by the code with the integrity of words in the pipeline (generate, the checks of a state, the P-wide branch
           of the profiles) in outputs/nir4/review2/equivalence_run/ (not in git), the loading of a model refused,
           against the same run by the code before it (outputs/nir4/review2/equivalence_before/, made at the commit
           BEFORE_COMMIT the same way): records equal; the states of the stored spaces of NIR-3 checked as the checks of
           a state now do (a failed one must change the words of the text and be named in no record of NIR-3) ->
           outputs/nir4/review2/word_integrity_equivalence.json; --register — the entry kind "correction", key
           "word_integrity_pipeline".
detectors-unchanged [--register] — Задача 11: the frames of dev and eval of the detectors of semester 4 made again by the
           current code with their three names (the guards focus and boundaries in the registry) against the stored
           records and counters, for the detectors whose module did not change -> outputs/nir4/review2/
           detectors_unchanged.json; --register — the entry kind "correction", key "detectors_unchanged".
guards-scan [--packet] [--register], guards-reading [--register], detector-a [--register] — Задача 12 (definitions
           (п)): the guards focus and boundaries on layer 1 of the stored spaces of NIR-3, on the ALLOW tests of S2 of
           NIR-2 and on the chain states of semester 4 and the confirmed chains of NIR-3 -> guards_scan.json (counts
           and ids); the packet of up to 120 flagged moves (hidden fields) and the share of defective ones among them
           (labels of the assistant) -> guards_review/, guards_review.json; the acceptance of detector A read again
           with §18.6 -> detector_a_acceptance.json.
mutations [--register] — Задача 18 (SECOND_REVIEW.md §13): the 13 mutations that survived the suites of the review, each
           applied to a copy of its module put into sys.modules in a separate process; the tests of
           tests/test_review2_mutants.py named for it must fail there and pass on the code -> mutations.json.
answer-relocation [--register] — Задача 19 (definitions (р)): the answer string of the source searched again in the
           text of every saved ALLOW export and chain state — the first exact occurrence and the first one regardless
           of case — against the position certified by the character map: matched, another occurrence, not found;
           the same on the source as a control -> answer_relocation.json (counts only).
case-scan [--register] — Доработка комплекса, Задача 1 (research/method.md §22): the guard case on the regression set of
           748 labelled states (the 18 casing errors the patch recase_2026_10_05 did not fix, the 707 states without a
           casing error; their steps derived again by the current core) with the decision by the rule of §22.4, and on
           layer 1 of R1 / P-strict of the stored spaces of eval and XQuAD -> outputs/nir4/finish/case_scan.json
           (counts and ids); --register — the entry kind "correction", key "case_guard", series «Доработка комплекса».
           --broad [--register] — after the scan, at the request of the user (13.10.2026): the same regression set
           with the broad reading «the whole word or at least one part of a word with a hyphen outside the
           dictionary», added to the file as the block broad_reading (descriptive; the decision does not change);
           --register — the entry "correction", key "case_guard-2".
llm-equivalence [--register] — Доработка комплекса, Задача 2 (уточнение 13.10.2026): the LLM through the code of the
           complex on eval and XQuAD — the stage generate (S2, the whole corpus) in .cache/nir4_finish_llm_equivalence/,
           the suite of the stage test, its ALLOW tests, the runner of NIR-2 with the reader llm, the model refused, on
           the tests whose pairs are in the cache of Задача 15 — against the records of Задача 15 (their SHA-256 in
           analysis.json) and the counts of analysis.json; every miss checked against the text of the test of S2 (case
           only) -> outputs/nir4/finish/llm_equivalence.json; --register — the entry "correction", key "llm_in_complex".
recommended-demo [--register] — Доработка комплекса, Задача 3: the demonstration (the stub, CPU) by its settings and by
           nir4/data/recommended_settings.json, to the report: tests by layer, the guards on the candidates, the states
           of S(D), the violating and minimal states -> outputs/nir4/finish/recommended_demo.json; --register — the entry
           "correction", key "recommended_settings" (with the recommended settings file).
p1-power-nested, b2-common, false-alarms-per-test — Доработка комплекса, Задача 6 (THIRD_REVIEW.md, findings 11, 12,
           14; definitions (с), (т), (у) of research/second_review_definitions.md): the power of П1 with nested
           populations, В2′ and В2 on the common tests, the false alarms of В3/В5 by distinct tests ->
           outputs/nir4/finish/p1_power_nested.json, b2_common_support.json, false_alarms_per_test.json (counts, shares,
           intervals; no texts, no ids; no addenda entry: PLAN_NIR4_FINISH.md, rule 12).
distant-moves — Доработка комплекса, Задача 7 (definitions (ф)): the states of depth 1 of the stored spaces of NIR-3
           (R1 / P-base, R2 / P-wide), the move in the sentence of the answer or outside it, the answers only from the
           prediction cache of NIR-3 (a miss stops), the questions with a correct source -> outputs/nir4/finish/
           distant_moves.json (counts, shares, intervals).
glue-scan — Доработка комплекса, Задача 6 (research/method.md §21.5): the scan of the guards of Задача 12 by the guard
           boundaries with the glue of sentences -> outputs/nir4/finish/guards_scan_glue.json (descriptive).
w5-scan, w5-equivalence — Доработка комплекса, Задача 6 (THIRD_REVIEW.md, finding 13; research/method.md §20, W5): the
           scan of Задача 9 by the checker with W5 -> outputs/nir4/finish/word_integrity_scan_w5.json; the equivalence
           run by the code with W5 from the cache (outputs/nir4/finish/equivalence_w5_run/, not in git) against the run
           of Задача 10 -> outputs/nir4/finish/word_integrity_w5_equivalence.json.
finish-mutations — Доработка комплекса, Задача 4 (THIRD_REVIEW.md, finding 10): the seven mutations of the scientific
           core that survived (O1, M2, O3, M3, M4, M5, N1), each applied to a copy of its module; the tests of
           tests/test_nir4_finish_mutants.py named for it must fail there and pass on the code
           -> outputs/nir4/finish/mutations.json (no addenda entry: PLAN_NIR4_FINISH.md, rule 12).
Only paths, hashes and counts are printed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import nir4_protocol, review_fixes  # noqa: E402
from scripts.audit_sberquad import canonical, digest  # noqa: E402

TASK = "Второе ревью"  # the default series of the entries (--series)
FINISH = "Доработка комплекса"  # the series of PLAN_NIR4_FINISH.md
OUTPUT = ROOT / "outputs/nir4/review2"  # the new results of the plan (PLAN_SECOND_REVIEW.md, rule 5)
DEFINITIONS = "research/second_review_definitions.md"  # the definitions of the analyses, before they are counted
DEFINITIONS_KEY = "second_review_definitions"
KINDS = ("correction", "review_fix", "protocol_addendum", "llm_run")  # the kinds this plan records with `addendum`


def task_of(task, series=TASK):
    """«<series>, Задача N» — the task as it is recorded: «Второе ревью, Задача N», «Доработка комплекса, Задача N»."""
    return f"{series}, {task}"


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


def addendum(kind, key, task, reason, files=(), fields=None, manifest=nir4_protocol.MANIFEST, root=ROOT, series=TASK):
    """An addenda entry {kind, key, reason, **fields, files_sha256} of the manifest of semester 4 for the task of the
    series; [] when the same entry is there already, SystemExit when an entry of that kind and key differs."""
    if kind not in KINDS:
        raise SystemExit(f"{kind}: not a kind of this plan ({', '.join(KINDS)}); code_revision — `revise`, documents — "
                         "`documents`, definitions — `definitions`")
    fields = dict(fields or {})
    clash = {"kind", "key", "reason", "files_sha256", "task", "recorded_at_utc"} & set(fields)
    if clash:
        raise SystemExit(f"--fields may not set {sorted(clash)}")
    entry = {"kind": kind, "key": key, "reason": f"{task_of(task, series)}: {reason}", **fields}
    if files:
        entry["files_sha256"] = files_sha256(files, root)
    return nir4_protocol.add_addenda([entry], task_of(task, series), manifest=manifest)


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


# ---- Задача 3: the verdicts of NIR-2 under the variants (research/second_review_definitions.md (а)) ----------------

VERDICTS_NIR2 = OUTPUT / "verdicts_nir2.json"
SUBSETS = ("V0", "V1", "V2", "V6")  # subsets of V0: the labels of the reviews (given to V0 violations only) still apply
NOT_REVIEWED = ("В3 и В5 не считаются: у V3, V4, V5 своё правило верности и свои нарушения, а метки разбора есть только "
                "у нарушений V0 (PLAN_SECOND_REVIEW.md, Задача 3)")


def test_correct(record, item, name):
    """The test is correct by the rule of the variant (V3 — 0,5, V4 — EM, V5 — soft; the others — the protocol)."""
    from nir2.oracle import correct
    if name == "V3":
        return correct_at(record["test_em"], record["test_f1"], FAR)
    if name == "V4":
        return record["test_em"] == 1.0
    if name == "V5":
        return correct(*soft_score(record["test_prediction"]["text"], [g["text"] for g in item["mapped"]]))
    return record["test_correct"]


def variant_view(record, item, name):
    """The record of NIR-2 with the fields of the variant `name` put in, in memory (the code of NIR-2 is not changed):
    V1, V2, V6 — `violation` only; V3, V4, V5 — the correctness of the source and of the test, `violation` and the
    type of the divergence, computed again by nir2/oracle.py::divergence with these events."""
    if name == "V0" or "test_id" not in record:
        return record
    from nir2 import oracle
    ok, violation = variants(record, item)[name]
    if name in SUBSETS:
        return {**record, "violation": violation}
    events = {"source_correct": ok, "test_correct": test_correct(record, item, name), "violation": violation,
              "consistent": record["consistent"]}
    test = {"mapped_answers": item["mapped"], "primary": item["primary"], "certificate": item["certificate"]}
    return {**record, **events, "divergence": oracle.divergence(test, record["test_prediction"], events)}


def full_index(paths):
    """gold_index with what nir2/oracle.py::divergence reads: the moved group and the character map."""
    index = {}
    for path in paths:
        with open(ROOT / path, encoding="utf8") as handle:
            for line in handle:
                item = json.loads(line)
                group = item["primary"]["group"]
                index[item["test_id"]] = {
                    "source_golds": list(item["source"]["answers"]["text"]),
                    "mapped": [{k: a[k] for k in ("text", "start", "end")} for a in item["mapped_answers"]],
                    "primary": {"group": {"start": group["start"], "end": group["end"]}},
                    "certificate": {"character_map": {"runs": item["certificate"]["character_map"]["runs"]}}}
    return index


class Variant:
    """The context of one variant: metrics.read_run and nir2/extension_reading.py::rows_of give the records with its
    fields; the resampling matrices are kept between the variants (the same contexts, seed and count)."""
    matrices = {}

    def __init__(self, name, index):
        self.name, self.index = name, index

    def rows(self, rows):
        return [variant_view(r, self.index.get(r.get("test_id")), self.name) for r in rows]

    def __enter__(self):
        from unittest import mock
        from nir2 import extension_reading, metrics
        read_run, rows_of, resamples = metrics.read_run, extension_reading.rows_of, metrics.resamples

        def cached(contexts, seed=metrics.SEED, count=metrics.RESAMPLES):
            key = (tuple(contexts), seed, count)
            if key not in Variant.matrices:
                Variant.matrices[key] = resamples(contexts, seed, count)
            return Variant.matrices[key]
        self.patches = [mock.patch.object(metrics, "read_run", lambda d: {**(run := read_run(d)),
                                                                          "records": self.rows(run["records"])}),
                        mock.patch.object(extension_reading, "rows_of", lambda d: self.rows(rows_of(d))),
                        mock.patch.object(metrics, "resamples", cached)]
        for patch in self.patches:
            patch.start()
        return self

    def __exit__(self, *exc):
        for patch in reversed(self.patches):
            patch.stop()


def narrowed_key(key, violations):
    """The key of a review with the items of every group cut to the violations of a subset of V0 (their weights
    1 / inclusion probability unchanged) and the number of violations of the group by that subset.
    violations: {(corpus, suite, layer, model): {test_id}}."""
    out = {**key, "groups": {}}
    for name, group in key["groups"].items():
        found = violations.get((group["corpus"], group["suite"], group["layer"], group["model"]), set())
        out["groups"][name] = {**group, "items": [i for i in group["items"] if i["test_id"] in found],
                               "violations": len(found)}
    return out


def violation_sets(records_by_group):
    return {k: {r["test_id"] for r in rows if r["violation"]} for k, rows in records_by_group.items()}


def main_groups():
    """{(corpus, suite, layer, model): records} of the runs of the main experiment (S2 and S3, admitted), as read
    through metrics.read_run (so with the fields of the current variant)."""
    from nir2 import metrics
    from scripts import nir2_eval
    groups = {}
    for suite, directory in nir2_eval.named_runs():
        run = metrics.read_run(directory)
        records = metrics.admitted(run["records"], run["model"], run["corpus"])[0]
        for layer in NIR2_LAYERS:
            groups[(run["corpus"], suite, layer, run["model"])] = [r for r in records if layer in r["layers"]]
    return groups


def main_review_inputs():
    """The inputs of nir2/reading.py::false_alarm_reading as scripts/nir2_eval.py::review_reading builds them."""
    from nir1.ext import attachment
    from nir2 import metrics, triage
    from scripts import nir2_eval
    key, _, labels = triage.read_reviews(nir2_eval.REVIEW)
    counts = json.loads((nir2_eval.OUTPUT / "suites/counts.json").read_text(encoding="utf8"))
    allow_sets, guard_codes, coverage = {}, {}, {}
    for corpus in nir2_eval.INPUTS:
        allow_sets[corpus] = {n: set(nir2_eval.layer_ids(nir2_eval.suite_dir(corpus, n), "ALLOW"))
                              for n in nir2_eval.SUITES}
        removed = allow_sets[corpus]["S2"] - allow_sets[corpus]["S3"]
        with (nir2_eval.suite_dir(corpus, "S3") / "suite.jsonl").open(encoding="utf8") as stream:
            guard_codes[corpus] = {t["test_id"]: [c for c in t["reason_codes"] if c in attachment.GUARDS]
                                   for t in map(json.loads, stream) if t["test_id"] in removed}
        overlap = counts["corpora"][corpus]["S2_S3"]
        coverage[corpus] = round(overlap["both"] / overlap["S2_allow"], metrics.DIGITS)
    return key, labels, allow_sets, guard_codes, coverage


def main_verdicts(name, review_inputs):
    """В1, В2, В4, В6 (and В3, В5 for the subsets of V0) of the main experiment under the variant, by
    nir2/reading.py and the mapping of scripts/nir2_eval.py::conclusions."""
    from nir2 import reading
    from scripts import nir2_eval as ev
    read = json.loads(json.dumps(reading.read(ev.named_runs()), ensure_ascii=False))["corpora"]
    out = {}
    critical = read[ev.MAIN]["B1"]["family"]["critical"] + read[ev.MAIN]["B1"]["position"]["critical"]
    out["B1"] = {"verdict": ev.CONFIRMED if critical else ev.NOT_CONFIRMED,
                 "critical": {c: {f: read[c]["B1"][f]["critical"] for f in ("family", "position")} for c in read},
                 "violations": {c: {m: g["violations"] for m, g in read[c]["B1"]["models"].items()} for c in read}}
    b2 = read[ev.TRANSFER]["B2"]["main"]
    out["B2"] = {"comparison": b2["comparison"], "violation_rate": ev.value(b2["violation_rate"]["difference"]),
                 "verdict": ev.two_sided(b2["violation_rate"]["verdict"])}
    out["B4"] = {}
    for corpus, data in read.items():
        out["B4"][corpus] = {m: {"violations": t["violations"], "most_frequent": t["most_frequent"]["type"],
                                 "difference": ev.value(t["most_frequent"]["difference"]),
                                 "verdict": ev.one_sided(t["most_frequent"]["verdict"]),
                                 "counts": {k: s["count"] for k, s in t["shares"].items()}}
                             for m, t in data["B4"]["models"].items()}
    out["B4"]["verdict"] = ev.summary_of([v["verdict"] for v in out["B4"][ev.MAIN].values()])
    out["B6"] = {c: {layer: read[c]["B6"][layer]["count"] for layer in ("S2", "B")} for c in read}
    out["B6"]["verdict"] = ev.CONFIRMED if any(out["B6"][ev.MAIN].values()) else ev.NOT_CONFIRMED
    labels = review_inputs[1]
    out["B6_reviewed"] = {c: {layer: dict(sorted(Counter(labels[h["test_id"]]["label"] for h in
                                                         read[c]["B6"][layer]["list"] if h["test_id"] in labels).items()))
                              for layer in ("S2", "B")} for c in read}
    if name not in SUBSETS:
        out["B3"] = out["B5"] = NOT_REVIEWED
        return out, read
    key, labels, allow_sets, guard_codes, coverage = review_inputs
    fa = reading.false_alarm_reading(narrowed_key(key, violation_sets(main_groups())), labels, allow_sets,
                                     guard_codes, coverage)
    fa = json.loads(json.dumps(fa, ensure_ascii=False))["corpora"]
    out["B3"] = {c: {"B - S2": ev.value(fa[c]["differences"]["B - S2"]["false_alarm"]),
                     "S2 - S3": ev.value(fa[c]["differences"]["S2 - S3"]["false_alarm"]),
                     "false_alarm_S2": ev.value(fa[c]["layers"]["S2"].get("false_alarm")),
                     "reviewed_S2": fa[c]["layers"]["S2"]["reviewed"],
                     "allow_vs_B": ev.one_sided(fa[c]["reading"]["B3_allow_vs_B"]["verdict"]),
                     "guards": ev.one_sided(fa[c]["reading"]["B3_guards"]["verdict"])} for c in fa}
    out["B3"]["verdict"] = {"allow_vs_B": out["B3"][ev.MAIN]["allow_vs_B"], "guards": out["B3"][ev.MAIN]["guards"]}
    out["B5"] = {c: {"D - S2": ev.value(fa[c]["differences"]["D - S2"]["false_alarm"]),
                     "verdict": ev.defer_rule(fa[c]["reading"]["B5_defer_vs_allow"]["verdict"])} for c in fa}
    out["B5"]["verdict"] = out["B5"][ev.MAIN]["verdict"]
    return out, read


def extension_verdicts(name):
    """The questions of the extension (В1, В2′, В4, В6 and, for the subsets of V0, В3, В5 on E) under the variant, by
    nir2/extension_reading.py: analyse, false_alarm_reading on the narrowed key, conclude."""
    from nir2 import extension_reading as ext, metrics, triage
    read = ext.analyse()
    hard = json.loads(metrics.dumps(ext.hard_tests_document(read)))
    key, _, labels = triage.read_reviews(ext.REVIEW)
    groups, allow = {}, set()
    part_of = ext.parts()
    for label, model, _, _ in ext.review_runs():
        rows, _ = ext.records(label, model, part_of=part_of)
        if label == ext.E:
            allow |= {r["test_id"] for r in rows if "ALLOW" in r["layers"]}
        for layer in NIR2_LAYERS:
            groups[(label, "S2", layer, model)] = [r for r in rows if layer in r["layers"]]
    fa = ext.false_alarm_reading(narrowed_key(key, violation_sets(groups)), labels, allow)
    stripped = json.loads(metrics.dumps(ext.strip_lists(read)))
    conclusions = json.loads(metrics.dumps(ext.conclude(stripped, json.loads(metrics.dumps(fa)), hard, labels)))
    questions = conclusions["questions"]
    if name not in SUBSETS:
        questions["B3"] = questions["B5"] = NOT_REVIEWED
    return questions, stripped, conclusions


def b4_boundary(models):
    """(models whose most frequent type is boundary_shift, of them confirmed), per model verdicts of В4."""
    shift = [m for m, v in models.items() if v["most_frequent"] == "boundary_shift"]
    return {"most_frequent_boundary_shift": len(shift),
            "confirmed_boundary_shift": sum(models[m]["verdict"] == "подтверждено" for m in shift),
            "models": len(models)}


def reproduction(main_read, ext_read, ext_conclusions, main_out, ext_questions):
    """V0 against the records: reading.json of the main experiment and of the extension, the conclusions of the
    extension byte-equal in content; the questions of the main experiment field by field."""
    from nir2 import metrics, reading
    stored = {name: json.loads((ROOT / f"outputs/nir2/{name}").read_text(encoding="utf8"))
              for name in ("eval/reading.json", "eval/conclusions.json", "eval/false_alarms.json",
                           "extension/reading.json", "extension/conclusions.json")}
    ours_main = json.loads(metrics.dumps(reading.strip_lists({**stored["eval/reading.json"], "corpora": main_read})))
    found = {"main_reading": ours_main == stored["eval/reading.json"],
             "extension_reading": ext_read == stored["extension/reading.json"],
             "extension_conclusions": ext_conclusions["questions"] == stored["extension/conclusions.json"]["questions"]}
    q = stored["eval/conclusions.json"]["questions"]
    found["main_questions"] = all([
        main_out["B1"]["verdict"] == q["B1"]["verdict"],
        all(main_out["B1"]["critical"][c] == q["B1"][c]["critical"] for c in ("sberquad_val_eval", "xquad_ru")),
        (main_out["B2"]["verdict"], main_out["B2"]["violation_rate"]) == (q["B2"]["verdict"],
                                                                          q["B2"]["violation_rate"]),
        main_out["B4"]["verdict"] == q["B4"]["verdict"],
        all(main_out["B4"][c] == q["B4"][c]["models"] for c in ("sberquad_val_eval", "xquad_ru")),
        main_out["B6"]["verdict"] == q["B6"]["verdict"],
        all(main_out["B6"][c][l] == q["B6"][c][l]["count"] for c in ("sberquad_val_eval", "xquad_ru")
            for l in ("S2", "B")),
        all(main_out["B3"][c][k] == q["B3"][c][k] for c in ("sberquad_val_eval", "xquad_ru")
            for k in ("B - S2", "S2 - S3", "allow_vs_B", "guards")),
        main_out["B3"]["verdict"] == q["B3"]["verdict"],
        all(main_out["B5"][c] == {"D - S2": q["B5"][c]["D - S2"], "verdict": q["B5"][c]["verdict"]}
            for c in ("sberquad_val_eval", "xquad_ru")),
        ext_questions == stored["extension/conclusions.json"]["questions"]])
    return found


def verdicts_nir2(output=VERDICTS_NIR2, names=VARIANTS):
    """verdicts_nir2.json: the words and numbers of the verdicts of NIR-2 under every variant; V0 must reproduce the
    records (reproduction), else SystemExit."""
    from nir2 import extension_reading as ext
    paths = sorted(set(suite_paths(nir2_pairs_runs())) | {f"outputs/nir2/eval/suites/{c}/S3/suite.jsonl"
                                                          for c in ("sberquad_val_eval", "xquad_ru")})
    index = full_index(paths)
    review_inputs = main_review_inputs()
    document = {"schema": "review2_verdicts_nir2", "task": task_of("Задача 3"),
                "definitions": {DEFINITIONS: digest((ROOT / DEFINITIONS).read_bytes())},
                "substitution": "V1, V2, V6 — поле violation; V3, V4, V5 — верность исходника и теста, violation и тип "
                                "расхождения (nir2/oracle.py::divergence); в памяти, код чтения НИР-2 не меняется; "
                                "В3 и В5 при V1, V2, V6 — по меткам разбора, группы ключа сужены до нарушений "
                                "определения, веса 1 / вероятность включения прежние",
                "not_reviewed": NOT_REVIEWED, "variants": {}}
    for name in names:
        with Variant(name, index):
            main_out, main_read = main_verdicts(name, review_inputs)
            ext_questions, ext_read, ext_conclusions = extension_verdicts(name)
        if name == "V0":
            document["reproduced"] = reproduction(main_read, ext_read, ext_conclusions, main_out, ext_questions)
            if not all(document["reproduced"].values()):
                raise SystemExit(f"V0 does not reproduce the records: {document['reproduced']}")
        b2p = ext_questions["B2_prime"]
        document["variants"][name] = {
            "main": main_out, "extension": ext_questions,
            "summary": {
                "B1": main_out["B1"]["verdict"], "B1_E": ext_questions["B1"]["verdict"],
                "B2": main_out["B2"]["verdict"], "B2_violation_rate": main_out["B2"]["violation_rate"],
                "B2_prime": {c: {"verdict": d["verdict"], "violation_rate": d["violation_rate"]}
                             for c, d in b2p["corpora"].items()},
                "B3": main_out["B3"]["verdict"] if name in SUBSETS else None,
                "B3_E": ext_questions["B3"]["verdict"] if name in SUBSETS else None,
                "B4": main_out["B4"]["verdict"], "B4_E": ext_questions["B4"]["verdict"],
                "B4_boundary_shift": {"sberquad_val_eval": b4_boundary(main_out["B4"]["sberquad_val_eval"]),
                                      "xquad_ru": b4_boundary(main_out["B4"]["xquad_ru"]),
                                      ext.E: b4_boundary(ext_questions["B4"]["models"])},
                "B5": main_out["B5"]["verdict"] if name in SUBSETS else None,
                "B5_E": ext_questions["B5"]["verdict"] if name in SUBSETS else None,
                "B6": {"main": main_out["B6"]["verdict"], "S2": main_out["B6"]["sberquad_val_eval"]["S2"],
                       "sound": {l: main_out["B6_reviewed"]["sberquad_val_eval"][l].get("model_error", 0)
                                 for l in ("S2", "B")},
                       "B": main_out["B6"]["sberquad_val_eval"]["B"], "E": ext_questions["B6"]["verdict"],
                       "E_S2": ext_questions["B6"]["S2"]["count"], "E_B": ext_questions["B6"]["B"]["count"],
                       "E_sound": {l: len(ext_questions["B6"][l]["reviewed"]["model_error_tests"])
                                   for l in ("S2", "B")}}}}
    output.parent.mkdir(parents=True, exist_ok=True)
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def nir2_pairs_runs():
    """[(…, run)] of every S2 run of NIR-2 the measures read (the last field of nir2_pairs)."""
    from nir2 import extension_reading as ext
    runs = [(None, f"outputs/nir2/eval/runs/{c}/{m}/S2") for c in ("sberquad_val_eval", "xquad_ru")
            for m in sorted(p.name for p in (ROOT / f"outputs/nir2/eval/runs/{c}").iterdir() if p.is_dir())]
    runs += [(None, ext.run_path(label, model).relative_to(ROOT).as_posix())
             for label, names in ext.plan().items() for model in names]
    return runs


# ---- Задача 4: the measure of violation in the records of NIR-3 (definitions (а) for NIR-3, (б), (л)) ---------------

MEASURE_NIR3 = OUTPUT / "measure_nir3.json"
STRICT = ("V0", "V1", "V6")  # NIR-3 stores only the violations of V0: only its subsets V1, V6 are computable


def strict(name, source_f1, f1):
    """(л): a violation of V0 is strict by V1 (a drop of F1 of at least 0,34) or by V6 (F1 of the test below 0,5)."""
    if name == "V1":
        return source_f1 is not None and round(source_f1 - f1, 6) >= SMALL_DROP
    if name == "V6":
        return f1 < FAR
    return True


def read_searches(path):
    """{(combo, strategy): {index: run}} as scripts/nir3_eval.py::compact_runs, with the F1 of every violation and the
    source F1 kept (field "f1", "source_f1") and, for S2, the texts needed by the date pattern (not written out)."""
    runs_ = defaultdict(dict)
    runs_["texts"] = {}  # input index -> the answer of the model on the source (the date pattern only)
    with Path(path).open(encoding="utf8") as lines:
        for line in lines:
            r = json.loads(line)
            run = {"searched": r["searched"], "source_correct": r["source_correct"], "skip": r["skip_reason"],
                   "queries": r["queries"], "q": [v["query_index"] for v in r["violations"]],
                   "d": [v["depth"] for v in r["violations"]], "complete": r["space"]["complete"],
                   "capped": r["space"].get("depth_capped"), "by_depth": r["queries_by_depth"],
                   "divergence": [v["divergence"] for v in r["violations"]],
                   "f1": [v["f1"] for v in r["violations"]], "source_f1": r["source_f1"],
                   "sid": [v["state_id"] for v in r["violations"]]}
            if r["searched"]:
                runs_["texts"].setdefault(r["input_index"], r["source_prediction"]["text"])
            if r["strategy"] == "S2":
                run["dates"] = [date_pattern(r["source_prediction"]["text"], v["prediction"]["text"])
                                for v in r["violations"]]
            runs_[(f"{r['mode']}|{r['profile']}", r["strategy"])][r["input_index"]] = run
    return runs_


def source_of(runs_):
    """{input index: source F1} of the compact runs of one model."""
    return {i: r["source_f1"] for k, runs in runs_.items() if k != "texts" for i, r in runs.items()}


def strict_view(runs_, name):
    """The compact runs of scripts/nir3_eval.py::compact_runs with only the strict violations of `name` kept."""
    keys = ("searched", "source_correct", "skip", "queries", "complete", "capped", "by_depth")
    out = {}
    for combo_strategy, runs in runs_.items():
        if combo_strategy == "texts":
            continue
        part = {}
        for index, run in runs.items():
            kept = [i for i, f1 in enumerate(run["f1"]) if strict(name, run["source_f1"], f1)]
            part[index] = {**{k: run[k] for k in keys}, "q": [run["q"][i] for i in kept],
                           "d": [run["d"][i] for i in kept], "divergence": [run["divergence"][i] for i in kept]}
        out[combo_strategy] = part
    return out


def strict_transfer(transfer, source_f1, name):
    """transfer.jsonl with `correct` of every answer set to «not a strict violation» of `name` (definitions (л))."""
    if name == "V0":
        return transfer
    out = []
    for t in transfer:
        answers = {}
        for model, a in t["answers"].items():
            violated = not a["correct"] and strict(name, source_f1.get(model, {}).get(t["input_index"]), a["f1"])
            answers[model] = {**a, "correct": not violated}
        out.append({**t, "answers": answers})
    return out


def s2_shares(runs_, budget=64):
    """Violations of S2 at the budget (all recorded) per combo: V0, V1, V6, small drops, date patterns, divergences."""
    out = {}
    for key, runs in sorted((k, v) for k, v in runs_.items() if k != "texts"):
        combo, strategy = key
        if strategy != "S2":
            continue
        rows = [(run["source_f1"], f1, div, date) for run in runs.values() if run["searched"]
                for q, f1, div, date in zip(run["q"], run["f1"], run["divergence"], run["dates"]) if q <= budget]
        v1 = sum(strict("V1", s, f) for s, f, _, _ in rows)
        out[combo] = {"V0": len(rows), "V1": v1, "V6": sum(strict("V6", s, f) for s, f, _, _ in rows),
                      "small_drops": len(rows) - v1, "date_pattern": sum(d for *_, d in rows),
                      "boundary_shift": sum(d == "boundary_shift" for _, _, d, _ in rows),
                      "small_drops_boundary_shift": sum(d == "boundary_shift" and not strict("V1", s, f)
                                                        for s, f, d, _ in rows)}
    return out


def chains_strict(corpus_name, data, runs_by_model, names=STRICT):
    """The distinct minimal chains of the corpus and the confirmed chains (definitions (л)): observations, strict
    observations and chains by V1, V6; small drops and date patterns of the observations of the confirmed chains."""
    transfer = {t["state_id"]: t for t in data["transfer"]}
    source = {m: source_of(runs_by_model[m]) for m in runs_by_model}
    minimal = [c for c in json.loads((ROOT / "outputs/nir3/critical_chains.json").read_text(encoding="utf8"))["chains"]
               if c["corpus"] == corpus_name]
    confirmed = [c for c in json.loads((ROOT / "outputs/nir3/critical_chains_confirmed.json").read_text(
        encoding="utf8"))["chains"] if c["corpus"] == corpus_name]
    predictions = {}  # (model, combo, state_id) -> text of the answer on the minimal state (date pattern)
    for m in runs_by_model:
        with (ROOT / f"outputs/nir3/eval/runs/{corpus_name}/{m}/minimizations.jsonl").open(encoding="utf8") as lines:
            for line in lines:
                item = json.loads(line)
                if item["type"] == "min":
                    predictions[(m, item["combo"], item["minimal"]["state_id"])] = item["minimal"]["prediction"]["text"]
    texts = {(m, i): text for m in runs_by_model for i, text in runs_by_model[m]["texts"].items()}

    def observation(model, chain):
        a = transfer[chain["state_id"]]["answers"][model]
        s = source[model].get(chain["input_index"])
        return {n: (not a["correct"]) and strict(n, s, a["f1"]) for n in names}

    out = {"minimal": {"chains": len(minimal), "observations": 0, **{n: {"observations": 0, "chains": 0} for n in names}},
           "confirmed": {"chains": len(confirmed), "observations": 0, "small_drops": 0, "date_pattern": 0,
                         "small_drops_boundary_shift": 0,
                         **{n: {"observations": 0, "chains": 0, "interaction_fully_checked": 0} for n in names}}}
    for chain in minimal:
        flags = [observation(m, chain) for m in chain["found_by"]]
        out["minimal"]["observations"] += len(flags)
        for n in names:
            out["minimal"][n]["observations"] += sum(f[n] for f in flags)
            out["minimal"][n]["chains"] += any(f[n] for f in flags)
    divergence = {c["state_id"]: c["divergence"] for c in minimal}
    for chain in confirmed:
        flags = []
        for found in chain["found"]:
            model, combo = found.split("|", 1)
            flag = observation(model, chain)
            flags.append(flag)
            if not flag["V1"]:
                out["confirmed"]["small_drops"] += 1
                out["confirmed"]["small_drops_boundary_shift"] += divergence.get(chain["state_id"]) == "boundary_shift"
            text = predictions.get((model, combo, chain["state_id"]))
            out["confirmed"]["date_pattern"] += bool(text is not None and date_pattern(
                texts.get((model, chain["input_index"]), ""), text))
        out["confirmed"]["observations"] += len(flags)
        for n in names:
            hit = any(f[n] for f in flags)
            out["confirmed"][n]["observations"] += sum(f[n] for f in flags)
            out["confirmed"][n]["chains"] += hit
            out["confirmed"][n]["interaction_fully_checked"] += hit and chain["class"] == "interaction" and \
                bool(chain["fully_checked"])
    return out


def measure_nir3(output=MEASURE_NIR3, corpora=None, names=STRICT):
    """measure_nir3.json; V0 must reproduce Ц1 and Ц6 of outputs/nir3/reading.json, else SystemExit."""
    from unittest import mock
    from scripts import nir3_eval as e
    stored = json.loads((ROOT / "outputs/nir3/reading.json").read_text(encoding="utf8"))["corpora"]
    combos = (e.SETTINGS["main_combo"], e.SETTINGS["second_combo"])
    document = {"schema": "review2_measure_nir3", "task": task_of("Задача 4"),
                "definitions": {DEFINITIONS: digest((ROOT / DEFINITIONS).read_bytes())}, "corpora": {},
                "reproduced": {}}
    for corpus_name in corpora or e.EVAL:
        runs_by_model = {m: read_searches(e.RUNS / corpus_name / m / "searches.jsonl")
                         for m in e.SETTINGS["corpora"][corpus_name]["models"]}
        source_f1 = {m: source_of(rs) for m, rs in runs_by_model.items()}
        entry = {"s2_violations": {m: s2_shares(rs) for m, rs in runs_by_model.items()}, "c1": {}, "c6": {}}
        base = None
        for name in names:
            views = {str(e.RUNS / corpus_name / m / "searches.jsonl"): strict_view(rs, name)
                     for m, rs in runs_by_model.items()}
            with mock.patch.object(e, "compact_runs", lambda path: views[str(path)]):
                data = e.corpus_data(corpus_name)
            if base is None:
                base = data
            data["transfer"] = strict_transfer(data["transfer"], source_f1, name)
            c1 = json.loads(json.dumps({c: e.read_c1(data, c) for c in combos}, ensure_ascii=False, default=sorted))
            c6 = json.loads(json.dumps({c: e.read_c6(data, c) for c in combos}, ensure_ascii=False, default=sorted))
            if name == "V0":
                same_c1 = c1 == stored[corpus_name]["c1"]
                same_c6 = {c: {m: {k: p.get(k) for k in ("pairs", "transfers", "transfer_share", "baseline_share",
                                                          "difference")} for m, p in c6[c]["per_model"].items()}
                           == {m: {k: p.get(k) for k in ("pairs", "transfers", "transfer_share", "baseline_share",
                                                          "difference")}
                               for m, p in stored[corpus_name]["c6"][c]["per_model"].items()} for c in combos}
                document["reproduced"][corpus_name] = {"c1": same_c1, "c6": all(same_c6.values())}
            entry["c1"][name] = {c: {"verdict": r["corpus_verdict"],
                                     "per_model": {m: {k: p["protocol"][k] for k in ("questions", "a", "b",
                                                                                      "difference", "verdict")}
                                                   for m, p in r["per_model"].items()}} for c, r in c1.items()}
            entry["c6"][name] = {c: {"verdict": r["corpus_verdict"],
                                     "per_model": {m: {k: p.get(k) for k in ("pairs", "transfers", "transfer_share",
                                                                             "baseline_share", "difference",
                                                                             "verdict")}
                                                   for m, p in r["per_model"].items()}} for c, r in c6.items()}
        entry["chains"] = chains_strict(corpus_name, base, runs_by_model)
        document["corpora"][corpus_name] = entry
    totals = {}
    for corpus_name, entry in document["corpora"].items():
        for combo in combos:
            part = [s[combo] for s in entry["s2_violations"].values() if combo in s]
            totals[f"{corpus_name}|{combo}"] = {k: sum(p[k] for p in part) for k in part[0]}
    document["totals_s2"] = totals
    document["totals_confirmed"] = {
        k: sum(document["corpora"][c]["chains"]["confirmed"][k] if not isinstance(
            document["corpora"][c]["chains"]["confirmed"][k], dict) else 0 for c in document["corpora"])
        for k in ("chains", "observations", "small_drops", "date_pattern", "small_drops_boundary_shift")}
    failed = [c for c, r in document["reproduced"].items() if not all(r.values())]
    if failed:
        raise SystemExit(f"V0 does not reproduce Ц1 / Ц6 of outputs/nir3/reading.json: {document['reproduced']}")
    output.parent.mkdir(parents=True, exist_ok=True)
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


# ---- Задача 5: Ц1 — the actual spending and the comparison at equal spending (definitions (в), (з), (м)) -------------

C1_SPEND = OUTPUT / "c1_spend.json"
SIGN_LEVEL = 0.025
SIGN_BELOW = 10  # (з): the sign test is read beside the bootstrap when fewer discordant contexts


def spend(run, budget):
    """(в): the queries of a strategy on a question at the budget."""
    return min(run["queries"], budget)


def first_violation(run, budget):
    """(query index, depth) of the first violation within the budget, or None."""
    found = [(q, d) for q, d in zip(run["q"], run["d"]) if q <= budget]
    return min(found) if found else None


def sign_test(per_context, value):
    """(з): per_context {context: wins − losses}; the side of `value` (> 0 — the chain strategy, < 0 — S0, 0 — the
    larger side); p = P(X ≥ k), X ~ Bin(n; 0,5) over the n contexts that are not tied."""
    from math import comb
    plus = sum(v > 0 for v in per_context.values())
    minus = sum(v < 0 for v in per_context.values())
    n = plus + minus
    side = "chain" if value > 0 or (value == 0 and plus >= minus) else "S0"
    k = plus if side == "chain" else minus
    p = sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else 1.0
    shown = n > 0 and p <= SIGN_LEVEL
    verdict = ("above_0" if side == "chain" else "below_0") if shown else "not_shown"
    return {"for_chain": plus, "for_S0": minus, "discordant_contexts": n, "side": side, "p": round(p, 6),
            "verdict": verdict, "applies": n < SIGN_BELOW}


def c1_spend_model(data, combo, chain, model, budgets=(8, 16, 32, 64)):
    """The numbers of (в), (з), (м) for one model in one combo, every budget."""
    from scripts import nir3_eval as e
    cluster, boot = data["cluster"], data["boot"]
    runs_ = data["runs"][model]
    s0, other = runs_[(combo, "S0")], runs_[(combo, chain)]
    layer1 = {i: data["spaces"][i][combo]["layers"][0] for i in s0}
    chain_q = [i for i, r in s0.items() if r["searched"] and data["spaces"][i][combo]["layers"][1] > 0]
    out = {"chain_questions": len(chain_q), "budgets": {}}
    for budget in budgets:
        spends = {s: [spend(runs_[(combo, s)][i], budget) for i in chain_q] for s in ("S0", "S1", "S2", "S3", "S4")}
        protocol = e.share_comparison(boot, chain_q, cluster, lambda i: e.success(s0[i], budget),
                                      lambda i: e.success(other[i], budget))
        equal = e.share_comparison(boot, chain_q, cluster, lambda i: e.success(s0[i], budget),
                                   lambda i: e.success(other[i], spend(s0[i], budget)))
        wins = [i for i in chain_q if e.success(other[i], budget) and not e.success(s0[i], budget)]
        losses = [i for i in chain_q if e.success(s0[i], budget) and not e.success(other[i], budget)]
        per_context = defaultdict(int)
        for i in wins:
            per_context[cluster[i]] += 1
        for i in losses:
            per_context[cluster[i]] -= 1
        firsts = {i: first_violation(other[i], budget) for i in wins}
        n = len(chain_q)
        out["budgets"][str(budget)] = {
            "layer_1_below_budget": value_of(sum(layer1[i] < budget for i in chain_q), n),
            "mean_spend": {s: value_of(sum(v), n) for s, v in spends.items()},
            "s0_exhausts_budget": value_of(sum(spend(s0[i], budget) == budget for i in chain_q), n),
            "protocol": protocol, "equal_spend": equal,
            "wins": len(wins), "losses": len(losses),
            "wins_layer_1_clean_by_s0": sum(layer1[i] <= budget and not first_violation(s0[i], budget) for i in wins),
            "wins_first_depth": dict(sorted(Counter(str(firsts[i][1]) for i in wins).items())),
            "wins_layer_1_asked_first": (sum(firsts[i][0] > layer1[i] for i in wins) if chain == "S4" else None),
            "sign_test": sign_test(per_context, protocol["difference"]["value"] or 0)}
    return out


def value_of(num, den):
    return round(num / den, 4) if den else None


def c1_spend(output=C1_SPEND, corpora=None):
    """c1_spend.json; the protocol comparison of every model, combo and budget must equal outputs/nir3/reading.json."""
    from unittest import mock
    from nir3 import reading as nir3_reading
    from scripts import nir3_eval as e
    stored = json.loads((ROOT / "outputs/nir3/reading.json").read_text(encoding="utf8"))["corpora"]
    chains = {e.SETTINGS["main_combo"]: e.SETTINGS["reading"]["c1_best_chain_strategy"][e.SETTINGS["main_combo"]],
              e.SETTINGS["second_combo"]: e.SETTINGS["reading"]["c1_best_chain_strategy"][e.SETTINGS["second_combo"]]}
    main_budget = e.SETTINGS["reading"]["c1_budget"]
    document = {"schema": "review2_c1_spend", "task": task_of("Задача 5"),
                "definitions": {DEFINITIONS: digest((ROOT / DEFINITIONS).read_bytes())}, "chain_strategy": chains,
                "budget_of_c1": main_budget, "corpora": {}, "reproduced": {}, "summary": {}}
    mismatches = []
    for corpus_name in corpora or e.EVAL:
        views = {str(e.RUNS / corpus_name / m / "searches.jsonl"):
                 strict_view(read_searches(e.RUNS / corpus_name / m / "searches.jsonl"), "V0")
                 for m in e.SETTINGS["corpora"][corpus_name]["models"]}
        with mock.patch.object(e, "compact_runs", lambda path: views[str(path)]):
            data = e.corpus_data(corpus_name)
        entry = {}
        for combo, chain in chains.items():
            per_model = {m: c1_spend_model(data, combo, chain, m) for m in data["models"]}
            for m, part in per_model.items():
                published = stored[corpus_name]["c1"][combo]["per_model"][m]["comparisons"]
                for budget, numbers in part["budgets"].items():
                    ours = json.loads(json.dumps(numbers["protocol"]))
                    if {k: ours[k] for k in ("a", "b", "difference", "verdict")} != \
                            {k: published[f"{chain}|{budget}"][k] for k in ("a", "b", "difference", "verdict")}:
                        mismatches.append(f"{corpus_name}/{combo}/{m}/{budget}")
            equal_words = {m: p["budgets"][str(main_budget)]["equal_spend"]["verdict"] for m, p in per_model.items()}
            entry[combo] = {"chain_strategy": chain, "per_model": per_model,
                            "equal_spend_verdicts": equal_words,
                            "equal_spend_corpus_verdict": nir3_reading.majority(equal_words.values())}
            at = [p["budgets"][str(main_budget)] for p in per_model.values()]
            sign = [p["budgets"][str(main_budget)]["sign_test"] for p in per_model.values()]
            protocol_words = [b["protocol"]["verdict"] for b in at]
            document["summary"][f"{corpus_name}|{combo}"] = {
                "mean_spend_range": {s: [min(b["mean_spend"][s] for b in at), max(b["mean_spend"][s] for b in at)]
                                     for s in ("S0", chain)},
                "layer_1_below_budget_range": [min(b["layer_1_below_budget"] for b in at),
                                               max(b["layer_1_below_budget"] for b in at)],
                "s0_exhausts_budget_range": [min(b["s0_exhausts_budget"] for b in at),
                                             max(b["s0_exhausts_budget"] for b in at)],
                "wins": {m: p["budgets"][str(main_budget)]["wins"] for m, p in per_model.items()},
                "losses": {m: p["budgets"][str(main_budget)]["losses"] for m, p in per_model.items()},
                "wins_layer_1_clean_by_s0": sum(b["wins_layer_1_clean_by_s0"] for b in at),
                "equal_spend_range": [min(b["equal_spend"]["difference"]["value"] for b in at),
                                      max(b["equal_spend"]["difference"]["value"] for b in at)],
                "equal_spend_shown": sum(b["equal_spend"]["verdict"] in ("above_0", "below_0") for b in at),
                "protocol_shown": sum(v == "above_0" for v in protocol_words),
                "sign_test_applies": sum(s["applies"] for s in sign),
                "sign_test_shown_where_applies": sum(s["applies"] and s["verdict"] == "above_0" for s in sign),
                "bootstrap_shown_where_sign_applies": sum(s["applies"] and w == "above_0"
                                                          for s, w in zip(sign, protocol_words))}
        document["corpora"][corpus_name] = entry
    document["reproduced"] = not mismatches
    if mismatches:
        raise SystemExit(f"the protocol comparisons of Ц1 differ from outputs/nir3/reading.json: {mismatches}")
    output.parent.mkdir(parents=True, exist_ok=True)
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


# ---- Задача 6: Ц6 — the baseline of the same question and the labels (definitions (г), (н)) -------------------------

C6_CONTROLS = OUTPUT / "c6_controls.json"
NOT_LABELLED = "not_labelled"


def nir3_state_labels():
    """{(corpus, state_id): label} of the review of NIR-3: the prior labels of the key (already in the vocabulary of
    NIR-3) and the new labels of labels.jsonl by review item; an element without a label is absent."""
    from scripts import nir3_eval as e
    key = json.loads((e.REVIEW / "key.json").read_text(encoding="utf8"))
    new = e.read_labels(e.REVIEW, key)
    labels = {}
    for item in key["items"]:
        if item["prior"]:
            labels[(item["corpus"], item["state_id"])] = item["prior"][0]
        elif item["review_item"]:
            labels[(item["corpus"], item["state_id"])] = new[item["review_item"]][0]
    return labels


def c6_observations(data, runs_, combo, recipient, corpus_name, labels):
    """The observations of Ц6 of one recipient (the pairs of scripts/nir3_eval.py::read_c6) with the baseline of the
    same question (definitions (н)): asked and violated other states of the same depth, the undecidable case apart."""
    from scripts import nir3_eval as e
    chains = e.minimal_chains(data, combo)
    by_state = {t["state_id"]: t for t in data["transfer"]}
    s2 = runs_[(combo, "S2")]
    asked_depths = {int(d) for r in s2.values() if r["searched"] for d, k in r["by_depth"].items() if k}
    out, anomalies = [], 0
    for chain in chains.values():
        sources = chain["found_by"] - {recipient}
        answer = by_state[chain["state_id"]]["answers"].get(recipient)
        run = s2.get(chain["input_index"])
        if not sources or answer is None or run is None or not run["source_correct"] \
                or chain["length"] not in asked_depths:
            continue
        depth, violated = chain["length"], not answer["correct"]
        asked = int(run["by_depth"].get(str(depth), 0))
        hit = sum(d == depth for d in run["d"])
        own = chain["state_id"] in {s for s, d in zip(run["sid"], run["d"]) if d == depth}
        undecided = False
        if own:
            asked, hit = asked - 1, hit - 1
        elif run["complete"]:
            asked -= 1
            anomalies += violated  # a violated state of a space asked whole must be among the violations
        elif not violated:
            undecided = True
        for donor in sorted(sources):
            out.append({"context": chain["context_cluster"], "donor": donor, "violated": violated, "asked": asked,
                        "hit": hit, "asked_alt": asked - 1 if undecided else asked, "undecided": undecided,
                        "complete": run["complete"], "length": depth,
                        "label": labels.get((corpus_name, chain["state_id"]), NOT_LABELLED)})
    return out, anomalies


def question_comparison(boot, observations, alt=False):
    """Transfer against the baseline of the same question on the observations with other states (definitions (н))."""
    from nir3 import reading as r
    field = "asked_alt" if alt else "asked"
    kept = [o for o in observations if o[field] > 0]
    if not kept:
        return {"observations": 0, "verdict": "insufficient_data"}
    n = boot.vector((o["context"], 1.0) for o in kept)
    t = boot.vector((o["context"], float(o["violated"])) for o in kept)
    b = boot.vector((o["context"], o["hit"] / o[field]) for o in kept)
    base = {"value": r.value(b.sum(), n.sum()), "n": int(n.sum()), "events": float(b.sum()),
            "ci95": r.interval(boot.draws(b, n))}
    transfer = boot.ratio(t, n)
    difference = boot.paired(b, t, n)
    return {"observations": len(kept), "without_other_states": len(observations) - len(kept),
            "transfer": transfer, "question_baseline": base, "difference": difference,
            "verdict": r.share_verdict(base, transfer, difference, len(kept))}


def label_breakdown(observations):
    groups = {}
    for o in observations:
        g = groups.setdefault(o["label"], {"observations": 0, "transfers": 0})
        g["observations"] += 1
        g["transfers"] += o["violated"]
    for g in groups.values():
        g["share"] = value_of(g["transfers"], g["observations"])
    labelled = [o for o in observations if o["label"] != NOT_LABELLED and o["violated"]]
    return {"by_label": dict(sorted(groups.items())),
            "transfers_labelled": len(labelled),
            "transfers_from_defective_move": sum(o["label"] == "defective_move" for o in labelled),
            "share_from_defective_move": value_of(sum(o["label"] == "defective_move" for o in labelled),
                                                  len(labelled))}


def question_level(runs_by_model, combo, donor, recipient):
    """(г): P(the recipient violated on a question | the donor violated there) against P(the recipient violated)."""
    a, b = runs_by_model[donor][(combo, "S2")], runs_by_model[recipient][(combo, "S2")]
    questions = [i for i in b if i in a and a[i]["searched"] and b[i]["searched"] and b[i]["source_correct"]]
    donor_hit = [i for i in questions if a[i]["q"]]
    return {"questions": len(questions), "donor_violated": len(donor_hit),
            "p_recipient_given_donor": value_of(sum(bool(b[i]["q"]) for i in donor_hit), len(donor_hit)),
            "p_recipient": value_of(sum(bool(b[i]["q"]) for i in questions), len(questions))}


def c6_controls(output=C6_CONTROLS, corpora=None):
    """c6_controls.json; the protocol transfer and baseline of every recipient must equal outputs/nir3/reading.json."""
    from unittest import mock
    from nir3 import reading as r
    from scripts import nir3_eval as e
    stored = json.loads((ROOT / "outputs/nir3/reading.json").read_text(encoding="utf8"))["corpora"]
    combos = (e.SETTINGS["main_combo"], e.SETTINGS["second_combo"])
    labels = nir3_state_labels()
    document = {"schema": "review2_c6_controls", "task": task_of("Задача 6"),
                "definitions": {DEFINITIONS: digest((ROOT / DEFINITIONS).read_bytes())}, "corpora": {},
                "summary": {}}
    mismatches = []
    keys = ("pairs", "transfers", "transfer_share", "baseline_share", "difference")
    for corpus_name in corpora or e.EVAL:
        runs_by_model = {m: read_searches(e.RUNS / corpus_name / m / "searches.jsonl")
                         for m in e.SETTINGS["corpora"][corpus_name]["models"]}
        views = {str(e.RUNS / corpus_name / m / "searches.jsonl"): strict_view(rs, "V0")
                 for m, rs in runs_by_model.items()}
        with mock.patch.object(e, "compact_runs", lambda path: views[str(path)]):
            data = e.corpus_data(corpus_name)
        entry = {}
        for combo in combos:
            protocol = json.loads(json.dumps(e.read_c6(data, combo), default=sorted))
            published = stored[corpus_name]["c6"][combo]["per_model"]
            per_model, everyone, anomalies = {}, [], 0
            for recipient in data["models"]:
                if {k: protocol["per_model"][recipient].get(k) for k in keys} != \
                        {k: published[recipient].get(k) for k in keys}:
                    mismatches.append(f"{corpus_name}/{combo}/{recipient}")
                observations, wrong = c6_observations(data, runs_by_model[recipient], combo, recipient, corpus_name,
                                                      labels)
                anomalies += wrong
                everyone += observations
                per_model[recipient] = {
                    "protocol": {k: protocol["per_model"][recipient].get(k) for k in (*keys, "verdict")},
                    "question_baseline": question_comparison(data["boot"], observations),
                    "question_baseline_undecided_asked": question_comparison(data["boot"], observations, alt=True),
                    "undecided": sum(o["undecided"] for o in observations),
                    "space_complete": question_comparison(data["boot"], [o for o in observations if o["complete"]]),
                    "sound_only": question_comparison(data["boot"], [o for o in observations
                                                                     if o["label"] == "sound"]),
                    "defective_only": question_comparison(data["boot"], [o for o in observations
                                                                         if o["label"] == "defective_move"]),
                    "labels": label_breakdown(observations),
                    "question_level": {donor: question_level(runs_by_model, combo, donor, recipient)
                                       for donor in data["models"] if donor != recipient}}
            words = {name: {m: p[name]["verdict"] for m, p in per_model.items()}
                     for name in ("question_baseline", "question_baseline_undecided_asked", "space_complete",
                                  "sound_only", "defective_only")}
            entry[combo] = {"per_model": per_model, "all_recipients": question_comparison(data["boot"], everyone),
                            "all_recipients_labels": label_breakdown(everyone),
                            "corpus_verdicts": {"protocol": protocol["corpus_verdict"],
                                                **{name: r.majority(w.values()) for name, w in words.items()}},
                            "anomalies": anomalies}
            levels = [x for p in per_model.values() for x in p["question_level"].values()]
            document["summary"][f"{corpus_name}|{combo}"] = {
                "protocol": {"verdict": protocol["corpus_verdict"],
                             "shown": sum(p["protocol"]["verdict"] == "above_0" for p in per_model.values()),
                             "baseline_range": [min(p["protocol"]["baseline_share"] for p in per_model.values()),
                                                max(p["protocol"]["baseline_share"] for p in per_model.values())]},
                **{name: {"verdict": entry[combo]["corpus_verdicts"][name],
                          "shown": sum(v == "above_0" for v in w.values()),
                          "difference_range": [min(per_model[m][name]["difference"]["value"] for m in w
                                                   if per_model[m][name]["observations"]),
                                               max(per_model[m][name]["difference"]["value"] for m in w
                                                   if per_model[m][name]["observations"])]
                          if any(per_model[m][name]["observations"] for m in w) else None}
                   for name, w in words.items()},
                "question_baseline_range": [min(p["question_baseline"]["question_baseline"]["value"]
                                                for p in per_model.values()),
                                            max(p["question_baseline"]["question_baseline"]["value"]
                                                for p in per_model.values())],
                "all_recipients": {k: entry[combo]["all_recipients"][k] for k in ("question_baseline", "transfer",
                                                                                 "difference", "verdict")},
                "share_from_defective_move_range": [
                    min(p["labels"]["share_from_defective_move"] for p in per_model.values()
                        if p["labels"]["share_from_defective_move"] is not None),
                    max(p["labels"]["share_from_defective_move"] for p in per_model.values()
                        if p["labels"]["share_from_defective_move"] is not None)],
                "transfer_by_label_range": {
                    label: [min(p["labels"]["by_label"][label]["share"] for p in per_model.values()
                                if label in p["labels"]["by_label"]),
                            max(p["labels"]["by_label"][label]["share"] for p in per_model.values()
                                if label in p["labels"]["by_label"])]
                    for label in ("sound", "defective_move")},
                "question_level_range": {
                    "given_donor": [min(x["p_recipient_given_donor"] for x in levels
                                        if x["p_recipient_given_donor"] is not None),
                                    max(x["p_recipient_given_donor"] for x in levels
                                        if x["p_recipient_given_donor"] is not None)],
                    "recipient": [min(x["p_recipient"] for x in levels), max(x["p_recipient"] for x in levels)]},
                "undecided": sum(p["undecided"] for p in per_model.values()), "anomalies": anomalies}
        document["corpora"][corpus_name] = entry
    document["reproduced"] = not mismatches
    if mismatches:
        raise SystemExit(f"the transfer of Ц6 differs from outputs/nir3/reading.json: {mismatches}")
    output.parent.mkdir(parents=True, exist_ok=True)
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


# ---- Задача 7: Ц3 by strata, the rubric, the intervals of Horvitz–Thompson (definitions (д), (е), (ж)) --------------

C3_STRATA = OUTPUT / "c3_strata.json"
HT_INTERVALS = OUTPUT / "ht_intervals.json"
Z95 = 1.959963984540054
C3_SLICES = {"R1 / P-base": lambda o: o["mode"] == "R1" and o["profile"] == "P-base",
             "P-strict": lambda o: o["profile"] == "P-strict", "R1": lambda o: o["mode"] == "R1",
             "no DEFER step": lambda o: not o["defer"], "R2": lambda o: o["mode"] == "R2"}


def review_items(relabel_ambiguous_prior=False):
    """The labelled items of the review of NIR-3 with their weights, as scripts/nir3_eval.py::review builds them;
    (е): the prior labels of NIR-2 «ambiguous» read as «defective_move» when asked."""
    from scripts import nir3_eval as e
    key = json.loads((e.REVIEW / "key.json").read_text(encoding="utf8"))
    labels = e.read_labels(e.REVIEW, key)
    probability = {g: v["inclusion_probability"] for g, v in key["groups"].items()}
    labelled = []
    for item in key["items"]:
        if not item["selected"]:
            continue
        label, move = labels[item["review_item"]] if item["review_item"] else tuple(item["prior"][:2])
        if relabel_ambiguous_prior and not item["review_item"] and label == "ambiguous":
            label = "defective_move"
        labelled.append({**item, "label": label, "move": move, "weight": 1 / probability[item["group"]]})
    return key, labelled


def c3_observations(labelled):
    """The observations of Ц3 (pair minimal state, model of `found`) as scripts/nir3_eval.py::review."""
    return [{"context": i["context_cluster"], "corpus": i["corpus"], "length": i["length"],
             "mode": f.split("|")[1], "profile": f.split("|")[2], "model": f.split("|")[0],
             "defer": i["defer_step"], "label": i["label"], "weight": i["weight"]}
            for i in labelled for f in i["found"]]


def c3_comparisons(boot, observations):
    """The five comparisons of the protocol (scripts/nir3_eval.py::review), by its fa_compare."""
    from scripts import nir3_eval as e

    def pick(**want):
        return [o for o in observations if all(o[k] == v if not callable(v) else v(o[k]) for k, v in want.items())]
    return {"length >= 2 - length 1": e.fa_compare(boot, pick(length=1), pick(length=lambda x: x >= 2)),
            "P-strict - P-base": e.fa_compare(boot, pick(profile="P-base"), pick(profile="P-strict")),
            "P-wide - P-base": e.fa_compare(boot, pick(profile="P-base"), pick(profile="P-wide")),
            "DEFER step - no DEFER step (P-wide)": e.fa_compare(boot, pick(profile="P-wide", defer=False),
                                                                pick(profile="P-wide", defer=True)),
            "R2 - R1": e.fa_compare(boot, pick(mode="R1"), pick(mode="R2"))}


def standardized(boot, observations, bound="lower"):
    """(д): the mean of the differences (length ≥ 2 − length 1) of the strata mode × profile × DEFER step, weighted by
    the weights of the observations of length ≥ 2 in the stratum; in every resample with the weights of that resample."""
    import numpy as np
    from nir3 import reading as r
    from scripts import nir3_eval as e
    labels_ = e.FALSE_ALARM + (("ambiguous",) if bound == "upper" else ())
    layers = sorted({(o["mode"], o["profile"], o["defer"]) for o in observations})
    w = boot.weights
    points, draws, weights, kept, dropped = [], [], [], [], []
    for layer in layers:
        part = [o for o in observations if (o["mode"], o["profile"], o["defer"]) == layer]
        one, more = [o for o in part if o["length"] == 1], [o for o in part if o["length"] >= 2]
        if not one or not more:
            dropped.append("|".join(map(str, layer)))
            continue
        vec = {}
        for name, obs in (("1", one), ("2", more)):
            vec[name] = (boot.vector((o["context"], o["weight"] * (o["label"] in labels_)) for o in obs),
                         boot.vector((o["context"], o["weight"]) for o in obs))
        n1, d1 = vec["1"]
        n2, d2 = vec["2"]
        points.append(n2.sum() / d2.sum() - n1.sum() / d1.sum())
        weights.append(d2.sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            draws.append(((w @ n2) / (w @ d2) - (w @ n1) / (w @ d1), w @ d2))
        kept.append({"stratum": "|".join(map(str, layer)), "difference": round(float(points[-1]), r.DIGITS),
                     "weight_length_2_plus": round(float(weights[-1]), 2), "observations": [len(one), len(more)]})
    value = float(np.dot(points, weights) / np.sum(weights))
    diffs = np.array([d for d, _ in draws])
    ws = np.array([x for _, x in draws])
    finite = np.isfinite(diffs)
    with np.errstate(divide="ignore", invalid="ignore"):
        resampled = np.where(finite, diffs * ws, 0).sum(axis=0) / np.where(finite, ws, 0).sum(axis=0)
    return {"value": round(value, r.DIGITS), "ci95": r.interval(resampled), "strata": kept,
            "strata_left_out": dropped}


def weight_composition(observations):
    """(д): the share of the weight of the observations in R2 and in P-wide with a DEFER step, by length."""
    out = {}
    for name, part in (("length 1", [o for o in observations if o["length"] == 1]),
                       ("length >= 2", [o for o in observations if o["length"] >= 2])):
        total = sum(o["weight"] for o in part)
        out[name] = {"observations": len(part), "weight": round(total, 2),
                     "R2": value_of(sum(o["weight"] for o in part if o["mode"] == "R2"), total),
                     "P-wide with DEFER": value_of(sum(o["weight"] for o in part if o["profile"] == "P-wide"
                                                      and o["defer"]), total)}
    return out


def brief_comparison(found):
    return {"observations": found["observations"], "verdict": found["verdict"],
            **{bound: {"a": found[bound]["a"] and found[bound]["a"]["value"],
                       "b": found[bound]["b"] and found[bound]["b"]["value"],
                       "difference": found[bound]["difference"]} for bound in ("lower", "upper")}}


def c3_strata(output=C3_STRATA):
    """c3_strata.json; the five comparisons of the protocol must equal outputs/nir3/eval/review/reading.json."""
    from nir3 import reading as r
    from scripts import nir3_eval as e
    stored = json.loads((e.REVIEW / "reading.json").read_text(encoding="utf8"))["c3"]["comparisons"]
    key, labelled = review_items()
    boot = r.Bootstrap([i["context_cluster"] for i in key["items"]])
    observations = c3_observations(labelled)
    protocol = json.loads(json.dumps(c3_comparisons(boot, observations)))
    reproduced = protocol == stored
    if not reproduced:
        raise SystemExit("the comparisons of Ц3 differ from outputs/nir3/eval/review/reading.json")
    slices = {}
    for name, keep in C3_SLICES.items():
        part = [o for o in observations if keep(o)]
        slices[name] = brief_comparison(e.fa_compare(boot, [o for o in part if o["length"] == 1],
                                                     [o for o in part if o["length"] >= 2]))
    _, relabelled = review_items(relabel_ambiguous_prior=True)
    rubric = json.loads(json.dumps(c3_comparisons(boot, c3_observations(relabelled))))
    document = {"schema": "review2_c3_strata", "task": task_of("Задача 7"),
                "definitions": {DEFINITIONS: digest((ROOT / DEFINITIONS).read_bytes())}, "reproduced": reproduced,
                "protocol": {k: brief_comparison(v) for k, v in protocol.items()},
                "weight_composition": weight_composition(observations), "slices": slices,
                "standardized": {"lower": standardized(boot, observations, "lower"),
                                 "upper": standardized(boot, observations, "upper")},
                "rubric": {"relabelled_prior_ambiguous": sum(1 for a, b in zip(labelled, relabelled)
                                                            if a["label"] != b["label"]),
                           "observations_relabelled": sum(len(b["found"]) for a, b in zip(labelled, relabelled)
                                                          if a["label"] != b["label"]),
                           "comparisons": {k: brief_comparison(v) for k, v in rubric.items()}}}
    output.parent.mkdir(parents=True, exist_ok=True)
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def stratified_total(strata, y):
    """(ж): Σ N_g ȳ_g and its variance Σ N_g² (1 − n_g / N_g) s_g² / n_g; strata = [(N_g, [element])]."""
    total = variance = 0.0
    for size, elements in strata:
        values = [float(y(e)) for e in elements]
        n = len(values)
        mean = sum(values) / n
        s2 = sum((v - mean) ** 2 for v in values) / (n - 1) if n > 1 else 0.0
        total += size * mean
        variance += size ** 2 * (1 - n / size) * s2 / n
    return total, variance


def strata_bootstrap(strata, ys, count=10000, seed=20260924):
    """(ж): totals of every y over `count` resamples with replacement inside every stratum -> {name: draws}."""
    import numpy as np
    rng = np.random.default_rng(seed)
    out = {name: np.zeros(count) for name in ys}
    for size, elements in strata:
        n = len(elements)
        index = rng.integers(0, n, size=(count, n))
        for name, y in ys.items():
            values = np.array([float(y(e)) for e in elements])
            out[name] += size * values[index].mean(axis=1)
    return out


def ht_intervals(output=HT_INTERVALS):
    """ht_intervals.json; the totals must equal the estimates of outputs/nir3/conclusions.json (confirmed)."""
    import numpy as np
    from scripts import nir3_eval as e
    key, labelled = review_items()
    population = len(key["items"])
    by_group = defaultdict(list)
    for item in labelled:
        by_group[item["group"]].append(item)
    strata = [(g["items"], by_group[name]) for name, g in sorted(key["groups"].items())]
    if any(len(elements) != g["selected"] for (size, elements), g in zip(strata, [key["groups"][n]
                                                                                  for n in sorted(key["groups"])])):
        raise SystemExit("a selected element without its label")
    sound = lambda i: i["label"] == "sound"
    lower = lambda i: i["label"] in e.FALSE_ALARM
    upper = lambda i: i["label"] in e.FALSE_ALARM + ("ambiguous",)
    domains = {"all": lambda i: True, "length 1": lambda i: i["length"] == 1, "length 2": lambda i: i["length"] == 2,
               "length >= 3": lambda i: i["length"] >= 3,
               "interaction fully checked": lambda i: i["class"] == "interaction" and bool(i["fully_checked"]),
               **{f"corpus {c}": (lambda i, c=c: i["corpus"] == c) for c in e.EVAL}}
    ys = {}
    for name, inside in domains.items():
        ys[f"{name}|elements"] = lambda i, inside=inside: inside(i)
        ys[f"{name}|sound"] = lambda i, inside=inside: inside(i) and sound(i)
        ys[f"{name}|false_alarm_lower"] = lambda i, inside=inside: inside(i) and lower(i)
        ys[f"{name}|false_alarm_upper"] = lambda i, inside=inside: inside(i) and upper(i)
    boot = strata_bootstrap(strata, ys)
    estimates = {}
    for name, y in ys.items():
        total, variance = stratified_total(strata, y)
        se = variance ** 0.5
        low, high = np.percentile(boot[name], [2.5, 97.5])
        estimates[name] = {"total": round(total, 1), "se": round(se, 2),
                           "ci95": [round(total - Z95 * se, 1), round(total + Z95 * se, 1)],
                           "ci95_bootstrap_in_strata": [round(float(low), 1), round(float(high), 1)]}
    shares = {}
    for bound in ("lower", "upper"):
        total, variance = stratified_total(strata, lower if bound == "lower" else upper)
        se = variance ** 0.5 / population
        draws = boot[f"all|false_alarm_{bound}"] / population
        low, high = np.percentile(draws, [2.5, 97.5])
        shares[bound] = {"value": round(total / population, 4), "se": round(se, 4),
                         "ci95": [round(total / population - Z95 * se, 4), round(total / population + Z95 * se, 4)],
                         "ci95_bootstrap_in_strata": [round(float(low), 4), round(float(high), 4)]}
    stored = json.loads((ROOT / "outputs/nir3/conclusions.json").read_text(encoding="utf8"))["confirmed"]
    expected = {"all|sound": stored["all"]["estimated_sound"],
                "length 1|sound": stored["by_length"]["1"]["estimated_sound"],
                "length 2|sound": stored["by_length"]["2"]["estimated_sound"],
                "length >= 3|sound": round(sum(v["estimated_sound"] for k, v in stored["by_length"].items()
                                               if int(k) >= 3), 1),
                "interaction fully checked|sound": stored["interaction_fully_checked"]["estimated_sound"],
                **{f"corpus {c}|sound": stored["by_corpus"][c]["estimated_sound"] for c in e.EVAL}}
    reproduced = all(abs(estimates[k]["total"] - v) <= 0.1 for k, v in expected.items()) and \
        shares["lower"]["value"] == stored["all"]["false_alarm_share_lower"]
    if not reproduced:
        raise SystemExit(f"the estimates differ from outputs/nir3/conclusions.json: "
                         f"{ {k: (estimates[k]['total'], v) for k, v in expected.items()} }")
    document = {"schema": "review2_ht_intervals", "task": task_of("Задача 7"),
                "definitions": {DEFINITIONS: digest((ROOT / DEFINITIONS).read_bytes())}, "population": population,
                "strata": len(strata), "labelled": len(labelled), "reproduced": reproduced,
                "bootstrap": {"resamples": 10000, "seed": 20260924}, "estimates": estimates,
                "false_alarm_share": shares,
                "note": "the uncertainty of the labels themselves is not in the intervals"}
    output.parent.mkdir(parents=True, exist_ok=True)
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


# ---- Задача 8: small numbers — the calibration of the percentile bootstrap, the power of П1 (definitions (и), (к), (о))

SMALL_NUMBERS = OUTPUT / "small_numbers.json"
SIMULATION_SEED = 20261011
REPEATS = 1000
FIELDS = ("family", "position")
ZERO_SIDE, EVENTS_SIDE = 1, 5  # (о): 0–1 violations against at least 5


def zero_group(a, b):
    """(о): one side has 0–1 violations, the other at least 5."""
    return (a <= ZERO_SIDE and b >= EVENTS_SIDE) or (b <= ZERO_SIDE and a >= EVENTS_SIDE)


def word(low, high, low_data):
    """nir2/reading.py::verdict on a rounded interval."""
    if low_data:
        return "insufficient_data"
    return "above_0" if low > 0 else "below_0" if high < 0 else "not_shown"


class Structure:
    """The records of one model on one corpus with a correct source (by the rule of a variant): their contexts and
    groups; the resampling matrix of the corpus (as nir2/reading.py::load builds it)."""

    def __init__(self, corpus, records):
        import numpy as np
        self.n = len(corpus.contexts)
        rows = [r for r in records if r["source_correct"]]
        self.context = np.array([corpus.position[r["context_cluster"]] for r in rows], dtype=np.int64)
        self.violated = np.array([bool(r["violation"]) for r in rows])
        self.p = float(self.violated.mean()) if len(rows) else 0.0
        self.groups = []  # (field, value, member mask)
        for field in FIELDS:
            for value in sorted({r[field] for r in records}):
                self.groups.append((field, value, np.array([r[field] == value for r in rows], dtype=bool)))
        self.den = np.stack([np.bincount(self.context[m], minlength=self.n) for _, _, m in self.groups], axis=1)
        self.sizes = self.den.sum(axis=0)
        self.pairs = [(i, j) for i in range(len(self.groups)) for j in range(i + 1, len(self.groups))
                      if self.groups[i][0] == self.groups[j][0]]

    def name(self, k):
        return f"{self.groups[k][0]}:{self.groups[k][1]}"

    def counts(self, violated):
        return [int(violated[m].sum()) for _, _, m in self.groups]


def compare_all(weights, structure, violated, wd):
    """Every pair of the structure on one outcome vector: (verdicts, low, high, coverage of the shares at p)."""
    import numpy as np
    from nir2 import metrics
    num = np.stack([np.bincount(structure.context[m & violated], minlength=structure.n)
                    for _, _, m in structure.groups], axis=1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        shares = (weights @ num) / wd
    low_data = structure.sizes < metrics.LOW_DATA
    i, j = (np.array(x) for x in zip(*structure.pairs))
    diffs = shares[:, i] - shares[:, j]
    bounds = np.round(np.nanpercentile(diffs, [2.5, 97.5], axis=0), metrics.DIGITS)
    verdicts = ["no_data" if not structure.sizes[a] or not structure.sizes[b]  # a group without a correct source
                else word(bounds[0, k], bounds[1, k], low_data[a] or low_data[b])
                for k, (a, b) in enumerate(structure.pairs)]
    cover = np.round(np.nanpercentile(shares, [2.5, 97.5], axis=0), metrics.DIGITS)
    covered = (cover[0] <= structure.p) & (structure.p <= cover[1])
    return verdicts, covered


def simulate(corpus, structures, repeats=REPEATS, seed=SIMULATION_SEED):
    """(к), (о): the null hypothesis on the real structure of every model of a corpus, `repeats` repeats; the same
    resampling matrix and the reading rule; per pair the shares of «shown», the zero-group case apart; the majority."""
    import numpy as np
    from nir2 import reading
    rng = np.random.default_rng(seed)
    weights = corpus.weights.astype(float)
    wd = {m: weights @ s.den.astype(float) for m, s in structures.items()}
    out = {m: {"p": round(s.p, 4), "records": int(len(s.context)),
               "pairs": {f"{s.name(a)} - {s.name(b)}": {"sizes": [int(s.sizes[a]), int(s.sizes[b])], "above": 0,
                                                        "below": 0, "zero_group": 0, "zero_group_shown": 0,
                                                        "other": 0, "other_shown": 0}
                         for a, b in s.pairs},
               "coverage": [0] * len(s.groups)} for m, s in structures.items()}
    majority = Counter()
    any_majority = 0
    for _ in range(repeats):
        votes = defaultdict(Counter)
        for m, s in structures.items():
            violated = rng.random(len(s.context)) < s.p
            verdicts, covered = compare_all(weights, s, violated, wd[m])
            counts = s.counts(violated)
            for (a, b), verdict in zip(s.pairs, verdicts):
                entry = out[m]["pairs"][f"{s.name(a)} - {s.name(b)}"]
                shown = verdict in ("above_0", "below_0")
                entry["above"] += verdict == "above_0"
                entry["below"] += verdict == "below_0"
                kind = "zero_group" if zero_group(counts[a], counts[b]) else "other"
                entry[kind] += 1
                entry[f"{kind}_shown"] += shown
                if shown:
                    votes[f"{s.name(a)} - {s.name(b)}"][verdict] += 1
            for k, c in enumerate(covered):
                out[m]["coverage"][k] += bool(c)
        passed = [pair for pair, v in votes.items() if max(v.values()) >= reading.MAJORITY]
        majority.update(passed)
        any_majority += bool(passed)
    for m, s in structures.items():
        for entry in out[m]["pairs"].values():
            entry["shown_share"] = round((entry["above"] + entry["below"]) / repeats, 4)
        out[m]["coverage"] = {s.name(k): round(c / repeats, 4) for k, c in enumerate(out[m]["coverage"])}
        out[m]["group_sizes"] = {s.name(k): int(size) for k, size in enumerate(s.sizes)}
    zero = sum(e["zero_group"] for m in out for e in out[m]["pairs"].values())
    zero_shown = sum(e["zero_group_shown"] for m in out for e in out[m]["pairs"].values())
    other = sum(e["other"] for m in out for e in out[m]["pairs"].values())
    other_shown = sum(e["other_shown"] for m in out for e in out[m]["pairs"].values())
    return {"repeats": repeats, "seed": seed, "models": out,
            "majority": {pair: round(c / repeats, 4) for pair, c in sorted(majority.items())},
            "any_pair_majority": round(any_majority / repeats, 4),
            "zero_group": {"instances": zero, "shown": zero_shown, "shown_share": value_of(zero_shown, zero),
                           "other_instances": other, "other_shown": other_shown,
                           "other_shown_share": value_of(other_shown, other)}}


def same_words(corpus, records_by_model, structures):
    """The vectorised reading of compare_all on the real outcomes gives the words of nir2/reading.py::compare."""
    from nir2 import reading
    weights = corpus.weights.astype(float)
    words = {field: reading.compare(corpus, records_by_model, field)["pairs"] for field in FIELDS}
    for m, s in structures.items():
        verdicts, _ = compare_all(weights, s, s.violated, weights @ s.den.astype(float))
        for (a, b), verdict in zip(s.pairs, verdicts):
            field = s.groups[a][0]
            expected = words[field][f"{s.groups[a][1]} - {s.groups[b][1]}"]["models"][m]["verdict"]
            if verdict != expected:
                return False
    return True


def b1_on_zero_groups(corpus, records_by_model):
    """(о): the pairs of В1 that pass the majority rule (nir2/reading.py::compare) and their models with the difference
    above 0, the zero-group case marked by the violations of the records."""
    from nir2 import reading
    out = {}
    for field in FIELDS:
        found = reading.compare(corpus, records_by_model, field)
        for pair, data in found["pairs"].items():
            if data["reading"] == "not shown by the majority":
                continue
            f, g = pair.split(" - ")
            side = data["above_0"] if len(data["above_0"]) >= reading.MAJORITY else data["below_0"]
            models = {}
            for m in side:
                a = found["groups"][m][f]["violations"]
                b = found["groups"][m][g]["violations"]
                models[m] = {"violations": [a, b], "zero_group": zero_group(a, b)}
            without = sum(not v["zero_group"] for v in models.values())
            out[f"{field}: {pair}"] = {"reading": data["reading"], "models": models,
                                       "holds_only_on_zero_groups": without < reading.MAJORITY}
    return out


def power_two_shares(p1, n1, p2, n2, z=Z95):
    """(и): the power of the two-sided z test of two shares at the level 0,05 (normal approximation)."""
    from statistics import NormalDist
    pooled = (p1 * n1 + p2 * n2) / (n1 + n2)
    se0 = (pooled * (1 - pooled) * (1 / n1 + 1 / n2)) ** 0.5
    se1 = (p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2) ** 0.5
    delta = abs(p1 - p2)
    phi = NormalDist().cdf
    return phi((delta - z * se0) / se1) + phi((-delta - z * se0) / se1)


def power_p1():
    """(и): the power of П1 at the observed shares, at the expected differences of the protocol, and the number of
    observations per profile (equal) for the power 0,8 at the observed shares."""
    p1 = json.loads((ROOT / "outputs/nir4/eval/reading.json").read_text(encoding="utf8"))["p1"]["lower"]
    base, strict = p1["a"], p1["b"]  # a — P-base, b — P-strict (difference P-strict − P-base)
    out = {"P-base": {"share": base["value"], "observations": base["n"]},
           "P-strict": {"share": strict["value"], "observations": strict["n"]},
           "observed": round(power_two_shares(base["value"], base["n"], strict["value"], strict["n"]), 4),
           "expected": {}}
    for delta in (-0.005, -0.009):
        out["expected"][str(delta)] = round(power_two_shares(base["value"], base["n"], base["value"] + delta,
                                                             strict["n"]), 4)
    n = 2
    while power_two_shares(base["value"], n, strict["value"], n) < 0.8:
        n += 1
    out["observations_per_profile_for_0_8"] = n
    return out


def small_numbers(output=SMALL_NUMBERS, repeats=REPEATS, variants_=("V0", "V1", "V3", "V4", "V5", "V6")):
    """small_numbers.json: (к) — V0 on both corpora; (о) — the zero groups of В1 and their calibration on eval under
    V0, V1, V3–V6; (и) — the power of П1."""
    from nir2 import metrics, reading
    from scripts import nir2_eval as ev
    paths = [f"outputs/nir2/eval/suites/{c}/{s}/suite.jsonl" for c in ("sberquad_val_eval", "xquad_ru")
             for s in ("S2", "S3")]
    index = full_index(paths)
    document = {"schema": "review2_small_numbers", "task": task_of("Задача 8"),
                "definitions": {DEFINITIONS: digest((ROOT / DEFINITIONS).read_bytes())}, "repeats": repeats,
                "calibration": {}, "b1_zero_groups": {}, "small_sides": {}}
    for name in variants_:
        with Variant(name, index):
            corpora = reading.load(ev.named_runs())
        for corpus_name, (corpus, kept) in corpora.items():
            if name != "V0" and corpus_name != ev.MAIN:
                continue
            s2 = reading.layer_records(kept, "S2")
            if name != "V0" or corpus_name == ev.MAIN:
                document["b1_zero_groups"].setdefault(name, b1_on_zero_groups(corpus, s2) if corpus_name == ev.MAIN
                                                      else {})
            if name == "V0":
                small = {}
                for m, records in s2.items():
                    for field in FIELDS:
                        for v in sorted({r[field] for r in records}):
                            k = sum(r["violation"] for r in records if r[field] == v)
                            small[f"{m}|{field}:{v}"] = k
                document["small_sides"][corpus_name] = {
                    "groups": len(small), "below_5": sum(k < 5 for k in small.values()),
                    "zero": sum(k == 0 for k in small.values()),
                    "groups_below_5": sorted(g for g, k in small.items() if k < 5)}
            structures = {m: Structure(corpus, records) for m, records in s2.items()}
            if name == "V0":
                document.setdefault("reproduced", {})[corpus_name] = same_words(corpus, s2, structures)
                if not document["reproduced"][corpus_name]:
                    raise SystemExit(f"{corpus_name}: the vectorised reading differs from nir2/reading.py::compare")
            document["calibration"][f"{name}|{corpus_name}"] = simulate(corpus, structures, repeats)
    document["power_p1"] = power_p1()
    output.parent.mkdir(parents=True, exist_ok=True)
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def small_numbers_summary(document):
    """The numbers to compare with SECOND_REVIEW.md §5а, §5г and the counts of (о)."""
    v0 = document["calibration"]["V0|sberquad_val_eval"]["models"]
    named = ("family:argument_group_move - family:place_group_move", "family:place_group_move - family:time_group_move",
             "position:before_predicate_block - position:sentence_start",
             "position:before_head - position:sentence_start")
    out = {"mbert_squad1": {k: v0["mbert_squad1"]["pairs"][k]["shown_share"] for k in named
                            if k in v0["mbert_squad1"]["pairs"]},
           "shown_share_range": {m: [min(e["shown_share"] for e in d["pairs"].values()),
                                     max(e["shown_share"] for e in d["pairs"].values())] for m, d in v0.items()},
           "coverage_range_readable_groups": {  # groups with at least LOW_DATA tests with a correct source
               m: [min(c for g, c in d["coverage"].items() if d["group_sizes"][g] >= 20),
                   max(c for g, c in d["coverage"].items() if d["group_sizes"][g] >= 20)] for m, d in v0.items()},
           "xquad_majority": document["calibration"]["V0|xquad_ru"]["majority"],
           "xquad_any_pair_majority": document["calibration"]["V0|xquad_ru"]["any_pair_majority"],
           "small_sides": {c: {k: v for k, v in s.items() if k != "groups_below_5"}
                           for c, s in document["small_sides"].items()},
           "zero_group": {name: {**document["calibration"][f"{name}|sberquad_val_eval"]["zero_group"],
                                 "any_pair_majority": document["calibration"][f"{name}|sberquad_val_eval"][
                                     "any_pair_majority"]}
                          for name in ("V0", "V1", "V3", "V4", "V5", "V6")
                          if f"{name}|sberquad_val_eval" in document["calibration"]},
           "b1_pairs": {name: {pair: d["holds_only_on_zero_groups"] for pair, d in pairs.items()}
                        for name, pairs in document["b1_zero_groups"].items()},
           "power_p1": document["power_p1"]}
    return out


# ---- Задача 9: the scan of the integrity of words (research/method.md §20) ------------------------------------------

WORD_INTEGRITY_SCAN = OUTPUT / "word_integrity_scan.json"
SCAN_CATEGORIES = (("main_experiment", "outputs/main_experiment/"),
                   ("nir2_s2", ("outputs/nir2/eval/gen/", "outputs/nir2/extension/gen/")),
                   ("nir3", "outputs/nir3/"), ("nir4", "outputs/nir4/"), ("demonstration", "outputs/generator/"))


def scan_category(path):
    for name, prefixes in SCAN_CATEGORIES:
        if path.startswith(prefixes):
            if name == "nir2_s2" and "/S2/" not in path:
                break
            return name
    return "other"


def empty_counts():
    return {"files": 0, "records": 0, "chain_states": 0, "step_certificates": 0, "records_failed": 0,
            "failures": {rule: 0 for rule in ("W0", "W1", "W2", "W3", "W4")}}


def scan_export_file(path, counts):
    """Every qa_handoff record of a JSONL file checked by scripts/check_word_integrity.py::record_failures."""
    from scripts import check_word_integrity as words_
    counts["files"] += 1
    failed_lines = []
    with open(path, encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("schema") != "qa_handoff":  # an export of the format before qa_handoff (counted apart)
                counts["not_qa_handoff"] = counts.get("not_qa_handoff", 0) + 1
                continue
            counts["records"] += 1
            if record.get("chain"):
                counts["chain_states"] += 1
                counts["step_certificates"] += len(record["chain"]["moves"])
            failed = words_.record_failures(record)
            if failed:
                counts["records_failed"] += 1
                failed_lines.append(number)
                for rule, _ in failed:
                    counts["failures"][rule] += 1
    return failed_lines


SAMPLE_REVIEW = 20  # decision of the user 12.10.2026: the failures without the code group_punctuation looked at


def word_bag(text):
    from scripts import check_word_integrity as words_
    return Counter(text[a:b].lower() for a, b in words_.words(text))


def scan_space_moves(directory, counts, sample):
    """The moves of the source of the stored spaces of NIR-3 (every combo, distinct moves per question), by the decision
    of the generator; the reason codes of the failed moves; the first SAMPLE_REVIEW failures without the code
    group_punctuation classified by whether the words of the text changed (a real defect of the text) or not (a false
    alarm of the check)."""
    import pickle
    import zlib
    from scripts import check_word_integrity as words_, nir3_eval  # noqa: F401  (the classes of the pickled spaces)
    failed_where = []
    by_status = counts.setdefault("by_decision", {})
    codes = counts.setdefault("failed_reason_codes", Counter())
    for path in sorted(Path(directory).glob("*.pkl.z"), key=lambda p: int(p.name.split(".")[0])):
        spaces_ = pickle.loads(zlib.decompress(path.read_bytes()))
        counts["files"] += 1
        seen = set()
        for space in spaces_.values():
            source = space.source["context"]
            for move in space.source_moves:
                if move["move_id"] in seen:
                    continue
                seen.add(move["move_id"])
                counts["records"] += 1
                status = move["decision"]["status"]
                part = by_status.setdefault(status, {"moves": 0, "failed": 0, "W1": 0, "W2": 0, "W3": 0, "W4": 0})
                part["moves"] += 1
                certificate = {k: move[k] for k in ("character_map", "capitalization_changes", "punctuation_changes")
                               if k in move}
                failed = words_.certificate_failures(source, move["context"], certificate, [move["family"]])
                if failed:
                    counts["records_failed"] += 1
                    part["failed"] += 1
                    failed_where.append(f"{path.name}:{move['move_id'][:12]}")
                    codes.update(move["decision"]["reason_codes"])
                    for rule in failed:
                        counts["failures"][rule] += 1
                        part[rule] += 1
                    if "group_punctuation" not in move["decision"]["reason_codes"] and \
                            len(sample) < SAMPLE_REVIEW:
                        sample.append({"move": move["move_id"][:12], "status": status, "rules": failed,
                                       "words_changed": word_bag(source) != word_bag(move["context"])})
    return failed_where


def word_integrity_scan(output=WORD_INTEGRITY_SCAN):
    """word_integrity_scan.json: every saved export (*.allowed.jsonl) and chain state (states.jsonl,
    minimal_states.jsonl) under outputs/ and the moves of the stored spaces of NIR-3; counts only."""
    files = sorted({p for pattern in ("**/*.allowed.jsonl", "**/states.jsonl", "**/minimal_states.jsonl")
                    for p in (ROOT / "outputs").glob(pattern) if p.is_file()})
    categories = defaultdict(empty_counts)
    failures = {}
    for path in files:
        relative = path.relative_to(ROOT).as_posix()
        lines = scan_export_file(path, categories[scan_category(relative)])
        if lines:
            failures[relative] = lines[:20]
    sample = []
    for corpus_dir in sorted((ROOT / "outputs/nir3/eval/runs/spaces").iterdir()):
        where = scan_space_moves(corpus_dir, categories["nir3_space_moves"], sample)
        if where:
            failures[corpus_dir.relative_to(ROOT).as_posix()] = where[:20]
    moves = categories["nir3_space_moves"]
    moves["failed_reason_codes"] = dict(moves["failed_reason_codes"].most_common())
    main = categories["main_experiment"]
    exports_states = {k: v for k, v in categories.items() if k != "nir3_space_moves"}
    document = {"schema": "review2_word_integrity_scan", "task": task_of("Задача 9"),
                "checker": {"scripts/check_word_integrity.py": digest((ROOT / "scripts/check_word_integrity.py")
                                                                      .read_bytes())},
                "definitions": "research/method.md §20", "files_scanned": len(files),
                "categories": dict(sorted(categories.items())),
                "totals": {"records": sum(c["records"] for c in exports_states.values()),
                           "step_certificates": sum(c["step_certificates"] for c in exports_states.values()),
                           "records_failed": sum(c["records_failed"] for c in exports_states.values()),
                           "main_experiment_allow": main["records"]},
                "space_moves": {"moves": moves["records"], "failed": moves["records_failed"],
                                "by_decision": moves["by_decision"],
                                "admitted_failed": sum(v["failed"] for k, v in moves["by_decision"].items()
                                                       if k != "REJECT")},
                "rejected_sample_review": {
                    "decision": "user, 12.10.2026: up to 20 failures without the code group_punctuation",
                    "reviewed": len(sample), "real_text_defect": sum(s["words_changed"] for s in sample),
                    "false_alarm": sum(not s["words_changed"] for s in sample),
                    "criterion": "a real defect of the text when the multiset of the words (lower case) of the text "
                                 "after the move differs from that of the source; independent: false",
                    "independent": False, "items": sample},
                "failed_at": failures}
    output.parent.mkdir(parents=True, exist_ok=True)
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


# ---- Задача 10: the integrity of words in the pipeline and in the certification of chains --------------------------

WORD_INTEGRITY_EQUIVALENCE = OUTPUT / "word_integrity_equivalence.json"
EQUIVALENCE_RUN = "outputs/nir4/review2/equivalence_run"  # the run of the code with the check (.gitignore)
EQUIVALENCE_BEFORE = "outputs/nir4/review2/equivalence_before"  # the same run of the code before it (.gitignore)
BEFORE_COMMIT = "aa5b6e7"  # HEAD when the run before the check was made: the code of Задача 9
RUN_EXPORTS = ("generate/run.allowed.jsonl", "search/states.jsonl", "minimize/minimal_states.jsonl")


def run_equivalence(directory):
    """The stages generate … minimize of the equivalence run of Задача 6 of semester 4 into `directory`
    (scripts/review_fixes.py::run_equivalence: the loading of a model refused, every answer from the prediction cache)."""
    previous = review_fixes.EQUIVALENCE_RUN
    review_fixes.EQUIVALENCE_RUN = directory
    try:
        return review_fixes.run_equivalence()
    finally:
        review_fixes.EQUIVALENCE_RUN = previous


def relocated(before, target, old, new):
    """A copy of the run directory `before` in `target` with the name of the run directory `old` replaced by `new`: two
    runs of the same settings differ only by the directory, which the records name (settings.json, stage.json, run.json,
    suite.json, suite.jsonl). The name is replaced in every file, and the SHA-256 of every file so changed is replaced by
    its new one wherever a record holds it, until nothing changes. -> the number of files changed."""
    import shutil
    old, new = old.encode(), new.encode()
    shutil.copytree(before, target)
    swapped, changed = {}, set()
    while True:
        moved = False
        for path in sorted(p for p in Path(target).rglob("*") if p.is_file()):
            data = path.read_bytes()
            text = data.replace(old, new)
            for a, b in swapped.items():
                text = text.replace(a, b)
            if text != data:
                path.write_bytes(text)
                swapped[digest(data).encode()] = digest(text).encode()
                changed.add(path)
                moved = True
        if not moved:
            return len(changed)


def run_exports_checked(directory):
    """The integrity of words (scripts/check_word_integrity.py::consume) of the export and the states of a run."""
    from scripts import check_word_integrity as words_
    found = {}
    for name in RUN_EXPORTS:
        summary = words_.consume(Path(directory) / name)
        found[name] = {k: summary[k] for k in ("records", "chain_states", "certificates", "records_failed")}
    return found


def space_file_states(path):
    """({combo: counts}, [failed states]) of one file of the stored spaces of NIR-3: every state (the representatives
    of S(D) of every combo, the source excluded) checked by scripts/check_word_integrity.py::validate on its export, as
    nir3/chain.py::checks does with the check. A failed state: its id, depth, the rules, whether the words of its text
    differ from those of the source (word_bag) and the decision of the generator of its failed steps; no text."""
    import pickle
    import zlib
    from scripts import check_word_integrity as words_, nir3_eval  # noqa: F401  (the classes of the pickled spaces)
    path = Path(path)
    counts, failed = {}, []
    for combo, space in pickle.loads(zlib.decompress(path.read_bytes())).items():
        part = counts.setdefault(combo, {"questions": 0, "states": 0, "steps": 0, "failed": 0})
        part["questions"] += 1
        for state in space.representative.values():
            if not state.moves:
                continue
            part["states"] += 1
            part["steps"] += len(state.moves)
            record = state.export()
            try:
                words_.validate(record)
            except (ValueError, KeyError, TypeError, IndexError):
                part["failed"] += 1
                rules = words_.record_failures(record)
                moves = sorted(state.moves, key=lambda m: m["step"])
                steps = [moves[int(where.split()[1]) - 1] for _, where in rules if where != "composite"]
                failed.append({"corpus": path.parent.name, "input_index": int(path.name.split(".")[0]),
                               "combo": combo, "state_id": state.state_id, "depth": state.depth,
                               "rules": sorted({f"{rule} {where}" for rule, where in rules}),
                               "words_changed": word_bag(state.source["context"]) != word_bag(state.context),
                               "failed_steps": sorted({f"{m['family']} {m['generator_status']} "
                                                       f"{'/'.join(m['reason_codes'])}" for m in steps})})
    return counts, failed


def space_states(directory=None, workers=None):
    """space_file_states over every file of the stored spaces of NIR-3 (processes in parallel); counts by corpus and
    combo, the failed states in the order of the files."""
    from concurrent.futures import ProcessPoolExecutor
    directory = Path(directory or review_fixes.SPACES)
    paths = [p for corpus_dir in sorted(p for p in directory.iterdir() if p.is_dir())
             for p in sorted(corpus_dir.glob("*.pkl.z"), key=lambda p: int(p.name.split(".")[0]))]
    counts, failed = {}, []
    with ProcessPoolExecutor(workers) as pool:
        for path, (found, states) in zip(paths, pool.map(space_file_states, paths, chunksize=20)):
            for combo, c in found.items():
                part = counts.setdefault(f"{path.parent.name}|{combo}", {k: 0 for k in c})
                for k, v in c.items():
                    part[k] += v
            failed += states
    return counts, failed


NIR3_RECORDS = ("outputs/nir3/eval/runs/*/*/searches.jsonl", "outputs/nir3/eval/runs/*/*/states.jsonl",
                "outputs/nir3/eval/runs/*/*/minimal_states.jsonl", "outputs/nir3/eval/runs/*/*/minimizations.jsonl",
                "outputs/nir3/eval/runs/*/transfer.jsonl", "outputs/nir3/critical_chains.json",
                "outputs/nir3/critical_chains_confirmed.json", "outputs/nir3/eval/review/**/*.json",
                "outputs/nir3/eval/review/**/*.jsonl")


def named_in_records(ids):
    """{state id: [records of NIR-3 that name it]} over the violations, states, minimal states, minimizations, transfer,
    critical chains and the review (NIR3_RECORDS)."""
    import re
    found = {i: [] for i in ids}
    if not ids:
        return found
    pattern = re.compile("|".join(sorted(ids)).encode())
    files = sorted({p for pattern_ in NIR3_RECORDS for p in ROOT.glob(pattern_) if p.is_file()})
    for path in files:
        name = path.relative_to(ROOT).as_posix()
        with path.open("rb") as stream:
            for line in stream:
                for hit in set(pattern.findall(line)):
                    if name not in found[hit.decode()]:
                        found[hit.decode()].append(name)
    return found


def affected_searches(failed):
    """The search records of NIR-3 on the questions and combos of the failed states, by corpus and model: searched,
    violations (they asked states of the question; their counts of queries and of the space and queried_sha256 would
    change)."""
    wanted = {(f["corpus"], f["input_index"], f["combo"]) for f in failed}
    result = {}
    for corpus in sorted({c for c, _, _ in wanted}):
        for path in sorted((ROOT / "outputs/nir3/eval/runs" / corpus).glob("*/searches.jsonl")):
            part = {"records": 0, "searched": 0, "violations": 0}
            with path.open(encoding="utf8") as stream:
                for line in stream:
                    record = json.loads(line)
                    if (corpus, record["input_index"], f"{record['mode']}|{record['profile']}") in wanted:
                        part["records"] += 1
                        part["searched"] += bool(record["searched"])
                        part["violations"] += len(record["violations"])
            result[f"{corpus}|{path.parent.name}"] = part
    return result


def word_integrity_equivalence(output=WORD_INTEGRITY_EQUIVALENCE, spaces=True):
    """word_integrity_equivalence.json: the equivalence run by the code with the check against the same run by the
    code before it (scripts/review_fixes.py::against_pre_review: every output byte for byte, stage.json equal but for
    the times, the code hashes and cache_directory), descriptively against the run of the review fixes (Задача 21);
    the model calls of both 0; the integrity of words of the exports and states of the run; the states of the stored
    spaces of NIR-3 (`spaces`): a failed state must change the words of the text and be named in no record of NIR-3
    (decision of the user 12.10.2026: a finding, the records are not rewritten)."""
    import tempfile
    from nir4 import settings
    directory, before = ROOT / EQUIVALENCE_RUN, ROOT / EQUIVALENCE_BEFORE
    stages = {}
    for name, run in (("with_check", directory), ("before", before)):
        found = {n: json.loads((run / n / "stage.json").read_text(encoding="utf8"))
                 for n in review_fixes.EQUIVALENCE_STAGES}
        if any(m["status"] != "complete" for m in found.values()):
            raise SystemExit(f"{run.relative_to(ROOT).as_posix()}: the run is not complete")
        stages[name] = found
    former = ROOT / review_fixes.EQUIVALENCE_RUN
    with tempfile.TemporaryDirectory(prefix="review2-before-") as temp:
        renamed = relocated(before, Path(temp) / "before", EQUIVALENCE_BEFORE, EQUIVALENCE_RUN)
        pre = review_fixes.against_pre_review(directory, Path(temp) / "before")
        former_renamed = relocated(former, Path(temp) / "former", review_fixes.EQUIVALENCE_RUN, EQUIVALENCE_RUN)
        against_former = review_fixes.against_pre_review(directory, Path(temp) / "former")
    code = {n: sorted(p for p in set(stages["with_check"][n]["code"]) | set(stages["before"][n]["code"])
                      if stages["with_check"][n]["code"].get(p) != stages["before"][n]["code"].get(p))
            for n in review_fixes.EQUIVALENCE_STAGES}
    calls = {"with_check": review_fixes.pre_review_calls(directory), "before": review_fixes.pre_review_calls(before)}
    former_code = {n: sorted(p for p, h in json.loads((former / n / "stage.json").read_text(encoding="utf8"))["code"]
                             .items() if stages["with_check"][n]["code"].get(p) != h)
                   for n in review_fixes.EQUIVALENCE_STAGES}
    exports = run_exports_checked(directory)
    problems = [f"вызовы модели: {calls}"] if any(v for part in calls.values() for v in part.values()) else []
    problems += [] if pre["equal"] else ["записи отличаются от прогона кода до правки"]
    problems += [f"целостность слов: {name}" for name, c in exports.items() if c["records_failed"]]
    s = settings.normalize({**json.loads((directory / "settings.json").read_text(encoding="utf8"))})
    document = {"schema": "review2_word_integrity_equivalence", "task": task_of("Задача 10"),
                "written_at_utc": nir4_protocol.now(),
                "what": "the equivalence run of Задача 6 of semester 4 (mbert_squad1, sberquad_val_eval, R1 / P-base, "
                        "generate … minimize) by the code with the integrity of words in generate, in the checks of a "
                        "state and in the P-wide branch of the profiles, against the same run by the code before it",
                "settings_sha256": settings.settings_sha256(s), "run": EQUIVALENCE_RUN, "run_in_git": False,
                "checker": {"scripts/check_word_integrity.py": digest((ROOT / "scripts/check_word_integrity.py")
                                                                      .read_bytes())},
                "stages": {n: {"outputs": m["outputs"], "code": m["code"], "seconds": m["seconds"]}
                           for n, m in stages["with_check"].items()},
                "model_calls": calls,
                "against_before": {"commit": BEFORE_COMMIT, "run": EQUIVALENCE_BEFORE, "run_in_git": False,
                                   "directory_renamed_in_files": renamed, "code_changed": code,
                                   "seconds": {n: m["seconds"] for n, m in stages["before"].items()}, **pre},
                "against_review_fixes_run": {"run": review_fixes.EQUIVALENCE_RUN, "code_changed": former_code,
                                             "directory_renamed_in_files": former_renamed, **against_former,
                                             "note": "descriptive: made by the code of the review fixes, Задача 21; "
                                                     "nir4/settings.py changed after it"},
                "word_integrity_of_the_run": exports}
    if spaces:
        counts, failed = space_states()
        named = named_in_records([f["state_id"] for f in failed])
        for f in failed:
            f["named_in_records"] = named[f["state_id"]]
        document["stored_spaces_nir3"] = {
            "what": "every state of the stored spaces of NIR-3 (outputs/nir3/eval/runs/spaces, the representatives of "
                    "S(D) of every combo, the source excluded) checked on its export as nir3/chain.py::checks does",
            "combos": counts, "questions": sum(c["questions"] for k, c in counts.items() if k.endswith("|R1|P-base")),
            "states": sum(c["states"] for c in counts.values()), "steps": sum(c["steps"] for c in counts.values()),
            "failed": len(failed), "failed_states": failed,
            "failed_by": {key: dict(Counter(x for f in failed for x in (f[key] if isinstance(f[key], list)
                                                                        else [f[key]])))
                          for key in ("corpus", "combo", "input_index", "depth", "rules", "failed_steps")},
            "words_changed": sum(f["words_changed"] for f in failed),
            "named_in_records": sum(bool(f["named_in_records"]) for f in failed),
            "records_searched": list(NIR3_RECORDS),
            "affected_searches": affected_searches(failed),
            "decision": "user, 12.10.2026: recorded as a finding; the records of NIR-3 are not rewritten; a failed "
                        "state must change the words of the text and be named in no record of NIR-3",
            "not_covered": "an edge to a representative built before through another move (Задача 14г of NIR-3) is not "
                           "checked again: its step certificate is not stored"}
        bad = [f["state_id"][:12] for f in failed if not f["words_changed"] or f["named_in_records"]]
        problems += [f"хранимые пространства НИР-3: отказ без смены набора слов или в записях — {bad}"] if bad else []
    document["problems"], document["equal"] = problems, not problems
    output.parent.mkdir(parents=True, exist_ok=True)
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def word_integrity_summary(document):
    pre = document["against_before"]
    summary = {"equal": document["equal"], "model_calls": document["model_calls"],
               "against_before": {"equal": pre["equal"],
                                  "outputs": dict(Counter(h for i in pre["outputs"].values() for h in i.values())),
                                  "code_changed": pre["code_changed"]},
               "against_review_fixes_run": {"equal": document["against_review_fixes_run"]["equal"], "outputs": dict(
                   Counter(h for i in document["against_review_fixes_run"]["outputs"].values() for h in i.values()))},
               "word_integrity_of_the_run": document["word_integrity_of_the_run"]}
    if "stored_spaces_nir3" in document:
        part = document["stored_spaces_nir3"]
        summary["stored_spaces_nir3"] = {
            **{k: part[k] for k in ("questions", "states", "steps", "failed", "words_changed", "named_in_records")},
            "failed_by": {k: part["failed_by"][k] for k in ("combo", "input_index", "failed_steps")},
            "affected_searches": {k: sum(v[k] for v in part["affected_searches"].values())
                                  for k in ("records", "searched", "violations")}}
    return summary


# ---- Задача 11: the guards focus and boundaries do not change the detectors of semester 4 ---------------------------

DETECTORS_UNCHANGED = OUTPUT / "detectors_unchanged.json"
SEMESTER_4_DETECTORS = ("predicate_attachment", "group_integrity", "coordination")


def unchanged_detectors(document):
    """The detectors of semester 4 whose module has the SHA-256 recorded in a counters file (dev.json, eval.json): only
    they are counted again by the current code (method.md §18.6, decision of the user 12.10.2026)."""
    return [name for name in SEMESTER_4_DETECTORS
            if digest((ROOT / f"nir4/detectors/{name}.py").read_bytes()) == document["code"][f"nir4/detectors/{name}.py"]]


def compare_frame(stored, records, names):
    """The codes of the detectors `names` on the moves of the sources and on the states of layer 1, matched by move_id
    and state_id between the stored records of a frame and the records made again: matched, only on one side, codes
    that differ."""
    def index(rows, part, key):
        return {(r["input_index"], x[key]): x for r in rows for x in r.get(part) or []}
    found = {}
    for part, key in (("moves", "move_id"), ("layer1", "state_id")):
        a, b = index(stored, part, key), index(records, part, key)
        both = sorted(set(a) & set(b))
        differ = [k for k in both if any(a[k]["codes"][n] != b[k]["codes"][n] for n in names)]
        found[part] = {"stored": len(a), "again": len(b), "matched": len(both), "only_stored": len(set(a) - set(b)),
                       "only_again": len(set(b) - set(a)), "codes_differ": len(differ),
                       "codes_differ_at": [f"{i}:{x[:12]}" for i, x in differ[:20]]}
    return found


def detectors_unchanged(output=DETECTORS_UNCHANGED, workers=None):
    """The frames of dev and eval (layer 1 of R1 / P-strict, scripts/nir4_detectors.py::frame_item) made again by the
    current code with the three detectors of semester 4 (apply() with their names, the guards present in the registry),
    compared with the stored records and counters of dev.json and eval.json for the detectors whose module did not
    change; nothing of semester 4 is rewritten."""
    import multiprocessing
    from scripts import nir4_detectors as det
    result = {}
    for corpus in (det.DEV, det.EVAL):
        label, path = det.FRAMES[corpus]
        document = json.loads((det.OUTPUT / f"{label}.json").read_text(encoding="utf-8"))
        layer = det.layer_path(corpus)
        if digest(layer.read_bytes()) != document["records"]["sha256"]:
            raise SystemExit(f"{layer.relative_to(ROOT).as_posix()}: not the records of {label}.json")
        stored = det.read_jsonl(layer)
        names = unchanged_detectors(document)
        rows = det.read_jsonl(path)
        with multiprocessing.Pool(workers or det.WORKERS, initializer=det.init_worker,
                                  initargs=(SEMESTER_4_DETECTORS,)) as pool:
            records = pool.map(det.frame_item, [(corpus, i, row) for i, row in enumerate(rows)], chunksize=4)
        compared = compare_frame(stored, records, names)
        counts_equal = (det.dev_summary(records, SEMESTER_4_DETECTORS) == document["counts"]
                        if names == list(SEMESTER_4_DETECTORS) else None)
        result[label] = {"corpus": corpus, "file": f"outputs/nir4/detectors/{label}.json", "detectors_compared": names,
                         "questions": len(records), **compared, "counts_equal": counts_equal,
                         "equal": counts_equal is not False and all(
                             c["codes_differ"] == 0 and c["only_stored"] == 0 and c["only_again"] == 0
                             for c in compared.values())}
    document = {"schema": "review2_detectors_unchanged", "task": task_of("Задача 11"), "written_at_utc": nir4_protocol.now(),
                "what": "the frames of dev and eval of the detectors of semester 4 made again by the current code with "
                        "their three names, the guards focus and boundaries in the registry",
                "code": {path: digest((ROOT / path).read_bytes())
                         for path in sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "nir4/detectors").glob("*.py"))},
                "frames": result, "equal": all(r["equal"] for r in result.values())}
    output.parent.mkdir(parents=True, exist_ok=True)
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


# ---- Задача 12: the guards on the saved data, the review of the flagged moves, detector A (definitions (п)) ----------

GUARDS_SCAN = OUTPUT / "guards_scan.json"
GUARDS_REVIEW = OUTPUT / "guards_review"
GUARDS_READING = OUTPUT / "guards_review.json"
DETECTOR_A = OUTPUT / "detector_a_acceptance.json"
GUARDS = ("focus", "boundaries")
GUARD_CORPORA = ("sberquad_val_eval", "xquad_ru", "sberquad_train_free")
LAYER1_CORPORA = ("sberquad_val_eval", "xquad_ru")
LAYER1_COMBOS = ("R1|P-strict", "R1|P-base")
S2_SUITES = {"sberquad_val_eval": "outputs/nir2/eval/suites/sberquad_val_eval/S2/suite.jsonl",
             "xquad_ru": "outputs/nir2/eval/suites/xquad_ru/S2/suite.jsonl",
             "sberquad_train_free": "outputs/nir2/extension/suites/sberquad_train_free/S2/suite.jsonl"}
STRONG = {"только", "лишь", "даже", "именно", "не", "ни", "ещё", "еще", "почти"}  # (п): the strong particles
REVIEW_LIMIT = 120
REVIEW_SEED = "review2-guards"
E_CONTEXT = ("sberquad_train_free", 13005)  # SECOND_REVIEW.md §7: «РБК.Рейтинг», 6 ALLOW


def guard_codes(parsed, move):
    """{guard: codes} of the guards on a move (the first parse for both parses: the guards read only it)."""
    from nir4.detectors import check_move
    return check_move(parsed, parsed, move, GUARDS)


def particle_before(parsed, move):
    """The particle of F that is L(t) or prev(first(G)) when focus_neighbor fires: (where, word) or None."""
    from nir4.detectors import Context, focus
    ctx = Context(parsed, parsed, move)
    for where, token in (("insertion", focus.left_of_insertion(ctx)), ("group", ctx.previous(ctx.first))):
        if focus.particle(ctx, token):
            return where, "хотя бы" if token["text"].lower() == "бы" else token["text"].lower()
    return None


def guards_init():
    from nir3 import moves as mv
    from scripts import nir4_detectors as det
    det.WORKER["parse"] = mv.parser()


CASE_CODES = {"capitalization_conflict", "uncertain_capital", "uncertain_lowercase"}  # method.md §17
CONTROL = OUTPUT / "guards_enumeration_control.json"
CONTROL_SEED = "review2-guards-control"
CONTROL_PER_CORPUS = 70


NIR2_FILES = {"sberquad_val_eval": "data/sberquad_val_eval.jsonl", "xquad_ru": "data/xquad_ru.jsonl",
              "sberquad_train_free": "data/sberquad_train_free.jsonl"}  # the rows the S2 suites of NIR-2 number


def source_hash(row):
    from scripts.audit_sberquad import canonical
    return digest(canonical(row))


def nir2_rows(corpus):
    with (ROOT / NIR2_FILES[corpus]).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def nir3_index(corpus):
    """{SHA-256 of the source: the number of the question in NIR-3} (definitions (п), уточнение 2)."""
    from scripts import nir3_eval
    return {source_hash(row): i for i, row in enumerate(nir3_eval.rows_of(corpus))}


def enumerated_moves(row):
    """The moves of the source enumerated by the current core as the moves of the stored spaces (nir3/moves.py, the
    configuration S2, the base of R1 — the hash of the source)."""
    from nir3 import moves as mv
    from scripts import nir4_detectors as det
    return mv.enumerate_moves(row, det.WORKER["parse"], base=source_hash(row))["moves"]


def move_key(move):
    return (move["sentence_index"], move["family"], move["position"], move["group"]["start"], move["group"]["end"],
            move["destination_original_offset"])


def text_match(a, b):
    return "exact" if a == b else "case" if a.lower() == b.lower() else "other"


def control_question(job):
    """One question of the control (definitions (п), уточнение): the stored moves of the source against the moves
    enumerated again: keys, decisions, codes and texts."""
    import pickle
    import zlib
    from scripts import nir3_eval  # noqa: F401  (the classes of the pickled spaces)
    corpus, index, path = job
    base = pickle.loads(zlib.decompress(Path(path).read_bytes()))["R1|P-base"]
    stored = {move_key(m): m for m in base.source_moves}
    moves = enumerated_moves(base.source)
    again = {move_key(m): m for m in moves}
    found = Counter(stored=len(stored), again=len(again), matched=len(set(stored) & set(again)),
                    only_stored=len(set(stored) - set(again)), only_again=len(set(again) - set(stored)))
    other = []
    for key in sorted(set(stored) & set(again), key=str):
        a, b = stored[key], again[key]
        match = text_match(a["context"], b["context"])
        found[f"text_{match}"] += 1
        codes = set(a["decision"]["reason_codes"]) ^ set(b["decision"]["reason_codes"])
        status = a["decision"]["status"] != b["decision"]["status"]
        found["decision_differs"] += status
        found["codes_differ"] += bool(codes)
        explained = codes <= CASE_CODES and match in ("exact", "case")
        if (status or codes or match != "exact") and not explained:
            found["other_difference"] += 1
            other.append(f"{index}:{a['move_id'][:12]}")
    if found["only_stored"] or found["only_again"]:
        other.append(f"{index}:keys")
    return corpus, dict(found), other


def guards_control(output=CONTROL, workers=None):
    """The control of the way of definitions (п), уточнение: 70 questions per corpus with a stored space and ALLOW tests
    of S2, the moves enumerated again against the stored ones."""
    import time
    from concurrent.futures import ProcessPoolExecutor
    jobs = []
    for corpus in GUARD_CORPORA:
        directory = ROOT / "outputs/nir3/eval/runs/spaces" / corpus
        have = {int(p_.name.split(".")[0]) for p_ in directory.glob("*.pkl.z")}
        rows, index = nir2_rows(corpus), nir3_index(corpus)
        mapped = {index[source_hash(rows[i])] for i in s2_tests(corpus) if source_hash(rows[i]) in index}
        indices = sorted((i for i in mapped if i in have),
                         key=lambda i: digest(f"{CONTROL_SEED}|{corpus}|{i}"))[:CONTROL_PER_CORPUS]
        jobs += [(corpus, i, str(directory / f"{i}.pkl.z")) for i in indices]
    started = time.time()
    with ProcessPoolExecutor(workers, initializer=guards_init) as pool:
        results = list(pool.map(control_question, jobs, chunksize=2))
    by_corpus, other = {}, {}
    for corpus, found, where in results:
        total = by_corpus.setdefault(corpus, Counter(questions=0))
        total["questions"] += 1
        total.update(found)
        if where:
            other.setdefault(corpus, []).extend(where)
    document = {"schema": "review2_guards_enumeration_control", "task": task_of("Задача 12"),
                "definitions": "research/second_review_definitions.md (п), уточнение", "seed": CONTROL_SEED,
                "per_corpus": CONTROL_PER_CORPUS, "seconds": round(time.time() - started, 1),
                "corpora": {c: dict(v) for c, v in by_corpus.items()}, "other_differences": other,
                "equal_up_to_case": not other}
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def guards_question(job):
    """One question of the stored spaces: the guards on the moves of the source; layer 1 of R1|P-strict and R1|P-base;
    the ALLOW tests of S2 matched to the moves of the source of R1|P-base."""
    import pickle
    import zlib
    from scripts import nir3_eval, nir4_detectors as det  # noqa: F401  (the classes of the pickled spaces)
    corpus, index, path, tests, row = job
    if path is None:
        return guards_question_enumerated(corpus, index, tests, row)
    spaces_ = pickle.loads(zlib.decompress(Path(path).read_bytes()))
    base = spaces_["R1|P-base"]
    result = {"corpus": corpus, "input_index": index, "origin": "space", "layer1": {}, "tests": [], "codes": {},
              "space": True}
    if base.root is None:
        result["tests"] = [{"test_id": t["test_id"], "nir2_index": t["nir2_index"], "move_id": None, "text": None}
                           for t in tests]
        return result
    parsed = det.WORKER["parse"].parse(base.source["context"])
    moves = {m["move_id"]: m for m in base.source_moves}
    codes = {}

    def coded(move_id):
        if move_id not in codes:
            move = moves[move_id]
            found = guard_codes(parsed, move)
            entry = {"codes": found, "family": move["family"], "position": move["position"]}
            if "focus_neighbor" in found["focus"]:
                entry["particle"] = particle_before(parsed, move)
            codes[move_id] = entry
        return codes[move_id]
    if corpus in LAYER1_CORPORA:
        for combo in LAYER1_COMBOS:
            space = spaces_[combo]
            layer = [s for s in space.representative.values() if len(s.moves) == 1]
            result["layer1"][combo] = [{"state_id": s.state_id, "move_id": s.moves[0]["move_id"]} for s in layer]
            for s in layer:
                coded(s.moves[0]["move_id"])
    source_ok = base.source_sha256
    for test in tests:
        match = None
        if test["source_sha256"] == source_ok:
            match = next((m for m in base.source_moves if (m["family"], m["position"], m["group"]["start"],
                                                          m["group"]["end"], m["context"])
                          == (test["family"], test["position"], test["start"], test["end"], test["context"])), None)
        result["tests"].append({"test_id": test["test_id"], "nir2_index": test["nir2_index"],
                                "move_id": match["move_id"] if match else None, "text": "exact" if match else None})
        if match:
            coded(match["move_id"])
    result["codes"] = codes
    return result


def guards_question_enumerated(corpus, index, tests, row):
    """A question without a stored space (definitions (п), уточнения 1 и 2; `index` — its number in NIR-2): the moves
    of the source enumerated by the current core, the tests matched by family, position and group, the text after the
    move compared."""
    import time
    from scripts import nir4_detectors as det
    started = time.time()
    moves = enumerated_moves(row)
    parsed = det.WORKER["parse"].parse(row["context"])
    result = {"corpus": corpus, "input_index": index, "origin": "nir2", "layer1": {}, "tests": [], "codes": {},
              "space": False}
    for test in tests:
        same = [m for m in moves if (m["family"], m["position"], m["group"]["start"], m["group"]["end"])
                == (test["family"], test["position"], test["start"], test["end"])]
        match = next((m for m in same if m["context"] == test["context"]), same[0] if same else None)
        text = text_match(match["context"], test["context"]) if match else None
        result["tests"].append({"test_id": test["test_id"], "nir2_index": test["nir2_index"],
                                "move_id": match["move_id"] if match else None, "text": text,
                                "generator_status_now": match["decision"]["status"] if match else None})
        if match and match["move_id"] not in result["codes"]:
            found = guard_codes(parsed, match)
            entry = {"codes": found, "family": match["family"], "position": match["position"]}
            if "focus_neighbor" in found["focus"]:
                entry["particle"] = particle_before(parsed, match)
            result["codes"][match["move_id"]] = entry
    result["seconds"] = round(time.time() - started, 3)
    return result


def guards_chain(job):
    """One chain state: its steps derived again by the current core and the guards on every step."""
    from scripts import nir3_eval, nir4_detectors as det
    rows = det.WORKER.setdefault("rows", {})
    if not rows:
        rows.update({c: nir3_eval.rows_of(c) for c in GUARD_CORPORA})
    source, state_id, export = job
    steps, error = det.derive_steps(export, rows)
    if error:
        return {"source": source, "state_id": state_id, "error": error}
    found = []
    for text, move, old in steps:
        codes = guard_codes(det.WORKER["parse"].parse(text), move)
        found.append({"step": old["step"], "family": move["family"], "codes": codes})
    return {"source": source, "state_id": state_id, "corpus": export["chain"]["corpus"],
            "mode": export["chain"]["mode"], "steps": found}


def s2_tests(corpus):
    """{input_index: [ALLOW tests of S2]} of a corpus: id, source hash, family, position, group, text after the move."""
    tests = defaultdict(list)
    with (ROOT / S2_SUITES[corpus]).open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["status"] != "ALLOW":
                continue
            primary = record["primary"]
            tests[record["input_index"]].append({
                "test_id": record["test_id"], "nir2_index": record["input_index"],
                "source_sha256": record["source_sha256"], "family": primary["family"],
                "position": primary["position"], "start": primary["group"]["start"], "end": primary["group"]["end"],
                "context": record["new_context"]})
    return tests


def chain_jobs():
    """(source, state_id, export) of the states of the four runs of the protocol of semester 4 and of the confirmed
    critical chains of NIR-3 (the first mode of `found`, as scripts/nir4_detectors.py reproduce)."""
    from scripts.nir4_patch import exports_of
    jobs, seen = [], set()
    for path in sorted((ROOT / "outputs/nir4/eval/runs").glob("*/*/*states.jsonl")):
        run = path.parts[-3]
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                export = json.loads(line)
                key = (run, export["chain"]["state_id"])
                if export.get("chain") and key not in seen:
                    seen.add(key)
                    jobs.append((f"nir4|{run}", export["chain"]["state_id"], export))
    chains = json.loads((ROOT / "outputs/nir3/critical_chains_confirmed.json").read_text(encoding="utf-8"))["chains"]
    exports = exports_of(chains)
    for chain_ in chains:
        chosen = None
        for found in chain_["found"]:
            combo = found.split("|", 1)[1]
            if (chain_["state_id"], combo) in exports:
                chosen = exports[(chain_["state_id"], combo)]
                break
        jobs.append(("nir3|confirmed", chain_["state_id"], chosen))
    return jobs


def fired(entry):
    return [c for g in GUARDS for c in entry["codes"][g]]


def share_of(part, whole):
    return round(part / whole, 4) if whole else None


def guards_scan(output=GUARDS_SCAN, workers=None):
    """guards_scan.json and the records of the questions (counts and ids only); returns (document, questions)."""
    from concurrent.futures import ProcessPoolExecutor
    from nir4.detectors import boundaries, focus
    jobs = []
    for corpus in GUARD_CORPORA:
        tests = s2_tests(corpus)
        directory = ROOT / "outputs/nir3/eval/runs/spaces" / corpus
        have = {int(p_.name.split(".")[0]) for p_ in directory.glob("*.pkl.z")}
        rows, index = nir2_rows(corpus), nir3_index(corpus)
        by_space, enumerated = defaultdict(list), []
        for i, found in sorted(tests.items()):
            j = index.get(source_hash(rows[i]))
            if j is not None and j in have:
                by_space[j] += found
            else:
                enumerated.append((corpus, i, None, found, rows[i]))
        spaces_ = sorted(have) if corpus in LAYER1_CORPORA else sorted(by_space)
        jobs += [(corpus, j, str(directory / f"{j}.pkl.z"), by_space.get(j, []), None) for j in spaces_]
        jobs += enumerated
    codes_all = focus.CODES + boundaries.CODES
    with ProcessPoolExecutor(workers, initializer=guards_init) as pool:
        questions = list(pool.map(guards_question, jobs, chunksize=20))
        chains = list(pool.map(guards_chain, [j for j in chain_jobs() if j[2] is not None], chunksize=4))
    layer1, tests_part = {}, {}
    for q in questions:
        for combo, states in q["layer1"].items():
            part = layer1.setdefault(f"{q['corpus']}|{combo}", {"states": 0, "flagged": 0, "by_code": Counter(),
                                                               "flagged_ids": []})
            for s_ in states:
                entry = q["codes"][s_["move_id"]]
                part["states"] += 1
                if fired(entry):
                    part["flagged"] += 1
                    part["by_code"].update(fired(entry))
                    part["flagged_ids"].append(s_["state_id"])
        part = tests_part.setdefault(q["corpus"], {"tests": 0, "matched": 0, "flagged": 0, "by_code": Counter(),
                                                   "questions_enumerated": 0, "tests_enumerated": 0,
                                                   "enumeration_seconds": 0.0, "text": Counter(),
                                                   "unmatched_ids": [], "text_other_ids": [],
                                                   "strong_before_insertion": Counter(),
                                                   "soft_before_insertion": Counter(),
                                                   "particle_before_group": Counter(), "flagged_ids": []})
        if not q.get("space", True):
            part["questions_enumerated"] += 1
            part["tests_enumerated"] += len(q["tests"])
            part["enumeration_seconds"] = round(part["enumeration_seconds"] + q.get("seconds", 0), 3)
        for t in q["tests"]:
            part["tests"] += 1
            if t["move_id"] is None:
                part["unmatched_ids"].append(t["test_id"])
                continue
            part["text"][t["text"]] += 1
            if t["text"] == "other":
                part["text_other_ids"].append(t["test_id"])
            part["matched"] += 1
            entry = q["codes"][t["move_id"]]
            if fired(entry):
                part["flagged"] += 1
                part["by_code"].update(fired(entry))
                part["flagged_ids"].append(t["test_id"])
            if entry.get("particle"):
                where, word_ = entry["particle"]
                key = ("strong_before_insertion" if word_ in STRONG else "soft_before_insertion") \
                    if where == "insertion" else "particle_before_group"
                part[key][word_] += 1
    chain_part = {}
    for c in chains:
        part = chain_part.setdefault(c["source"], {"states": 0, "derived": 0, "not_derived": 0, "flagged": 0,
                                                   "steps": 0, "flagged_steps": 0, "by_code": Counter(),
                                                   "flagged_ids": [], "not_derived_ids": []})
        part["states"] += 1
        if "error" in c:
            part["not_derived"] += 1
            part["not_derived_ids"].append(c["state_id"])
            continue
        part["derived"] += 1
        part["steps"] += len(c["steps"])
        hits = [x for st in c["steps"] for x in fired(st)]
        part["flagged_steps"] += sum(1 for st in c["steps"] if fired(st))
        if hits:
            part["flagged"] += 1
            part["by_code"].update(hits)
            part["flagged_ids"].append(c["state_id"])
    for part in list(layer1.values()) + list(tests_part.values()) + list(chain_part.values()):
        for key, value in list(part.items()):
            if isinstance(value, Counter):
                part[key] = {c: value[c] for c in codes_all if value[c]} if key == "by_code" else dict(value.most_common())
        whole = part.get("states", part.get("matched"))
        part["share"] = share_of(part["flagged"], whole)
    for part in tests_part.values():
        part["not_matched_or_other"] = len(part["unmatched_ids"]) + len(part["text_other_ids"])
        part["not_matched_or_other_share"] = share_of(part["not_matched_or_other"], part["tests"])
    e_corpus, e_index = E_CONTEXT
    e_tests = [(q, t) for q in questions if q["corpus"] == e_corpus for t in q["tests"] if t["nir2_index"] == e_index]
    e_check = {"corpus": e_corpus, "nir2_index": e_index, "allow_tests": len(e_tests),
               "origin": sorted({q["origin"] for q, _ in e_tests}),
               "matched": sum(t["move_id"] is not None for _, t in e_tests),
               "text": dict(Counter(t["text"] for _, t in e_tests)),
               "boundaries": sum(bool(t["move_id"] and q["codes"][t["move_id"]]["codes"]["boundaries"])
                                 for q, t in e_tests),
               "codes": dict(Counter(c for q, t in e_tests if t["move_id"]
                                     for c in q["codes"][t["move_id"]]["codes"]["boundaries"]))}
    document = {"schema": "review2_guards_scan", "task": task_of("Задача 12"), "written_at_utc": nir4_protocol.now(),
                "definitions": "research/second_review_definitions.md (п); research/method.md §21",
                "code": {path: digest((ROOT / path).read_bytes()) for path in
                         ("nir4/detectors/__init__.py", "nir4/detectors/focus.py", "nir4/detectors/boundaries.py")},
                "layer1": layer1, "s2_allow": tests_part, "chains": chain_part,
                "checks": {"e_13005": e_check,
                           "strong_particles_before_insertion": {c: tests_part[c]["strong_before_insertion"]
                                                                 for c in tests_part},
                           "strong_total": sum(sum(tests_part[c]["strong_before_insertion"].values())
                                               for c in tests_part)}}
    output.parent.mkdir(parents=True, exist_ok=True)
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document, questions


def guards_summary(document):
    """The totals of guards_scan.json without the ids."""
    def brief(part):
        return {k: v for k, v in part.items() if not k.endswith("_ids")}
    return {"layer1": {k: brief(v) for k, v in document["layer1"].items()},
            "s2_allow": {k: brief(v) for k, v in document["s2_allow"].items()},
            "chains": {k: brief(v) for k, v in document["chains"].items()}, "checks": document["checks"]}


def review_population(questions):
    """The distinct flagged moves of layer 1 and of the matched ALLOW tests of S2: {(corpus, index, move_id): entry}."""
    found = {}
    for q in questions:
        ids = {s_["move_id"] for states in q["layer1"].values() for s_ in states}
        ids |= {t["move_id"] for t in q["tests"] if t["move_id"]}
        for move_id in ids:
            entry = q["codes"][move_id]
            if fired(entry):
                key = (q["corpus"], q["origin"], q["input_index"], move_id)
                found[key] = {**entry, "sources": sorted(
                    [f"layer1|{c}" for c, states in q["layer1"].items() if any(x["move_id"] == move_id for x in states)]
                    + (["s2_allow"] if any(t["move_id"] == move_id for t in q["tests"]) else []))}
    return found


def review_strata(population):
    """The round-robin choice of definitions (п): codes in order, the next untaken move by the hash order."""
    from nir4.detectors import boundaries, focus
    order_ = {k: digest(f"{REVIEW_SEED}|{k[0]}|{k[1]}|{k[2]}|{k[3]}") for k in population}
    strata = {c: sorted((k for k, e in population.items() if c in fired(e)), key=order_.get)
              for c in focus.CODES + boundaries.CODES}
    chosen, stratum = [], {}
    while len(chosen) < REVIEW_LIMIT and any(strata.values()):
        for code, keys in strata.items():
            while keys and keys[0] in stratum:
                keys.pop(0)
            if keys and len(chosen) < REVIEW_LIMIT:
                key = keys.pop(0)
                stratum[key] = code
                chosen.append(key)
    return chosen, stratum


def review_view(job):
    """The packet view of one move (nir4/review.py::view) on its stored space, R1|P-base."""
    import pickle
    import zlib
    from nir3 import chain, search
    from nir4 import review
    from scripts import nir3_eval, nir4_detectors as det
    corpus, origin, index, move_id = job
    if origin == "space":
        path = ROOT / "outputs/nir3/eval/runs/spaces" / corpus / f"{index}.pkl.z"
        base = pickle.loads(zlib.decompress(path.read_bytes()))["R1|P-base"]
        root, moves = base.root, base.source_moves
    else:  # definitions (п), уточнения 1 и 2: the row of NIR-2, the moves enumerated again
        row = nir2_rows(corpus)[index]
        moves = enumerated_moves(row)
        root = chain.State.initial(row, corpus, index, "R1", "P-base")
    move = next(m for m in moves if m["move_id"] == move_id)
    parse = det.WORKER["parse"]
    state = chain.apply(root, move)
    before, after = nir3_eval.changed_sentences(parse, root.context, state.context)
    moved_after = [list(span) for span in search.group_images(state)]
    inverse = {target: original for original, target in state.mapping.items()}
    moved_before = review.spans(inverse[q] for a, b in moved_after for q in range(a, b) if q in inverse)
    return review.view(root.source["question"], root.context, state.context, [{"before": before, "after": after}],
                       root.source["answers"]["text"], root.source["answers"]["answer_start"], state.mapped_answers(),
                       moved_before, moved_after, parse)


def guards_packet(questions, directory=GUARDS_REVIEW, workers=None):
    """The packet of up to REVIEW_LIMIT flagged moves (hidden fields), its key and the template of the labels."""
    from concurrent.futures import ProcessPoolExecutor
    from scripts.audit_sberquad import canonical
    if (directory / "packet.jsonl").exists():
        raise SystemExit("the packet of the guards is built: once (definitions (п))")
    population = review_population(questions)
    chosen, stratum = review_strata(population)
    with ProcessPoolExecutor(workers, initializer=guards_init) as pool:
        views = list(pool.map(review_view, chosen, chunksize=2))
    numbers = {k: f"G{n + 1:04d}" for n, k in enumerate(chosen)}
    directory.mkdir(parents=True, exist_ok=True)
    text = "".join(canonical({"item": numbers[k], **v}) + "\n" for k, v in zip(chosen, views))
    nir4_protocol.write_atomic(directory / "packet.jsonl", text)
    packet_sha256 = digest(text)
    key = {"schema": "review2_guards_review_key", "definitions": "research/second_review_definitions.md (п)",
           "independent": False, "seed": REVIEW_SEED, "limit": REVIEW_LIMIT, "population": len(population),
           "population_by_code": dict(Counter(c for e in population.values() for c in fired(e))),
           "packet_sha256": packet_sha256,
           "items": [{"item": numbers[k], "corpus": k[0], "origin": k[1], "input_index": k[2], "move_id": k[3],
                      "stratum": stratum[k], "codes": population[k]["codes"], "family": population[k]["family"],
                      "position": population[k]["position"], "sources": population[k]["sources"]} for k in chosen]}
    nir4_protocol.write_atomic(directory / "key.json", nir4_protocol.dump(key))
    template = "".join(canonical({"item": numbers[k], "label": None, "note": "", "reviewer": None,
                                  "independent": None, "packet_sha256": packet_sha256}) + "\n" for k in chosen)
    nir4_protocol.write_atomic(directory / "labels.template.jsonl", template)
    return key


def wilson(k, n, z=1.96):
    if not n:
        return None
    p_ = k / n
    centre = (p_ + z * z / (2 * n)) / (1 + z * z / n)
    half = z * (p_ * (1 - p_) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
    return [round(centre - half, 4), round(centre + half, 4)]


def distinct_texts(directory, key, labels):
    """The items with the same texts before and after the move (other questions of one context) counted once: the
    number of distinct texts and the share of defective among them (the label of the first item of a text)."""
    first = {}
    with (directory / "packet.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            view = json.loads(line)
            first.setdefault(digest(view["context_before"] + "|" + view["context_after"]), view["item"])
    defective = sum(labels[i]["label"] == "defective_move" for i in first.values())
    return {"texts": len(first), "defective": defective, "share": share_of(defective, len(first)),
            "wilson95": wilson(defective, len(first))}


def guards_reading(directory=GUARDS_REVIEW, output=GUARDS_READING):
    """The share of defective moves among the flagged ones: all and by code (descriptive, definitions (п))."""
    key = json.loads((directory / "key.json").read_text(encoding="utf-8"))
    labels = {}
    with (directory / "labels.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            label = json.loads(line)
            labels[label["item"]] = label
    missing = [i["item"] for i in key["items"] if i["item"] not in labels]
    if missing:
        raise SystemExit(f"labels missing: {missing[:5]}")
    if any(l["reviewer"] != "assistant" or l["independent"] is not False or l["packet_sha256"] != key["packet_sha256"]
           for l in labels.values()):
        raise SystemExit("a label is not of the assistant, independent: false, of this packet")

    def part(items):
        counts = Counter(labels[i["item"]]["label"] for i in items)
        n, k = len(items), counts["defective_move"]
        return {"items": n, "labels": dict(sorted(counts.items())), "defective": k, "share": share_of(k, n),
                "wilson95": wilson(k, n), "ambiguous_as_defective": share_of(k + counts["ambiguous"], n)}
    by_code = defaultdict(list)
    for item in key["items"]:
        for code in fired(item):
            by_code[code].append(item)
    document = {"schema": "review2_guards_review", "task": task_of("Задача 12"), "independent": False,
                "definitions": "research/second_review_definitions.md (п)", "key_sha256": digest(
                    (directory / "key.json").read_bytes()), "labels_sha256": digest((directory / "labels.jsonl")
                                                                                     .read_bytes()),
                "all": part(key["items"]), "by_code": {c: part(v) for c, v in by_code.items()},
                "by_stratum": {c: part([i for i in key["items"] if i["stratum"] == c])
                               for c in sorted({i["stratum"] for i in key["items"]})},
                "by_guard": {g: part([i for i in key["items"] if i["codes"][g]]) for g in GUARDS},
                "distinct_texts": distinct_texts(directory, key, labels),
                "note": "descriptive: the share among the chosen flagged moves (round-robin by code), not an estimate "
                        "over the whole population; the labels are the assistant's"}
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def detector_a_acceptance(output=DETECTOR_A):
    """The acceptance of Задача 13 of semester 4 read again with detector A as method.md §18.6 has it (definitions (п)):
    the codes of A on the items of its flagged half by the current code; the items it no longer flags leave the half."""
    import copy
    from nir3 import search
    from nir4 import review
    from scripts import nir4_detectors as det
    key = json.loads((det.ACCEPTANCE / "key.json").read_text(encoding="utf-8"))
    labels, missing = review.read_labels(det.ACCEPTANCE)
    if missing:
        raise SystemExit("labels of the acceptance missing")
    det.init_worker(("predicate_attachment",))
    rows = det.read_jsonl(det.FRAMES[det.EVAL][1])
    by_number = {i["item"]: i for i in key["items"]}
    flagged = key["halves"]["predicate_attachment"]["flagged"]
    now = {}
    for number in flagged:
        item = by_number[number]
        row = rows[item["input_index"]]
        space = search.Space(row, det.EVAL, item["input_index"], "R1", "P-strict", det.WORKER["parse"],
                             [search.sentence_moves("P-strict", det.WORKER["second"])])
        move = next(m for m in space.source_moves if m["move_id"] == item["move_id"])
        now[number] = det.codes_of(row["context"], [move])[move["move_id"]]["predicate_attachment"]
    kept = [n for n in flagged if now[n]]
    changed = copy.deepcopy(key)
    changed["halves"]["predicate_attachment"]["flagged"] = kept
    for item in changed["items"]:
        if item["item"] in now:
            item["codes"]["predicate_attachment"] = now[item["item"]]
    former = det.acceptance_reading(key, labels)["predicate_attachment"]
    reading = det.acceptance_reading(changed, labels)["predicate_attachment"]
    left = [n for n in flagged if not now[n]]
    document = {"schema": "review2_detector_a_acceptance", "task": task_of("Задача 12"),
                "definitions": "research/method.md §18.6 (12.10.2026); research/second_review_definitions.md (п)",
                "code": {"nir4/detectors/predicate_attachment.py": digest(
                    (ROOT / "nir4/detectors/predicate_attachment.py").read_bytes())},
                "acceptance": {"key.json": digest((det.ACCEPTANCE / "key.json").read_bytes()),
                               "labels.jsonl": digest((det.ACCEPTANCE / "labels.jsonl").read_bytes())},
                "flagged_half": {"former": len(flagged), "now": len(kept), "left": left,
                                 "left_families": dict(Counter(by_number[n]["family"] for n in left)),
                                 "left_labels": dict(Counter(labels[n]["label"] for n in left))},
                "former": {k: former[k] for k in ("main", "accepted")},
                "now": {k: reading[k] for k in ("main", "ambiguous_as_defective", "accepted", "flagged_by_code")},
                "verdict": "descriptive: the verdict of semester 4 «not accepted» is not revised (§18.7)",
                "independent": False}
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


# ---- Задача 18: the tests against the mutations that survived (SECOND_REVIEW.md §13) ----------------------------

MUTATIONS_OUT = OUTPUT / "mutations.json"
MUTANTS = "tests.test_review2_mutants"
# id, module, the text replaced (once in the module), the mutated text, what the mutation does, the tests that kill it
MUTATIONS = [
    ("S1", "nir3.search", 'if misses >= params["tries"]:', 'if misses > params["tries"]:',
     "S1 stops one miss later (>= → >)", ["SearchMutantsTest.test_s1_stops_after_exactly_tries_misses"]),
    ("S2", "nir3.search", '(stop if stop in ("tries", "strategy") else "budget")',
     '(stop if stop in ("strategy",) else "budget")', "S1 writes tries as budget in stopped_by",
     ["SearchMutantsTest.test_s2_s1_records_tries_as_its_stop"]),
    ("S3", "nir3.search", "return digest(canonical([seed, state.state_id]))",
     "return digest(canonical([0, state.state_id]))", "the hash order does not depend on the seed",
     ["SearchMutantsTest.test_s3_hash_order_depends_on_the_seed"]),
    ("S4", "nir3.search", "if child.state_id not in seen:", "if True:",
     "the candidates of the beam of S4 keep repeats", ["SearchMutantsTest.test_s4_beam_candidates_without_repeats"]),
    ("D1", "nir4.detectors.predicate_attachment", 'len(before["text"]) > 3', 'len(before["text"]) >= 3',
     "detector A: a full stop after a word of 3 letters ends a sentence (> 3 → >= 3)",
     ["DetectorMutantsTest.test_d1_a_three_letter_word_before_a_dot_is_no_sentence_end"]),
    ("D2", "nir4.detectors.group_integrity",
     "return number_a is None or number_b is None or number_a == number_b",
     "return number_a is not None and number_b is not None and number_a == number_b",
     "detector B: agreement in number needs Number on both tokens",
     ["DetectorMutantsTest.test_d2_number_agrees_when_one_side_has_no_number"]),
    ("D3", "nir4.detectors.group_integrity", "return after is not None and numeric(after)", "return after is not None",
     "detector B: in a range the token after «по / до / —» need not be a number",
     ["DetectorMutantsTest.test_d3_a_range_needs_a_number_after_its_word"]),
    ("J1", "nir4.jobs", "elif (code == 0 or code is None) and self.finished(job):",
     "elif code == 0 and self.finished(job):", "a job finished while the server was stopped becomes failed",
     ["QueueMutantsTest.test_j1_a_job_finished_while_the_server_was_down_is_complete"]),
    ("J2", "nir4.jobs", 'busy = {j["needs_gpu"] for j in jobs if j["state"] in WORKING}',
     'busy = {j["needs_gpu"] for j in jobs if j["state"] == "running"}',
     "the slot of a device is busy only in the state running",
     ["QueueMutantsTest.test_j2_a_starting_job_holds_the_slot_of_its_device"]),
    ("J3", "nir4.jobs", 'if j["state"] in ACTIVE\n                    and settings_module.fold',
     'if j["state"] in ("queued", "running")\n                    and settings_module.fold',
     "the directory of a run is busy only in the states queued and running",
     ["QueueMutantsTest.test_j3_a_starting_or_stopping_job_holds_its_directory"]),
    ("P1", "nir4.pipeline", 'if derived and changed == ["inputs"]:',
     'if derived and changed and set(changed) <= {"inputs", "code"}:',
     "a derived stage is computed again when its code changed",
     ["PipelineMutantsTest.test_p1_a_derived_stage_refuses_changed_code"]),
    ("P2", "nir4.pipeline", 'if violation["query_index"] <= b:', 'if violation["query_index"] < b:',
     "Q_min leaves out the violation found at the budget (<= → <)",
     ["PipelineMutantsTest.test_p2_q_min_counts_the_violation_found_at_the_budget"]),
    ("P4", "nir4.pipeline", 'if not all(q["record_same"] for q in qmins):', "if False:",
     "the check «the search repeated from the cache = its record» removed",
     ["PipelineMutantsTest.test_p4_a_search_repeated_from_the_cache_must_give_its_record"]),
]
MUTATION_RUNNER = """
import importlib, importlib.util, json, os, sys, types, unittest
spec = json.loads(sys.argv[1])
sys.path.insert(0, spec["root"])
if spec.get("old") is not None:
    name, path = spec["module"], spec["path"]
    parent, _, leaf = name.rpartition(".")
    package = importlib.import_module(parent)
    source = open(path, encoding="utf-8").read()
    if source.count(spec["old"]) != 1:
        raise SystemExit("the text to mutate is not in the module exactly once")
    module = types.ModuleType(name)
    module.__file__, module.__package__ = path, parent
    module.__spec__ = importlib.util.spec_from_file_location(name, path)
    sys.modules[name] = module
    exec(compile(source.replace(spec["old"], spec["new"]), path, "exec"), module.__dict__)
    setattr(package, leaf, module)
with open(os.devnull, "w") as sink:
    result = unittest.TextTestRunner(stream=sink, verbosity=0).run(
        unittest.defaultTestLoader.loadTestsFromNames(spec["tests"]))
print(json.dumps({"run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
                  "skipped": len(result.skipped)}))
"""


def mutation_run(module, tests, old=None, new=None, tests_module=MUTANTS):
    """{run, failures, errors, skipped} of the tests in a separate process, with the module mutated when old is given."""
    import subprocess
    path = ROOT / (module.replace(".", "/") + ".py")
    spec = {"root": str(ROOT), "module": module, "path": str(path), "old": old, "new": new,
            "tests": [f"{tests_module}.{t}" for t in tests]}
    done = subprocess.run([sys.executable, "-X", "utf8", "-c", MUTATION_RUNNER, json.dumps(spec)], cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8")
    lines = [l for l in done.stdout.splitlines() if l.startswith("{")]
    if done.returncode or not lines:
        raise SystemExit(f"{module}: the run of the tests failed: {done.stderr[-1500:]}")
    return json.loads(lines[-1])


def mutation_rows(table, tests_module):
    """The rows of mutations.json: every mutation of `table` with its tests run on the code and on the mutant."""
    rows = []
    for key, module, old, new, what, tests in table:
        path = ROOT / (module.replace(".", "/") + ".py")
        source = path.read_text(encoding="utf-8")
        line = source[:source.index(old)].count("\n") + 1 if source.count(old) == 1 else None
        real = mutation_run(module, tests, tests_module=tests_module)
        mutant = mutation_run(module, tests, old, new, tests_module=tests_module)
        rows.append({"id": key, "module": path.relative_to(ROOT).as_posix(), "line": line, "mutation": what,
                     "tests": [f"{tests_module}.{t}" for t in tests], "module_sha256": digest(path.read_bytes()),
                     "on_the_code": real, "on_the_mutant": mutant,
                     "passes_on_the_code": real["run"] > 0 and real["failures"] + real["errors"] + real["skipped"] == 0,
                     "killed": mutant["run"] > 0 and mutant["failures"] + mutant["errors"] > 0 and mutant["skipped"] == 0})
    return rows


def mutations(output=MUTATIONS_OUT):
    """mutations.json: every mutation of MUTATIONS killed by its tests (they fail on the mutant, pass on the code)."""
    rows = mutation_rows(MUTATIONS, MUTANTS)
    document = {"schema": "review2_mutations", "task": task_of("Задача 18"), "finding": "SECOND_REVIEW.md §13",
                "tests": "tests/test_review2_mutants.py",
                "tests_sha256": digest((ROOT / "tests/test_review2_mutants.py").read_bytes()), "mutations": rows,
                "killed": sum(r["killed"] for r in rows), "passing_on_the_code": sum(r["passes_on_the_code"] for r in rows),
                "total": len(rows)}
    output.parent.mkdir(parents=True, exist_ok=True)
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


# ---- Доработка комплекса, Задача 4: the mutations of the scientific core that survived (THIRD_REVIEW.md, finding 10)

FINISH_MUTANTS = "tests.test_nir4_finish_mutants"
FINISH_MUTATIONS = [
    ("O1", "nir2.oracle", "common = sum((Counter(predicted) & Counter(expected)).values())",
     "common = len(set(predicted) & set(expected))", "token F1: the intersection of sets instead of multisets",
     ["OracleMutantsTest.test_o1_f1_counts_repeated_tokens"]),
    ("M2", "nir2.metrics", "draws[name] = (corpus.weights @ vectors[num]) / (corpus.weights @ vectors[den])",
     "draws[name] = (corpus.weights @ vectors[num]) / vectors[den].sum()",
     "the denominator of the bootstrap is not resampled", ["MetricsMutantsTest.test_m2_the_denominator_is_resampled"]),
    ("O3", "nir2.oracle", "return a_start < b_end and b_start < a_end", "return a_start <= b_end and b_start <= a_end",
     "overlaps: touching spans overlap (< → <=)", ["OracleMutantsTest.test_o3_touching_spans_do_not_overlap"]),
    ("M3", "nir2.metrics", 'if a[name].get("low_data") or b[name].get("low_data"):',
     'if a[name].get("low_data") and b[name].get("low_data"):',
     "the flag «little data» of a difference needs both sides (or → and)",
     ["MetricsMutantsTest.test_m3_one_side_with_little_data_marks_the_difference"]),
    ("M4", "nir2.metrics", '"contexts": len({r["context_cluster"] for r in records}),', '"contexts": len(records),',
     "contexts = the number of tests", ["MetricsMutantsTest.test_m4_contexts_are_distinct_clusters"]),
    ("M5", "nir2.metrics", "finite = values[np.isfinite(values)]", "finite = values",
     "interval keeps NaN and inf", ["MetricsMutantsTest.test_m5_the_interval_leaves_out_nan_and_inf"]),
    ("N1", "nir3.minimize", "c, n = rest, max(n - 1, 2)", "c, n = rest, 2",
     "ddmin: the granularity after a violating complement is 2 (max(n − 1, 2) → 2)",
     ["MinimizeMutantsTest.test_n1_ddmin_keeps_the_granularity_after_a_complement"]),
]
FINISH_MUTATIONS_OUT = ROOT / "outputs/nir4/finish/mutations.json"


def finish_mutations(output=FINISH_MUTATIONS_OUT):
    """outputs/nir4/finish/mutations.json: the seven mutations of THIRD_REVIEW.md, finding 10, killed by their tests."""
    rows = mutation_rows(FINISH_MUTATIONS, FINISH_MUTANTS)
    path = ROOT / "tests/test_nir4_finish_mutants.py"
    document = {"schema": "finish_mutations", "task": task_of("Задача 4", FINISH), "finding": "THIRD_REVIEW.md, finding 10",
                "tests": path.relative_to(ROOT).as_posix(), "tests_sha256": digest(path.read_bytes()),
                "conditions": "synthetic inputs only: no file of .cache/ and none left out of git (the conditions of CI)",
                "mutations": rows, "killed": sum(r["killed"] for r in rows),
                "passing_on_the_code": sum(r["passes_on_the_code"] for r in rows), "total": len(rows)}
    output.parent.mkdir(parents=True, exist_ok=True)
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


# ---- Задача 19: the answer string searched again against the certificate (definitions (р)) -------------------------

ANSWER_RELOCATION = OUTPUT / "answer_relocation.json"
RELOCATION_SCOPE = ("main_experiment", "nir2_s2", "nir3_states", "nir4_states")  # the plan; "other" apart
RELOCATION_SKIPPED = "outputs/nir4/review2/"  # not in git: the copies of the equivalence run of Задача 10
MATCHED, OTHER_OCCURRENCE, NOT_FOUND = "matched", "other_occurrence", "not_found"
RELOCATION_CATEGORIES = (MATCHED, OTHER_OCCURRENCE, NOT_FOUND)
SEARCHES = ("exact", "nocase")  # (а) str.find, (б) the first occurrence regardless of case


def relocated_at(context, answer, nocase=False):
    """(а) the first exact occurrence of `answer` in `context`; (б) the first one regardless of case (character by
    character, the positions those of `context`); −1 when there is none."""
    import re
    if not nocase:
        return context.find(answer)
    found = re.search(re.escape(answer), context, re.IGNORECASE)
    return found.start() if found else -1


def relocation_category(context, answer, start, nocase=False):
    """matched — the search finds the certified occurrence; other_occurrence — another one; not_found — none."""
    at = relocated_at(context, answer, nocase)
    return NOT_FOUND if at < 0 else MATCHED if at == start else OTHER_OCCURRENCE


def occurrences(context, answer):
    """The exact occurrences of `answer` in `context`, overlapping ones too: 0 / 1 / 2 / 3+."""
    count, at = 0, context.find(answer)
    while at >= 0 and count < 3:
        count += 1
        at = context.find(answer, at + 1)
    return "3+" if count >= 3 else str(count)


def relocation_kind(path, record):
    """The category of a record of `path` (definitions (р)); None — outside the population."""
    if path.startswith(RELOCATION_SKIPPED):
        return None
    if record.get("chain"):
        return "nir3_states" if path.startswith("outputs/nir3/") else "nir4_states" if path.startswith(
            "outputs/nir4/") else "other"
    if path.startswith("outputs/main_experiment/"):
        return "main_experiment"
    if path.startswith(("outputs/nir2/eval/gen/", "outputs/nir2/extension/gen/")) and "/S2/" in path:
        return "nir2_s2"
    return "other"


def relocation_corpus(path, record, kind):
    if record.get("chain"):
        return record["chain"]["corpus"]
    parts = path.split("/")
    return f"main_experiment/{parts[2]}" if kind == "main_experiment" else parts[4] if kind == "nir2_s2" else "other"


def relocation_rows(record):
    """Per annotation: {search: (category on the source, category on the test)}, the case of the answer changed by the
    certificate, the class of length of the answer string and of its exact occurrences in the test."""
    source, context = record["source"], record["context"]
    rows = []
    for i, (answer, start) in enumerate(zip(source["answers"]["text"], source["answers"]["answer_start"])):
        certified = record["answers"]["answer_start"][i]
        rows.append({**{search: (relocation_category(source["context"], answer, start, search == "nocase"),
                                 relocation_category(context, answer, certified, search == "nocase"))
                        for search in SEARCHES},
                     "case_changed": record["answers"]["text"][i] != answer, "length": length_class([answer]),
                     "occurrences": occurrences(context, answer)})
    return rows


def relocation_counts():
    return {"records": 0, "tests": 0, "annotations": 0,
            **{search: {"test": Counter(), "source": Counter(), "source_to_test": Counter(), "tests_wrong": 0,
                        "introduced": 0, "tests_introduced": 0} for search in SEARCHES},
            "by": defaultdict(lambda: defaultdict(lambda: {"annotations": 0, **{s: Counter() for s in SEARCHES}}))}


def relocation_add(counts, rows, where):
    """One distinct test into `counts`; `where` — {breakdown: value} of the test."""
    counts["tests"] += 1
    counts["annotations"] += len(rows)
    for search in SEARCHES:
        part = counts[search]
        wrong = introduced = False
        for row in rows:
            source, test = row[search]
            part["test"][test] += 1
            part["source"][source] += 1
            part["source_to_test"][f"{source}->{test}"] += 1
            wrong |= test != MATCHED
            if source == MATCHED and test != MATCHED:
                part["introduced"] += 1
                introduced = True
        part["tests_wrong"] += wrong
        part["tests_introduced"] += introduced
    for row in rows:
        for name, value in {**where, **{k: str(row[k]).lower() for k in ("case_changed", "length", "occurrences")}}.items():
            cell = counts["by"][name][value]
            cell["annotations"] += 1
            for search in SEARCHES:
                cell[search][row[search][1]] += 1


def relocation_document(counts):
    """The counts of a category as written: the categories in their order, the shares of the errors."""
    n, tests = counts["annotations"], counts["tests"]

    def ordered(counter):
        return {c: counter.get(c, 0) for c in RELOCATION_CATEGORIES}

    def searched(part):
        wrong = n - part["test"].get(MATCHED, 0)
        return {"test": ordered(part["test"]), "source": ordered(part["source"]),
                "source_to_test": dict(sorted(part["source_to_test"].items())),
                "wrong": wrong, "wrong_share": share_of(wrong, n),
                "tests_wrong": part["tests_wrong"], "tests_wrong_share": share_of(part["tests_wrong"], tests),
                "introduced": part["introduced"], "introduced_share": share_of(part["introduced"], n),
                "tests_introduced": part["tests_introduced"],
                "tests_introduced_share": share_of(part["tests_introduced"], tests),
                "source_not_matched": n - part["source"].get(MATCHED, 0)}

    by = {name: {value: {"annotations": cell["annotations"],
                         **{s: {**ordered(cell[s]), "wrong_share": share_of(cell["annotations"] - cell[s].get(MATCHED, 0),
                                                                           cell["annotations"])}
                            for s in SEARCHES}}
                 for value, cell in sorted(values.items())}
          for name, values in sorted(counts["by"].items())}
    return {"records": counts["records"], "tests": tests, "annotations": n,
            **{s: searched(counts[s]) for s in SEARCHES}, "by": by}


def answer_relocation(output=ANSWER_RELOCATION):
    """answer_relocation.json: the answer string of the source searched again in every saved ALLOW export and chain
    state (definitions (р)) against the certified position; counts only."""
    files = sorted({p for pattern in ("**/*.allowed.jsonl", "**/states.jsonl", "**/minimal_states.jsonl")
                    for p in (ROOT / "outputs").glob(pattern) if p.is_file()})
    categories = defaultdict(relocation_counts)
    everything = relocation_counts()
    seen, seen_all = defaultdict(set), set()
    used, not_qa_handoff = [], 0
    for path in files:
        relative = path.relative_to(ROOT).as_posix()
        if relative.startswith(RELOCATION_SKIPPED):
            continue
        used.append(relative)
        with open(path, encoding="utf-8-sig") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("schema") != "qa_handoff":
                    not_qa_handoff += 1
                    continue
                kind = relocation_kind(relative, record)
                counts = categories[kind]
                counts["records"] += 1
                key = digest(json.dumps([record["context"], record["source_sha256"], record["answers"]],
                                        ensure_ascii=False, sort_keys=True).encode("utf8"))
                if key in seen[kind]:
                    continue
                seen[kind].add(key)
                rows = relocation_rows(record)
                chain = record.get("chain")
                where = {"family": f"chain_depth_{chain['depth']}" if chain else record.get("family", "unknown")}
                if kind != "other":
                    where["corpus"] = relocation_corpus(relative, record, kind)
                if chain:
                    where["mode"] = chain["mode"]
                relocation_add(counts, rows, where)
                if kind in RELOCATION_SCOPE:
                    everything["records"] += 1
                    if key not in seen_all:
                        seen_all.add(key)
                        relocation_add(everything, rows, {"category": kind, **where})
    document = {"schema": "review2_answer_relocation", "task": task_of("Задача 19"),
                "finding": "SECOND_REVIEW.md §17 (contribution B)",
                "definitions": f"{DEFINITIONS} (р)",
                "searches": {"exact": "(а) context.find(answer): the first exact occurrence (RuTransform, TAPE)",
                             "nocase": "(б) the first occurrence regardless of case (close to is_legal of TextFlint)"},
                "files": len(used), "not_qa_handoff": not_qa_handoff, "skipped": RELOCATION_SKIPPED,
                "scope": list(RELOCATION_SCOPE),
                "all": relocation_document(everything),
                "categories": {k: relocation_document(categories[k]) for k in (*RELOCATION_SCOPE, "other")
                               if k in categories}}
    output.parent.mkdir(parents=True, exist_ok=True)
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def relocation_summary(document):
    def brief(part):
        return {"tests": part["tests"], "annotations": part["annotations"],
                **{s: {**part[s]["test"], **{k: part[s][k] for k in ("wrong_share", "tests_wrong", "introduced",
                                                                      "source_not_matched")}}
                   for s in SEARCHES}}
    return {"all": brief(document["all"]), **{k: brief(v) for k, v in document["categories"].items()}}


# ---- Задача 20: the random swap of two words (EDA swap) on the sources of the ALLOW tests of S2 ---------------------

EDA_PROTOCOL = "research/eda_baseline_protocol.md"
EDA_KEY = "eda_baseline_protocol"
EDA = OUTPUT / "eda"  # the export, suite, runs and cache: texts of the eval corpora, not in git
EDA_CACHE = EDA / "cache"
EDA_RESULT = OUTPUT / "eda_baseline.json"
EDA_REVIEW = OUTPUT / "eda_review"
EDA_CORPORA = ("sberquad_val_eval", "xquad_ru")
EDA_SEED = "eda-baseline|"
EDA_REVIEW_SEED = "eda-baseline-review|"
EDA_LIMIT = 60
EDA_LAYER = "EDA"
EDA_NIR2_FALSE_ALARMS = {"sberquad_val_eval": {"ALLOW": 0.062, "B": 0.831}, "xquad_ru": {"ALLOW": 0.159, "B": 0.837}}


def eda_registered():
    """The protocol is pinned by its entry with the current hash, before any test is built or model called."""
    entry = last_entry(EDA_KEY)
    if not entry or entry["files_sha256"].get(EDA_PROTOCOL) != digest((ROOT / EDA_PROTOCOL).read_bytes()):
        raise SystemExit(f"{EDA_PROTOCOL} is not registered with its current hash (addendum --key {EDA_KEY})")
    return entry


def changed_span(before, after):
    """The sentence of `before` around its difference from `after` (scripts/qa_pilot.py::changed_sentence) as
    [begin, stop) of `before`."""
    start = 0
    while start < min(len(before), len(after)) and before[start] == after[start]:
        start += 1
    tail = 0
    while tail < min(len(before), len(after)) - start and before[-1 - tail] == after[-1 - tail]:
        tail += 1
    left, right = before.rfind(". ", 0, start), before.find(". ", len(before) - tail)
    return (0 if left < 0 else left + 2), (len(before) if right < 0 else right + 1)


def eda_tokens(text, begin, stop, golds):
    """The maximal alphanumeric runs inside [begin, stop) that touch no gold span [(start, end)]."""
    from scripts import check_word_integrity as words_
    return [(a, b) for a, b in words_.words(text) if begin <= a and b <= stop
            and not any(a < e and s < b for s, e in golds)]


def eda_pair(text, tokens, source_sha256):
    """The pair of tokens of the protocol (§3.4–3.5): pairs with different texts in order of position, one drawn by the
    generator seeded with the hash of the question; None when there is no pair."""
    import hashlib
    import random
    pairs = [(x, y) for i, x in enumerate(tokens) for y in tokens[i + 1:] if text[x[0]:x[1]] != text[y[0]:y[1]]]
    if not pairs:
        return None
    rng = random.Random(int(hashlib.sha256((EDA_SEED + source_sha256).encode("utf8")).hexdigest(), 16))
    return pairs[rng.randrange(len(pairs))]


def eda_swap(text, first, second):
    """(the text with the two tokens exchanged, the runs of its exact character map) (§3.6–3.7)."""
    (a0, a1), (b0, b1) = first, second
    new = text[:a0] + text[b0:b1] + text[a1:b0] + text[a0:a1] + text[b1:]
    blocks = [(0, a0, 0), (b0, b1, a0), (a1, b0, a0 + b1 - b0), (a0, a1, a0 + b1 - b0 + b0 - a1), (b1, len(text), b1)]
    runs = [{"source_start": s, "source_end": e, "target_start": t} for s, e, t in sorted(blocks) if e > s]
    return new, runs


def image(runs, position):
    for run in runs:
        if run["source_start"] <= position < run["source_end"]:
            return run["target_start"] + position - run["source_start"]
    raise ValueError("an unmapped position")


def eda_test(test, corpus):
    """(qa_handoff export, nir2_test record, details) of the EDA test of the question of `test` (the first ALLOW test
    of its question), or (None, None, reason)."""
    from nir2.suite import certificate_sha256
    from scripts.audit_sberquad import canonical
    source = test["source"]
    text, answers = source["context"], source["answers"]
    golds = [(s, s + len(t)) for t, s in zip(answers["text"], answers["answer_start"])]
    begin, stop = changed_span(text, test["new_context"])
    tokens = eda_tokens(text, begin, stop, golds)
    pair = eda_pair(text, tokens, test["source_sha256"])
    if pair is None:
        return None, None, {"tokens": len(tokens)}
    new, runs = eda_swap(text, *pair)
    mapped = [{"source_answer_index": i, "status": "MAPPED", "source_text": t, "source_start": s, "text": t,
               "start": image(runs, s), "end": image(runs, s) + len(t)}
              for i, (t, s) in enumerate(zip(answers["text"], answers["answer_start"]))]
    character_map = {"unit": "python_unicode_codepoint", "end_exclusive": True, "runs": runs,
                     "unmapped_source": "deleted_join_whitespace", "unmapped_target": "inserted_join_whitespace"}
    context_sha256 = digest(new)
    export = {"schema": "qa_handoff", "id": f"{test['input_index']}:eda_swap:{context_sha256}",
              "input_index": test["input_index"], "source": source, "source_sha256": test["source_sha256"],
              "context": new, "question": source["question"],
              "answers": {"text": [m["text"] for m in mapped], "answer_start": [m["start"] for m in mapped]},
              "mapped_answers": mapped, "character_map": character_map, "capitalization_changes": [],
              "punctuation_changes": [], "family": "eda_swap", "parser_check": "none",
              "status": "AUTOMATIC_ALLOW_NOT_SEMANTICALLY_VERIFIED"}
    view = [{k: m[k] for k in ("source_answer_index", "source_text", "source_start", "text", "start", "end")}
            for m in mapped]
    certificate = {"character_map": character_map, "capitalization_changes": [], "punctuation_changes": []}
    starts = [m["start"] for m in mapped]
    group = {"start": pair[0][0], "end": pair[1][1], "tokens": [list(pair[0]), list(pair[1])]}
    record = {"schema": "nir2_test", "test_id": digest(canonical([corpus, test["source_sha256"], new, starts])),
              "test_key": f"{test['source_sha256']}:{context_sha256}:{','.join(map(str, starts))}", "corpus": corpus,
              "source": source, "source_sha256": test["source_sha256"], "context_cluster": digest(text),
              "question": source["question"], "new_context": new, "new_context_sha256": context_sha256,
              "mapped_answers": view, "status": EDA_LAYER, "reason_codes": [], "layers": [EDA_LAYER],
              "primary": {"candidate_id": export["id"], "family": "eda_swap", "position": "random_swap",
                          "group": group, "status": EDA_LAYER, "reason_codes": [],
                          "certificate_sha256": certificate_sha256(test["source_sha256"], source["question"],
                                                                   certificate, view)},
              "certificate": certificate, "derivations": [], "input_index": test["input_index"],
              "generator": {"eda_protocol": EDA_PROTOCOL, "first_allow_test": test["test_id"]}}
    return export, record, {"tokens": len(tokens), "sentence": [begin, stop]}


def s2_suite(corpus):
    return ROOT / f"outputs/nir2/eval/suites/{corpus}/S2/suite.jsonl"


def first_allow_tests(corpus):
    """{source_sha256: the first ALLOW test of the question} in the order of the lines of the suite S2."""
    first = {}
    with open(s2_suite(corpus), encoding="utf8") as stream:
        for line in stream:
            test = json.loads(line)
            if "ALLOW" in test["layers"] and test["source_sha256"] not in first:
                first[test["source_sha256"]] = test
    return first


def eda_build(corpus, directory=None):
    """The export and the suite of the EDA tests of a corpus in `directory` (default EDA/<corpus>), checked by both
    checkers in separate processes; -> counts and hashes."""
    import subprocess
    from scripts.audit_sberquad import canonical
    directory = Path(directory or EDA / corpus)
    first = first_allow_tests(corpus)
    exports, records, skipped, tokens = [], [], 0, []
    for test in first.values():
        export, record, details = eda_test(test, corpus)
        tokens.append(details["tokens"])
        if export is None:
            skipped += 1
            continue
        exports.append(export)
        records.append(record)
    directory.mkdir(parents=True, exist_ok=True)
    export_path, suite_path = directory / "export.jsonl", directory / "suite.jsonl"
    nir4_protocol.write_atomic(export_path, "".join(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n"
                                                    for e in exports))
    nir4_protocol.write_atomic(suite_path, "".join(canonical(r) + "\n" for r in records))
    checks = {}
    for name, command in (("check_qa_export", [sys.executable, str(ROOT / "scripts/check_qa_export.py")]),
                          ("check_word_integrity", [sys.executable, "-I", "-S",
                                                    str(ROOT / "scripts/check_word_integrity.py"),
                                                    # the checker of the protocol of the EDA swap (Задача 20): W1–W4;
                                                    # W5 refuses most random swaps (decision of the user 14.10.2026)
                                                    "--without-w5"])):
        done = subprocess.run([*command, str(export_path)], capture_output=True, text=True, encoding="utf-8")
        if done.returncode:
            raise SystemExit(f"{corpus}: {name} refuses the EDA export: {done.stderr[-500:]}")
        result = json.loads(done.stdout)
        checks[name] = {k: result[k] for k in ("records", "records_failed", "annotations") if k in result}
    from statistics import median
    return {"source_questions": len(first), "tests": len(records), "without_a_pair": skipped,
            "contexts": len({r["context_cluster"] for r in records}),
            "eligible_tokens": {"min": min(tokens), "median": median(tokens), "max": max(tokens)},
            "checkers": checks, "export_sha256": digest(export_path.read_bytes()),
            "suite_sha256": digest(suite_path.read_bytes())}


def eda_models(corpus):
    from nir2 import models, runner
    return [m for m in models.MODELS if runner.admitted(m, corpus)]


def eda_seed_cache(corpus, model, cache_dir=EDA_CACHE):
    """The answers of the model on the sources (the source_prediction of the first ALLOW test of each question in its
    S2 records) put into the cache of the EDA runs; the key the run computes must be the recorded cache_key."""
    from nir2 import runner
    identity = runner.model_identity(model)
    cache = runner.Cache(cache_dir, identity)
    records = {}
    with open(ROOT / f"outputs/nir2/eval/runs/{corpus}/{model}/S2/predictions.jsonl", encoding="utf8") as stream:
        for line in stream:
            record = json.loads(line)
            records[record["test_id"]] = record
    entries, seen = [], set()
    for test in first_allow_tests(corpus).values():
        prediction = records[test["test_id"]]["source_prediction"]
        key = cache.key(test["source"]["context"], test["question"])
        if key != prediction["cache_key"]:
            raise SystemExit(f"{corpus}/{model}: the key of the source differs from the recorded cache_key")
        if key in seen or key in cache.entries:
            continue
        seen.add(key)
        entries.append({"key": key, "device": "nir2_s2_records",
                        **{f: prediction[f] for f in ("text", "start", "end", "score", "empty")}})
    cache.add(entries)
    return {"seeded": len(entries), "cache_directory": cache.directory.relative_to(ROOT).as_posix()}


def gpu_snapshot():
    import subprocess
    try:
        done = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": str(error)}
    cards = []
    for line in done.stdout.strip().splitlines():
        index, name, used, total, load = [x.strip() for x in line.split(",")]
        cards.append({"index": int(index), "name": name, "memory_used_mib": int(used), "memory_total_mib": int(total),
                      "utilization_percent": int(load)})
    return {"at_utc": nir4_protocol.now(), "cards": cards}


def eda_run_dir(corpus, model):
    return EDA / "runs" / corpus / model


def eda_run(corpus, model):
    """One model on the EDA suite of a corpus through scripts/nir2_run.py (GPU) with the cache of the EDA runs; a
    stopped run is continued with --resume. -> the GPU state before it and the summary of the run."""
    import subprocess
    directory = eda_run_dir(corpus, model)
    manifest = directory / "run.json"
    status = json.loads(manifest.read_text(encoding="utf8"))["status"] if manifest.exists() else None
    before = gpu_snapshot()
    if status != "complete":
        seeded = eda_seed_cache(corpus, model)
        done = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts/nir2_run.py"), "--model", model,
                               "--corpus", corpus, "--kind", "suite",
                               "--input", (EDA / corpus / "suite.jsonl").relative_to(ROOT).as_posix(),
                               "--output", directory.relative_to(ROOT).as_posix(),
                               "--cache-dir", EDA_CACHE.relative_to(ROOT).as_posix(), *(["--resume"] if status else [])],
                              cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        if done.returncode:
            raise SystemExit(f"{corpus}/{model}: nir2_run.py failed: {done.stderr[-1500:]}")
    else:
        seeded = None
    run = json.loads(manifest.read_text(encoding="utf8"))
    if run["status"] != "complete":
        raise SystemExit(f"{corpus}/{model}: the run stopped before the end; repeat the command to continue")
    return {"gpu_before": before, "seeded": seeded, "invocations": run["invocations"]}


def main_corpus(corpus_name):
    """The resampling matrix of a corpus of the main experiment of NIR-2 (every run of summary.json, as
    nir2_pairs builds it) and {model: the kept records of its S2 run}."""
    from nir2 import metrics
    summary = json.loads((ROOT / "outputs/nir2/eval/summary.json").read_text(encoding="utf8"))
    runs = [metrics.read_run(ROOT / r["path"]) for r in summary["runs"] if r["corpus"] == corpus_name]
    kept = {(r["suite"], r["model"]): metrics.admitted(r["records"], r["model"], corpus_name)[0] for r in runs}
    corpus = metrics.Corpus({x["context_cluster"] for rs in kept.values() for x in rs})
    return corpus, {m: rs for (s, m), rs in kept.items() if s == "S2"}


def rate_draws(corpus, rows, num, den):
    """rate() and its resampled ratios."""
    import numpy as np
    entry = rate(corpus, rows, num, den)
    numerator, denominator = corpus.vector(rows, num), corpus.vector(rows, den)
    with np.errstate(invalid="ignore", divide="ignore"):
        return entry, (corpus.weights @ numerator) / (corpus.weights @ denominator)


def eda_records(corpus, model):
    from nir2 import metrics
    run = metrics.read_run(eda_run_dir(corpus, model))
    return metrics.admitted(run["records"], model, corpus)[0], run["predictions_sha256"]


def eda_pair_measure(corpus_matrix, eda_rows, allow_rows):
    """V0, V1 on the EDA tests and the ALLOW tests of the same sources, the paired difference EDA − ALLOW and the
    descriptive numbers of the EDA tests."""
    from nir2 import metrics
    out = {}
    for name in ("V0", "V1"):
        eda, eda_draws = rate_draws(corpus_matrix, eda_rows, f"v_{name}", f"ok_{name}")
        allow, allow_draws = rate_draws(corpus_matrix, allow_rows, f"v_{name}", f"ok_{name}")
        out[name] = {"eda": {"violations": sum(r[f"v_{name}"] for r in eda_rows),
                             "source_correct": sum(r[f"ok_{name}"] for r in eda_rows), "violation_rate": eda},
                     "allow": {"violations": sum(r[f"v_{name}"] for r in allow_rows),
                               "source_correct": sum(r[f"ok_{name}"] for r in allow_rows), "violation_rate": allow},
                     "eda_minus_allow": {"value": round(eda["value"] - allow["value"], metrics.DIGITS),
                                         "ci95": metrics.interval(eda_draws - allow_draws)}}
    group = metrics.group(corpus_matrix, eda_rows)[0]
    out["eda_descriptive"] = {"tests": len(eda_rows), "up": group["improved"],
                              "changed_answer_share": round(group["inconsistent"] / len(eda_rows), metrics.DIGITS),
                              "delta_f1": group["degradation"],
                              "divergence_of_violations": group["divergence_of_violations"]}
    return out


def eda_analysis(builds=None, runs=None):
    """{corpus: {models: {model: measure}, violating tests}} and the problems (ALLOW against measure_nir2.json)."""
    measured = json.loads(MEASURE_NIR2.read_text(encoding="utf8"))
    published = {(p["corpus"], p["model"]): p["layers"] for p in measured["pairs"] if p["group"] == "main"}
    corpora, problems, violating = {}, [], {}
    for corpus_name in EDA_CORPORA:
        corpus_matrix, allow_records = main_corpus(corpus_name)
        golds = gold_index([s2_suite(corpus_name).relative_to(ROOT).as_posix(),
                            (EDA / corpus_name / "suite.jsonl").relative_to(ROOT).as_posix()])
        part = {"models": {}}
        violating[corpus_name] = defaultdict(dict)
        for model in eda_models(corpus_name):
            records, sha = eda_records(corpus_name, model)
            eda_rows, eda_problems = measure_rows(records, golds)
            allow_rows, allow_problems = measure_rows([r for r in allow_records[model] if "ALLOW" in r["layers"]],
                                                      golds)
            if eda_problems or allow_problems:
                problems.append(f"{corpus_name}/{model}: {dict(eda_problems)} {dict(allow_problems)}")
            entry = eda_pair_measure(corpus_matrix, eda_rows, allow_rows)
            stored = published[(corpus_name, model)]
            for name in ("V0", "V1"):
                if entry[name]["allow"]["violation_rate"] != stored["ALLOW"]["variants"][name]["violation_rate"]:
                    problems.append(f"{corpus_name}/{model}: ALLOW {name} differs from measure_nir2.json")
            entry["b_layer_v0"] = stored["B"]["variants"]["V0"]["violation_rate"]
            entry["predictions_sha256"] = sha
            if runs:
                entry["run"] = runs.get(f"{corpus_name}/{model}")
            part["models"][model] = entry
            for record in records:
                if record["violation"]:
                    violating[corpus_name][record["test_id"]][model] = record
        if builds:
            part["build"] = builds.get(corpus_name)
        part["violating_tests"] = len(violating[corpus_name])
        part["violation_pairs"] = sum(len(v) for v in violating[corpus_name].values())
        part["source_correct_pairs"] = sum(e["V0"]["eda"]["source_correct"] for e in part["models"].values())
        corpora[corpus_name] = part
    return corpora, problems, violating


def eda_allocation(counts, limit=EDA_LIMIT):
    """Places of the review per corpus: all when the total is within the limit, else proportional by the largest
    remainders, at least one per corpus with violating tests."""
    total = sum(counts.values())
    if total <= limit:
        return dict(counts)
    quotas = {c: limit * n / total for c, n in counts.items()}
    places = {c: max(1 if counts[c] else 0, int(quotas[c])) for c in counts}
    order = sorted(counts, key=lambda c: (-(quotas[c] - int(quotas[c])), c))
    while sum(places.values()) < limit:
        for c in order:
            if sum(places.values()) < limit and places[c] < counts[c]:
                places[c] += 1
    return places


def eda_packet(violating, directory=EDA_REVIEW):
    """The review packet of the EDA tests violated by at least one model (protocol §7), made once."""
    from nir2 import triage
    from scripts.audit_sberquad import canonical
    directory = Path(directory)
    if (directory / "key.json").exists():
        raise SystemExit("the EDA review packet exists; it is made once")
    places = eda_allocation({c: len(v) for c, v in violating.items()})
    chosen = []
    for corpus_name in EDA_CORPORA:
        ranked = sorted(violating[corpus_name], key=lambda t: (digest(EDA_REVIEW_SEED + t), t))
        chosen += [(corpus_name, t) for t in ranked[:places[corpus_name]]]
    tests = {}
    for corpus_name in EDA_CORPORA:
        with open(EDA / corpus_name / "suite.jsonl", encoding="utf8") as stream:
            tests.update({t["test_id"]: t for t in map(json.loads, stream)})
    units = sorted(chosen, key=lambda u: (digest(f"{EDA_REVIEW_SEED}packet|{u[1]}"), u[1]))
    packet, items = [], {}
    for number, (corpus_name, test_id) in enumerate(units, 1):
        by_model = violating[corpus_name][test_id]
        answers = sorted(by_model, key=lambda m: (digest(f"{EDA_REVIEW_SEED}answers|{test_id}|{m}"), m))
        item = f"E{number:03d}"
        packet.append(triage.packet_item(item, tests[test_id], [by_model[m] for m in answers]))
        items[test_id] = {"test_id": test_id, "test_key": tests[test_id]["test_key"], "prior": None,
                          "review_item": item, "answers": {chr(65 + i): m for i, m in enumerate(answers)},
                          "corpus": corpus_name, "context_cluster": tests[test_id]["context_cluster"]}
    directory.mkdir(parents=True, exist_ok=True)
    nir4_protocol.write_atomic(directory / "packet.jsonl", "".join(json.dumps(p, ensure_ascii=False) + "\n"
                                                                   for p in packet))
    key = {"schema": "review2_eda_review_key", "protocol": EDA_PROTOCOL, "seed": EDA_REVIEW_SEED,
           "limit": EDA_LIMIT, "packet_sha256": digest((directory / "packet.jsonl").read_bytes()),
           "rubric": triage.RUBRIC, "population": {c: len(v) for c, v in violating.items()}, "places": places,
           "tests": items}
    nir4_protocol.write_atomic(directory / "key.json", json.dumps(key, ensure_ascii=False, indent=1) + "\n")
    template = {"packet_sha256": key["packet_sha256"], "reviewer": None, "independent": False, "procedure": None,
                "reviews": {p["item"]: {"label": None, "model_error_types": {}, "note": ""} for p in packet}}
    nir4_protocol.write_atomic(directory / "reviews.template.json",
                               json.dumps(template, ensure_ascii=False, indent=1) + "\n")
    return {"items": len(packet), "places": places, "population": key["population"]}


def eda_reading(violating, corpora, directory=EDA_REVIEW):
    """The false-alarm shares of the reviewed (test, model) pairs per corpus, pooled over the models, each pair weighted
    by 1 / the inclusion probability of its test in the corpus (nir2/reading.py::pooled)."""
    from nir2 import reading, triage
    key, reviews, labels = triage.read_reviews(directory)
    out = {"reviewer": reviews.get("reviewer"), "independent": reviews.get("independent"),
           "packet_sha256": key["packet_sha256"], "corpora": {}}
    for corpus_name in EDA_CORPORA:
        corpus_matrix, _ = main_corpus(corpus_name)
        population, places = key["population"][corpus_name], key["places"][corpus_name]
        rows = [{"context_cluster": entry["context_cluster"], "test_id": test_id, "model": model,
                 "label": labels[test_id]["label"], "weight": population / places}
                for test_id, entry in sorted(key["tests"].items()) if entry["corpus"] == corpus_name
                for model in sorted(violating[corpus_name][test_id])]
        result, _ = reading.pooled(corpus_matrix, rows, corpora[corpus_name]["source_correct_pairs"])
        result.update(tests_reviewed=places, violating_tests=population,
                      test_labels=dict(sorted(Counter(labels[t]["label"] for t, e in key["tests"].items()
                                                      if e["corpus"] == corpus_name).items())),
                      nir2_false_alarm_lower=EDA_NIR2_FALSE_ALARMS[corpus_name])
        out["corpora"][corpus_name] = result
    return out


def eda_baseline(build=False, run=False, packet=False, output=EDA_RESULT):
    """eda_baseline.json (protocol research/eda_baseline_protocol.md): the build of the EDA suites, the runs, V0 and V1
    against ALLOW, the review packet (once) and its reading when the labels are there; counts, ids and hashes only."""
    eda_registered()
    builds_path, runs_path = EDA / "builds.json", EDA / "runs.json"
    if build:
        builds = {c: eda_build(c) for c in EDA_CORPORA}
        nir4_protocol.write_atomic(builds_path, json.dumps(builds, ensure_ascii=False, indent=1) + "\n")
    builds = json.loads(builds_path.read_text(encoding="utf8"))
    for corpus_name in EDA_CORPORA:
        if digest((EDA / corpus_name / "suite.jsonl").read_bytes()) != builds[corpus_name]["suite_sha256"]:
            raise SystemExit(f"{corpus_name}: the EDA suite differs from its build")
    runs = json.loads(runs_path.read_text(encoding="utf8")) if runs_path.exists() else {}
    if run:
        for corpus_name in EDA_CORPORA:
            for model in eda_models(corpus_name):
                name = f"{corpus_name}/{model}"
                if name not in runs:
                    runs[name] = eda_run(corpus_name, model)
                    nir4_protocol.write_atomic(runs_path, json.dumps(runs, ensure_ascii=False, indent=1) + "\n")
    corpora, problems, violating = eda_analysis(builds, runs)
    document = {"schema": "review2_eda_baseline", "task": task_of("Задача 20"), "finding": "SECOND_REVIEW.md §16",
                "protocol": {EDA_PROTOCOL: digest((ROOT / EDA_PROTOCOL).read_bytes())},
                "definitions": f"{DEFINITIONS} (а): V0, V1", "corpora": corpora, "problems": problems,
                "not_in_git": [p.relative_to(ROOT).as_posix() for p in (EDA,)]}
    if packet:
        eda_packet(violating)
    if (EDA_REVIEW / "key.json").exists():
        key = json.loads((EDA_REVIEW / "key.json").read_text(encoding="utf8"))
        document["packet"] = {"items": len(key["tests"]), "places": key["places"], "population": key["population"],
                              "packet_sha256": key["packet_sha256"]}
    if (EDA_REVIEW / "reviews.json").exists():
        document["review"] = eda_reading(violating, corpora)
    output.parent.mkdir(parents=True, exist_ok=True)
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def eda_summary(document):
    summary = {}
    for corpus_name, part in document["corpora"].items():
        summary[corpus_name] = {
            "tests": part["build"]["tests"], "violating_tests": part["violating_tests"],
            "models": {m: {name: {"eda": e[name]["eda"]["violation_rate"]["value"],
                                  "allow": e[name]["allow"]["violation_rate"]["value"],
                                  "difference": e[name]["eda_minus_allow"]}
                           for name in ("V0", "V1")} for m, e in part["models"].items()}}
        if "review" in document:
            review = document["review"]["corpora"][corpus_name]
            summary[corpus_name]["false_alarm"] = {k: review[k] for k in ("false_alarm", "false_alarm_upper")}
    return summary


# ---- Доработка комплекса, Задача 1: the guard case (PLAN_NIR4_FINISH.md; research/method.md §22) --------------------

FINISH_OUTPUT = ROOT / "outputs/nir4/finish"  # the results of PLAN_NIR4_FINISH.md (counts, ids and hashes only)
CASE_SCAN = FINISH_OUTPUT / "case_scan.json"
CASE = "case"
CASE_RULE = {"not_fixed_min": 15, "not_fixed_of": 18, "unchanged_max": 35, "unchanged_of": 707}  # method.md §22.4
CASE_DEFINITIONS = ("method_md-7", "method_md-8")  # §22 and its clarification §22.6, recorded before the scan
CASE_CLASSES = {  # the class of a casing error the patch did not fix: (kind, reason) of outputs/nir4/recase/regression.json
    ("capital_inside", "PROPN, unknown to the dictionary: the rule keeps the behaviour before the patch"):
        "capital_inside|propn_unknown",
    ("capital_inside", "no PROPN tag, unknown to the dictionary: the rule keeps the behaviour before the patch"):
        "capital_inside|no_propn_unknown",
    ("lower_name", "no PROPN tag, unknown to the dictionary: the rule keeps the behaviour before the patch"):
        "lower_name|no_propn_unknown",
    ("lower_name", "no PROPN tag, only common readings: the rule keeps the behaviour before the patch"):
        "lower_name|no_propn_only_common"}


def case_view(parsed, move, names=(CASE,)):
    """{guard: codes} of the guards `names` on a move and the part of speech of the formerly initial word w (the first
    token of sigma by the first parser; method.md §22.2) — no text."""
    from nir4.detectors import Context, check_move
    return check_move(parsed, parsed, move, names), Context(parsed, parsed, move).sigma[0]["pos"]


def case_state(job):
    """One labelled state of the regression set: its steps derived again by the current core in each mode (as
    scripts/nir4_detectors.py::reproduce) and the guard case on every step."""
    from scripts import nir3_eval, nir4_detectors as det
    rows = det.WORKER.setdefault("rows", {})
    if not rows:
        rows.update({c: nir3_eval.rows_of(c) for c in GUARD_CORPORA})
    state_id, exports = job
    result = {"state_id": state_id, "modes": {}}
    for mode, export in sorted(exports.items()):
        steps, error = det.derive_steps(export, rows)
        if error:
            result["modes"][mode] = {"error": error}
            continue
        found = []
        for text, move, old in steps:
            codes, pos = case_view(det.WORKER["parse"].parse(text), move)
            found.append({"step": old["step"], "family": move["family"], "generator_status": move["decision"]["status"],
                          "codes": codes[CASE], "pos": pos})
        result["modes"][mode] = {"steps": found}
    return result


def case_layer1_question(job):
    """Layer 1 of R1|P-strict of one question of the stored spaces of NIR-3: the guard case and the guards focus and
    boundaries on the move of every state of length 1 (the moves of the source, its first parse; method.md §22.5)."""
    import pickle
    import zlib
    from scripts import nir3_eval, nir4_detectors as det  # noqa: F401  (the classes of the pickled spaces)
    corpus, index, path = job
    spaces_ = pickle.loads(zlib.decompress(Path(path).read_bytes()))
    base, space = spaces_["R1|P-base"], spaces_["R1|P-strict"]
    result = {"corpus": corpus, "input_index": index, "states": []}
    if base.root is None:
        return result
    parsed = det.WORKER["parse"].parse(base.source["context"])
    moves = {m["move_id"]: m for m in base.source_moves}
    for state in space.representative.values():
        if len(state.moves) != 1:
            continue
        move = moves[state.moves[0]["move_id"]]
        codes, pos = case_view(parsed, move, (CASE,) + GUARDS)
        result["states"].append({"state_id": state.state_id, "codes": codes, "pos": pos,
                                 "generator_status": move["decision"]["status"]})
    return result


def case_regression_states():
    """(the 18 casing errors the patch did not fix with their class and step, the 707 states without a casing error):
    the labelled states of outputs/nir3/recase_regression.json; the 18 — outputs/nir4/recase/regression.json, fixed
    false (method.md §22.4)."""
    nir3_set = json.loads((ROOT / "outputs/nir3/recase_regression.json").read_text(encoding="utf-8"))
    patched = json.loads((ROOT / "outputs/nir4/recase/regression.json").read_text(encoding="utf-8"))
    by_id = {s["state_id"]: s for s in nir3_set["casing"]}
    not_fixed = []
    for entry in patched["regression_set"]["casing"]:
        if not entry["fixed"]:
            state = by_id[entry["state_id"]]
            not_fixed.append({**state, "class": CASE_CLASSES[(entry["kind"], entry["reason"])],
                              "casing_step": state["casing"]["step"]})
    return not_fixed, nir3_set["unchanged"]


def case_jobs(states):
    """(state id, {mode: export}): one export per mode among the combinations the state was found in (as reproduce)."""
    from scripts.nir4_patch import exports_of
    exports = exports_of(states)
    jobs = []
    for state in states:
        chosen = {}
        for found in state["found"]:
            combo = found.split("|", 1)[1]
            mode = combo.split("|")[0]
            if mode not in chosen and (state["state_id"], combo) in exports:
                chosen[mode] = exports[(state["state_id"], combo)]
        jobs.append((state["state_id"], chosen))
    return jobs


def case_flags(result, step=None):
    """(flagged in at least one derived mode, in every derived mode, the steps flagged) at the step `step` or at any
    step; a state derived in no mode is not flagged."""
    modes = [m for m in result["modes"].values() if "steps" in m]
    flagged = [[s for s in m["steps"] if s["codes"] and (step is None or s["step"] == step)] for m in modes]
    return any(flagged), bool(modes) and all(flagged), [s for found in flagged for s in found]


def case_breakdown(steps_of_states):
    """{by_code, by_pos, by_code_and_pos}: the states counted once per code and per part of speech of w over their
    flagged steps (method.md §22.6, decision of the user: which code gives false flags)."""
    by_code, by_pos, by_both = Counter(), Counter(), defaultdict(Counter)
    for steps in steps_of_states:
        codes = {c for s in steps for c in s["codes"]}
        pairs = {(c, s["pos"]) for s in steps for c in s["codes"]}
        by_code.update(codes)
        by_pos.update({s["pos"] for s in steps})
        for code, pos in pairs:
            by_both[code][pos] += 1
    return {"by_code": dict(sorted(by_code.items())), "by_pos": dict(sorted(by_pos.items())),
            "by_code_and_pos": {c: dict(sorted(v.items())) for c, v in sorted(by_both.items())}}


def case_regression(not_fixed, unchanged, results):
    by_id = {r["state_id"]: r for r in results}
    derived = {i for i, r in by_id.items() if any("steps" in m for m in r["modes"].values())}
    errors = Counter(m["error"].split(":", 1)[1].strip() for r in results for m in r["modes"].values() if "error" in m)
    part = {"states": len(not_fixed), "not_derived": sorted(s["state_id"] for s in not_fixed
                                                            if s["state_id"] not in derived)}
    at_step = {s["state_id"]: case_flags(by_id[s["state_id"]], s["casing_step"]) for s in not_fixed}
    any_step = {s["state_id"]: case_flags(by_id[s["state_id"]]) for s in not_fixed}
    part.update({
        "flagged": sum(f[0] for f in at_step.values()),
        "flagged_every_mode": sum(f[1] for f in at_step.values()),
        "flagged_any_step": sum(f[0] for f in any_step.values()),
        "by_class": {c: {"states": sum(1 for s in not_fixed if s["class"] == c),
                         "flagged": sum(at_step[s["state_id"]][0] for s in not_fixed if s["class"] == c)}
                     for c in sorted({s["class"] for s in not_fixed})},
        "casing_step_generator_status": dict(sorted(Counter(
            next(x["generator_status"] for m in by_id[s["state_id"]]["modes"].values() for x in m.get("steps", [])
                 if x["step"] == s["casing_step"]) for s in not_fixed if s["state_id"] in derived).items())),
        **case_breakdown([at_step[i][2] for i in sorted(at_step) if at_step[i][0]]),
        "flagged_ids": sorted(i for i, f in at_step.items() if f[0]),
        "not_flagged_ids": sorted(i for i, f in at_step.items() if not f[0])})
    flags = {s["state_id"]: case_flags(by_id[s["state_id"]]) for s in unchanged}
    rest = {"states": len(unchanged),
            "not_derived": sorted(s["state_id"] for s in unchanged if s["state_id"] not in derived),
            "flagged": sum(f[0] for f in flags.values()), "flagged_every_mode": sum(f[1] for f in flags.values()),
            "flagged_by_label": dict(sorted(Counter(s["label"] for s in unchanged if flags[s["state_id"]][0]).items())),
            "labels": dict(sorted(Counter(s["label"] for s in unchanged).items())),
            "flagged_steps_generator_status": dict(sorted(Counter(
                x["generator_status"] for f in flags.values() for x in f[2]).items())),
            **case_breakdown([flags[i][2] for i in sorted(flags) if flags[i][0]]),
            "flagged_ids": sorted(i for i, f in flags.items() if f[0])}
    return {"counted_states": len(not_fixed) + len(unchanged), "derived": len(derived),
            "errors": dict(sorted(errors.items())), "not_fixed": part, "unchanged": rest}


def case_layer1(results):
    by_corpus = {}
    for corpus in LAYER1_CORPORA:
        states = [s for r in results if r["corpus"] == corpus for s in r["states"]]
        flagged = [s for s in states if s["codes"][CASE]]
        others = [s for s in states if any(s["codes"][g] for g in GUARDS)]
        union = [s for s in states if any(s["codes"].values())]
        by_corpus[corpus] = {
            "questions": sum(1 for r in results if r["corpus"] == corpus),
            "questions_with_layer1": sum(1 for r in results if r["corpus"] == corpus and r["states"]),
            "states": len(states), "flagged": len(flagged), "share": share_of(len(flagged), len(states)),
            "flagged_by_generator_status": dict(sorted(Counter(s["generator_status"] for s in flagged).items())),
            **case_breakdown([[{"codes": s["codes"][CASE], "pos": s["pos"]}] for s in flagged]),
            "focus_boundaries": {"flagged": len(others), "share": share_of(len(others), len(states))},
            "with_focus_boundaries": {"flagged": len(union), "share": share_of(len(union), len(states))},
            "only_case": len([s for s in flagged if not any(s["codes"][g] for g in GUARDS)]),
            "flagged_ids": sorted(f"{r['input_index']}:{s['state_id'][:16]}" for r in results if r["corpus"] == corpus
                                  for s in r["states"] if s["codes"][CASE])}
    return by_corpus


def case_scan(output=CASE_SCAN, workers=None):
    """outputs/nir4/finish/case_scan.json (counts and ids only): the guard case on the regression set of 748 labelled
    states with the decision by the rule of method.md §22.4, and on layer 1 of R1|P-strict of eval and XQuAD (§22.5)."""
    import time
    from concurrent.futures import ProcessPoolExecutor
    from nir4.pipeline import code_hashes
    manifest = json.loads(nir4_protocol.MANIFEST.read_text(encoding="utf-8"))
    entries = {e["key"]: e for e in manifest["addenda"] if e.get("kind") == "definitions"}
    if any(k not in entries for k in CASE_DEFINITIONS):
        raise SystemExit(f"the definitions {CASE_DEFINITIONS} are not recorded: nothing is counted")
    method = digest((ROOT / "research/method.md").read_bytes())
    if entries[CASE_DEFINITIONS[-1]]["definitions_sha256"]["research/method.md"] != method:
        raise SystemExit("research/method.md differs from its entry method_md-8: nothing is counted")
    not_fixed, unchanged = case_regression_states()
    started = time.time()
    layer_jobs = []
    for corpus in LAYER1_CORPORA:
        directory = ROOT / "outputs/nir3/eval/runs/spaces" / corpus
        layer_jobs += [(corpus, int(p_.name.split(".")[0]), str(p_)) for p_ in
                       sorted(directory.glob("*.pkl.z"), key=lambda p_: int(p_.name.split(".")[0]))]
    with ProcessPoolExecutor(workers, initializer=guards_init) as pool:
        states = list(pool.map(case_state, case_jobs(not_fixed + unchanged), chunksize=2))
        layer = list(pool.map(case_layer1_question, layer_jobs, chunksize=4))
    regression = case_regression(not_fixed, unchanged, states)
    flagged, false_flags = regression["not_fixed"]["flagged"], regression["unchanged"]["flagged"]
    accepted = (flagged >= CASE_RULE["not_fixed_min"] and false_flags <= CASE_RULE["unchanged_max"]
                and regression["not_fixed"]["states"] == CASE_RULE["not_fixed_of"]
                and regression["unchanged"]["states"] == CASE_RULE["unchanged_of"])
    document = {
        "schema": "nir4_finish_case_scan", "task": task_of("Задача 1", FINISH),
        "definitions": {"research/method.md": method, "entries": list(CASE_DEFINITIONS), "sections": "§22, §22.6"},
        "code": code_hashes(["nir4/detectors/*.py", "scripts/review2.py"]),
        "independent": False,
        "labels": "the labels of the regression set are those of the review of NIR-3 (the assistant, independent: "
                  "false); the classes of the 18 — outputs/nir4/recase/regression.json",
        "sources": {p: digest((ROOT / p).read_bytes()) for p in ("outputs/nir3/recase_regression.json",
                                                                  "outputs/nir4/recase/regression.json")},
        "rule": {**CASE_RULE, "text": "the guard enters the recommended settings if it flags at least 15 of the 18 "
                                      "casing errors the patch did not fix (at the step of the error, in at least one "
                                      "mode) and at most 35 of the 707 states without a casing error (any step, at "
                                      "least one mode); otherwise it stays an option (research/method.md §22.4)"},
        "decision": {"not_fixed_flagged": flagged, "unchanged_flagged": false_flags, "accepted": accepted,
                     "words": ("принят: входит в рекомендуемые настройки" if accepted
                               else "не принят: остаётся опцией generator.guards")},
        "regression_set": {"labelled": 748, "casing": 41, "fixed_by_the_patch": 41 - len(not_fixed),
                           "not_fixed": len(not_fixed), "unchanged": len(unchanged),
                           "note": "the 23 casing errors the patch fixed are not counted (method.md §22.4)"},
        "regression": regression, "layer1_r1_p_strict": case_layer1(layer),
        "seconds": round(time.time() - started, 1)}
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


BROAD_NOTE = "после замера, на решение не влияет"


def broad_outside(text):
    """The broad reading of «outside the dictionary» (after the scan, not the definition of method.md §22.2): the whole
    word unknown to the dictionary, or, for a word with a hyphen inside, at least one part."""
    from nir4.detectors import case
    parts = [part for part in text.split("-") if any(ch.isalpha() for ch in part)]
    hyphen = "-" in text[1:-1] and len(parts) >= 2
    return not case.known(text) or (hyphen and any(not case.known(part) for part in parts))


def case_miss_reason(parsed, move):
    """Why the guard is silent on a step, by the attributes of w only (no text)."""
    from nir4.detectors import Context, case
    ctx = Context(parsed, parsed, move)
    word = ctx.sigma[0]
    if word["pos"] == "PUNCT":
        return "the first token of sigma is punctuation"
    if case.leaves_start(ctx, word) is None:
        return "w does not leave the start"
    if case.known(word["text"]) and not case.name_reading(word["text"]):
        return "known to the dictionary without a name reading"
    return "other"


def case_state_broad(job):
    """case_state with the broad reading of «outside the dictionary» put into the guard for this job only, and the
    reason of silence at every step."""
    from scripts import nir3_eval, nir4_detectors as det
    from nir4.detectors import case
    rows = det.WORKER.setdefault("rows", {})
    if not rows:
        rows.update({c: nir3_eval.rows_of(c) for c in GUARD_CORPORA})
    state_id, exports = job
    result = {"state_id": state_id, "modes": {}}
    narrow = case.outside_dictionary
    case.outside_dictionary = broad_outside
    try:
        for mode, export in sorted(exports.items()):
            steps, error = det.derive_steps(export, rows)
            if error:
                result["modes"][mode] = {"error": error}
                continue
            found = []
            for text, move, old in steps:
                parsed = det.WORKER["parse"].parse(text)
                codes, pos = case_view(parsed, move)
                entry = {"step": old["step"], "family": move["family"], "generator_status": move["decision"]["status"],
                         "codes": codes[CASE], "pos": pos}
                if not codes[CASE]:
                    entry["silent"] = case_miss_reason(parsed, move)
                found.append(entry)
            result["modes"][mode] = {"steps": found}
    finally:
        case.outside_dictionary = narrow
    return result


def case_broad(output=CASE_SCAN, workers=None):
    """The descriptive count of the user's request after the scan (13.10.2026): the regression set with the broad reading
    of «outside the dictionary», added to case_scan.json as the block broad_reading; the fields of the scan, its rule
    and its decision are kept as they are."""
    from concurrent.futures import ProcessPoolExecutor
    document = json.loads(Path(output).read_text(encoding="utf-8"))
    if "broad_reading" in document:
        raise SystemExit("the block broad_reading is there already")
    not_fixed, unchanged = case_regression_states()
    with ProcessPoolExecutor(workers, initializer=guards_init) as pool:
        results = list(pool.map(case_state_broad, case_jobs(not_fixed + unchanged), chunksize=2))
    regression = case_regression(not_fixed, unchanged, results)
    by_id = {r["state_id"]: r for r in results}
    silent = []
    for state in not_fixed:
        if state["state_id"] in regression["not_fixed"]["flagged_ids"]:
            continue
        reasons = sorted({s["silent"] for m in by_id[state["state_id"]]["modes"].values() for s in m.get("steps", [])
                          if s["step"] == state["casing_step"] and "silent" in s})
        silent.append({"state_id": state["state_id"], "class": state["class"], "reasons": reasons})
    part, rest = regression["not_fixed"], regression["unchanged"]
    document["broad_reading"] = {
        "note": BROAD_NOTE,
        "reading": "outside the dictionary: the whole word unknown to the dictionary, or, for a word with a hyphen "
                   "inside, at least one part (the definition of method.md §22.2: for a word with a hyphen, at least "
                   "one part only); the other conditions, the counting and the rule as in §22.4",
        "not_fixed": {"states": part["states"], "flagged": part["flagged"], "by_class": part["by_class"],
                      "by_code": part["by_code"], "flagged_ids": part["flagged_ids"], "not_flagged": silent},
        "unchanged": {"states": rest["states"], "flagged": rest["flagged"], "by_code": rest["by_code"],
                      "by_code_and_pos": rest["by_code_and_pos"], "flagged_by_label": rest["flagged_by_label"],
                      "flagged_ids": rest["flagged_ids"]},
        "added_to_narrow": {"not_fixed": sorted(set(part["flagged_ids"])
                                                - set(document["regression"]["not_fixed"]["flagged_ids"])),
                            "unchanged": sorted(set(rest["flagged_ids"])
                                                - set(document["regression"]["unchanged"]["flagged_ids"]))}}
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def case_summary(document):
    regression, layer = document["regression"], document["layer1_r1_p_strict"]
    return {"not_fixed": f"{regression['not_fixed']['flagged']} / {regression['not_fixed']['states']}",
            "unchanged": f"{regression['unchanged']['flagged']} / {regression['unchanged']['states']}",
            "accepted": document["decision"]["accepted"],
            "layer1": {c: f"{v['flagged']} / {v['states']} = {v['share']}" for c, v in layer.items()},
            **({"broad_reading": {"note": document["broad_reading"]["note"],
                                  "not_fixed": f"{document['broad_reading']['not_fixed']['flagged']} / 18",
                                  "unchanged": f"{document['broad_reading']['unchanged']['flagged']} / 707"}}
               if "broad_reading" in document else {})}


# ---- Доработка комплекса, Задача 2: the LLM in the complex against the cache of Задача 15 -------------------------

LLM_EQUIVALENCE = FINISH_OUTPUT / "llm_equivalence.json"
LLM_EQ_ROOT = ROOT / ".cache/nir4_finish_llm_equivalence"  # the root of the runs (not in git, not outputs/nir4/eval/)
LLM_EQ_CORPORA = ("sberquad_val_eval", "xquad_ru")
LLM_ANALYSIS = ROOT / "outputs/nir4/review2/llm/analysis.json"
EVENT_FIELDS = ("source_em", "source_f1", "source_correct", "test_em", "test_f1", "test_correct", "violation",
                "consistent", "degradation", "divergence", "divergence_llm")
VIEW_FIELDS = ("text", "start", "end", "empty")


class ModelRefused(RuntimeError):
    pass


def refused_generator(*args, **kwargs):
    raise ModelRefused("the model must not be loaded on an evaluation corpus (PLAN_NIR4_FINISH.md, Задача 2)")


def llm_eq_settings(corpus):
    """The settings of the run of the complex: the LLM, the corpus, single_step, the generator of S2 (the defaults)."""
    from nir4 import registry, settings as settings_module
    return settings_module.normalize({"schema": "nir4_settings", "name": f"llm-equivalence-{corpus.replace('_', '-')}",
                                      "model": registry.LLM, "corpus": corpus, "kind": "single_step"})


def llm_eq_suite(s, root):
    """The ALLOW tests of the suite the stage test of the complex builds from its stage generate (nir2/suite.py)."""
    from contextlib import chdir
    from nir2 import suite
    from nir4 import pipeline
    run = pipeline.Run(s, root)
    with chdir(run.root):
        tests, _ = suite.build(run.relative(run.stage("generate").dir / "run.jsonl"), s["corpus"],
                               require_config=False)
    return run, tests


def pair_view(record):
    return {"source_prediction": {k: record["source_prediction"][k] for k in VIEW_FIELDS},
            "test_prediction": {k: record["test_prediction"][k] for k in VIEW_FIELDS},
            **{k: record[k] for k in EVENT_FIELDS}}


def event_counts(records):
    return {"tests": len(records), "source_correct": sum(r["source_correct"] for r in records),
            "violations_v0": sum(r["violation"] for r in records),
            "down": sum(r["violation"] for r in records),
            "up": sum((not r["source_correct"]) and r["test_correct"] for r in records),
            "outside_text": sum(r["divergence_llm"] == "outside_text" for r in records)}


def llm_eq_corpus(corpus, root):
    """One corpus: the run of the stage generate of the complex, the ALLOW tests of its suite, the pairs in the cache of
    Задача 15, the misses against the tests of the suite S2 (the text differs only in case), the runner of NIR-2 with the
    reader llm (the model refused) on the tests whose pairs are cached, and the records against those of Задача 15."""
    import tempfile
    from unittest import mock
    from nir2 import runner
    from nir4 import llm, llm_reader, pipeline, registry
    from scripts import llm_eval
    s = llm_eq_settings(corpus)
    with mock.patch.object(llm, "Generator", refused_generator):
        pipeline.run_stages(s, "generate", root=root)
    run, tests = llm_eq_suite(s, root)
    allow = [t for t in tests if "ALLOW" in t["layers"]]
    facts = llm.record()
    protocol = llm.Cache(facts)
    s2 = llm_eval.allow_items(corpus)
    by_lower = defaultdict(list)
    for item in s2:
        by_lower[(item["source_sha256"], item["question"], item["new_context"].lower())].append(item)
    s2_ids = {item["test_id"] for item in s2}
    matched, case_only, unexplained = [], [], []
    source_pairs, test_pairs = {}, {}
    for test in allow:
        source_key = protocol.key(test["source"]["context"], test["question"])
        test_key = protocol.key(test["new_context"], test["question"])
        source_pairs[source_key] = source_key in protocol.entries
        test_pairs[test_key] = test_key in protocol.entries
        if source_pairs[source_key] and test_pairs[test_key]:
            matched.append(test)
            continue
        counterpart = by_lower.get((test["source_sha256"], test["question"], test["new_context"].lower()), [])
        if source_pairs[source_key] and counterpart and all(c["new_context"] != test["new_context"]
                                                             for c in counterpart):
            case_only.append({"test_id": test["test_id"], "s2_test_id": counterpart[0]["test_id"]})
        else:
            unexplained.append({"test_id": test["test_id"], "source_cached": source_pairs[source_key],
                                "s2_counterpart": bool(counterpart)})
    complex_ids = {t["test_id"] for t in allow}
    explained_s2 = {c["s2_test_id"] for c in case_only}
    s2_only = sorted(item["test_id"] for item in s2 if item["test_id"] not in complex_ids
                     and item["test_id"] not in explained_s2)
    lowered_all = {(t["source_sha256"], t["question"], t["new_context"].lower()): t for t in tests}
    s2_only_status = Counter()
    for item in s2:
        if item["test_id"] in s2_only:
            found = lowered_all.get((item["source_sha256"], item["question"], item["new_context"].lower()))
            codes = set(found["reason_codes"]) if found else set()
            s2_only_status["not in the suite" if found is None else
                           f"{found['status']}|{'casing codes' if codes & CASE_CODES else 'other codes'}"] += 1
    work = Path(root) / "equivalence" / corpus
    if work.exists():
        import shutil
        shutil.rmtree(work)
    work.mkdir(parents=True)
    suite_path = work / "suite_allow_cached.jsonl"
    suite_path.write_text("".join(canonical(t) + "\n" for t in matched), encoding="utf-8")
    identity = registry.runner_identity(registry.LLM, "llm")
    adapter = registry.adapter_sha256(registry.LLM, "llm")
    readers = []

    def make_reader():
        readers.append(registry.make_reader(registry.LLM, "llm", s["device"], cache_dir=work / "cache",
                                            before_load=refused_generator))
        return readers[-1]
    with mock.patch.object(llm, "Generator", refused_generator), tempfile.TemporaryDirectory() as temp:
        manifest = runner.run(suite_path, "suite", Path(temp) / "run", identity, make_reader, corpus,
                              cache_dir=work / "cache", adapter_sha256=adapter)
        raw_records = pipeline.records_of(Path(temp) / "run/predictions.jsonl")
    if manifest["status"] != "complete":
        raise SystemExit(f"{corpus}: the run of the runner is not complete")
    records = [llm_reader.outside_text(r) for r in raw_records]
    reader = readers[0] if readers else None
    raw_same = sum(reader.entry(t["new_context"], t["question"])["raw"] == protocol.get(t["new_context"],
                                                                                       t["question"])["raw"]
                   and reader.entry(t["source"]["context"], t["question"])["raw"]
                   == protocol.get(t["source"]["context"], t["question"])["raw"] for t in matched) if reader else 0
    analysis = json.loads(LLM_ANALYSIS.read_text(encoding="utf-8"))
    pinned = analysis["corpora"][corpus]["predictions"]
    task15_path = ROOT / pinned["path"]
    if digest(task15_path.read_bytes()) != pinned["sha256"]:
        raise SystemExit(f"{pinned['path']}: SHA-256 differs from analysis.json")
    task15 = {r["test_id"]: r for r in pipeline.records_of(task15_path)}
    outside_s2 = sorted(r["test_id"] for r in records if r["test_id"] not in task15)  # cached text, other S2 test
    records = [r for r in records if r["test_id"] in task15]
    equal = sum(pair_view(r) == pair_view(task15[r["test_id"]]) for r in records)
    same_tests = [task15[r["test_id"]] for r in records]
    missed_s2 = [task15[c["s2_test_id"]] for c in case_only] + [task15[i] for i in s2_only]
    measure = analysis["corpora"][corpus]["llm"]["measure"]
    from_analysis = {"tests": measure["tests"], "source_correct": measure["variants"]["V0"]["source_correct"],
                     "violations_v0": measure["variants"]["V0"]["violations"],
                     "down": measure["transitions"]["down"], "up": measure["transitions"]["up"]}
    combined = event_counts(records + missed_s2)
    return {
        "settings_sha256": pipeline.settings_module.settings_sha256(s),
        "suite": {"tests": len(tests), "allow_complex": len(allow), "allow_s2": len(s2),
                  "allow_same_text": sum(t["test_id"] in s2_ids for t in allow),
                  "allow_case_only": len(case_only), "allow_unexplained": len(unexplained),
                  "s2_allow_not_in_complex_allow": {"tests": len(s2_only), "where": dict(sorted(s2_only_status.items()))}},
        "pairs": {"sources": {"distinct": len(source_pairs), "cached": sum(source_pairs.values()),
                              "missed": len(source_pairs) - sum(source_pairs.values())},
                  "tests": {"distinct": len(test_pairs), "cached": sum(test_pairs.values()),
                            "missed": len(test_pairs) - sum(test_pairs.values())}},
        "misses": {"tests": len(case_only) + len(unexplained), "explained_case_only_after_recase": len(case_only),
                   "unexplained": unexplained},
        "runner": {"tests": len(records) + len(outside_s2), "not_tests_of_s2": outside_s2,
                   "pairs_asked_of_the_reader": sum(i["model_calls"] for i in manifest["invocations"]),
                   "model_calls": sum(r.model_calls for r in readers), "reader_made": len(readers),
                   "generator_loaded": any(r.generator is not None for r in readers),
                   "predictions_sha256": manifest["predictions_sha256"]},
        "raw_answers_same": f"{raw_same} / {len(matched)}",
        "records_equal_to_task15": f"{equal} / {len(records)}",
        "events": {"complex": event_counts(records), "task15_same_tests": event_counts(same_tests),
                   "complex_and_task15_on_the_rest": combined, "analysis_json": from_analysis,
                   "equal_on_same_tests": event_counts(records) == event_counts(same_tests),
                   "equal_to_analysis": {k: combined[k] for k in from_analysis} == from_analysis,
                   "partition": f"{len(records)} same + {len(case_only)} case only + {len(s2_only)} S2 only = "
                                f"{len(records) + len(case_only) + len(s2_only)} of {len(s2)}"},
        "task15_predictions": pinned}


def llm_equivalence(output=LLM_EQUIVALENCE, root=LLM_EQ_ROOT):
    """outputs/nir4/finish/llm_equivalence.json (counts and ids): the LLM through the code of the complex against the
    cache and the records of Задача 15 of the second review on eval and XQuAD (PLAN_NIR4_FINISH.md, Задача 2, уточнение
    13.10.2026); the model is never loaded."""
    import time
    from nir4 import llm, pipeline, registry
    started = time.time()
    corpora = {corpus: llm_eq_corpus(corpus, root) for corpus in LLM_EQ_CORPORA}
    problems = [f"{c}: {n} unexplained misses" for c, v in corpora.items()
                if (n := len(v["misses"]["unexplained"]))]
    problems += [f"{c}: records differ" for c, v in corpora.items()
                 if v["records_equal_to_task15"].split(" / ")[0] != v["records_equal_to_task15"].split(" / ")[1]]
    problems += [f"{c}: events differ" for c, v in corpora.items()
                 if not (v["events"]["equal_on_same_tests"] and v["events"]["equal_to_analysis"])]
    problems += [f"{c}: the model was asked" for c, v in corpora.items()
                 if v["runner"]["model_calls"] or v["runner"]["generator_loaded"]]
    document = {"schema": "nir4_finish_llm_equivalence", "task": task_of("Задача 2", FINISH),
                "model": {"name": registry.LLM, "record_sha256": digest(llm.RECORD.read_bytes()),
                          "settings_sha256": registry.llm_settings_sha256(registry.LLM)},
                "analysis_sha256": digest(LLM_ANALYSIS.read_bytes()),
                "code": pipeline.code_hashes(["nir4/llm.py", "nir4/llm_reader.py", "nir4/registry.py",
                                              "nir4/pipeline.py", "nir4/settings.py", "nir2/runner.py",
                                              "nir2/suite.py", "nir2/oracle.py", "scripts/review2.py"]),
                "root": root.relative_to(ROOT).as_posix(), "way": "the stage generate of the complex (S2, the whole "
                "corpus) -> the suite of the stage test (nir2/suite.py) -> its ALLOW tests -> the runner of NIR-2 with "
                "the reader llm, the model refused, on the tests whose pairs are in the cache of Задача 15; the full "
                "stage test is not run (it needs answers on the layers DEFER and B, out of the protocol of the LLM)",
                "corpora": corpora, "problems": problems, "seconds": round(time.time() - started, 1)}
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def llm_equivalence_summary(document):
    return {c: {"pairs_cached": f"{v['pairs']['sources']['cached'] + v['pairs']['tests']['cached']} / "
                                f"{v['pairs']['sources']['distinct'] + v['pairs']['tests']['distinct']}",
                "misses": v["misses"]["tests"], "explained": v["misses"]["explained_case_only_after_recase"],
                "records_equal": v["records_equal_to_task15"], "violations_v0": v["events"]["complex"]["violations_v0"],
                "equal_to_analysis": v["events"]["equal_to_analysis"]}
            for c, v in document["corpora"].items()} | {"problems": document["problems"]}


# ---- Доработка комплекса, Задача 3: the recommended settings on the demonstration --------------------------------

RECOMMENDED_DEMO = FINISH_OUTPUT / "recommended_demo.json"
RECOMMENDED_SETTINGS = "nir4/data/recommended_settings.json"
DEMO_SETTINGS = "nir4/data/demo_settings.json"


def demo_counts(run, done):
    """The counts of a run of the demonstration: tests by layer, the guards on the candidates of the generator, the
    states of the spaces S(D) by depth, the searches, the minimizations (counts only)."""
    layers = [0] * run.settings["depth"]
    admitted = moves = 0
    for line in (run.dir / "search/spaces.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        layers = [a + b for a, b in zip(layers, record["layers"])]
        admitted += record["admitted_source_moves"]
        moves += record["source_moves"]
    test = done["test"]["counts"]
    return {"questions": done["generate"]["counts"]["questions"], "tests": test["tests"], "layers": test["layers"],
            "violations": test["violations"], "guards": test.get("guards"),
            "states_by_depth": layers, "states": sum(layers), "source_moves": moves,
            "admitted_source_moves": admitted, "violating_states": done["search"]["counts"]["violating_states"],
            "searched": {k: v["searched"] for k, v in done["search"]["counts"]["summary"].items()},
            "minimal_states": done["minimize"]["counts"]["minimal_states"]}


def recommended_demo(output=RECOMMENDED_DEMO):
    """outputs/nir4/finish/recommended_demo.json: the demonstration (the stub, on the CPU) by the settings of the
    demonstration and by the recommended settings, to the report; how many tests and states the guards take away."""
    import tempfile
    from nir4 import pipeline, settings as settings_module
    runs = {}
    with tempfile.TemporaryDirectory() as temp:
        for key, path in (("default", DEMO_SETTINGS), ("recommended", RECOMMENDED_SETTINGS)):
            s = settings_module.load(ROOT / path)
            done = pipeline.run_stages(s, "report", root=temp)
            runs[key] = {"settings": path, "settings_sha256": settings_module.settings_sha256(s),
                         "deviations": sorted(settings_module.deviations(s)),
                         "guards": s["generator"]["guards"], "counts": demo_counts(pipeline.Run(s, temp), done)}
    default, chosen = runs["default"]["counts"], runs["recommended"]["counts"]
    document = {"schema": "nir4_finish_recommended_demo", "task": task_of("Задача 3", FINISH),
                "files_sha256": {p: digest((ROOT / p).read_bytes()) for p in (DEMO_SETTINGS, RECOMMENDED_SETTINGS)},
                "runs": runs,
                "taken_away": {"allow_tests": default["layers"].get("ALLOW", 0) - chosen["layers"].get("ALLOW", 0),
                               "states": default["states"] - chosen["states"],
                               "admitted_source_moves": default["admitted_source_moves"]
                               - chosen["admitted_source_moves"],
                               "violating_states": default["violating_states"] - chosen["violating_states"]},
                "note": "the demonstration corpus (11 questions, the stub model): a check that the recommended settings "
                        "run, not an estimate of the guards; their shares on the saved data — research/NIR4.md §32.12"}
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def register_result(key, task, output, totals, reason):
    """The entry kind "correction" of a result file of a task, with its totals and files_sha256."""
    return addendum("correction", key, task, reason, [Path(output).relative_to(ROOT).as_posix()],
                    {"finding": "SECOND_REVIEW.md", "totals": totals})


# ---- Доработка комплекса, Задача 6: definitions (с), (т), (у) of the third review --------------------------------

P1_NESTED = FINISH_OUTPUT / "p1_power_nested.json"
B2_COMMON = FINISH_OUTPUT / "b2_common_support.json"
FALSE_ALARMS_PER_TEST = FINISH_OUTPUT / "false_alarms_per_test.json"
NESTED_SEED = 20261014
NESTED_REPEATS = 1000


def nested_parts(observations):
    """(с): the observations of P-base and P-strict by (corpus, state_id), the common, only P-base, only P-strict keys
    and the common keys whose labels differ."""
    base = {(o["corpus"], o["state_id"]): o for o in observations if o["profile"] == "P-base"}
    strict = {(o["corpus"], o["state_id"]): o for o in observations if o["profile"] == "P-strict"}
    common = sorted(set(base) & set(strict))
    return (base, strict, common, sorted(set(base) - set(strict)), sorted(set(strict) - set(base)),
            [k for k in common if base[k]["label"] != strict[k]["label"]])


def wald_power(delta, se, z=Z95):
    from statistics import NormalDist
    phi = NormalDist().cdf
    return phi(abs(delta) / se - z) + phi(-abs(delta) / se - z) if se else None


def nested_se(p_c, n_c, p_o, n_o):
    return (n_o / (n_c + n_o)) * (p_c * (1 - p_c) / n_c + p_o * (1 - p_o) / n_o) ** 0.5


def simulated_power(base, strict, common, only_base, p_c, p_o, repeats, seed, copies=1):
    """(с): the share of repeats read «confirmed» by the code of the protocol (compare, verdict_p1) when the labels are
    drawn: one label Bernoulli(p_c) for a common state on both profiles, Bernoulli(p_o) for a state of P-base only;
    with `copies`, every state repeated in a new context."""
    import random
    from scripts import nir4_protocol as protocol
    rng = random.Random(seed)
    confirmed = 0
    for _ in range(repeats):
        a, b = [], []
        for copy in range(copies):
            drawn = {k: rng.random() < p_c for k in common}
            drawn.update({k: rng.random() < p_o for k in only_base})
            for key, observation in base.items():
                label = protocol.FALSE_ALARM[0] if drawn[key] else "sound"
                fresh = {**observation, "label": label, "context": f"{observation['context']}#{copy}",
                         "state_id": f"{observation['state_id']}#{copy}"}
                a.append(fresh)
                if key in strict:
                    b.append({**strict[key], "label": label, "context": fresh["context"], "state_id": fresh["state_id"]})
        result = protocol.compare(a, b)
        confirmed += protocol.verdict_p1(result) == "confirmed"
    return round(confirmed / repeats, 4)


def p1_power_nested(output=P1_NESTED, repeats=NESTED_REPEATS, seed=NESTED_SEED):
    """p1_power_nested.json: (с) — the power of П1 with the populations of P-strict nested in those of P-base."""
    from scripts import nir4_protocol as protocol
    observations = [o for name in protocol.RUNS for o in protocol.observations_of(name)]
    base, strict, common, only_base, only_strict, mismatched = nested_parts(observations)
    weight = lambda keys: sum(base[k]["weight"] for k in keys)  # noqa: E731
    hits = lambda keys: sum(base[k]["weight"] for k in keys if protocol.false_alarm(base[k]))  # noqa: E731
    stored = json.loads((ROOT / "outputs/nir4/eval/reading.json").read_text(encoding="utf8"))["p1"]["lower"]
    document = {"schema": "finish_p1_power_nested", "task": task_of("Задача 6", FINISH),
                "definitions": "research/second_review_definitions.md (с)", "finding": "THIRD_REVIEW.md, finding 11",
                "nesting": {"P-base": len(base), "P-strict": len(strict), "common": len(common),
                            "only_P_base": len(only_base), "only_P_strict": len(only_strict),
                            "labels_differ": len(mismatched),
                            "weights": sorted({o["weight"] for o in observations}),
                            "by_corpus": {c: {"common": sum(k[0] == c for k in common),
                                              "only_P_base": sum(k[0] == c for k in only_base)}
                                          for c in sorted({k[0] for k in base})}},
                "nested": not only_strict and not mismatched}
    if not document["nested"]:
        document["note"] = "the populations are not nested or the labels differ: (с) does not apply"
        nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
        return document
    n_c, n_o = weight(common), weight(only_base)
    big_n = n_c + n_o
    p_c, p_o = hits(common) / n_c, hits(only_base) / n_o
    p_base, p_strict = (n_c * p_c + n_o * p_o) / big_n, p_c
    delta = p_strict - p_base
    se = nested_se(p_c, n_c, p_o, n_o)
    se_independent = (p_base * (1 - p_base) / big_n + p_strict * (1 - p_strict) / n_c) ** 0.5
    low, high = stored["difference"]["ci95"]
    z80 = 0.8416212335729143
    document["observed"] = {
        "false_alarms": {"common": hits(common), "only_P_base": hits(only_base)},
        "p_common": round(p_c, 4), "p_only_P_base": round(p_o, 4), "P-base": round(p_base, 4),
        "P-strict": round(p_strict, 4), "delta": round(delta, 4),
        "delta_by_formula": round((n_o / big_n) * (p_c - p_o), 4), "delta_of_the_protocol": stored["difference"]["value"],
        "se_nested": round(se, 4), "se_independent": round(se_independent, 4),
        "se_from_the_interval_of_the_protocol": round((high - low) / 2 / Z95, 4),
        "interval_of_the_protocol": [low, high]}
    powers = {}
    for name, value in (("observed", delta), ("expected_-0.005", -0.005), ("expected_-0.009", -0.009)):
        q_o = p_o if name == "observed" else p_c - value * big_n / n_o
        se_ = nested_se(p_c, n_c, q_o, n_o)
        powers[name] = {"delta": round(value, 4), "p_common": round(p_c, 4), "p_only_P_base": round(q_o, 4),
                        "se_nested": round(se_, 4), "wald": round(wald_power(value, se_), 4),
                        "simulated": simulated_power(base, strict, common, only_base, p_c, q_o, repeats, seed),
                        "observed_power_descriptive": name == "observed"}
    document["power"] = powers
    k = ((Z95 + z80) * se / abs(delta)) ** 2
    document["data_for_0_8"] = {
        "wald_multiplier": round(k, 2),
        "simulated": {str(c): simulated_power(base, strict, common, only_base, p_c, p_o, repeats, seed, copies=c)
                      for c in (2, 3)},
        "wald_at": {str(c): round(wald_power(delta, se / c ** 0.5), 4) for c in (2, 3)}}
    document["repeats"], document["seed"] = repeats, seed
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def mcnemar(b, c):
    """The exact two-sided McNemar test: min(1, 2 P(X <= min(b, c))), X ~ Bin(b + c, 1/2)."""
    from math import comb
    n = b + c
    if not n:
        return None
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def common_support(first, second, names):
    """(т): one comparison first − second on the tests both models have with a correct source."""
    import numpy as np
    from nir2 import metrics
    a, b = {r["test_id"]: r for r in first}, {r["test_id"]: r for r in second}
    both = set(a) & set(b)
    common = sorted(t for t in both if a[t]["source_correct"] and b[t]["source_correct"])
    only_first = [t for t in both if a[t]["source_correct"] and not b[t]["source_correct"]]
    only_second = [t for t in both if b[t]["source_correct"] and not a[t]["source_correct"]]
    out = {"comparison": f"{names[0]} - {names[1]}", "tests": {names[0]: len(a), names[1]: len(b)},
           "in_one_model_only": len(set(a) ^ set(b)), "common": len(common),
           "source_correct_only_first": len(only_first), "source_correct_only_second": len(only_second),
           "of_them_refusals_of_the_other_on_the_source": {
               "only_first": sum(bool(b[t]["source_prediction"].get("empty")) for t in only_first),
               "only_second": sum(bool(a[t]["source_prediction"].get("empty")) for t in only_second)}}
    if not common:
        return out
    rows_a, rows_b = [a[t] for t in common], [b[t] for t in common]

    def counted(skip_refusal):
        keep = lambda r: r["violation"] and not (skip_refusal and r["divergence"] == "empty")  # noqa: E731
        va, vb = sum(map(keep, rows_a)), sum(map(keep, rows_b))
        disc_a = sum(keep(x) and not keep(y) for x, y in zip(rows_a, rows_b))
        disc_b = sum(keep(y) and not keep(x) for x, y in zip(rows_a, rows_b))
        return va, vb, disc_a, disc_b, keep
    va, vb, disc_a, disc_b, keep = counted(False)
    corpus = metrics.Corpus({r["context_cluster"] for r in rows_a})
    index = np.array([corpus.position[r["context_cluster"]] for r in rows_a], dtype=np.int64)
    size = len(corpus.contexts)
    numerator = np.bincount(index, weights=np.array([float(keep(x)) - float(keep(y)) for x, y in zip(rows_a, rows_b)]),
                            minlength=size)
    denominator = np.bincount(index, minlength=size).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = (corpus.weights @ numerator) / (corpus.weights @ denominator)
    finite = draws[np.isfinite(draws)]
    out.update({
        "violations": {names[0]: va, names[1]: vb},
        "shares": {names[0]: round(va / len(common), 4), names[1]: round(vb / len(common), 4)},
        "difference": {"value": round((va - vb) / len(common), 4), "ci95": metrics.interval(draws),
                       "share_of_resamples_at_or_above_0": round(float((finite >= 0).mean()), 4),
                       "share_of_resamples_at_or_below_0": round(float((finite <= 0).mean()), 4)},
        "discordant": {"only_first": disc_a, "only_second": disc_b, "contexts": len(
            {r["context_cluster"] for x, r in zip(rows_a, rows_b) if keep(x) != keep(r)})},
        "mcnemar_p": mcnemar(disc_a, disc_b)})
    ra, rb, da, db, _ = counted(True)
    out["refusal_channel"] = {
        "violations_by_refusal": {names[0]: va - ra, names[1]: vb - rb},
        "without_refusals": {"violations": {names[0]: ra, names[1]: rb},
                             "discordant": {"only_first": da, "only_second": db}, "mcnemar_p": mcnemar(da, db)}}
    return out


def b2_common(output=B2_COMMON):
    """b2_common_support.json: (т) — В2′ and В2 on the tests with a correct source of both models."""
    from nir2 import extension_reading as ext, reading
    from scripts import nir2_eval as ev
    document = {"schema": "finish_b2_common_support", "task": task_of("Задача 6", FINISH),
                "definitions": "research/second_review_definitions.md (т)", "finding": "THIRD_REVIEW.md, finding 12",
                "B2_prime": {}, "B2": {}}
    loaded = ext.load()
    for label in (ext.MAIN, ext.E_A, ext.TRANSFER):
        _, kept, _ = loaded[label]
        first, second = ([x for x in kept[("S2", m)] if "ALLOW" in x["layers"]] for m in (ext.CONTROL, ext.PAIR))
        document["B2_prime"][label] = common_support(first, second, (ext.CONTROL, ext.PAIR))
    corpora = reading.load(ev.named_runs())
    one, two = reading.MAIN_B2
    for name in ("xquad_ru", "sberquad_val_eval"):
        s2 = reading.layer_records(corpora[name][1], "S2")
        if one in s2 and two in s2:
            document["B2"][name] = {**common_support(s2[one], s2[two], (one, two)),
                                    "role": "B2" if name == "xquad_ru" else "descriptive"}
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def false_alarms_per_test(output=FALSE_ALARMS_PER_TEST):
    """false_alarms_per_test.json: (у) — the shares of false alarms of В3 and В5 by pairs (the protocol) and by
    distinct tests (one label per test, no weights)."""
    from nir2 import metrics, reading
    key, labels, _, _, _ = main_review_inputs()
    document = {"schema": "finish_false_alarms_per_test", "task": task_of("Задача 6", FINISH),
                "definitions": "research/second_review_definitions.md (у)", "finding": "THIRD_REVIEW.md, finding 14",
                "corpora": {}}
    for corpus_name in sorted({g["corpus"] for g in key["groups"].values()}):
        groups = [g for g in key["groups"].values() if g["corpus"] == corpus_name]
        corpus = metrics.Corpus({i["context_cluster"] for g in groups for i in g["items"]} or {"-"})
        layers = {}
        for layer in reading.LAYERS:
            rows, _, _ = reading.review_rows(key, labels, corpus_name, layer)
            if not rows:
                continue
            pairs, _ = reading.pooled(corpus, rows)
            tests = {}
            for row in rows:
                tests.setdefault(row["test_id"], {**row, "weight": 1.0, "pairs": 0})["pairs"] += 1
            per_test, _ = reading.pooled(corpus, list(tests.values()))
            false = [t for t in tests.values() if t["label"] in reading.FALSE_LABELS]
            other = [t for t in tests.values() if t["label"] not in reading.FALSE_LABELS]
            mean = lambda xs: round(sum(t["pairs"] for t in xs) / len(xs), 3) if xs else None  # noqa: E731
            layers[layer] = {
                "by_pairs": {"pairs": len(rows), "false_alarm": pairs["false_alarm"],
                             "false_alarm_upper": pairs["false_alarm_upper"]},
                "by_tests": {"tests": len(tests), "false_alarm_tests": len(false),
                             "false_alarm": per_test["false_alarm"], "false_alarm_upper": per_test["false_alarm_upper"]},
                "pairs_per_test": {"false_alarm": mean(false), "other": mean(other)}}
        document["corpora"][corpus_name] = layers
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


W5_SCAN = FINISH_OUTPUT / "word_integrity_scan_w5.json"
W5_EQUIVALENCE = FINISH_OUTPUT / "word_integrity_w5_equivalence.json"
W5_RUN = "outputs/nir4/finish/equivalence_w5_run"  # the equivalence run by the code with W5 (.gitignore)


def w5_scan(output=W5_SCAN):
    """word_integrity_scan_w5.json: the scan of Задача 9 of the second review (every saved export and chain state, the
    moves of the stored spaces of NIR-3) by the checker with W5 (research/method.md §20.3; THIRD_REVIEW.md, finding
    13), written under a new name — word_integrity_scan.json of Задача 9 is not rewritten."""
    document = word_integrity_scan(output)
    document.update({"schema": "finish_word_integrity_scan_w5", "task": task_of("Задача 6", FINISH),
                     "definitions": "research/method.md §20 (W1–W5; W5 — method_md-9)",
                     "former": "outputs/nir4/review2/word_integrity_scan.json (W1–W4, Задача 9 of the second review)",
                     "w5_failures": {"exports_and_states": sum(c["failures"].get("W5", 0)
                                                               for k, c in document["categories"].items()
                                                               if k != "nir3_space_moves"),
                                     "space_moves": {d: v.get("W5", 0)
                                                     for d, v in document["space_moves"]["by_decision"].items()}}})
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def w5_equivalence(output=W5_EQUIVALENCE, run=True):
    """word_integrity_w5_equivalence.json: the equivalence run of Задача 6 of semester 4 by the code with W5 (every
    answer from the prediction cache) against the run of Задача 10 of the second review by the code with W1–W4
    (outputs/nir4/review2/equivalence_run): every output byte for byte (scripts/review_fixes.py::against_pre_review,
    the name of the run directory replaced), the model calls 0, the integrity of words W1–W5 of the run."""
    import tempfile
    from nir4 import settings
    directory = ROOT / W5_RUN
    if run:
        run_equivalence(W5_RUN)
    with tempfile.TemporaryDirectory(prefix="finish-w5-") as temp:
        renamed = relocated(ROOT / EQUIVALENCE_RUN, Path(temp) / "former", EQUIVALENCE_RUN, W5_RUN)
        same = review_fixes.against_pre_review(directory, Path(temp) / "former")
    calls = review_fixes.pre_review_calls(directory)
    exports = run_exports_checked(directory)
    s = settings.normalize({**json.loads((directory / "settings.json").read_text(encoding="utf8"))})
    outputs_equal = all(how != "differs" for found in same["outputs"].values() for how in found.values())
    environment = {stage: fields for stage, fields in same["stage_fields"].items() if fields}
    other_fields = {stage: [f for f in fields if not f.startswith("device.")] for stage, fields in environment.items()}
    problems = [f"вызовы модели: {calls}"] if any(calls.values()) else []
    problems += [] if outputs_equal else ["выходы этапов отличаются от прогона Задачи 10 (W1–W4)"]
    problems += [f"поля stage.json: {other_fields}"] if any(other_fields.values()) else []
    problems += [f"целостность слов: {name}" for name, c in exports.items() if c["records_failed"]]
    document = {"schema": "finish_word_integrity_w5_equivalence", "task": task_of("Задача 6", FINISH),
                "written_at_utc": nir4_protocol.now(), "run": W5_RUN, "run_in_git": False,
                "settings_sha256": settings.settings_sha256(s),
                "checker": {"scripts/check_word_integrity.py": digest((ROOT / "scripts/check_word_integrity.py")
                                                                      .read_bytes())},
                "against": {"run": EQUIVALENCE_RUN, "what": "the run of Задача 10 of the second review (W1–W4)",
                            "directory_renamed_in_files": renamed, **same},
                "model_calls": calls, "word_integrity_of_the_run": exports, "outputs_equal_byte_for_byte": outputs_equal,
                "stage_json_device_fields": {"differ": environment,
                                             "note": "device — the card and its driver at the time of the run "
                                                     "(nir4/pipeline.py::device_info), not the code; any other field of "
                                                     "stage.json that differs is a problem"},
                "problems": problems, "equal": not problems}
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


GLUE_SCAN = FINISH_OUTPUT / "guards_scan_glue.json"


def glue_scan(output=GLUE_SCAN):
    """guards_scan_glue.json: the scan of Задача 12 of the second review (the guards focus and boundaries on layer 1, the
    ALLOW tests of S2 and the states of chains) by the guard boundaries with the glue of sentences (research/method.md
    §21.5; THIRD_REVIEW.md, finding 13), written under a new name — guards_scan.json of §32.12 is not rewritten."""
    import time
    started = time.time()
    document, _ = guards_scan(output)
    document.update({"schema": "finish_guards_scan_glue", "task": task_of("Задача 6", FINISH),
                     "definitions": "research/method.md §21 with §21.5 (method_md-10); research/second_review_"
                                    "definitions.md (п)",
                     "former": "outputs/nir4/review2/guards_scan.json (§32.12, the guard before §21.5)",
                     "seconds": round(time.time() - started, 1)})
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


DISTANT = FINISH_OUTPUT / "distant_moves.json"
DISTANT_COMBOS = ("R1|P-base", "R2|P-wide")


def distant_stats(records):
    """(ф): the measures of one triple model — corpus — combo; records — (context, inside, violation, ΔF1)."""
    import numpy as np
    from nir2 import metrics
    contexts = sorted({r[0] for r in records})
    corpus = metrics.Corpus(contexts)
    index = np.array([corpus.position[r[0]] for r in records], dtype=np.int64)
    inside = np.array([r[1] for r in records], dtype=bool)
    violation = np.array([float(r[2]) for r in records])
    delta = np.array([r[3] for r in records])
    ones = np.ones(len(records))

    def vector(mask, values):
        return np.bincount(index[mask], weights=values[mask], minlength=len(contexts))
    out, draws = {}, {}
    for name, mask in (("inside", inside), ("outside", ~inside)):
        n, v, f = vector(mask, ones), vector(mask, violation), vector(mask, delta)
        with np.errstate(invalid="ignore", divide="ignore"):
            draws[name] = (corpus.weights @ v) / (corpus.weights @ n)
            mean = (corpus.weights @ f) / (corpus.weights @ n)
        states = int(mask.sum())
        out[name] = {"states": states, "violations": int(violation[mask].sum()),
                     "share": {"value": round(float(v.sum() / n.sum()), 4) if states else None,
                               "ci95": metrics.interval(draws[name]) if states else None},
                     "delta_f1": {"value": round(float(f.sum() / n.sum()), 4) if states else None,
                                  "ci95": metrics.interval(mean) if states else None}}
    both = out["inside"]["states"] and out["outside"]["states"]
    with np.errstate(invalid="ignore", divide="ignore"):
        difference, ratio = draws["inside"] - draws["outside"], draws["outside"] / draws["inside"]
    a = out["inside"]["violations"] / out["inside"]["states"] if out["inside"]["states"] else None
    b = out["outside"]["violations"] / out["outside"]["states"] if out["outside"]["states"] else None
    out["difference_inside_minus_outside"] = {"value": round(a - b, 4) if both else None,
                                              "ci95": metrics.interval(difference) if both else None}
    out["ratio_outside_over_inside"] = {"value": round(b / a, 4) if both and a else None,
                                        "ci95": metrics.interval(ratio) if both else None}
    low = lambda entry: entry["ci95"][0] if entry and entry.get("ci95") else None  # noqa: E731
    out["background"] = bool(out["outside"]["states"]) and (low(out["outside"]["share"]) or 0) > 0
    out["local_action"] = bool(both) and (low(out["difference_inside_minus_outside"]) or 0) > 0
    out["contexts"] = len(contexts)
    return out


def distant_moves(output=DISTANT):
    """distant_moves.json: (ф) — the moves of depth 1 in the sentence of the answer and outside it, the answers only from
    the prediction cache of NIR-3 (a miss stops the count; the model is never loaded)."""
    from collections import Counter
    from nir3 import oracle
    from scripts import nir3_eval as ev
    document = {"schema": "finish_distant_moves", "task": task_of("Задача 7", FINISH),
                "definitions": "research/second_review_definitions.md (ф)",
                "finding": "THIRD_REVIEW.md §2, item 2", "combos": list(DISTANT_COMBOS), "corpora": {}}
    for corpus in ev.EVAL:
        rows = ev.rows_of(corpus)
        names = list(ev.SETTINGS["corpora"][corpus]["models"])
        oracles = {m: oracle.Oracle(m, device="cpu") for m in names}
        excluded = {m: ev.excluded_contexts(corpus, m) for m in names}
        data = {(m, c): [] for m in names for c in DISTANT_COMBOS}
        misses, counts = Counter(), Counter()
        for index, row in enumerate(rows):
            if not ev.stored_path(corpus, index).exists():
                continue
            spaces = ev.load_spaces(corpus, index)
            context = digest(row["context"])
            for combo in DISTANT_COMBOS:
                space = spaces[combo]
                if space.root is None:
                    counts[f"{combo}|no_moves"] += 1
                    continue
                layer = space.traverse(1)[0]
                for name in names:
                    if context in excluded[name]:
                        continue
                    cache = oracles[name]
                    source = cache.entries.get(cache.key(space.source))
                    if source is None:
                        misses[f"{name}|{combo}|source"] += 1
                        continue
                    if not source["correct"]:
                        counts[f"{name}|{combo}|source_incorrect"] += 1
                        continue
                    for state in layer:
                        entry = cache.entries.get(cache.key(state.row()))
                        if entry is None:
                            misses[f"{name}|{combo}|state"] += 1
                            continue
                        data[(name, combo)].append((context, bool(state.moves[0]["answer_sentence"]),
                                                    not entry["correct"], entry["f1"] - source["f1"]))
        if misses:
            raise SystemExit(f"{corpus}: cache misses of NIR-3 {dict(misses)}: the count stops (the model is not "
                             "called; PLAN_NIR4_FINISH.md, Задача 7)")
        part = {"models": names, "skipped": dict(sorted(counts.items())), "by_combo": {}}
        for combo in DISTANT_COMBOS:
            models_ = {name: distant_stats(data[(name, combo)]) for name in names if data[(name, combo)]}
            local = sum(v["local_action"] for v in models_.values())
            part["by_combo"][combo] = {"models": models_, "background_models": sum(v["background"] for v in models_.values()),
                                       "local_action_models": local,
                                       "local_action_shown": local >= 3}
        document["corpora"][corpus] = part
    document["cache_misses"] = 0
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def registered_outputs(command):
    """The result files a command with --register writes and pins (the files of its addenda entry)."""
    files = {
        "measure-nir2": [MEASURE_NIR2], "verdicts-nir2": [VERDICTS_NIR2], "measure-nir3": [MEASURE_NIR3],
        "c1-spend": [C1_SPEND], "c6-controls": [C6_CONTROLS], "c3-strata": [C3_STRATA], "ht": [HT_INTERVALS],
        "bootstrap-calibration": [SMALL_NUMBERS], "word-integrity-scan": [WORD_INTEGRITY_SCAN],
        "word-integrity-equivalence": [WORD_INTEGRITY_EQUIVALENCE], "detectors-unchanged": [DETECTORS_UNCHANGED],
        "guards-control": [CONTROL], "guards-scan": [GUARDS_SCAN],
        "guards-reading": [GUARDS_READING] + [GUARDS_REVIEW / n for n in ("packet.jsonl", "key.json", "labels.jsonl")],
        "detector-a": [DETECTOR_A], "mutations": [MUTATIONS_OUT], "answer-relocation": [ANSWER_RELOCATION],
        "eda-baseline": [EDA_RESULT] + [EDA_REVIEW / n for n in ("packet.jsonl", "key.json", "reviews.json")],
        "case-scan": [CASE_SCAN], "llm-equivalence": [LLM_EQUIVALENCE], "recommended-demo": [RECOMMENDED_DEMO]}
    return [Path(f).relative_to(ROOT).as_posix() for f in files.get(command, [])]


def pinned_files(manifest=None):
    """The paths of files_sha256 of every addenda entry of the manifest of semester 4."""
    document = json.loads(Path(manifest or nir4_protocol.MANIFEST).read_text(encoding="utf-8"))
    return {path for entry in document["addenda"] for path in entry.get("files_sha256") or {}}


def refuse_pinned(command, manifest=None):
    """THIRD_REVIEW.md, finding 9: a command with --register does not write over a result file an addenda entry pins —
    it refuses before anything is computed or written (the entry would refuse later, the file being lost already)."""
    taken = sorted(set(registered_outputs(command)) & pinned_files(manifest))
    if taken:
        raise SystemExit(f"{', '.join(taken)}: файл уже закреплён записью addenda — команда с --register его не "
                         "перезаписывает; запустите без --register (счёт печатается) или запишите новый результат в "
                         "новый файл")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest="command", required=True)
    command = commands.add_parser("revise", help="записать ревизию кода во все манифесты, которые его замораживают")
    command.add_argument("--path", required=True, help="изменённый или новый файл кода относительно проекта")
    command.add_argument("--task", required=True, help="задача плана второго ревью, например «Задача 1»")
    command.add_argument("--series", default=TASK, help="серия записей: «Второе ревью» (по умолчанию) или «Доработка комплекса»")
    command.add_argument("--reason", required=True, help="почему изменён код")
    command = commands.add_parser("reference", help="переснять эталон демонстрации после правки кода этапов: выходы "
                                                    "должны совпасть с прежними байт в байт")
    command.add_argument("--task", required=True, help="задача плана второго ревью, например «Задача 10»")
    command.add_argument("--series", default=TASK, help="серия записей: «Второе ревью» (по умолчанию) или «Доработка комплекса»")
    command = commands.add_parser("documents", help="запись addenda с документами и тестами, изменёнными после снимка")
    command.add_argument("--task", required=True, help="задача плана второго ревью, например «Задача 1»")
    command.add_argument("--series", default=TASK, help="серия записей: «Второе ревью» (по умолчанию) или «Доработка комплекса»")
    command.add_argument("--reason", required=True, help="что изменено в документах и тестах")
    command = commands.add_parser("definitions", help="записать хеши определений (research/method.md, NIR2.md)")
    command.add_argument("--task", required=True, help="задача плана второго ревью, например «Задача 9»")
    command.add_argument("--series", default=TASK, help="серия записей: «Второе ревью» (по умолчанию) или «Доработка комплекса»")
    command.add_argument("--reason", required=True, help="почему записываются (или изменены) определения")
    command = commands.add_parser("addendum", help="запись addenda манифеста семестра 4 с files_sha256")
    command.add_argument("--kind", required=True, choices=KINDS, help="вид записи")
    command.add_argument("--key", required=True, help="ключ записи, например second_review_definitions")
    command.add_argument("--task", required=True, help="задача плана второго ревью, например «Задача 1»")
    command.add_argument("--series", default=TASK, help="серия записей: «Второе ревью» (по умолчанию) или «Доработка комплекса»")
    command.add_argument("--reason", required=True, help="что записывается и почему")
    command.add_argument("--file", action="append", default=[], help="файл, чей SHA-256 входит в запись (несколько)")
    command.add_argument("--fields", default=None, help="дополнительные поля записи — объект JSON")
    command = commands.add_parser("measure-nir2", help="Задача 2: мера нарушения НИР-2 по V0–V6 (только счётчики)")
    command.add_argument("--register", action="store_true", help="запись addenda violation_measure_nir2 с хешем файла")
    command = commands.add_parser("verdicts-nir2", help="Задача 3: вердикты НИР-2 при V0–V6 (слова и числа)")
    command.add_argument("--register", action="store_true", help="запись addenda verdicts_by_measure с хешем файла")
    command = commands.add_parser("measure-nir3", help="Задача 4: мера нарушения по записям НИР-3 (только счётчики)")
    command.add_argument("--register", action="store_true", help="запись addenda violation_measure_nir3 с хешем файла")
    command = commands.add_parser("c1-spend", help="Задача 5: Ц1 — фактические траты и сравнение при равных тратах")
    command.add_argument("--register", action="store_true", help="запись addenda c1_spend с хешем файла")
    command = commands.add_parser("c6-controls", help="Задача 6: Ц6 — база по тому же вопросу, метки, уровень вопроса")
    command.add_argument("--register", action="store_true", help="запись addenda c6_controls с хешем файла")
    command = commands.add_parser("c3-strata", help="Задача 7: Ц3 по слоям, стандартизованная разность, рубрика")
    command.add_argument("--register", action="store_true", help="запись addenda c3_strata с хешем файла")
    command = commands.add_parser("ht", help="Задача 7: интервалы стратифицированной оценки Хорвица — Томпсона")
    command.add_argument("--register", action="store_true", help="запись addenda ht_intervals с хешем файла")
    command = commands.add_parser("bootstrap-calibration", help="Задача 8: калибровка перцентильного бутстрепа, "
                                                                "нулевые группы В1, мощность П1")
    command.add_argument("--repeats", type=int, default=REPEATS, help="число повторов симуляции (протокол — 1000)")
    command.add_argument("--register", action="store_true", help="запись addenda small_numbers с хешем файла")
    command = commands.add_parser("power-p1", help="Задача 8: мощность сравнения П1 (печать)")
    command = commands.add_parser("word-integrity-scan", help="Задача 9: целостность слов во всех сохранённых экспортах "
                                                              "и состояниях (только счётчики)")
    command.add_argument("--register", action="store_true", help="запись addenda word_integrity_scan с хешем файла "
                                                                 "(только при 0 отказов)")
    command = commands.add_parser("word-integrity-equivalence", help="Задача 10: прогон эквивалентности кодом с "
                                                                     "проверкой целостности слов против прогона кода "
                                                                     "до правки; состояния хранимых пространств НИР-3")
    command.add_argument("--run", action="store_true", help="сначала выполнить прогон (ответы только из кэша)")
    command.add_argument("--no-spaces", action="store_true", help="без проверки состояний хранимых пространств")
    command.add_argument("--register", action="store_true", help="запись addenda word_integrity_pipeline с хешем "
                                                                 "файла (только при равенстве и 0 отказов)")
    command = commands.add_parser("detectors-unchanged", help="Задача 11: кадры dev и eval тремя детекторами семестра 4 "
                                                              "текущим кодом против записанных (стражи в реестре)")
    command.add_argument("--register", action="store_true", help="запись addenda detectors_unchanged с хешем файла "
                                                                 "(только при равенстве)")
    command = commands.add_parser("guards-control", help="Задача 12: контроль перечисления ходов заново на вопросах с "
                                                         "хранимыми пространствами (до замера)")
    command.add_argument("--register", action="store_true", help="запись addenda guards_enumeration_control")
    command = commands.add_parser("guards-scan", help="Задача 12: стражи focus и boundaries на сохранённых данных "
                                                      "(только счётчики и id), пакет разбора помеченного")
    command.add_argument("--packet", action="store_true", help="построить пакет разбора (один раз)")
    command.add_argument("--register", action="store_true", help="запись addenda guards_scan с хешем файла")
    command = commands.add_parser("guards-reading", help="Задача 12: доля дефектных среди помеченных по меткам пакета")
    command.add_argument("--register", action="store_true", help="запись addenda guards_review с хешами файлов")
    command = commands.add_parser("detector-a", help="Задача 12: приёмка детектора А по §18.6 (новый файл)")
    command.add_argument("--register", action="store_true", help="запись addenda detector_a_definition с хешем файла")
    command = commands.add_parser("mutations", help="Задача 18: тесты против 13 выживших мутаций — на мутанте падают, "
                                                    "на коде проходят")
    command.add_argument("--register", action="store_true", help="запись addenda mutations с хешем файла")
    commands.add_parser("p1-power-nested", help="Доработка комплекса, Задача 6: мощность П1 при вложенных "
                                                 "совокупностях, определения (с) (≈ 10 мин)")
    commands.add_parser("b2-common", help="Доработка комплекса, Задача 6: В2′ и В2 на общих вопросах, определения (т)")
    commands.add_parser("false-alarms-per-test", help="Доработка комплекса, Задача 6: ложные тревоги В3/В5 по "
                                                      "различным тестам, определения (у)")
    commands.add_parser("w5-scan", help="Доработка комплекса, Задача 6: скан целостности слов Задачи 9 проверщиком с W5 "
                                         "(новый файл; ≈ 30 мин)")
    command = commands.add_parser("w5-equivalence", help="Доработка комплекса, Задача 6: прогон эквивалентности кодом с "
                                                         "W5 из кэша против прогона Задачи 10 (≈ 10 мин)")
    command.add_argument("--no-run", action="store_true", help="только сверка уже сделанного прогона")
    commands.add_parser("glue-scan", help="Доработка комплекса, Задача 6: скан стражей Задачи 12 стражем «границы» со "
                                           "склейкой предложений (новый файл)")
    commands.add_parser("distant-moves", help="Доработка комплекса, Задача 7: ходы глубины 1 в предложении ответа и вне "
                                               "его, ответы только из кэша НИР-3, определения (ф)")
    commands.add_parser("finish-mutations", help="Доработка комплекса, Задача 4: тесты против 7 выживших мутаций "
                                                  "научного ядра (третье ревью, находка 10)")
    command = commands.add_parser("answer-relocation", help="Задача 19: повторный поиск строки ответа против "
                                                            "свидетельства (только счётчики)")
    command.add_argument("--register", action="store_true", help="запись addenda answer_relocation с хешем файла")
    command = commands.add_parser("eda-baseline", help="Задача 20: случайная перестановка двух слов (EDA swap) на "
                                                       "исходниках ALLOW-тестов S2 — набор, прогоны, V0 и V1 против "
                                                       "ALLOW, разбор нарушений")
    command.add_argument("--build", action="store_true", help="собрать экспорт и набор (оба проверщика)")
    command.add_argument("--run", action="store_true", help="прогнать модели на GPU (ответы на исходниках — из "
                                                            "записей S2)")
    command.add_argument("--packet", action="store_true", help="построить пакет разбора (один раз)")
    command.add_argument("--register", action="store_true", help="запись addenda eda_baseline с хешами файлов")
    command = commands.add_parser("case-scan", help="Доработка комплекса, Задача 1: страж регистра case на регрессионном "
                                                    "наборе 748 состояний (решение по правилу §22.4) и на слое 1")
    command.add_argument("--register", action="store_true", help="запись addenda case_guard с хешем файла")
    command.add_argument("--broad", action="store_true", help="после замера: описательный счёт при широком прочтении "
                                                              "«вне словаря» — блок broad_reading того же файла")
    command = commands.add_parser("llm-equivalence", help="Доработка комплекса, Задача 2: LLM через код комплекса на eval "
                                                          "и XQuAD против кэша и записей Задачи 15 (модель не грузится)")
    command.add_argument("--register", action="store_true", help="запись addenda llm_in_complex с хешем файла")
    command = commands.add_parser("recommended-demo", help="Доработка комплекса, Задача 3: демонстрация по своим и по "
                                                           "рекомендуемым настройкам — что убрали стражи")
    command.add_argument("--register", action="store_true", help="запись addenda recommended_settings с хешами файлов")
    args = cli.parse_args(argv)
    if getattr(args, "register", False):
        refuse_pinned(args.command)
    if args.command == "recommended-demo":
        document = recommended_demo()
        summary = {k: {"tests": v["counts"]["layers"], "states": v["counts"]["states"],
                       "guards": v["counts"]["guards"]} for k, v in document["runs"].items()}
        summary["taken_away"] = document["taken_away"]
        if args.register:
            addendum("correction", "recommended_settings", "Задача 3", "рекомендуемые настройки "
                     "(nir4/data/recommended_settings.json: R1, P-strict, S1, бюджет 16, стражи focus и boundaries; "
                     "страж case не принят, §33.1) и прогон демонстрации по ним против настроек демонстрации; значения "
                     "по умолчанию не меняются",
                     [RECOMMENDED_DEMO.relative_to(ROOT).as_posix(), RECOMMENDED_SETTINGS],
                     {"finding": "PLAN_NIR4_FINISH.md", "totals": summary}, series=FINISH)
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return
    if args.command == "llm-equivalence":
        document = llm_equivalence()
        summary = llm_equivalence_summary(document)
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        if document["problems"]:
            raise SystemExit(f"problems: {document['problems']} — stop and ask (PLAN_NIR4_FINISH.md, Задача 2)")
        if args.register:
            addendum("correction", "llm_in_complex", "Задача 2", "LLM в комплексе: модель второго ревью — модель реестра, "
                     "читатель llm (nir4/llm_reader.py); сверка через код комплекса на eval и XQuAD с кэшем и записями "
                     "Задачи 15 без загрузки модели (уточнение 13.10.2026)",
                     [LLM_EQUIVALENCE.relative_to(ROOT).as_posix()], {"finding": "PLAN_NIR4_FINISH.md",
                                                                       "totals": summary}, series=FINISH)
        return
    if args.command == "case-scan" and args.broad:
        document = case_broad()  # counted with --register too, as the other commands (THIRD_REVIEW.md, finding 9)
        summary = case_summary(document)
        if args.register:
            addendum("correction", "case_guard-2", "Задача 1", "case_scan.json с блоком broad_reading: описательный счёт "
                     "при широком прочтении «вне словаря» (целое слово или хотя бы одна часть слова через дефис) — "
                     "после замера, на решение не влияет; поля замера, правило и решение §22.4 прежние",
                     [CASE_SCAN.relative_to(ROOT).as_posix()], {"finding": "PLAN_NIR4_FINISH.md", "totals": summary},
                     series=FINISH)
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return
    if args.command == "case-scan":
        document = case_scan()
        summary = case_summary(document)
        if args.register:
            addendum("correction", "case_guard", "Задача 1", "страж регистра case (research/method.md §22, §22.6) на "
                     "регрессионном наборе 748 размеченных состояний — решение по правилу приёмки §22.4, записанному до "
                     "замера, — и на слое 1 R1 / P-strict eval и XQuAD (описательно)",
                     [CASE_SCAN.relative_to(ROOT).as_posix()], {"finding": "PLAN_NIR4_FINISH.md", "totals": summary},
                     series=FINISH)
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return
    if args.command == "eda-baseline":
        document = eda_baseline(build=args.build, run=args.run, packet=args.packet)
        if document["problems"]:
            raise SystemExit(f"problems: {document['problems']}")
        summary = eda_summary(document)
        if args.register:
            if "review" not in document:
                raise SystemExit("the review is not read yet: nothing is registered")
            files = [EDA_RESULT] + [EDA_REVIEW / n for n in ("packet.jsonl", "key.json", "reviews.json")]
            addendum("correction", "eda_baseline", "Задача 20", "случайная перестановка двух слов (EDA swap) на "
                     "исходниках ALLOW-тестов S2 eval и XQuAD (research/eda_baseline_protocol.md): доли нарушений V0 и "
                     "V1 против ALLOW тех же исходников, разбор нарушенных тестов (метки ассистента, independent: "
                     "false), доля ложных тревог — описательно",
                     [Path(f).relative_to(ROOT).as_posix() for f in files],
                     {"finding": "SECOND_REVIEW.md", "totals": summary})
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return
    if args.command == "answer-relocation":
        document = answer_relocation()
        summary = relocation_summary(document)
        if args.register:
            register_result("answer_relocation", "Задача 19", ANSWER_RELOCATION, summary,
                            "повторный поиск строки ответа исходника в тексте теста (точный и без учёта регистра) "
                            "против позиции по свидетельству переноса разметки на всех сохранённых экспортах ALLOW и "
                            "состояниях цепочек (research/second_review_definitions.md (р)); только счётчики")
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return
    if args.command == "distant-moves":
        document = distant_moves()
        brief = {c: {combo: {"local_action_models": v["local_action_models"], "background_models": v["background_models"]}
                     for combo, v in part["by_combo"].items()} for c, part in document["corpora"].items()}
        print(json.dumps(brief, ensure_ascii=False, indent=1))
        return
    if args.command == "glue-scan":
        document = glue_scan()
        print(json.dumps({"seconds": document["seconds"], "checks": document.get("checks", {}).get("e_13005")},
                         ensure_ascii=False, indent=1))
        return
    if args.command == "w5-scan":
        document = w5_scan()
        print(json.dumps({"totals": document["totals"], "w5_failures": document["w5_failures"]}, ensure_ascii=False,
                         indent=1))
        return
    if args.command == "w5-equivalence":
        document = w5_equivalence(run=not args.no_run)
        print(json.dumps({"equal": document["equal"], "problems": document["problems"],
                          "model_calls": document["model_calls"]}, ensure_ascii=False, indent=1))
        return
    if args.command in ("p1-power-nested", "b2-common", "false-alarms-per-test"):
        document = {"p1-power-nested": p1_power_nested, "b2-common": b2_common,
                    "false-alarms-per-test": false_alarms_per_test}[args.command]()
        print(json.dumps({k: v for k, v in document.items() if k not in ("schema", "task")}, ensure_ascii=False,
                         indent=1)[:6000])
        return
    if args.command == "finish-mutations":
        document = finish_mutations()
        print(json.dumps({**{k: document[k] for k in ("killed", "passing_on_the_code", "total")},
                          "mutations": {r["id"]: r["killed"] for r in document["mutations"]}}, ensure_ascii=False,
                         indent=1))
        return
    if args.command == "mutations":
        document = mutations()
        summary = {k: document[k] for k in ("killed", "passing_on_the_code", "total")}
        if args.register:
            if document["killed"] != document["total"] or document["passing_on_the_code"] != document["total"]:
                raise SystemExit(f"not every mutation is killed by tests passing on the code: {summary}")
            register_result("mutations", "Задача 18", MUTATIONS_OUT, summary,
                            "тесты против 13 выживших мутаций SECOND_REVIEW.md §13 (S1–S4, D1–D3, J1–J3, P1, P2, P4): "
                            "каждая мутация — копия модуля в sys.modules, её тесты падают на мутанте и проходят на коде")
        print(json.dumps({**summary, "mutations": {r["id"]: r["killed"] for r in document["mutations"]}},
                         ensure_ascii=False, indent=1))
        return
    if args.command == "guards-control":
        document = guards_control()
        if args.register:
            if not document["equal_up_to_case"]:
                raise SystemExit("the moves enumerated again differ otherwise: nothing is registered")
            register_result("guards_enumeration_control-2", "Задача 12", CONTROL, document["corpora"],
                            "контроль способа (research/second_review_definitions.md (п), уточнение): ходы исходника, "
                            "перечисленные заново текущим ядром, против хранимых на 210 вопросах")
        print(json.dumps({k: document[k] for k in ("corpora", "other_differences", "equal_up_to_case", "seconds")},
                         ensure_ascii=False, indent=1))
        return
    if args.command == "guards-scan":
        control = json.loads(CONTROL.read_text(encoding="utf-8")) if CONTROL.exists() else {}
        if not control.get("equal_up_to_case"):
            raise SystemExit("the control of the enumeration is not done or differs: scripts/review2.py guards-control")
        document, questions = guards_scan()
        over = {c: v["not_matched_or_other_share"] for c, v in document["s2_allow"].items()
                if (v["not_matched_or_other_share"] or 0) > 0.01}
        if over:
            raise SystemExit(f"more than 1 % of the ALLOW tests unmatched or with another text: {over} — ask the user "
                             "(definitions (п), уточнение); guards_scan.json is written, nothing else")
        summary = guards_summary(document)
        if args.packet:
            key = guards_packet(questions)
            summary["packet"] = {"items": len(key["items"]), "population": key["population"],
                                 "strata": dict(Counter(i["stratum"] for i in key["items"]))}
        if args.register:
            register_result("guards_scan", "Задача 12", GUARDS_SCAN, guards_summary(document),
                            "стражи focus и boundaries на сохранённых данных (research/second_review_definitions.md "
                            "(п)): слой 1 хранимых пространств R1 / P-strict и P-base, ALLOW-тесты S2 НИР-2, состояния "
                            "прогонов семестра 4 и подтверждённые цепочки НИР-3; только счётчики и id")
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return
    if args.command == "guards-reading":
        document = guards_reading()
        summary = {k: document[k] for k in ("all", "by_guard")}
        if args.register:
            files = [GUARDS_READING] + [GUARDS_REVIEW / n for n in ("packet.jsonl", "key.json", "labels.jsonl",
                                                                    "labels.template.jsonl")]
            addendum("correction", "guards_review", "Задача 12", "разбор помеченных стражами ходов: пакет со "
                     "скрытыми полями, метки ассистента (independent: false), доля дефектных среди помеченных — "
                     "описательно (research/second_review_definitions.md (п))",
                     [Path(f).relative_to(ROOT).as_posix() for f in files], {"finding": "SECOND_REVIEW.md",
                                                                              "totals": summary})
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return
    if args.command == "detector-a":
        document = detector_a_acceptance()
        summary = {"flagged_half": {k: document["flagged_half"][k] for k in ("former", "now", "left_families",
                                                                             "left_labels")},
                   "p1_former": document["former"]["main"]["flagged"]["share"],
                   "p1_now": document["now"]["main"]["flagged"]["share"],
                   "interval_now": document["now"]["main"]["interval"], "accepted_now": document["now"]["accepted"]}
        if args.register:
            register_result("detector_a_definition", "Задача 12", DETECTOR_A, summary,
                            "детектор А по research/method.md §18.6: приёмка Задачи 13 семестра 4 прочитана заново "
                            "(помеченная половина А по текущему коду); вердикт «не принят» не пересматривается")
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return
    if args.command == "detectors-unchanged":
        document = detectors_unchanged()
        summary = {label: {k: v for k, v in frame.items() if k not in ("moves", "layer1")}
                   | {part: {k: v for k, v in frame[part].items() if k != "codes_differ_at"} for part in ("moves", "layer1")}
                   for label, frame in document["frames"].items()}
        if args.register:
            if not document["equal"]:
                raise SystemExit("the detectors of semester 4 give other codes: nothing is registered")
            register_result("detectors_unchanged", "Задача 11", DETECTORS_UNCHANGED, summary,
                            "стражи focus и boundaries в реестре детекторов не меняют работу трёх детекторов семестра 4: "
                            "кадры dev и eval, пересчитанные текущим кодом, дают записанные коды и счётчики "
                            "(research/method.md §18.6, решение пользователя 12.10.2026)")
        print(json.dumps({"equal": document["equal"], "frames": summary}, ensure_ascii=False, indent=1))
        return
    if args.command == "word-integrity-equivalence":
        if args.register and args.no_spaces:
            raise SystemExit("the registered result includes the stored spaces")
        if args.run:
            run_equivalence(EQUIVALENCE_RUN)
        document = word_integrity_equivalence(spaces=not args.no_spaces)
        summary = word_integrity_summary(document)
        if args.register:
            if not document["equal"]:
                raise SystemExit(f"not equal: {document['problems']}; nothing is registered (PLAN_SECOND_REVIEW.md, "
                                 "Задача 10)")
            register_result("word_integrity_pipeline", "Задача 10", WORD_INTEGRITY_EQUIVALENCE, summary,
                            "целостность слов (research/method.md §20) в конвейере: этап generate, проверка экспорта "
                            "состояния (nir3/chain.py::checks), ветка P-wide профилей; прогон эквивалентности из кэша "
                            "равен прогону кода до правки; отказы в хранимых пространствах НИР-3 — настоящие дефекты текста, которых нет ни в одной записи НИР-3 (находка, решение пользователя 12.10.2026)")
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return
    if args.command == "word-integrity-scan":
        document = word_integrity_scan()
        if args.register:
            if document["totals"]["records_failed"] or document["space_moves"]["admitted_failed"] or \
                    document["rejected_sample_review"]["false_alarm"]:
                raise SystemExit("the scan found failures on admitted data or a false alarm: nothing is registered "
                                 "(PLAN_SECOND_REVIEW.md, Задача 9)")
            register_result("word_integrity_scan", "Задача 9", WORD_INTEGRITY_SCAN,
                            {**document["totals"], "space_moves": {k: document["space_moves"][k]
                                                                   for k in ("moves", "failed", "admitted_failed")},
                             "rejected_sample_review": {k: document["rejected_sample_review"][k]
                                                        for k in ("reviewed", "real_text_defect", "false_alarm")}},
                            "целостность слов (research/method.md §20, W0–W4) во всех сохранённых экспортах ALLOW и "
                            "состояниях цепочек outputs/ и в ходах хранимых пространств НИР-3")
        print(json.dumps({"totals": document["totals"], "space_moves": document["space_moves"],
                          "rejected_sample_review": {k: v for k, v in document["rejected_sample_review"].items()
                                                     if k != "items"}}, ensure_ascii=False, indent=1))
        return
    if args.command == "power-p1":
        print(json.dumps(power_p1(), ensure_ascii=False, indent=1))
        return
    if args.command == "bootstrap-calibration":
        if args.register and args.repeats != REPEATS:
            raise SystemExit(f"the registered calibration has {REPEATS} repeats")
        document = small_numbers(repeats=args.repeats)
        summary = small_numbers_summary(document)
        if args.register:
            register_result("small_numbers", "Задача 8", SMALL_NUMBERS, summary,
                            "малые числа: калибровка перцентильного бутстрепа при нулевой гипотезе, случай "
                            "«нулевая группа» и сравнения В1 на eval при V1, V3–V6, мощность П1 "
                            "(research/second_review_definitions.md (и), (к), (о))")
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return
    if args.command == "c3-strata":
        document = c3_strata()
        summary = {"slices": {k: v["lower"]["difference"] for k, v in document["slices"].items()},
                   "standardized": {k: {x: v[x] for x in ("value", "ci95")} for k, v in document["standardized"].items()},
                   "rubric_main": document["rubric"]["comparisons"]["length >= 2 - length 1"]["lower"],
                   "weight_composition": document["weight_composition"]}
        if args.register:
            register_result("c3_strata", "Задача 7", C3_STRATA, summary,
                            "Ц3: состав наблюдений по весу, разности по слоям, стандартизованная разность по слоям "
                            "режим × профиль × шаг DEFER, вариант рубрики (research/second_review_definitions.md (д), (е))")
        print(json.dumps({"reproduced": document["reproduced"], **summary}, ensure_ascii=False, indent=1))
        return
    if args.command == "ht":
        document = ht_intervals()
        summary = {"all_sound": document["estimates"]["all|sound"],
                   "false_alarm_share": document["false_alarm_share"],
                   "sound": {k.split("|")[0]: v for k, v in document["estimates"].items() if k.endswith("|sound")}}
        if args.register:
            register_result("ht_intervals", "Задача 7", HT_INTERVALS, summary,
                            "интервалы стратифицированной оценки Хорвица — Томпсона разбора НИР-3 с поправкой на "
                            "конечность и бутстрепом в стратах (research/second_review_definitions.md (ж))")
        print(json.dumps({"reproduced": document["reproduced"], **summary}, ensure_ascii=False, indent=1))
        return
    if args.command == "c6-controls":
        document = c6_controls()
        if args.register:
            register_result("c6_controls", "Задача 6", C6_CONTROLS, document["summary"],
                            "Ц6: протокольные перенос и база, база по тому же вопросу, вариант «S(D) получателя "
                            "пройден целиком», перенос по меткам разбора НИР-3, уровень вопроса "
                            "(research/second_review_definitions.md (г), (н))")
        print(json.dumps({"reproduced": document["reproduced"], "summary": document["summary"]}, ensure_ascii=False,
                         indent=1))
        return
    if args.command == "c1-spend":
        document = c1_spend()
        if args.register:
            register_result("c1_spend", "Задача 5", C1_SPEND, document["summary"],
                            "Ц1: фактические траты стратегий, выигрыши и проигрыши, сравнение при равных фактических "
                            "тратах, точный знаковый тест (research/second_review_definitions.md (в), (з), (м))")
        print(json.dumps({"reproduced": document["reproduced"], "summary": document["summary"]}, ensure_ascii=False,
                         indent=1))
        return
    if args.command == "measure-nir3":
        document = measure_nir3()
        if args.register:
            register_result("violation_measure_nir3", "Задача 4", MEASURE_NIR3,
                            {"s2": document["totals_s2"], "confirmed": document["totals_confirmed"]},
                            "мера нарушения по записям НИР-3 (research/second_review_definitions.md (а), (б), (л)): "
                            "доли малых падений и паттерна дат среди нарушений S2 при B = 64, Ц1 и Ц6 при V1 и V6, "
                            "строгие критические цепочки и Ц4 (нижняя граница)")
        print(json.dumps({"reproduced": document["reproduced"], "totals_s2": document["totals_s2"],
                          "totals_confirmed": document["totals_confirmed"]}, ensure_ascii=False, indent=1))
        return
    if args.command == "verdicts-nir2":
        document = verdicts_nir2()
        summary = {name: v["summary"] for name, v in document["variants"].items()}
        if args.register:
            register_result("verdicts_by_measure", "Задача 3", VERDICTS_NIR2, summary,
                            "вердикты НИР-2 (В1, В2, В2′, В4, В6; В3 и В5 — при V0, V1, V2, V6) при определениях "
                            "нарушения V0–V6 кодом чтения НИР-2 с подстановкой полей в памяти")
        print(json.dumps({"reproduced": document["reproduced"], "summary": summary}, ensure_ascii=False, indent=1))
        return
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
        result = review_fixes.revise(args.path, task_of(args.task, args.series), args.reason)
    elif args.command == "reference":
        result = review_fixes.reference(task_of(args.task, args.series))
    elif args.command == "documents":
        result = review_fixes.register_documents(task_of(args.task, args.series), args.reason)
    elif args.command == "definitions":
        added = nir4_protocol.record_definitions(f"{args.task}: {args.reason}", task_of(args.task, args.series))
        result = [{k: e[k] for k in ("key", "definitions_sha256")} for e in added]
    else:
        fields = json.loads(args.fields) if args.fields else None
        if fields is not None and not isinstance(fields, dict):
            raise SystemExit("--fields: an object JSON")
        added = addendum(args.kind, args.key, args.task, args.reason, args.file, fields, series=args.series)
        result = [{k: e.get(k) for k in ("kind", "key", "files_sha256")} for e in added] or "the same entry is there"
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
