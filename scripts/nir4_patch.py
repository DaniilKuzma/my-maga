"""Patch of the casing rule of the NIR-1 core (PLAN_NIR4.md, задачи 7–8; research/method.md §17).

The rule of §17.2: a formerly initial word that stops being first is lowered or keeps its capital by the PROPN tag of
the parser checked against the pymorphy3 dictionary; when they disagree the move is DEFER with uncertain_capital.
Three files change (§17.3): scripts/audit_sberquad.py (the predicate initial_word_case and move_with_map),
nir1/families.py (recase), nir1/generator.py (additional_conditions and MESSAGES). The state before the patch is the
git tag nir3-frozen; nir3/ is not changed (nir3/moves.py calls the same decision function of the generator).

before     — with the core still frozen: the NIR-1 demos and the dev part in S2 are generated
             -> outputs/nir4/recase/before/<case>/; the 748 states of the regression set (outputs/nir3/recase_regression
             .json) are derived again from their sources and compared with the exports of NIR-3: the method must
             reproduce every one of them -> outputs/nir4/recase/before.json.
regression — with the patched core: (a) the 748 states derived again: acceptance — every one of the 41 states with a
             casing error lost it (the word lowered or its capital kept) or its step became DEFER, the 707 others
             unchanged; (b) the demos and dev generated again and compared record by record with `before`, every
             changed record listed and classified (casing of the text, ALLOW -> DEFER, casing codes, other); (c) the
             stage test of the pipeline on sberquad_val_eval for mbert_squad1 after the patch against the run of
             Задача 6 (before): tests whose text or decision changed, violation rates before and after — descriptive
             -> outputs/nir4/recase/regression.json.
register   — once: the patch (frozen and patched SHA-256 of every file, reason, tag, regression file) into the addenda
             of research/main_experiment_manifest.json as post_freeze_patches, then code_revision entries with
             nir1_patch into the manifests of NIR-2, of its extension and of NIR-3; the six checks must stay intact.
Only counts, identifiers and character positions are written, not the texts of the evaluation corpora.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.audit_sberquad import canonical, digest, write_atomic  # noqa: E402

PATCH_ID = "recase_2026_10_05"
TASK = "Семестр 4, Задача 8"
TAG = "nir3-frozen"
NIR1_MANIFEST = ROOT / "research/main_experiment_manifest.json"
REGRESSION_SET = ROOT / "outputs/nir3/recase_regression.json"
RUNS = ROOT / "outputs/nir3/eval/runs"
OUTPUT = ROOT / "outputs/nir4/recase"
PATCHED = {
    "scripts/audit_sberquad.py": "initial_word_case — the predicate of the casing rule of research/method.md §17.2 (the "
                                 "PROPN tag against the pymorphy3 dictionary); move_with_map lowers or keeps the formerly "
                                 "initial word by it",
    "nir1/families.py": "recase lowers or keeps the formerly initial word by initial_word_case, as move_with_map",
    "nir1/generator.py": "additional_conditions gives uncertain_capital (DEFER) when the tag and the dictionary disagree "
                         "on a formerly initial word that stops being first; MESSAGES explains the code",
}
REASON = ("the casing rule trusted the PROPN tag of the parser: 41 of the 198 new defective moves of the review of NIR-3 "
          "(research/NIR3.md §30.5, §32.2); rule research/method.md §17, user decisions of 04.10.2026 and 05.10.2026")
REVIEWS = ["research/sberquad_reviews.json", "research/admissibility_reviews.json"]
FIVE = "time_group_move,argument_group_move,source_group_move,place_group_move,adverbial_clause_swap"
S2 = ["--candidates", "all", "--positions", "clause", "--families", FIVE]
CASES = {
    "demo": ("data/generator_demo.jsonl", ["--source-reviews", *REVIEWS]),
    "checked_demo": ("data/generator_demo.jsonl", ["--source-reviews", *REVIEWS, "--parser-check", "subtree"]),
    "annotations_demo": ("data/qa_annotations_demo.json", []),
    "extended_demo": ("data/extended_demo.jsonl", [*S2, "--source-reviews", *REVIEWS]),
    "dev_S2": ("data/sberquad_val_dev.jsonl", S2),
}
CODE_HASH_FIELDS = {"run_sha256", "record_sha256"}
# The casing codes: of the rule of §17 and of the strict check (nir1/generator.py), and the dictionary casing check of
# nir1/quality.py (capitalization_conflict: a common word left with a capital inside the sentence). The last one was
# added to the classification after the first regression output (05.10.2026): it is a casing code by its definition;
# the rule of §17 is not changed by it.
CASING_CODES = {"uncertain_capital", "uncertain_lowercase", "capitalization_conflict"}
DERIVED_DECISIONS = ("pre_quality_decision", "quality_check")  # the decision before the dictionary check and the check
TEXT_FIELDS = {"context", "context_sha256", "capitalization_changes", "answer", "mapped_answers", "group_token_mapping",
               "reparse", "output_check", "character_map", "answers"}


# ---- the state of the core -----------------------------------------------------------------------------------

def frozen_hashes():
    return {p: json.loads(NIR1_MANIFEST.read_text(encoding="utf8"))["frozen"]["code_sha256"][p] for p in PATCHED}


def core_state():
    current = {p: digest((ROOT / p).read_bytes()) for p in PATCHED}
    return "frozen" if current == frozen_hashes() else "patched"


def tag_commit():
    return subprocess.run(["git", "rev-list", "-n", "1", TAG], capture_output=True, text=True, cwd=ROOT).stdout.strip()


def at_tag(path):
    return subprocess.run(["git", "show", f"{TAG}:{path}"], capture_output=True, cwd=ROOT, check=True).stdout


# ---- (a) the regression set ----------------------------------------------------------------------------------

def regression_states():
    document = json.loads(REGRESSION_SET.read_text(encoding="utf8"))
    return document["casing"], document["unchanged"]


def exports_of(states):
    """{(state id, mode|profile): export} of the minimal states of NIR-3, one export per combination."""
    wanted = {}
    for state in states:
        for found in state["found"]:
            model, mode, profile = found.split("|")
            wanted.setdefault((state["corpus"], model), set()).add((state["state_id"], f"{mode}|{profile}"))
    exports = {}
    for (corpus, model), keys in sorted(wanted.items()):
        with (RUNS / corpus / model / "minimal_states.jsonl").open(encoding="utf8") as stream:
            for line in stream:
                export = json.loads(line)
                key = (export["chain"]["state_id"], f"{export['chain']['mode']}|{export['chain']['profile']}")
                if key in keys and key not in exports:
                    exports[key] = export
    return exports


class Engines:
    """The parser, the second parser and the rows of the corpora, loaded once."""

    def __init__(self):
        from nir3 import moves, profiles, search
        from scripts import nir3_eval
        self.parse, self.second, self.search = moves.parser(), profiles.SecondParser(), search
        self.rows = {c: nir3_eval.rows_of(c) for c in ("sberquad_val_eval", "xquad_ru", "sberquad_train_free")}


def same_move(record):
    return (record["sentence_index"], record["family"], record["position"], record["group"]["start"],
            record["group"]["end"], record["insertion"])


def rederive(export, engines):
    """The minimal state of an export built again by the current core: the same moves in the same order (R1: by move
    id among the moves of the source; R2: by sentence, family, position, group and insertion among the moves of every
    state, since a change of case moves no character), whatever the profile now decides; then its checks."""
    from nir3 import chain
    record = export["chain"]
    row = engines.rows[record["corpus"]][export["input_index"]]
    state = chain.State.initial(row, record["corpus"], export["input_index"], record["mode"], record["profile"])
    enumerate_ = engines.search.sentence_moves(record["profile"], engines.second)
    source_moves, states = None, [state]
    for old in record["moves"]:
        if record["mode"] == "R1":
            source_moves = source_moves or enumerate_(row, engines.parse, state.source_sha256)
            move = next((m for m in source_moves if m["move_id"] == old["move_id"]), None)
        else:
            move = next((m for m in enumerate_(state.row(), engines.parse, state.state_id)
                         if (m["sentence_index"], m["family"], m["position"], m["group"]["start"], m["group"]["end"],
                             m["destination_original_offset"]) == same_move(old)), None)
        if move is None:
            return None, f"step {old['step']}: the move is not enumerated any more", states
        try:
            state = chain.apply(state, move)
        except chain.ChainError as error:
            return None, f"step {old['step']}: {error}", states
        states.append(state)
    return state.export(chain.checks(state, engines.parse)), None, states


def step_word(export, step, states, engines):
    """The formerly initial word of the sentence of a step (no text): its tag, its dictionary kind and the rule of §17
    on it — the first token of the sentence in the text the move was enumerated on (R1: the source)."""
    from scripts import audit_sberquad as engine
    move = export["chain"]["moves"][step - 1]
    text = (states[0] if export["chain"]["mode"] == "R1" else states[step - 1]).context
    parsed = engines.parse.parse(text)
    sentence = parsed["sentences"][move["sentence_index"]]
    token = next(t for t in parsed["tokens"] if t["id"] in sentence["token_ids"])
    from nir1.quality import analyzer
    lower, uncertain = engine.initial_word_case(token)
    return {"pos": token["pos"], "dictionary": engine.dictionary_kind(token["text"]),
            "known": any(p.is_known for p in analyzer().parse(token["text"])), "lower": lower,
            "uncertain_capital": uncertain}


def capitals(move):
    return {(c["source_index"], c["from"], c["to"]) for c in move["step_certificate"]["capitalization_changes"]}


def case_changes(before, after):
    """[(position, direction)] of the letters whose case changed, if the texts differ only by case; None otherwise."""
    if len(before) != len(after) or before.lower() != after.lower():
        return None
    return [[i, "lowered" if a.isupper() and b.islower() else "raised"]
            for i, (a, b) in enumerate(zip(before, after)) if a != b]


def compare_export(old, new):
    if new is None:
        return {"same": False, "derived": False}
    changes = {"same": canonical(old) == canonical(new), "derived": True,
               "state_id_changed": old["chain"]["state_id"] != new["chain"]["state_id"],
               "case_changes": case_changes(old["context"], new["context"]), "steps": []}
    for a, b in zip(old["chain"]["moves"], new["chain"]["moves"]):
        lowered = lambda caps: sorted(i for i, x, y in caps if x.isupper() and y.islower())  # noqa: E731
        added, removed = capitals(b) - capitals(a), capitals(a) - capitals(b)
        if (a["generator_status"], a["status"], a["reason_codes"]) != (b["generator_status"], b["status"],
                                                                         b["reason_codes"]) or added or removed:
            changes["steps"].append({"step": a["step"], "generator_status": [a["generator_status"], b["generator_status"]],
                                     "profile_status": [a["status"], b["status"]],
                                     "codes_added": sorted(set(b["reason_codes"]) - set(a["reason_codes"])),
                                     "codes_removed": sorted(set(a["reason_codes"]) - set(b["reason_codes"])),
                                     "lowered_now": lowered(added), "lowered_before": lowered(removed)})
    if not changes["same"] and changes["case_changes"] is not None and not changes["steps"]:
        changes["other_fields"] = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
    return changes


def regression_set(engines):
    casing, unchanged = regression_states()
    exports = exports_of(casing + unchanged)
    results = {}
    for state in casing + unchanged:
        per_combo = {}
        for found in state["found"]:
            combo = found.split("|", 1)[1]
            if combo in per_combo or (state["state_id"], combo) not in exports:
                continue
            old = exports[(state["state_id"], combo)]
            new, error, states = rederive(old, engines)
            change = {**compare_export(old, new), **({"error": error} if error else {})}
            if "casing" in state and not error:  # the word of the step of the casing error (for the reasons)
                change["casing_step_word"] = step_word(old, state["casing"]["step"], states, engines)
            per_combo[combo] = change
        results[state["state_id"]] = per_combo
    return casing, unchanged, results


def casing_fixed(state, per_combo):
    """The casing error of a state of the 41 is gone in every combination (§17.4), judged at the step of the error by
    its certificate: capital inside — that step lowers a letter it did not lower before; lower-case name — that step no
    longer lowers a letter it lowered before; or the step became DEFER. The final text alone does not show it: a later
    step of the chain may bring the word back to the start of the sentence."""
    verdicts = {}
    for combo, change in per_combo.items():
        step = next((s for s in change.get("steps", []) if s["step"] == state["casing"]["step"]), None)
        if state["casing"]["kind"] == "capital_inside":
            gone = bool(step and step["lowered_now"])
        else:
            gone = bool(step and step["lowered_before"])
        deferred = bool(step and step["generator_status"] == ["ALLOW", "DEFER"])
        verdicts[combo] = {"case_fixed_at_step": gone, "step_deferred": deferred, "fixed": gone or deferred}
    return verdicts


def not_fixed_reason(state, per_combo):
    """Why the rule of §17 did not touch the word of the casing step (no text): by its tag and dictionary kind."""
    words = [c["casing_step_word"] for c in per_combo.values() if "casing_step_word" in c]
    if not words:
        return "the chain is not derived again"
    word = words[0]
    if word["uncertain_capital"]:
        return "the rule applies to the formerly initial word, but the casing error of the review is another letter"
    tag = "PROPN" if word["pos"] == "PROPN" else "no PROPN tag"
    kind = {None: "readings of both kinds" if word["known"] else "unknown to the dictionary",
            "common": "only common readings", "proper": "only proper readings"}[word["dictionary"]]
    return f"{tag}, {kind}: the rule keeps the behaviour before the patch"


def part_a(engines):
    casing, unchanged, results = regression_set(engines)
    fixed, rows = [], []
    for state in casing:
        verdicts = casing_fixed(state, results[state["state_id"]])
        ok = bool(verdicts) and all(v["fixed"] for v in verdicts.values())
        fixed.append(ok)
        rows.append({"review_item": state["review_item"], "corpus": state["corpus"], "state_id": state["state_id"],
                     "kind": state["casing"]["kind"], "step": state["casing"]["step"],
                     "generator_status_before": state["casing"]["generator_status"], "other_defect": state["other_defect"],
                     "fixed": ok, "combos": verdicts, "changes": results[state["state_id"]],
                     **({} if ok else {"reason": not_fixed_reason(state, results[state["state_id"]])})})
    changed = [{"review_item": s["review_item"], "corpus": s["corpus"], "state_id": s["state_id"],
                "label": s["label"], "first_defective_move": s["first_defective_move"],
                "changes": results[s["state_id"]]} for s in unchanged
               if not all(c["same"] for c in results[s["state_id"]].values())]
    by_kind = Counter(f"{r['kind']}|{r['generator_status_before']}" for r in rows if r["fixed"])
    reasons = Counter(f"{r['kind']}: {r['reason']}" for r in rows if not r["fixed"])
    return {"casing_states": len(casing), "casing_fixed": sum(fixed),
            "casing_fixed_by_kind_and_status": dict(sorted(by_kind.items())),
            "casing_not_fixed_reasons": dict(sorted(reasons.items())),
            "unchanged_changed_kinds": dict(sorted(Counter(
                "text case" if any(c.get("state_id_changed") for c in r["changes"].values()) else "step records only"
                for r in changed).items())),
            "casing_only_fixed": sum(r["fixed"] for r in rows if not r["other_defect"]),
            "unchanged_states": len(unchanged), "unchanged_kept": len(unchanged) - len(changed),
            "unchanged_changed": changed, "casing": rows,
            "combinations_compared": sum(len(v) for v in results.values()),
            "accepted": sum(fixed) == len(casing) and not changed}


def method_check(engines):
    """Before the patch: the derivation must reproduce every export of NIR-3."""
    casing, unchanged, results = regression_set(engines)
    combos = [(sid, combo, change) for sid, per in results.items() for combo, change in per.items()]
    differing = [{"state_id": sid, "combo": combo, **{k: v for k, v in change.items() if k != "same"}}
                 for sid, combo, change in combos if not change["same"]]
    return {"states": len(results), "combinations": len(combos), "reproduced": len(combos) - len(differing),
            "differing": differing}


# ---- (b) demos and dev ---------------------------------------------------------------------------------------

def generate(case, directory):
    source, options = CASES[case]
    output = directory / case / "run.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    done = subprocess.run([sys.executable, str(ROOT / "scripts/generate_qa.py"), str(ROOT / source), "--output",
                           str(output), "--parse-cache", str(ROOT / ".cache/parses"), *options],
                          capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    if done.returncode:
        raise SystemExit(f"{case}: {done.stderr[-2000:]}")
    return output


def records(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines() if line.strip()]


def candidate_key(candidate):
    g = candidate["group"]
    return (candidate["family"], candidate.get("position"), g["start"], g["end"], candidate["destination_original_offset"])


def casing_decision(x, y):
    """Two decisions (or dictionary checks) differ only by casing codes, their explanations and evidence, and by a
    status that stays or becomes DEFER from ALLOW."""
    inner = set(x.get("reason_codes", [])) ^ set(y.get("reason_codes", []))
    status = (x.get("status"), y.get("status"))
    extra = [k for k in set(x) | set(y) if x.get(k) != y.get(k)
             and k not in ("reason_codes", "explanations", "status", "evidence")]
    return inner <= CASING_CODES and (status[0] == status[1] or status == ("ALLOW", "DEFER")) and not extra


def classify(a, b):
    """The kinds of the differences between two candidates of the same move."""
    kinds = set()
    if a.get("context") != b.get("context"):
        kinds.add("text_case" if case_changes(a["context"], b["context"]) is not None else "text_other")
    if a["decision"]["status"] != b["decision"]["status"]:
        kinds.add("allow_to_defer" if (a["decision"]["status"], b["decision"]["status"]) == ("ALLOW", "DEFER")
                  else f"status_{a['decision']['status']}_to_{b['decision']['status']}")
    codes = set(a["decision"]["reason_codes"]) ^ set(b["decision"]["reason_codes"])
    if codes:
        kinds.add("casing_codes" if codes <= CASING_CODES else "other_codes")
    for field in DERIVED_DECISIONS:  # the decision before the dictionary check and the check itself
        x, y = a.get(field) or {}, b.get(field) or {}
        if x != y:
            kinds.add("casing_codes" if casing_decision(x, y) else f"other_fields:{field}")
    rest = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k) and k not in TEXT_FIELDS
                  and k not in ("decision", *DERIVED_DECISIONS))
    if rest:
        kinds.add("other_fields:" + ",".join(rest))
    return sorted(kinds)


def compare_runs(before, after):
    old, new = records(before), records(after)
    summary = {"records": [len(old), len(new)], "changed_records": [], "kinds": Counter(),
               "allow": [0, 0], "candidates": [0, 0], "sources_with_allow": [0, 0]}
    for side, items in enumerate((old, new)):
        for record in items:
            states = [c["decision"]["status"] for c in record.get("candidates") or []]
            summary["allow"][side] += states.count("ALLOW")
            summary["candidates"][side] += len(states)
            summary["sources_with_allow"][side] += "ALLOW" in states
    for a, b in zip(old, new):
        x = {k: v for k, v in a.items() if k not in CODE_HASH_FIELDS}
        y = {k: v for k, v in b.items() if k not in CODE_HASH_FIELDS}
        if x == y:
            continue
        ca = {candidate_key(c): c for c in a.get("candidates") or []}
        cb = {candidate_key(c): c for c in b.get("candidates") or []}
        changes = []
        for key in sorted(set(ca) | set(cb), key=str):
            if key not in ca or key not in cb:
                changes.append({"move": list(key), "kinds": ["candidate_added" if key in cb else "candidate_removed"]})
            elif ca[key] != cb[key]:
                changes.append({"move": list(key), "kinds": classify(ca[key], cb[key]),
                                "status": [ca[key]["decision"]["status"], cb[key]["decision"]["status"]]})
        record_level = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k) and k != "candidates")
        if record_level == ["decision"] and casing_decision(x["decision"], y["decision"]):
            record_level = []  # the decision of the record unites the codes of its candidates: casing codes only
            changes.append({"move": None, "kinds": ["record_decision_casing_codes"]})
        for change in changes:
            summary["kinds"].update(change["kinds"])
        summary["changed_records"].append({"input_index": a["input_index"], "record_fields": record_level,
                                           "candidates": changes})
    summary["kinds"] = dict(sorted(summary["kinds"].items()))
    allowed = {"text_case", "allow_to_defer", "casing_codes", "record_decision_casing_codes"}
    summary["only_casing_or_defer"] = all(set(k.split(":")[0] for k in c["kinds"]) <= allowed
                                          for r in summary["changed_records"] for c in r["candidates"]) and \
        not any(r["record_fields"] for r in summary["changed_records"])
    summary["allow_share"] = [round(summary["allow"][i] / summary["candidates"][i], 4) if summary["candidates"][i]
                              else None for i in (0, 1)]
    return summary


def generate_all(directory):
    return {case: generate(case, directory) for case in CASES}


# ---- (c) the stage test of the pipeline ----------------------------------------------------------------------

def test_after():
    """The stage test of the pipeline after the patch, in the settings of the run of Задача 6 (reader of NIR-2, S2,
    its prediction cache); a model is loaded only for tests whose text changed."""
    from nir4 import pipeline, settings
    from scripts import nir4_equivalence as equivalence
    s = settings.normalize({**equivalence.SETTINGS, "name": "recase_after", "kind": "single_step",
                            "output": "outputs/nir4/recase/test_after"})
    run = pipeline.Run(s).open()
    for name in ("generate", "test"):
        pipeline.STAGES[name](run)
    return run.dir, ROOT / equivalence.SETTINGS["output"]


def part_c():
    after_dir, before_dir = test_after()
    old_tests = records(before_dir / "test/suite.jsonl")
    new_tests = records(after_dir / "test/suite.jsonl")
    key = lambda t: (t["source_sha256"], t["new_context"].lower(), tuple(a["start"] for a in t["mapped_answers"]))  # noqa: E731
    old_by, new_by = {key(t): t for t in old_tests}, {key(t): t for t in new_tests}
    old_pred = {r["test_id"]: r for r in records(before_dir / "test/run/predictions.jsonl")}
    new_pred = {r["test_id"]: r for r in records(after_dir / "test/run/predictions.jsonl")}
    changed_text = [k for k in set(old_by) & set(new_by) if old_by[k]["test_id"] != new_by[k]["test_id"]]
    status = Counter(f"{old_by[k]['status']}->{new_by[k]['status']}" for k in set(old_by) & set(new_by)
                     if old_by[k]["status"] != new_by[k]["status"])
    violations = Counter()
    for k in changed_text:
        a, b = old_pred[old_by[k]["test_id"]], new_pred[new_by[k]["test_id"]]
        violations[f"{a['violation']}->{b['violation']}"] += 1
    metrics = [json.loads((d / "test/metrics.json").read_text(encoding="utf8")) for d in (before_dir, after_dir)]
    rates = {layer: {"before": metrics[0]["layers"].get(layer, {}).get("violation_rate"),
                     "after": metrics[1]["layers"].get(layer, {}).get("violation_rate"),
                     "tests": [metrics[0]["layers"].get(layer, {}).get("tests"),
                               metrics[1]["layers"].get(layer, {}).get("tests")],
                     "violations": [metrics[0]["layers"].get(layer, {}).get("violations"),
                                    metrics[1]["layers"].get(layer, {}).get("violations")]}
             for layer in ("ALLOW", "DEFER", "B")}
    manifest = json.loads((after_dir / "test/run/run.json").read_text(encoding="utf8"))
    return {"tests": [len(old_tests), len(new_tests)], "matched_by_text_ignoring_case": len(set(old_by) & set(new_by)),
            "only_before": len(set(old_by) - set(new_by)), "only_after": len(set(new_by) - set(old_by)),
            "text_changed": len(changed_text), "status_changed": dict(sorted(status.items())),
            "violation_on_changed_text": dict(sorted(violations.items())), "violation_rates": rates,
            "model_calls_after": sum(i["model_calls"] for i in manifest["invocations"]),
            "note": "descriptive; violations are not labelled again"}


# ---- commands ------------------------------------------------------------------------------------------------

def before():
    if core_state() != "frozen":
        raise SystemExit("the core is already patched: `before` runs on the frozen core only")
    generate_all(OUTPUT / "before")
    document = {"schema": "nir4_recase_before", "task": TASK, "core": "frozen (tag nir3-frozen)",
                "cases": {case: {"source": src, "options": opts} for case, (src, opts) in CASES.items()},
                "method_check": method_check(Engines())}
    write_atomic(OUTPUT / "before.json", json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return document


def regression():
    if core_state() != "patched":
        raise SystemExit("the core is not patched yet")
    if not (OUTPUT / "before.json").exists():
        raise SystemExit("run `before` on the frozen core first")
    with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as name:
        after = generate_all(Path(name))
        runs = {case: compare_runs(OUTPUT / "before" / case / "run.jsonl", path) for case, path in after.items()}
    a = part_a(Engines())
    c = part_c()
    document = {"schema": "nir4_recase_regression", "task": TASK, "patch_id": PATCH_ID, "tag": TAG,
                "tag_commit": tag_commit(), "rule": "research/method.md §17",
                "patched_files": {p: {"frozen_sha256": frozen_hashes()[p],
                                      "patched_sha256": digest((ROOT / p).read_bytes())} for p in PATCHED},
                "acceptance": {"criterion": "the 41 casing errors gone (the word lowered or its capital kept) or their "
                                            "step DEFER; the 707 other states unchanged (PLAN_NIR4.md, Задача 8)",
                               "casing_fixed": f"{a['casing_fixed']} / {a['casing_states']}",
                               "unchanged_kept": f"{a['unchanged_kept']} / {a['unchanged_states']}",
                               "accepted": a["accepted"]},
                "regression_set": a, "generator_runs": runs, "pipeline_test": c,
                "canary": "scripts/main_experiment.py verify --canary reruns the five methods of NIR-1 on "
                          "data/extended_demo.jsonl; the decisions that change there (generator_runs.extended_demo) "
                          "make it report 'canary decisions differ' — the frozen canary keeps the decisions before the "
                          "patch; the six checks do not run it"}
    write_atomic(OUTPUT / "regression.json", json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return document


def register():
    from scripts import nir2_protocol, nir3_protocol
    nir1 = json.loads(NIR1_MANIFEST.read_text(encoding="utf8"))
    if any(e.get("patch_id") == PATCH_ID for e in nir1["addenda"]):
        raise SystemExit(f"the patch {PATCH_ID} is registered once")
    result_file = OUTPUT / "regression.json"
    result = json.loads(result_file.read_text(encoding="utf8"))
    current = {p: digest((ROOT / p).read_bytes()) for p in PATCHED}
    if {p: v["patched_sha256"] for p, v in result["patched_files"].items()} != current:
        raise SystemExit("the patched files changed after the regression; run it again")
    frozen = frozen_hashes()
    for path in PATCHED:
        if digest(at_tag(path)) != frozen[path]:
            raise SystemExit(f"{path}: the file at {TAG} is not the frozen one")
    commit = tag_commit()
    before_sha256 = digest(NIR1_MANIFEST.read_bytes())
    entry = {"kind": "post_freeze_patches", "patch_id": PATCH_ID, "task": TASK,
             "written_at_utc": datetime.now(timezone.utc).isoformat(), "tag": TAG, "tag_commit": commit,
             "patches": [{"path": p, "frozen_sha256": frozen[p], "patched_sha256": current[p], "reason": PATCHED[p]}
                         for p in PATCHED],
             "rule": "research/method.md §17", "reason": REASON,
             "regression": {"path": result_file.relative_to(ROOT).as_posix(), "sha256": digest(result_file.read_bytes()),
                            "acceptance": result["acceptance"]}}
    nir1["addenda"].append(entry)
    write_atomic(NIR1_MANIFEST, json.dumps(nir1, ensure_ascii=False, indent=1) + "\n")
    after_sha256 = digest(NIR1_MANIFEST.read_bytes())
    written = []
    for manifest in (nir2_protocol.MANIFEST, nir2_protocol.EXT_MANIFEST, nir3_protocol.MANIFEST):
        document = json.loads(manifest.read_text(encoding="utf8"))
        for path in PATCHED:
            document["addenda"].append({
                "kind": "code_revision", "task": TASK, "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                "path": path, "frozen_sha256": document["frozen"]["code_sha256"].get(path),
                "revised_sha256": current[path], "reason": f"{PATCHED[path]}; {REASON}",
                "nir1_patch": {"id": PATCH_ID, "tag": TAG, "tag_commit": commit, "frozen_sha256": frozen[path],
                               "patched_sha256": current[path], "nir1_manifest_sha256_before": before_sha256,
                               "nir1_manifest_sha256_after": after_sha256}})
        write_atomic(manifest, json.dumps(document, ensure_ascii=False, indent=1) + "\n")
        written.append(manifest.relative_to(ROOT).as_posix())
    return {"nir1_manifest": [before_sha256, after_sha256], "code_revisions": written, "entry": entry}


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["before", "regression", "register"])
    command = cli.parse_args().command
    result = {"before": before, "regression": regression, "register": register}[command]()
    if command == "before":
        print(json.dumps({k: v for k, v in result["method_check"].items() if k != "differing"}, ensure_ascii=False))
    elif command == "regression":
        print(json.dumps({"acceptance": result["acceptance"],
                          "runs": {c: {k: r[k] for k in ("kinds", "only_casing_or_defer", "allow_share")}
                                   for c, r in result["generator_runs"].items()},
                          "pipeline_test": {k: v for k, v in result["pipeline_test"].items() if k != "violation_rates"}},
                         ensure_ascii=False, indent=1))
    else:
        print(json.dumps({k: v for k, v in result.items() if k != "entry"}, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
