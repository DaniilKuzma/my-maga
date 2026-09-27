"""Locality condition --locality boundary: development and checks (PLAN.md, З28-З29; method.md §13).

development — ranks 1-500 (development data): run M2 with --locality boundary through scripts/generate_ext.py,
              check that it equals the condition applied to the stored M2 reference run, count the loss
              of ALLOW and coverage -> outputs/locality/development.json (З28).
data        — prepare SberQuAD ranks 1501-2000 once; hashes go to research/locality_protocol.md §9 (З29б).
fresh       — run M2 (frozen generate_qa.py) and M2+B (generate_ext.py) on them, check exports and equality.
select      — hash selection of removed and kept ALLOW tests -> outputs/locality/fresh/{selection,packet} (once).
summary     — parts (а) and (б) of the protocol, readings L1-L3 -> outputs/locality/summary.json.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import review_selection as selection
from scripts.audit_sberquad import canonical, digest, write_atomic

OUTPUT = ROOT / "outputs/locality"
FIVE = "time_group_move,argument_group_move,source_group_move,place_group_move,adverbial_clause_swap"
M2 = ["--candidates", "all", "--positions", "clause", "--families", FIVE]
DEVELOPMENT = {
    "input": (".cache/main_dev_final/ranks_1_500.jsonl",
              "8badb444494efcc039d16ac475470e548a382c9b33098565239ece098db0a550"),
    "reference_run": ".cache/main_dev_final/M2/run.jsonl",
    "run": ".cache/locality_dev/M2_B/run.jsonl",
}
# Development view of every ALLOW removed on ranks 1-500 (assistant, not independent; not a quality measurement).
DEVELOPMENT_VIEW = {
    "1044": ("defect", "группа вставлена внутрь сноски: «Росгидромета[мощность … γ-излучения 38]»"),
    "1361": ("acceptable", "«а первые трамваи и метрополитены также появились»: разбито «а также», смысл сохранён"),
    "1364": ("acceptable", "тот же текст, другой вопрос"),
    "1373": ("acceptable", "тот же текст, другой вопрос"),
    "2148": ("defect", "«формированием модерных ранее наций»: наречие при прилагательном вставлено внутрь именной группы"),
    "2149": ("defect", "тот же текст, другой вопрос"),
    "2322": ("defect", "группа вставлена внутрь сноски: «[обвинения в адрес Бориса Ефимова 13]»"),
}


def sha256_file(path):
    return digest((ROOT / path).read_bytes())


def parser():
    """Natasha with the project's persistent parse cache (results equal an uncached parse)."""
    from importlib.metadata import version
    from natasha.data import NEWS_EMBEDDING, NEWS_MORPH, NEWS_SYNTAX
    from nir1.generator import CachedParser
    from nir1.parse_cache import DiskParseCache, parse_fingerprint
    natasha = {p: version(p) for p in ["natasha", "navec", "slovnet", "razdel", "numpy"]}
    models = {Path(p).name: digest(Path(p).read_bytes()) for p in [NEWS_EMBEDDING, NEWS_MORPH, NEWS_SYNTAX]}
    return CachedParser(disk=DiskParseCache(ROOT / ".cache/parses", parse_fingerprint(natasha, models)))


def read_jsonl(path):
    with (ROOT / path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def candidate_key(record, candidate):
    return f"{record['input_index']}:{candidate['family']}:{candidate.get('position')}:{candidate['context_sha256']}"


def apply_to_run(path, parse):
    """The condition applied to a stored run: {candidate key: (pre status, post status, reasons, check)}."""
    from nir1.ext.locality import apply_locality
    result, records = {}, []
    for record in read_jsonl(path):
        if record.get("candidates"):
            apply_locality(record, parse(record["source"]["context"]))
        records.append({"input_index": record["input_index"], "context": record["source"]["context"],
                        "source_id": record["source"].get("id"), "decision": record["decision"]["status"]})
        for candidate in record.get("candidates") or []:
            result[candidate_key(record, candidate)] = {
                "pre": candidate["pre_locality_decision"]["status"], "post": candidate["decision"]["status"],
                "reasons": candidate["decision"]["reason_codes"], "check": candidate["locality_check"],
                "input_index": record["input_index"], "context": record["source"]["context"],
                "family": candidate["family"], "position": candidate.get("position"),
                "group": candidate["group"]["text"], "context_sha256": candidate["context_sha256"],
                "test": selection.test_key(record, candidate)}
    return result, records


def coverage(candidates, records, status_field):
    contexts = {r["context"] for r in records}
    questions = {r["input_index"] for r in records}
    allowed = [c for c in candidates.values() if c[status_field] == "ALLOW"]
    return {"allow": len(allowed), "contexts": len(contexts), "questions": len(questions),
            "contexts_with_allow": len({c["context"] for c in allowed}),
            "questions_with_allow": len({c["input_index"] for c in allowed}),
            "unique_allowed_texts": len({c["context_sha256"] for c in allowed})}


def removed_summary(candidates):
    removed = [c for c in candidates.values() if c["pre"] != c["post"]]
    rows = [{"input_index": c["input_index"], "family": c["family"], "position": c["position"], "group": c["group"],
             "before": c["pre"], "context_sha256": c["context_sha256"],
             "constituents": [f"{v['constituent']}:{v['text']}" for v in c["check"]["violations"]]}
            for c in sorted(removed, key=lambda c: (c["input_index"], c["context_sha256"]))]
    flagged = [c for c in candidates.values() if c["check"].get("violations")]
    return {
        "changed_candidates": len(removed),
        "changed_by_previous_status": dict(Counter(c["pre"] for c in removed)),
        "flagged_by_previous_status": dict(Counter(c["pre"] for c in flagged)),
        "flagged_by_constituent": dict(Counter(v["constituent"] for c in flagged for v in c["check"]["violations"])),
        "removed_allow_by_family": dict(Counter(c["family"] for c in removed if c["pre"] == "ALLOW")),
        "removed_allow_by_position": dict(Counter(c["position"] for c in removed if c["pre"] == "ALLOW")),
        "not_applicable_candidates": sum(not c["check"].get("violations") and c["check"].get("applicable") is False
                                         for c in candidates.values()),
        "removed_allow": [r for r in rows if r["before"] == "ALLOW"],
    }


def run_cli(input_path, output, extra, script="scripts/generate_ext.py"):
    """A generator CLI in a fresh process; resumes an interrupted run of the same identity."""
    output = ROOT / output
    command = [sys.executable, str(ROOT / script), str(ROOT / input_path), "--output", str(output),
               *extra, "--parse-cache", str(ROOT / ".cache/parses")]
    if output.with_suffix(".manifest.json").exists():
        command.append("--resume")
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)


def development():
    input_path, input_sha = DEVELOPMENT["input"]
    if sha256_file(input_path) != input_sha:
        raise SystemExit(f"development input changed: {input_path}")
    run_cli(input_path, DEVELOPMENT["run"], [*M2, "--locality", "boundary"])
    parse = parser().parse
    applied, records = apply_to_run(DEVELOPMENT["reference_run"], parse)
    produced = {candidate_key(r, c): (c["decision"]["status"], c["decision"]["reason_codes"])
                for r in read_jsonl(DEVELOPMENT["run"]) for c in r.get("candidates") or []}
    mismatches = sorted(k for k in applied.keys() | produced.keys() if k not in applied or k not in produced
                        or (applied[k]["post"], applied[k]["reasons"]) != produced[k])
    removed = removed_summary(applied)
    view = []
    for row in removed["removed_allow"]:
        verdict, note = DEVELOPMENT_VIEW.get(str(row["input_index"]), (None, None))
        view.append({"input_index": row["input_index"], "verdict": verdict, "note": note, "independent": False})
    before, after = coverage(applied, records, "pre"), coverage(applied, records, "post")
    summary = {
        "task": "З28",
        "data": "SberQuAD ranks 1-500, all questions (development data of the main experiment)",
        "input": {"path": input_path, "sha256": input_sha},
        "reference_run": {"path": DEVELOPMENT["reference_run"], "sha256": sha256_file(DEVELOPMENT["reference_run"])},
        "method": "M2 (all candidates, clause positions, five families) vs M2+B (M2 + --locality boundary)",
        "code_sha256": {p: sha256_file(p) for p in ["nir1/ext/__init__.py", "nir1/ext/locality.py",
                                                     "scripts/generate_ext.py", "scripts/locality_experiment.py"]},
        "cli_equals_condition_on_reference_run": not mismatches, "mismatches": mismatches[:20],
        "candidates": len(applied),
        "M2": before, "M2+B": after,
        "loss": {k: before[k] - after[k] for k in ("allow", "contexts_with_allow", "questions_with_allow",
                                                   "unique_allowed_texts")},
        **removed,
        "development_view": {"reviewer": "assistant", "independent": False,
                             "note": "просмотр при разработке, не измерение качества", "items": view},
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "development.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return summary


# ---- З29: protocol research/locality_protocol.md ------------------------------------------------------

PROTOCOL = ROOT / "research/locality_protocol.md"
FRESH = OUTPUT / "fresh"
FRESH_DATA = "data/sberquad_locality.jsonl"
RANKS = [1501, 2000]
SEED = "nir1-locality-2026-09-24"
CAP = 100
# Contexts whose parses were looked at while the condition was developed (З28): reported with and without.
KNOWN_SOURCE_IDS = {74659, 5457}
MAIN_RUNS = {corpus: f"outputs/main_experiment/{corpus}/M2/run.jsonl" for corpus in ("sberquad", "xquad")}
FRESH_RUNS = {"M2": "outputs/locality/fresh/M2/run.jsonl", "M2+B": "outputs/locality/fresh/M2_B/run.jsonl"}


def prepare_fresh_data():
    """Ranks 1501-2000 of the frozen SberQuAD order, written once without viewing texts (protocol §4, §9)."""
    from datetime import datetime, timezone
    from scripts import main_experiment as experiment
    target = ROOT / FRESH_DATA
    if target.exists() or (FRESH / "data.json").exists():
        raise SystemExit("fresh data exist; they are prepared once")
    protocol_before = sha256_file("research/locality_protocol.md")
    spec = json.loads(experiment.MANIFEST.read_text(encoding="utf8"))["frozen"]["data"]["sberquad"]
    rows = experiment.read_parquet(experiment.fetch(spec["dataset"], spec["revision"], spec["file"], spec["sha256"],
                                                    ROOT / ".cache/sberquad-audit" / f"train-{spec['revision']}.parquet"))
    fresh = experiment.sberquad_main(rows, RANKS)
    _, order = experiment.sberquad_order(rows)
    contexts = {r["context"] for r in fresh}
    write_atomic(target, experiment.jsonl(fresh))
    entry = {"task": "З29б", "written_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "path": FRESH_DATA, "sha256": sha256_file(FRESH_DATA), "ranks": RANKS,
             "source_sha256_verified": spec["sha256"], "revision": spec["revision"],
             "contexts_shared_with_ranks_1_1500": len(contexts & set(order[:RANKS[0] - 1])),
             "protocol_sha256_before_this_entry": protocol_before, "checks": experiment.automatic_checks(fresh)}
    FRESH.mkdir(parents=True, exist_ok=True)
    (FRESH / "data.json").write_text(json.dumps(entry, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    checks = entry["checks"]
    with PROTOCOL.open("a", encoding="utf-8") as stream:
        stream.write(f"\n- {entry['written_at_utc']}: SHA-256 протокола до этой записи `{protocol_before}`.\n"
                     f"- `{FRESH_DATA}`: SHA-256 `{entry['sha256']}`; контекстов {checks['contexts']}, "
                     f"вопросов {checks['questions']}, с точным совпадением ответа по координатам "
                     f"{checks['questions_with_all_answers_exact']}; общих контекстов с рангами 1–1500: "
                     f"{entry['contexts_shared_with_ranks_1_1500']}.\n")
    return entry


def fresh_runs():
    """M2 by the frozen CLI, M2+B by the wrapper; exports checked; M2+B equals the condition applied to M2."""
    from scripts import main_experiment as experiment
    data = json.loads((FRESH / "data.json").read_text(encoding="utf8"))
    if sha256_file(FRESH_DATA) != data["sha256"]:
        raise SystemExit("fresh data changed after registration")
    run_cli(FRESH_DATA, FRESH_RUNS["M2"], M2, script="scripts/generate_qa.py")
    run_cli(FRESH_DATA, FRESH_RUNS["M2+B"], [*M2, "--locality", "boundary"])
    applied, _ = apply_to_run(FRESH_RUNS["M2"], parser().parse)
    produced = {candidate_key(r, c): (c["decision"]["status"], c["decision"]["reason_codes"])
                for r in read_jsonl(FRESH_RUNS["M2+B"]) for c in r.get("candidates") or []}
    mismatches = sorted(k for k in applied.keys() | produced.keys() if k not in applied or k not in produced
                        or (applied[k]["post"], applied[k]["reasons"]) != produced[k])
    facts = {"task": "З29б", "data_sha256": data["sha256"], "mismatches": mismatches[:20],
             "cli_equals_condition_on_M2_run": not mismatches,
             "runs": {m: {"path": p, "sha256": sha256_file(p),
                          "allowed_sha256": sha256_file(p.replace(".jsonl", ".allowed.jsonl")),
                          "checker": experiment.checker_report(ROOT / p.replace(".jsonl", ".allowed.jsonl"))}
                      for m, p in FRESH_RUNS.items()}}
    (FRESH / "runs.json").write_text(json.dumps(facts, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return facts


def order(purpose, key):
    return (digest(f"{SEED}/{purpose}\n{key}"), key)


def allowed_tests(path):
    return {k for k, t in selection.read_run(ROOT / path).items() if t["status"] == "ALLOW"}


def select_fresh():
    """Up to CAP removed and CAP kept ALLOW tests in hash order; the packet hides the group (protocol §4)."""
    if (FRESH / "selection.json").exists():
        raise SystemExit("selection exists; it is made once")
    runs = json.loads((FRESH / "runs.json").read_text(encoding="utf8"))
    for method, path in FRESH_RUNS.items():
        if sha256_file(path) != runs["runs"][method]["sha256"]:
            raise SystemExit(f"run changed after registration: {path}")
    document, packet = fresh_selection()
    (FRESH / "packet.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in packet),
                                        encoding="utf-8")
    (FRESH / "selection.json").write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return document["sizes"]


def fresh_selection():
    """The selection document and packet computed from the registered runs (no files written)."""
    tests = selection.read_run(ROOT / FRESH_RUNS["M2"])
    before = {k for k, t in tests.items() if t["status"] == "ALLOW"}
    after = allowed_tests(FRESH_RUNS["M2+B"])
    if not after <= before:
        raise SystemExit("M2+B allows a test that M2 does not")
    pools = {"removed": before - after, "kept": after}
    chosen = {name: sorted(pool, key=lambda k: order(name, k))[:CAP] for name, pool in pools.items()}
    keys = sorted(set().union(*map(set, chosen.values())), key=lambda k: order("order", k))
    items = [{"item": f"L{n:03d}", "key": k, "group": next(g for g, ks in chosen.items() if k in ks),
              "family": tests[k]["family"], "position": tests[k]["position"],
              "context_cluster": tests[k]["context_cluster"], "source_id": tests[k]["source_id"],
              "input_index": tests[k]["input_index"]} for n, k in enumerate(keys, 1)]
    packet = [{"item": it["item"], **tests[it["key"]]["item"]} for it in items]
    document = {"seed": SEED, "cap": CAP,
                "sizes": {"allowed_M2": len(before), "allowed_M2+B": len(after),
                          **{f"pool_{g}": len(p) for g, p in pools.items()},
                          **{f"chosen_{g}": len(c) for g, c in chosen.items()}},
                "inclusion_probabilities": {g: (min(1.0, CAP / len(p)) if p else None) for g, p in pools.items()},
                "items": items}
    return document, packet


# ---- summary ------------------------------------------------------------------------------------------

def context_coverage(applied, records, excluded_clusters=frozenset()):
    """Counts and context-bootstrap differences M2+B − M2 of the context and question shares with ALLOW."""
    from scripts import main_experiment as experiment
    records = [r for r in records if digest(r["context"]) not in excluded_clusters]
    contexts = sorted({digest(r["context"]) for r in records})
    position = {c: i for i, c in enumerate(contexts)}
    n = len(contexts)
    has = {"pre": [0] * n, "post": [0] * n}
    questions = {"pre": [0] * n, "post": [0] * n}
    per_context_questions = [0] * n
    for r in records:
        per_context_questions[position[digest(r["context"])]] += 1
    allowed_questions = {"pre": set(), "post": set()}
    tests = {"pre": set(), "post": set()}
    for c in applied.values():
        cluster = digest(c["context"])
        if cluster in excluded_clusters:
            continue
        for side in ("pre", "post"):
            if c[side] == "ALLOW":
                has[side][position[cluster]] = 1
                allowed_questions[side].add(c["input_index"])
                tests[side].add(c["test"])
    question_context = {r["input_index"]: position[digest(r["context"])] for r in records}
    for side in ("pre", "post"):
        for index in allowed_questions[side]:
            questions[side][question_context[index]] += 1
    weights = experiment.resamples(contexts)
    ones = [1] * n
    share = lambda v, d: round(sum(v) / sum(d), 4)
    return {
        "contexts": n, "questions": len(records),
        "allowed_tests": {"M2": len(tests["pre"]), "M2+B": len(tests["post"]),
                          "removed": len(tests["pre"] - tests["post"])},
        "contexts_with_allow": {"M2": sum(has["pre"]), "M2+B": sum(has["post"])},
        "questions_with_allow": {"M2": len(allowed_questions["pre"]), "M2+B": len(allowed_questions["post"])},
        "context_share": {"M2": share(has["pre"], ones), "M2+B": share(has["post"], ones),
                          "difference": experiment.difference(weights, has["pre"], has["post"], ones)},
        "question_share": {"M2": share(questions["pre"], per_context_questions),
                           "M2+B": share(questions["post"], per_context_questions),
                           "difference": experiment.difference(weights, questions["pre"], questions["post"],
                                                               per_context_questions)},
    }, tests["pre"] - tests["post"]


def estimates(groups, pairs):
    from scripts import main_experiment as experiment
    result, differences, _ = experiment.cluster_estimates(groups, pairs)
    return result, differences


def reading_l1(difference):
    if difference is None:
        return "insufficient data"
    low, high = difference["ci95"]
    return "confirmed" if high < 0 else "refuted" if low > 0 else "insufficient data"


def balance(items):
    statuses = Counter(i["overall"] for i in items)
    return {"reviewed": len(items), "plausible": statuses.get("PLAUSIBLE", 0), "review": statuses.get("REVIEW", 0),
            "reject": statuses.get("REJECT", 0),
            "more_defective_than_plausible": statuses.get("REJECT", 0) > statuses.get("PLAUSIBLE", 0)}


def part_a():
    """Existing reviews of the main experiment joined with the condition applied to the M2 runs."""
    from scripts import main_experiment as experiment
    parse = parser().parse
    result = {}
    for corpus, path in MAIN_RUNS.items():
        applied, records = apply_to_run(path, parse)
        chosen = json.loads((ROOT / f"outputs/main_experiment/{corpus}/selection.json").read_text(encoding="utf8"))
        reviewed, _ = experiment.reviewed_items(corpus)
        keys = {it["item"]: it for it in chosen["items"]}
        known = {digest(r["context"]) for r in records if r["source_id"] in KNOWN_SOURCE_IDS}
        variants = {"all_contexts": frozenset(), "without_known_contexts": frozenset(known)}
        entry = {"known_contexts_excluded": len(known)}
        for variant, excluded in variants.items():
            if corpus == "xquad" and variant == "without_known_contexts":
                continue
            coverage_facts, removed = context_coverage(applied, records, excluded)
            m2 = [dict(i, key=keys[i["item"]]["key"]) for i in reviewed
                  if i["methods"]["M2"] == "ALLOW" and i["cluster"] not in excluded]
            groups = {"kept": [i for i in m2 if i["key"] not in removed],
                      "removed": [i for i in m2 if i["key"] in removed],
                      "main M2": [i for i in m2 if "main" in i["samples"]],
                      "main M2+B": [i for i in m2 if "main" in i["samples"] and i["key"] not in removed]}
            values, differences = estimates(groups, [("kept", "removed"), ("main M2", "main M2+B")])
            entry[variant] = {
                "coverage": coverage_facts, "reviewed": values, "differences": differences,
                "removed_reviewed": [{"item": i["item"], "overall": i["overall"], "errors": i["errors"],
                                      "in_main_sample": "main" in i["samples"]} for i in groups["removed"]],
                "balance": balance(groups["removed"]),
                "L1_descriptive": reading_l1(differences.get("removed - kept")),
            }
        result[corpus] = entry
    return result


def fresh_reviews():
    document = json.loads((FRESH / "reviews.json").read_text(encoding="utf8"))
    if document["packet_sha256"] != digest((FRESH / "packet.jsonl").read_bytes()):
        raise SystemExit("reviews do not belong to the packet")
    chosen = json.loads((FRESH / "selection.json").read_text(encoding="utf8"))
    items = []
    for it in chosen["items"]:
        review = document["reviews"][it["item"]]
        transformation, overall = selection.statuses(review)
        if (transformation, overall) != (review["transformation_status"], review["overall_status"]):
            raise SystemExit(f"{it['item']}: statuses are not derived from the fields")
        items.append({"item": it["item"], "key": it["key"], "group": it["group"], "family": it["family"],
                      "position": it["position"], "cluster": it["context_cluster"], "overall": overall,
                      "transformation": transformation, "errors": review["error_types"]})
    return items, chosen, document


def part_b():
    runs = json.loads((FRESH / "runs.json").read_text(encoding="utf8"))
    applied, records = apply_to_run(FRESH_RUNS["M2"], parser().parse)
    coverage_facts, removed = context_coverage(applied, records)
    items, chosen, document = fresh_reviews()
    groups = {"kept": [i for i in items if i["group"] == "kept"], "removed": [i for i in items if i["group"] == "removed"]}
    values, differences = estimates(groups, [("kept", "removed")])
    sizes = chosen["sizes"]
    k, r = sizes["pool_kept"], sizes["pool_removed"]
    p_kept, p_removed = values["kept"].get("plausible"), values["removed"].get("plausible")
    p_m2 = round((k * p_kept + r * p_removed) / (k + r), 4) if p_kept is not None and p_removed is not None else None
    loss = coverage_facts["context_share"]["difference"]["value"]
    kept_errors = Counter(e for i in groups["kept"] if i["overall"] != "PLAUSIBLE" for e in i["errors"])
    removed_balance = balance(groups["removed"])
    scale = r / max(1, removed_balance["reviewed"])
    readings = {"L1": reading_l1(differences.get("removed - kept")),
                "L2": removed_balance["more_defective_than_plausible"],
                "L3": -loss <= 0.02}
    return {"runs": runs, "coverage": coverage_facts, "selection_sizes": sizes,
            "inclusion_probabilities": chosen["inclusion_probabilities"],
            "reviewer": document["reviewer"], "independent": document["independent"],
            "reviewed": values, "differences": differences,
            "p_M2_weighted": p_m2, "p_M2+B": p_kept,
            "change_in_plausible_share": round(p_kept - p_m2, 4) if p_m2 is not None else None,
            "removed_balance": removed_balance,
            "removed_balance_scaled_to_pool": {key: round(removed_balance[key] * scale, 1)
                                               for key in ("plausible", "review", "reject")},
            "kept_error_types": dict(sorted(kept_errors.items(), key=lambda x: (-x[1], x[0]))),
            "removed_items": [{"item": i["item"], "overall": i["overall"], "errors": i["errors"],
                               "family": i["family"], "position": i["position"]} for i in groups["removed"]],
            "readings": readings}


def pooled_balance(part):
    """L2 for part (а): removed reviewed tests of both corpora together, per variant (XQuAD has no known contexts)."""
    result = {}
    for variant in ("all_contexts", "without_known_contexts"):
        rows = [row for corpus in part.values() for row in corpus.get(variant, corpus["all_contexts"])["removed_reviewed"]]
        statuses = Counter(row["overall"] for row in rows)
        result[variant] = {"reviewed": len(rows), "plausible": statuses.get("PLAUSIBLE", 0),
                           "reject": statuses.get("REJECT", 0), "review": statuses.get("REVIEW", 0),
                           "more_defective_than_plausible": statuses.get("REJECT", 0) > statuses.get("PLAUSIBLE", 0)}
    return result


def decide(balance_a, readings):
    """Protocol §6. It does not say which variant of part (а) governs L2; the stricter one (without the contexts
    looked at in З28) is used. The choice was made after the results were seen, so both readings are reported."""
    def decision(l2a):
        recommended = readings["L1"] == "confirmed" and readings["L2"] and l2a and readings["L3"]
        return "recommend together with M2" if recommended else "stays an option; trade-off table goes to the report"
    return {"L2_part_a": {v: b["more_defective_than_plausible"] for v, b in balance_a.items()},
            "L2_part_a_variant_used": "without_known_contexts", "variant_choice_made_after_results": True,
            "decision": decision(balance_a["without_known_contexts"]["more_defective_than_plausible"]),
            "decision_if_part_a_all_contexts": decision(balance_a["all_contexts"]["more_defective_than_plausible"])}


def build_summary():
    part_a_result, part_b_result = part_a(), part_b()
    balance_a = pooled_balance(part_a_result)
    part_b_result["readings"].update(decide(balance_a, part_b_result["readings"]))
    summary = {
        "task": "З29",
        "protocol": {"path": "research/locality_protocol.md", "sha256": sha256_file("research/locality_protocol.md")},
        "code_sha256": {p: sha256_file(p) for p in ["nir1/ext/locality.py", "scripts/generate_ext.py",
                                                     "scripts/locality_experiment.py"]},
        "measure": "PLAUSIBLE overall status (rubric of the main protocol §7); assistant reviews, independent: false",
        "part_a": part_a_result,
        "part_a_balance_pooled": balance_a,
        "part_b": part_b_result,
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return summary


COMMANDS = {"development": development, "data": prepare_fresh_data, "fresh": fresh_runs, "select": select_fresh,
            "summary": build_summary}


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=sorted(COMMANDS))
    args = cli.parse_args()
    result = COMMANDS[args.command]()
    if args.command == "development":
        result = {k: result[k] for k in ("cli_equals_condition_on_reference_run", "M2", "M2+B", "loss")}
    elif args.command == "fresh":
        result = {"cli_equals_condition_on_M2_run": result["cli_equals_condition_on_M2_run"],
                  **{m: r["checker"] for m, r in result["runs"].items()}}
    elif args.command == "summary":
        result = {"part_b_readings": result["part_b"]["readings"]}
    print(canonical(result))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
