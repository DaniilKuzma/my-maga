"""Frozen-rule comparison on SberQuAD contexts 51-100; no QA inference."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

try:
    from scripts import audit_sberquad as audit
except ModuleNotFoundError:
    import audit_sberquad as audit

ROOT = audit.ROOT
LOCK = ROOT / "research/admissibility_manifest.json"
FILES = ["scripts/audit_sberquad.py", "scripts/validate_admissibility.py",
         "research/admissibility_protocol.md"]
ZONE_RELS = {"nsubj", "nsubj:pass", "obj", "iobj", "ccomp", "xcomp", "advcl",
             "acl", "acl:relcl", "parataxis", "conj"}
MODES = ["W", "L0", "O", "S", "F"]


def frozen_files():
    return {name: audit.digest((ROOT / name).read_bytes()) for name in FILES}


def freeze():
    if LOCK.exists():
        raise ValueError("Comparison already fixed; do not overwrite its manifest")
    pilot = ROOT / "data/sberquad_pilot.jsonl"
    first = json.loads(pilot.read_text(encoding="utf8").splitlines()[0])
    lock = {"version": "admissibility_comparison", "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
            "files": frozen_files(), "pilot_sha256": audit.digest(pilot.read_bytes()),
            "parquet_sha256": first["provenance"]["parquet_sha256"],
            "versions": first["provenance"]["versions"], "model_sha256": first["provenance"]["model_sha256"],
            "selection": {"start_rank": 51, "end_rank": 100, "seed": audit.SEED},
            "policy": "Rules fixed before inspecting the sample; changed rules require fresh data"}
    audit.write_atomic(LOCK, json.dumps(lock, ensure_ascii=False, indent=2) + "\n")
    print("Comparison fixed; holdout texts have not been loaded by this command.")


def ordinary_reasons(parsed, candidate):
    reasons = []
    if candidate["family"] == "time_group_move" and candidate["group"]["text"].split()[0].lower() == "от":
        reasons.append("unsupported_time_from")
    subjects = [t for t in parsed["tokens"] if t["head_id"] == candidate["group"]["parent_id"]
                and t["rel"] in {"nsubj", "nsubj:pass"}]
    if len(subjects) > 1:
        reasons.append("multiple_direct_subjects")
    return reasons


def structural_changes(old_tokens, new_tokens, mapping):
    old_by_id = {t["id"]: t for t in old_tokens}
    new_by_start = {t["start"]: t for t in new_tokens}
    changes = []
    for old in old_tokens:
        if old["pos"] == "PUNCT":
            continue
        new = new_by_start.get(mapping.get(old["start"]))
        causes = []
        expected_positions = [mapping.get(i) for i in range(old["start"], old["stop"])]
        aligned = bool(new and expected_positions == list(range(new["start"], new["stop"]))
                       and old["text"].casefold() == new["text"].casefold())
        if not aligned:
            causes.append("token_alignment")
        else:
            if old["pos"] != new["pos"]:
                causes.append("pos")
            if old["rel"] != new["rel"]:
                causes.append("relation")
            old_parent = old_by_id.get(old["head_id"])
            if old_parent:
                new_parent = new_by_start.get(mapping.get(old_parent["start"]))
                if not new_parent or new["head_id"] != new_parent["id"]:
                    causes.append("head")
            elif old["rel"] == "root":
                if new["rel"] != "root":
                    causes.append("head")
            else:
                causes.append("unresolved_source_head")
        if causes:
            changes.append({"token_id": old["id"], "text": old["text"], "causes": causes,
                            "before": old, "after": new})
    return changes


def extend_decision(base, reasons, changed=False):
    result = {"status": base["status"], "reasons": list(base["reasons"])}
    if reasons:
        result["status"] = "REJECT"
        result["reasons"] += reasons
    if changed:
        if result["status"] == "ELIGIBLE":
            result["status"] = "REVIEW"
        result["reasons"].append("structural_change")
    return result


def compare(record, candidate, parser):
    sent = record["parse"]["sentences"][record["input_check"]["sentence_index"]]
    tokens = [t for t in record["parse"]["tokens"] if t["id"] in sent["token_ids"]]
    g = candidate["group"]
    moved = audit.move_with_map(record["source"]["context"], g["start"], g["end"],
                                candidate["destination_original_offset"], sent["start"], tokens)
    assert moved and moved[0] == candidate["context"]
    reparsed = parser.parse(candidate["context"])
    changes = structural_changes(tokens, reparsed["tokens"], moved[1])
    zone = set(g["token_ids"]) | {g["parent_id"]} | {
        t["id"] for t in tokens if t["head_id"] == g["parent_id"] and t["rel"] in ZONE_RELS}
    local_changes = [x for x in changes if x["token_id"] in zone]
    ordinary = extend_decision(candidate["decisions"]["local"], ordinary_reasons(record["parse"], candidate))
    candidate["comparison"] = {"W": extend_decision(candidate["decisions"]["conservative"], []),
                               "L0": extend_decision(candidate["decisions"]["local"], []),
                               "O": ordinary, "S": extend_decision(ordinary, [], bool(local_changes)),
                               "F": extend_decision(ordinary, [], bool(changes))}
    candidate["structural_check"] = {"zone_token_ids": sorted(zone), "zone_changes": local_changes,
                                     "whole_sentence_changes": changes,
                                     "reparse_shared_by_S_and_F": True}


def metrics(records):
    result = {}
    for mode in MODES:
        accepted = [(r, c) for r in records for c in r["candidates"] if c["comparison"][mode]["status"] == "ELIGIBLE"]
        statuses = Counter(c["analytical_review"]["status"] for r, c in accepted
                           if r["analytical_review"].get("source_status") == "PLAUSIBLE")
        plausible = [(r, c) for r, c in accepted if r["analytical_review"].get("source_status") == "PLAUSIBLE"
                     and c["analytical_review"]["status"] == "PLAUSIBLE"]
        result[mode] = {"accepted": len(accepted), "plausible": statuses["PLAUSIBLE"],
                        "rejected_by_review": statuses["REJECT"], "uncertain": statuses["REVIEW"],
                        "unconfirmed_source": sum(r["analytical_review"].get("source_status") != "PLAUSIBLE" for r, c in accepted),
                        "plausible_contexts": len({r["context_sha256"] for r, c in plausible})}
    return result


def report(records, summary):
    cases = [(r, c) for r in records for c in r["candidates"]]
    lines = ["# Проверка допустимости на новой выборке", "",
             f"Всего {len(records)} новых контекстов (ранги 51–100); точных пересечений с первым пилотом нет. Кандидатов: {len(cases)}. Вход: `{dict(Counter(r['source_disposition'] for r in records))}`.", "",
             "Правила и выборка зафиксированы до просмотра текстов в `admissibility_protocol.md` и `admissibility_manifest.json`. Первые 50 исходников и старый аудит не изменялись. Все смысловые оценки — предварительные оценки ассистента, не независимая экспертиза. Фильтры не являются доказательством сохранения смысла.", "",
             "| Режим | Принято автоматически | PLAUSIBLE | REJECT | REVIEW | Источник не подтверждён | Контекстов с PLAUSIBLE / 50 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for mode, m in summary.items():
        lines.append(f"| {mode} | {m['accepted']} | {m['plausible']} | {m['rejected_by_review']} | {m['uncertain']} | {m['unconfirmed_source']} | {m['plausible_contexts']} / 50 |")
    lines += ["", "W — старый широкий фильтр; L0 — старый локальный; O — обычные условия, включая отказ для «от» и нескольких прямых подлежащих; S — O + связи в зоне изменения; F — O + связи всего предложения. REJECT/REVIEW в таблице — оценки кандидатов с предварительно подходящим источником. Кандидаты с неподтверждённым источником вынесены отдельно. Общий знаменатель — 50, а не число удобных примеров.", "", "## Расхождения проверок", ""]
    for r, c in cases:
        modes = c["comparison"]
        if len({m["status"] for m in modes.values()}) > 1:
            lines += [f"- QA {r['source']['id']}, {c['family']}: " + ", ".join(k + "=" + v["status"] for k, v in modes.items()) + "; предварительная оценка=" + c["analytical_review"]["status"]]
    lines += ["", "## Все примеры и решения", ""]
    for r in records:
        s = r["source"]
        lines += [f"### Ранг {r['rank']}, QA {s['id']}", "", f"Вопрос: {s['question']}", "",
                  f"Ответ: `{s['answers']['text'][0]}`, начало {s['answers']['answer_start'][0]}. Вход: {r['input_check']['status']}; причины: `{r['input_check']['reasons']}`.", "",
                  "Источник: " + r["analytical_review"].get("note", "PENDING") + "", ""]
        if not r["candidates"]:
            lines += ["Кандидатов нет; причины и разбор сохранены в JSONL.", ""]
        for c in r["candidates"]:
            sent = r["parse"]["sentences"][r["input_check"]["sentence_index"]]
            tail = len(s["context"]) - sent["stop"]
            new_sentence = c["context"][sent["start"]:len(c["context"])-tail if tail else None]
            lines += [f"**{c['family']}**, группа «{c['group']['text']}».", "", "> " + sent["text"], "", "> " + new_sentence, "",
                      "Ответ после переноса: `" + audit.canonical(c["answer"]) + "`.", ""]
            for mode, d in c["comparison"].items():
                lines.append(f"- {mode}: {d['status']}, причины `{d['reasons']}`")
            change = c["structural_check"]
            lines += ["", f"Различия связей/POS: {len(change['zone_changes'])} в зоне, {len(change['whole_sentence_changes'])} во всём предложении; детали токенов в JSONL.", "",
                      c["analytical_review"]["status"] + ": " + c["analytical_review"].get("note", "Не оценено."), ""]
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--freeze", action="store_true")
    cli.add_argument("--output", type=Path, default=ROOT / "data/sberquad_validation.jsonl")
    cli.add_argument("--report", type=Path, default=ROOT / "research/admissibility_validation.md")
    cli.add_argument("--reviews", type=Path, default=ROOT / "research/admissibility_reviews.json")
    args = cli.parse_args()
    if args.freeze:
        freeze()
        return
    lock = json.loads(LOCK.read_text(encoding="utf8"))
    if lock["files"] != frozen_files():
        raise ValueError("Comparison code/protocol changed; do not mix results from different rules")
    pilot_path = ROOT / "data/sberquad_pilot.jsonl"
    if audit.digest(pilot_path.read_bytes()) != lock["pilot_sha256"]:
        raise ValueError("Pilot has changed")
    pilot = [json.loads(x) for x in pilot_path.read_text(encoding="utf8").splitlines()]
    cache = ROOT / f".cache/sberquad-audit/train-{audit.REVISION}.parquet"
    if audit.digest(cache.read_bytes()) != lock["parquet_sha256"]:
        raise ValueError("Pinned source checksum mismatch")
    from importlib.metadata import version
    from natasha.data import NEWS_EMBEDDING, NEWS_MORPH, NEWS_SYNTAX
    if {p: version(p) for p in lock["versions"]} != lock["versions"]:
        raise ValueError("Dependency versions changed")
    if {Path(p).name: audit.digest(Path(p).read_bytes()) for p in [NEWS_EMBEDDING, NEWS_MORPH, NEWS_SYNTAX]} != lock["model_sha256"]:
        raise ValueError("Parser weights changed")
    import pyarrow.parquet as pq
    selected, _ = audit.select_rows(pq.read_table(cache).to_pylist(), 100)
    selected = selected[50:100]
    assert len(selected) == 50
    assert not {s["context"] for s in selected} & {r["source"]["context"] for r in pilot}
    reviews = json.loads(args.reviews.read_text(encoding="utf8")).get("reviews", {}) if args.reviews.exists() else {}
    parser = audit.Parser()
    records = []
    for rank, source in enumerate(selected, 51):
        parsed = parser.parse(source["context"])
        check = audit.validate_answer(source["context"], source["answers"]["text"][0], source["answers"]["answer_start"][0], parsed["tokens"], parsed["sentences"])
        cs, opportunities = audit.propose(source, parsed, check, parser) if check["status"] == "ELIGIBLE" else ([], {"skipped": "source_annotation_deferred"})
        record = {"schema_version": "admissibility_comparison", "rank": rank, "source": source,
                  "source_sha256": audit.digest(audit.canonical(source)), "context_sha256": audit.digest(source["context"]),
                  "provenance": {k: v for k, v in pilot[0]["provenance"].items() if k != "reviews_sha256"}, "experiment": {"lock_sha256": audit.digest(LOCK.read_bytes()),
                  "reviews_sha256": audit.digest(args.reviews.read_bytes()) if args.reviews.exists() else None},
                  "parse": parsed, "input_check": check, "candidates": cs, "opportunities": opportunities}
        for candidate in cs:
            compare(record, candidate, parser)
        audit.attach_review(record, reviews)
        record["source_disposition"] = audit.source_disposition(record)
        records.append(record)
    summary = metrics(records)
    audit.write_atomic(args.output, "".join(audit.canonical(r) + "\n" for r in records))
    audit.write_atomic(args.report, report(records, summary))
    print(audit.canonical({"sources": len(records), "candidates": sum(len(r['candidates']) for r in records), "metrics": summary}))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
