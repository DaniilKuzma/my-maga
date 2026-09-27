"""Prepare untouched corpus ranks 101–150 and report a fixed-rule evaluation."""
from collections import Counter
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_sberquad as audit
from scripts.generate_qa import fingerprint, read_sources

INPUT = ROOT / "data/sberquad_holdout.jsonl"
OUTPUT = ROOT / "outputs/generator/holdout.jsonl"
MANIFEST = ROOT / "research/generator_evaluation_manifest.json"
REVIEWS = ROOT / "research/generator_holdout_reviews.json"


def prepare():
    if INPUT.exists() or MANIFEST.exists():
        raise ValueError("Evaluation already prepared; preserve this sample and its rules")
    protocol = ROOT / "research/generator_evaluation_protocol.md"
    before = datetime.now(timezone.utc).isoformat()
    cache = ROOT / f".cache/sberquad-audit/train-{audit.REVISION}.parquet"
    pilot = [json.loads(s) for s in (ROOT / "data/sberquad_pilot.jsonl").read_text(encoding="utf8").splitlines()]
    if audit.digest(cache.read_bytes()) != pilot[0]["provenance"]["parquet_sha256"]:
        raise ValueError("Dataset checksum mismatch")
    import pyarrow.parquet as pq
    selected, _ = audit.select_rows(pq.read_table(cache).to_pylist(), 150)
    validation = read_sources(ROOT / "data/sberquad_validation.jsonl")
    if selected[:100] != [p["source"] for p in pilot] + validation:
        raise ValueError("Development partition changed")
    sources = selected[100:150]
    assert len(sources) == 50
    assert not {s["context"] for s in sources} & {s["context"] for s in selected[:100]}
    audit.write_atomic(INPUT, "".join(audit.canonical(s) + "\n" for s in sources))
    identity = {"prepared_at_utc": before, "selection": {"seed": audit.SEED, "start_rank": 101, "end_rank": 150},
                "dataset_revision": audit.REVISION, "parquet_sha256": audit.digest(cache.read_bytes()),
                "protocol_sha256": audit.digest(protocol.read_bytes()), "generator": fingerprint(INPUT, []),
                "review_policy": "Assistant reviews are preliminary, not independent; no rule changes on this sample"}
    audit.write_atomic(MANIFEST, json.dumps(identity, ensure_ascii=False, indent=2) + "\n")
    print("Prepared 50 new contexts. Generator rules recorded before inspecting their texts.")


def report(report_path=None):
    manifest = json.loads(MANIFEST.read_text(encoding="utf8"))
    # Saved results belong to their recorded implementation. Current code can
    # evolve; never rewrite the old run identity to make it look current.
    if manifest["generator"]["input_sha256"] != audit.digest(INPUT.read_bytes()):
        raise ValueError("Evaluation input changed after preparation")
    if manifest["protocol_sha256"] != audit.digest((ROOT / "research/generator_evaluation_protocol.md").read_bytes()):
        raise ValueError("Evaluation protocol changed")
    records = [json.loads(x) for x in OUTPUT.read_text(encoding="utf8").splitlines()]
    if [r["source"] for r in records] != read_sources(INPUT):
        raise ValueError("Evaluation incomplete or sources changed")
    run_hash = audit.digest(audit.canonical(manifest["generator"]))
    for r in records:
        if r["run_sha256"] != run_hash or r["record_sha256"] != audit.digest(audit.canonical({k: v for k, v in r.items() if k != "record_sha256"})):
            raise ValueError("Evaluation record checksum mismatch")
    reviews = json.loads(REVIEWS.read_text(encoding="utf8"))["reviews"] if REVIEWS.exists() else {}
    for r in records:
        review = reviews.get(str(r["source"]["id"]))
        if review:
            if review["source_sha256"] != r["source_sha256"] or review["independent"] is not False:
                raise ValueError("Review source/provenance mismatch")
            if set(review["candidates"]) != {c["context_sha256"] for c in r["candidates"]}:
                raise ValueError("Review candidate set mismatch")
    candidates = [(r, c) for r in records for c in r["candidates"]]
    summary = {"sources": len(records), "structurally_eligible": sum(r.get("input_check", {}).get("status") == "ELIGIBLE" for r in records),
               "source_states": dict(Counter(r["decision"]["status"] for r in records)),
               "candidate_states": dict(Counter(c["decision"]["status"] for r, c in candidates)),
               "candidate_reasons": dict(Counter(x for r, c in candidates for x in c["decision"]["reason_codes"])),
               "reviewed_sources": len(reviews), "independent_semantic_evaluation": False, "modes": {}}
    for mode in ["blanket", "local", "generator"]:
        accepted = [(r, c) for r, c in candidates if (c["decision"]["status"] == "ALLOW" if mode == "generator"
                    else c["decisions"]["conservative" if mode == "blanket" else "local"]["status"] == "ELIGIBLE")]
        judged = Counter()
        plausible_contexts = set()
        for r, c in accepted:
            rev = reviews.get(str(r["source"]["id"]))
            status = "UNREVIEWED" if not rev else "SOURCE_UNCERTAIN" if rev["source_status"] != "PLAUSIBLE" else rev["candidates"][c["context_sha256"]]["status"]
            judged[status] += 1
            if status == "PLAUSIBLE":
                plausible_contexts.add(r["source_sha256"])
        summary["modes"][mode] = {"accepted": len(accepted), "assistant_judgments": dict(judged), "plausible_contexts": len(plausible_contexts)}
    summary["plausible_candidates_not_allowed"] = [
        {"qa_id": r["source"]["id"], "family": c["family"], "automatic_status": c["decision"]["status"],
         "reason_codes": c["decision"]["reason_codes"]}
        for r, c in candidates if c["decision"]["status"] != "ALLOW"
        and reviews.get(str(r["source"]["id"]), {}).get("source_status") == "PLAUSIBLE"
        and reviews[str(r["source"]["id"])]["candidates"][c["context_sha256"]]["status"] == "PLAUSIBLE"]
    lines = ["# Проверка генератора на новых контекстах", "", "Ранги 101–150; 50 исходников без замены. Правила зафиксированы до просмотра этой выборки. Все смысловые оценки ассистента предварительные; независимая оценка качества отсутствует.", "", "```json", json.dumps(summary, ensure_ascii=False, indent=2), "```", "", "## Разбор всех исходников", ""]
    for rank, r in enumerate(records, 101):
        s = r["source"]; rev = reviews.get(str(s["id"]), {})
        lines += [f"### {rank}. QA {s['id']}", "", f"Вопрос: {s['question']}", f"Ответ: {audit.canonical(s['answers'])}", "", s["context"], "",
                  f"Автоматически: {audit.canonical(r['decision'])}", f"Источник, предварительно: {rev.get('source_status', 'UNREVIEWED')} — {rev.get('note', '')}", ""]
        for c in r["candidates"]:
            a = rev.get("candidates", {}).get(c["context_sha256"], {})
            lines += [f"**{c['family']}**, «{c['group']['text']}»", "", c["context"], "",
                      f"Ответ после: {audit.canonical(c['answer'])}", f"Решение: {audit.canonical(c['decision'])}",
                      f"Предварительная оценка: {a.get('status', 'UNREVIEWED')} — {a.get('note', '')}", ""]
    if report_path is not None:
        audit.write_atomic(report_path, "\n".join(lines))
    audit.write_atomic(OUTPUT.with_suffix(".evaluation.json"), json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(audit.canonical(summary))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepare", action="store_true")
    cli.add_argument("--report", type=Path, help="Optional detailed Markdown; omitted by default")
    args = cli.parse_args()
    prepare() if args.prepare else report(args.report)
