"""Test suites of NIR-2 from generator runs (PLAN_NIR2.md, Задача 5; research/NIR2.md §5, §6.1).

Input: a generator run — run.jsonl (all candidates with decisions), run.allowed.jsonl (qa_handoff export of ALLOW)
and run.manifest.json. Output: suite.jsonl (one `nir2_test` record per test, canonical lines) and suite.json.

Rules (user decisions of 27.09.2026, written verbatim in research/NIR2.md §5 and §6.1):
- export and log are joined strictly 1:1 by the export id (= candidate id); a missing partner or a duplicate
  stops the build. Family, position, reason codes, pre_* decisions come from the log, the certificate and the mapped
  answers from the export; context, answers, mapped answers and the certificate must be byte-identical in both.
- the whole export must pass scripts/check_qa_export.py; every derivation (ALLOW, DEFER, REJECT with mapped answers)
  is checked separately with the same validate(); a test with a failing derivation is dropped and the event is a
  build error (an ALLOW failure stops the build).
- test key = (corpus, source_sha256, new context, mapped answer starts); derivations with one key are one test;
  status = best status (ALLOW > DEFER > REJECT); primary = best status, then family order, position order,
  certificate hash; reason codes = union in derivation order; certificate = the primary's.
- layers: ALLOW (status ALLOW), DEFER (status DEFER), B (every test, whatever its status).
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from scripts import check_qa_export
from scripts.audit_sberquad import canonical, digest, write_atomic

ROOT = Path(__file__).resolve().parents[1]
STATUS_ORDER = ("ALLOW", "DEFER", "REJECT")
FAMILY_ORDER = ("time_group_move", "argument_group_move", "place_group_move", "source_group_move",
                "adverbial_clause_swap")
POSITION_ORDER = ("sentence_start", "before_head", "clause_start", "before_predicate_block", "after_predicate_block",
                  "clause_swap")
LAYERS = ("ALLOW", "DEFER", "B")
# The generator configuration of NIR-2 (research/NIR2.md §12; changed only through the protocol of Задача 10).
# S2 = this configuration; S3 = the same with --attachment-guards (Задача 8), recorded by scripts/generate_ext.py.
CONFIG = {"candidates": "all", "positions": "clause", "families": sorted(FAMILY_ORDER), "parser_check": "none",
          "casing": "strict", "locality": "none"}
MAPPED_FIELDS = ("source_answer_index", "source_text", "source_start", "text", "start", "end")
CERTIFICATE_FIELDS = ("character_map", "capitalization_changes", "punctuation_changes")


class SuiteError(Exception):
    pass


def export_id(record, candidate):
    """The generator's export id (scripts/generate_qa.py::export_id, frozen; equality is tested)."""
    return f"{record['input_index']}:{candidate['family']}:{candidate['context_sha256']}"


def configuration(manifest):
    """The generator options of a run in the terms of CONFIG (absent casing/locality keys mean the defaults)."""
    return {"candidates": manifest.get("candidates"), "positions": manifest.get("positions"),
            "families": sorted(manifest.get("families") or []), "parser_check": manifest.get("parser_check"),
            "casing": manifest.get("casing", "strict"), "locality": manifest.get("locality", "none"),
            **({"attachment_guards": manifest["attachment_guards"]} if "attachment_guards" in manifest else {})}


def suite_name(manifest):
    """'S2' or 'S3' when the run has the NIR-2 configuration; None otherwise."""
    config = configuration(manifest)
    guards = config.pop("attachment_guards", None)
    if config != CONFIG:
        return None
    return "S2" if guards in (None, "none") else "S3"


def mapped(candidate):
    answers = candidate.get("mapped_answers") or []
    return bool(answers) and candidate.get("answers") is not None and all(a.get("status") == "MAPPED" for a in answers)


def handoff(record, candidate):
    """The qa_handoff form of any candidate, for the checker (validate() requires the export status field)."""
    export = {"schema": "qa_handoff", "id": export_id(record, candidate), "input_index": record["input_index"],
              "source": record["source"], "source_sha256": record["source_sha256"], "context": candidate["context"],
              "question": record["source"]["question"], "answers": candidate["answers"],
              "mapped_answers": candidate["mapped_answers"], "character_map": candidate["character_map"],
              "capitalization_changes": candidate["capitalization_changes"], "family": candidate["family"],
              "parser_check": candidate.get("parser_check", {}).get("mode", "none"),
              "status": "AUTOMATIC_ALLOW_NOT_SEMANTICALLY_VERIFIED"}
    if "punctuation_changes" in candidate:
        export["punctuation_changes"] = candidate["punctuation_changes"]
    return export


def certificate_of(item):
    return {k: item[k] for k in CERTIFICATE_FIELDS if k in item}


def certificate_sha256(source_sha256, question, certificate, mapped_answers):
    return digest(canonical({"source_sha256": source_sha256, "question": question, "certificate": certificate,
                             "mapped_answers": mapped_answers}))


def order_key(derivation):
    for field, order in (("family", FAMILY_ORDER), ("position", POSITION_ORDER), ("status", STATUS_ORDER)):
        if derivation[field] not in order:
            raise SuiteError(f"unknown {field} {derivation[field]!r}: the primary order is undefined")
    return (STATUS_ORDER.index(derivation["status"]), FAMILY_ORDER.index(derivation["family"]),
            POSITION_ORDER.index(derivation["position"]), derivation["certificate_sha256"])


def read_export(path):
    """{id: export record}; the whole file must pass the standalone checker first."""
    try:
        checked = check_qa_export.consume(Path(path))
    except ValueError as error:
        raise SuiteError(f"{path}: the export fails check_qa_export.py: {error}") from error
    exports = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                record = json.loads(line)
                if record["id"] in exports:
                    raise SuiteError(f"duplicate export id {record['id']}")
                exports[record["id"]] = record
    return exports, checked


def join(record, candidate, export):
    """Byte-level agreement of an ALLOW candidate of the log with its export line."""
    pairs = {"context": (candidate["context"], export["context"]), "answers": (candidate["answers"], export["answers"]),
             "mapped_answers": (candidate["mapped_answers"], export["mapped_answers"]),
             "certificate": (certificate_of(candidate), certificate_of(export)),
             "source": (record["source"], export["source"]), "source_sha256": (record["source_sha256"],
                                                                                export["source_sha256"]),
             "family": (candidate["family"], export["family"]), "input_index": (record["input_index"],
                                                                                 export["input_index"])}
    for name, (a, b) in pairs.items():
        if canonical(a) != canonical(b):
            raise SuiteError(f"{export['id']}: {name} differs between run.jsonl and run.allowed.jsonl")


def derivation_of(record, candidate, check):
    view = [{k: a[k] for k in MAPPED_FIELDS} for a in candidate["mapped_answers"]]
    certificate = certificate_of(candidate)
    group = {k: candidate["group"][k] for k in ("text", "start", "end", "relation", "token_ids")
             if k in (candidate.get("group") or {})}
    return {"candidate_id": export_id(record, candidate), "family": candidate["family"],
            "family_rank": candidate.get("family_rank"), "position": candidate["position"], "group": group,
            "status": candidate["decision"]["status"], "reason_codes": list(candidate["decision"]["reason_codes"]),
            **{k: candidate[k] for k in sorted(candidate) if k.startswith("pre_")},
            "certificate_sha256": certificate_sha256(record["source_sha256"], record["source"]["question"],
                                                     certificate, view),
            "certificate_check": check, "_certificate": certificate, "_mapped": view}


def build(run_path, corpus, require_config=True):
    """(tests, summary) of one generator run; see the module docstring for the rules."""
    run_path = Path(run_path)
    allowed_path = run_path.with_suffix(".allowed.jsonl")
    manifest_path = run_path.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    name = suite_name(manifest)
    if require_config and name is None:
        raise SuiteError(f"the run does not have the NIR-2 generator configuration: {configuration(manifest)}")
    exports, checked = read_export(allowed_path)
    groups, sources, errors, counts = {}, {}, [], Counter()
    joined, run_hashes = set(), set()
    with run_path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            counts["records"] += 1
            run_hashes.add(record.get("run_sha256"))
            for candidate in record.get("candidates") or []:
                counts["candidates"] += 1
                status = candidate["decision"]["status"]
                cid = export_id(record, candidate)
                if status == "ALLOW":
                    if cid in joined:
                        raise SuiteError(f"two ALLOW candidates of the log have the export id {cid}")
                    if cid not in exports:
                        raise SuiteError(f"ALLOW candidate {cid} of the log has no export line")
                    join(record, candidate, exports[cid])
                    joined.add(cid)
                if not mapped(candidate):
                    counts["candidates_without_mapped_answers"] += 1
                    if status == "ALLOW":
                        raise SuiteError(f"ALLOW candidate {cid} without mapped answers")
                    continue
                try:
                    check_qa_export.validate(exports[cid] if status == "ALLOW" else handoff(record, candidate))
                    check = "passed"
                except (ValueError, KeyError, TypeError, IndexError) as error:
                    if status == "ALLOW":
                        raise SuiteError(f"{cid}: ALLOW candidate fails the checker: {error}") from error
                    check = f"failed: {error}"
                derivation = derivation_of(record, candidate, check)
                starts = [a["start"] for a in derivation["_mapped"]]
                key = (corpus, record["source_sha256"], candidate["context"], tuple(starts))
                groups.setdefault(key, []).append(derivation)
                sources[key] = (record, candidate["context"], candidate["context_sha256"], starts)
    missing = set(exports) - joined
    if missing:
        raise SuiteError(f"{len(missing)} export lines have no ALLOW candidate in the log, e.g. {sorted(missing)[0]}")
    tests = []
    for key, derivations in groups.items():
        record, context, context_sha256, starts = sources[key]
        failed = [d for d in derivations if d["certificate_check"] != "passed"]
        if failed:
            errors.append({"test_key": f"{record['source_sha256']}:{context_sha256}:{','.join(map(str, starts))}",
                           "candidate_ids": [d["candidate_id"] for d in failed],
                           "errors": [d["certificate_check"] for d in failed]})
            continue
        derivations = sorted(derivations, key=order_key)
        primary = derivations[0]
        status = primary["status"]
        codes = list(dict.fromkeys(c for d in derivations for c in d["reason_codes"]))
        layers = [layer for layer, member in (("ALLOW", status == "ALLOW"), ("DEFER", status == "DEFER"),
                                              ("B", True)) if member]
        test_key = f"{record['source_sha256']}:{context_sha256}:{','.join(map(str, starts))}"
        tests.append({
            "schema": "nir2_test", "test_id": digest(canonical([corpus, record["source_sha256"], context, starts])),
            "test_key": test_key, "corpus": corpus, "source": record["source"],
            "source_sha256": record["source_sha256"], "context_cluster": digest(record["source"]["context"]),
            "question": record["source"]["question"], "new_context": context, "new_context_sha256": context_sha256,
            "mapped_answers": primary["_mapped"], "status": status, "reason_codes": codes, "layers": layers,
            "primary": {k: v for k, v in primary.items() if not k.startswith("_") and k != "certificate_check"},
            "certificate": primary["_certificate"],
            "derivations": [{k: d[k] for k in ("candidate_id", "family", "position", "status", "reason_codes",
                                                "certificate_sha256", "certificate_check")} for d in derivations],
            "input_index": record["input_index"],
            "generator": {"run_sha256": record.get("run_sha256"),
                          "manifest_sha256": digest(canonical(manifest)), "log": run_path.as_posix(),
                          "export": allowed_path.as_posix()}})
    tests.sort(key=lambda t: (t["input_index"], order_key(t["primary"]), t["test_id"]))
    summary = summarize(tests, errors, counts, joined, checked, manifest, name, run_path, allowed_path, corpus,
                        run_hashes)
    return tests, summary


def summarize(tests, errors, counts, joined, checked, manifest, name, run_path, allowed_path, corpus, run_hashes):
    by_layer = {}
    for layer in LAYERS:
        members = [t for t in tests if layer in t["layers"]]
        by_layer[layer] = {
            "tests": len(members), "contexts": len({t["context_cluster"] for t in members}),
            "source_questions": len({t["source_sha256"] for t in members}),
            "by_status": dict(Counter(t["status"] for t in members)),
            "by_family": dict(sorted(Counter(t["primary"]["family"] for t in members).items())),
            "by_position": dict(sorted(Counter(t["primary"]["position"] for t in members).items())),
            "by_reason_code": dict(sorted(Counter(c for t in members for c in t["reason_codes"]).items())),
            # "overlapping": a test counts in every family it is derivable from; not summed into totals (§6.1)
            "by_family_any_derivation_overlapping": dict(sorted(Counter(
                f for t in members for f in {d["family"] for d in t["derivations"]}).items()))}
    return {"schema": "nir2_suite", "suite": name, "corpus": corpus, "configuration": configuration(manifest),
            "generator_manifest_sha256": digest(canonical(manifest)), "generator_run_sha256": sorted(filter(None, run_hashes)),
            "input_sha256": manifest.get("input_sha256"),
            "log": {"path": run_path.as_posix(), "sha256": digest(run_path.read_bytes())},
            "export": {"path": allowed_path.as_posix(), "sha256": digest(allowed_path.read_bytes()),
                       "checker": checked},
            "code_sha256": {p: digest((ROOT / p).read_bytes()) for p in ("nir2/suite.py", "scripts/check_qa_export.py")},
            "records": counts["records"], "candidates": counts["candidates"],
            "candidates_without_mapped_answers": counts["candidates_without_mapped_answers"],
            "joined_export_log": len(joined), "tests": len(tests),
            "derivations": sum(len(t["derivations"]) for t in tests),
            "tests_with_merged_derivations": sum(len(t["derivations"]) > 1 for t in tests),
            "build_errors": errors, "layers": by_layer}


def write(tests, summary, directory):
    directory = Path(directory)
    suite_path = directory / "suite.jsonl"
    write_atomic(suite_path, "".join(canonical(t) + "\n" for t in tests))
    summary = {**summary, "suite_sha256": digest(suite_path.read_bytes())}
    write_atomic(directory / "suite.json", json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    return summary
