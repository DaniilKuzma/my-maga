"""Main experiment of НИР-1 (PLAN.md, block 6; research/main_experiment_protocol.md).

freeze  — write research/main_experiment_manifest.json before any main data exist (З16);
verify  — check that code, environment, models and protocol still match the frozen manifest;
data    — prepare both main inputs once and register their hashes in the addenda (З17);
run     — run the five methods on one corpus, check every ALLOW, register the runs (З18, З19);
summary — automatic metrics with context bootstrap intervals -> outputs/main_experiment/summary.json (З20);
reviewed — join the reviews with the methods, estimates and criteria К1-К6 -> review_summary.json (З23).
This file itself is not frozen: the metrics are defined by the protocol text.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import sys
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import audit_sberquad as audit
from scripts import review_selection as selection
from scripts.audit_sberquad import canonical, digest

PROTOCOL = ROOT / "research/main_experiment_protocol.md"
MANIFEST = ROOT / "research/main_experiment_manifest.json"
FIVE = "time_group_move,argument_group_move,source_group_move,place_group_move,adverbial_clause_swap"
METHODS = {
    "M0": [],
    "M1": ["--candidates", "all", "--positions", "clause"],
    "M2": ["--candidates", "all", "--positions", "clause", "--families", FIVE],
    "M2+S": ["--candidates", "all", "--positions", "clause", "--families", FIVE, "--parser-check", "subtree"],
    "M2+L": ["--candidates", "all", "--positions", "clause", "--families", FIVE, "--casing", "lexicon"],
}
# Result-neutral options used in every main run (not part of the run fingerprint).
COMMON = ["--parse-cache", ".cache/parses"]
FROZEN_CODE = sorted([*(p.relative_to(ROOT).as_posix() for p in (ROOT / "nir1").glob("*.py")),
                      "scripts/generate_qa.py", "scripts/check_qa_export.py", "scripts/audit_sberquad.py",
                      "scripts/review_selection.py"])
PACKAGES = ["natasha", "numpy", "razdel", "navec", "slovnet", "pymorphy3", "pymorphy3-dicts-ru", "ufal.udpipe", "pyarrow"]
DATA = {
    "sberquad": {"dataset": audit.DATASET, "revision": audit.REVISION, "split": "train",
                 "file": "sberquad/train-00000-of-00001.parquet",
                 "sha256": "9c0ec202bab5e3a0ebfeb9d09943b88777fa2ddce4feb8f43b4c2e766f3dd095",
                 "order": "unique contexts sorted by SHA-256(seed + '\\n' + context), then context",
                 "order_seed": audit.SEED, "ranks": [501, 1500], "questions": "all questions of each context, by int(id)",
                 "output": "data/sberquad_main.jsonl"},
    "sberquad_other_splits": {"purpose": "exact-context overlap check with XQuAD only",
                              "validation_sha256": "6a2617d1212cb32e26e5a19f95a3e36a9c89fca8e60f6bcc9fe363ea78610d6f",
                              "test_sha256": "6e92c4d24f2fb2d70d4046237ed8f277b4889b9a424e41eebddf97e3d62f9ac9"},
    "xquad": {"dataset": "google/xquad", "revision": "51adfef1c1287aab1d2d91b5bead9bcfb9c68583",
              "file": "xquad.ru/validation-00000-of-00001.parquet",
              "sha256": "90034e23fcdf29dbfc589951a160240cbf8e82afcb10995cfaf7e4ea98d10232",
              "expected": {"questions": 1190, "paragraphs": 240}, "output": "data/xquad_ru.jsonl"},
}
STATISTICS = {"unit": "context", "bootstrap_resamples": 10000, "bootstrap_seed": 20260924, "confidence": 0.95,
              "interval": "percentile", "noninferiority_margin": 0.10}
CANARY_INPUT = "data/extended_demo.jsonl"


def environment():
    from natasha.data import NEWS_EMBEDDING, NEWS_MORPH, NEWS_SYNTAX
    from nir1.second_parser import DEFAULT_MODEL
    return {"python": sys.version.split()[0],
            "packages": {p: version(p) for p in PACKAGES},
            "models": {Path(p).name: digest(Path(p).read_bytes()) for p in [NEWS_EMBEDDING, NEWS_MORPH, NEWS_SYNTAX, DEFAULT_MODEL]},
            "requirements_lock_sha256": digest((ROOT / "requirements-lock.txt").read_bytes())}


def code_hashes():
    return {p: digest((ROOT / p).read_bytes()) for p in FROZEN_CODE}


def expected_identity(args):
    """The run fingerprint generate_qa.py will write for this method, without the input hash."""
    from scripts.generate_qa import fingerprint
    options = dict(zip(args[::2], args[1::2]))
    with tempfile.TemporaryDirectory() as name:
        dummy = Path(name) / "input.jsonl"
        dummy.write_text("", encoding="utf8")
        identity = fingerprint(dummy, [], options.get("--parser-check", "none"), "auto",
                               options.get("--candidates", "first"), options.get("--positions", "start"),
                               tuple(options.get("--families", "time_group_move,argument_group_move").split(",")),
                               options.get("--casing", "strict"))
    identity.pop("input_sha256")
    return identity


def decision_digest(path):
    """Paths- and hash-independent digest of all decisions of one run."""
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            rows.append([record["input_index"], record["source_sha256"], record["decision"]["status"],
                         sorted([c["context_sha256"], c.get("family"), c.get("position"), c["decision"]["status"],
                                 sorted(c["decision"]["reason_codes"])] for c in record.get("candidates") or [])])
    return digest(canonical(rows))


def run_method(input_path, output, method):
    import subprocess
    command = [sys.executable, str(ROOT / "scripts/generate_qa.py"), str(input_path), "--output", str(output),
               *METHODS[method], *COMMON]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf8")
    if result.returncode != 0:
        raise RuntimeError(f"{method} failed: {result.stderr}")


def canary():
    digests = {}
    with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as name:
        for method in METHODS:
            output = Path(name) / method.replace("+", "_") / "run.jsonl"
            run_method(ROOT / CANARY_INPUT, output, method)
            digests[method] = decision_digest(output)
    return {"input": CANARY_INPUT, "input_sha256": digest((ROOT / CANARY_INPUT).read_bytes()), "decision_digest": digests}


def run_statistics(path):
    """Automatic counts of one run (the З20 metrics are defined in the protocol, not here)."""
    states, families, contexts, questions, allowed_contexts, allowed_questions = Counter(), Counter(), set(), 0, set(), 0
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            questions += 1
            cluster = digest(record["source"]["context"])
            contexts.add(cluster)
            ok = False
            for c in record.get("candidates") or []:
                states[c["decision"]["status"]] += 1
                if c["decision"]["status"] == "ALLOW":
                    families[c["family"]] += 1
                    ok = True
            if ok:
                allowed_contexts.add(cluster)
                allowed_questions += 1
    return {"questions": questions, "contexts": len(contexts), "candidates": sum(states.values()),
            "candidate_states": dict(sorted(states.items())), "allowed_by_family": dict(sorted(families.items())),
            "contexts_with_allow": len(allowed_contexts), "questions_with_allow": allowed_questions}


def development_reference(directory):
    """Counts on the already-used ranks 1–500 (all questions); expectations, not results."""
    runs = {m: Path(directory) / m.replace("+", "_") / "run.jsonl" for m in METHODS}
    reference = {"data": "SberQuAD train, ranks 1-500 of the same order, all questions (development data)",
                 "input_sha256": digest((Path(directory) / "ranks_1_500.jsonl").read_bytes()),
                 "methods": {m: run_statistics(p) for m, p in runs.items()}}
    chosen, _ = selection.select({m: selection.read_run(p) for m, p in runs.items()})
    reference["selection_sizes"] = chosen["sizes"]
    return reference


def frozen_part(development):
    return {"protocol_sha256": digest(PROTOCOL.read_bytes()),
            "code_sha256": code_hashes(),
            "environment": environment(),
            "data": DATA,
            "methods": {m: {"arguments": METHODS[m], "common_arguments": COMMON, "expected_identity": expected_identity(METHODS[m])}
                        for m in METHODS},
            "review": {"module": "scripts/review_selection.py", "seed": selection.SEED, "main_size": selection.MAIN_SIZE,
                       "stratum_caps": selection.STRATUM_CAPS, "control_sizes": selection.CONTROL_SIZES,
                       "rubric": {k: list(v) for k, v in selection.FIELDS.items()},
                       "error_types": list(selection.ERROR_TYPES), "reviewer": "assistant", "independent": False},
            "statistics": STATISTICS,
            "canary": canary(),
            "development_reference": development}


def documented_patches(document):
    """{path: patch} of the post-freeze patches registered in the addenda (NIR-2, Задача 9а): each patch names
    the frozen and the patched SHA-256 of one file; verify() accepts exactly these replacements."""
    patches = {}
    for entry in document["addenda"]:
        if entry.get("kind") == "post_freeze_patches":
            for patch in entry["patches"]:
                patches[patch["path"]] = patch
    return patches


def verify(manifest=MANIFEST):
    """List of differences between the frozen manifest and the current project (empty when intact)."""
    document = json.loads(Path(manifest).read_text(encoding="utf8"))
    frozen = document["frozen"]
    problems = []
    if digest(canonical(frozen)) != document["frozen_sha256"]:
        problems.append("frozen part edited after freezing")
    if digest(PROTOCOL.read_bytes()) != frozen["protocol_sha256"]:
        problems.append("protocol changed")
    current = code_hashes()
    patches = documented_patches(document)
    patched = {path: p["frozen_sha256"] for path, p in patches.items()
               if current.get(path) == p["patched_sha256"] and frozen["code_sha256"].get(path) == p["frozen_sha256"]}
    for path in sorted(set(current) | set(frozen["code_sha256"])):
        if current.get(path) != frozen["code_sha256"].get(path) and path not in patched:
            problems.append(f"code changed: {path}")
    now = environment()
    for key in ("python", "requirements_lock_sha256"):
        if now[key] != frozen["environment"][key]:
            problems.append(f"environment changed: {key}")
    for group in ("packages", "models"):
        for name, value in frozen["environment"][group].items():
            if now[group].get(name) != value:
                problems.append(f"{group} changed: {name}")
    for method, spec in frozen["methods"].items():
        identity = expected_identity(spec["arguments"])
        identity["code_sha256"].update({path: old for path, old in patched.items() if path in identity["code_sha256"]})
        if identity != spec["expected_identity"]:
            problems.append(f"run identity changed: {method}")
    return problems


XQUAD_CACHE = ROOT / ".cache/xquad"
HISTORICAL_DATA = ["data/sberquad_pilot.jsonl", "data/sberquad_validation.jsonl", "data/sberquad_holdout.jsonl"]


def fetch(dataset, revision, file, sha256, target):
    """Download a pinned dataset file once; its SHA-256 must equal the frozen value."""
    import urllib.request
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        pending = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{file}", pending)
        pending.replace(target)
    actual = digest(target.read_bytes())
    if actual != sha256:
        raise ValueError(f"{target}: SHA-256 {actual} differs from the frozen {sha256}")
    return target


def read_parquet(path):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def normalized(text):
    """NFC and collapsed whitespace (protocol §2, overlap check)."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def sberquad_order(rows):
    """{context: questions} and the frozen context order shared by all SberQuAD samples of the project."""
    groups = {}
    for row in rows:
        groups.setdefault(row["context"], []).append(row)
    return groups, sorted(groups, key=lambda c: (digest(audit.SEED + "\n" + c), c))


def sberquad_main(rows, ranks):
    groups, order = sberquad_order(rows)
    chosen = order[ranks[0] - 1:ranks[1]]
    return [r for c in chosen for r in sorted(groups[c], key=lambda r: (int(r["id"]), canonical(r)))]


def xquad_kept(xquad_rows, sberquad_splits):
    """XQuAD questions whose paragraph is not a SberQuAD context, exactly or after normalisation."""
    exact = {r["context"] for rows in sberquad_splits.values() for r in rows}
    near = {normalized(c) for c in exact}
    paragraphs = {r["context"] for r in xquad_rows}
    same = {c for c in paragraphs if c in exact}
    similar = {c for c in paragraphs if c not in same and normalized(c) in near}
    kept = [r for r in xquad_rows if r["context"] not in same | similar]
    overlap = {"paragraphs_exact": len(same), "paragraphs_normalized_only": len(similar),
               "questions_excluded": len(xquad_rows) - len(kept)}
    return kept, overlap


def automatic_checks(rows):
    """Counts only; no text is shown (texts are read first in З21-З22)."""
    answers = Counter(len(r["answers"]["text"]) for r in rows)
    exact = sum(1 for r in rows if all(s >= 0 and r["context"][s:s + len(t)] == t
                                       for t, s in zip(r["answers"]["text"], r["answers"]["answer_start"])))
    ids = [str(r["id"]) for r in rows]
    return {"questions": len(rows), "contexts": len({r["context"] for r in rows}), "unique_ids": len(set(ids)),
            "answers_per_question": {str(k): v for k, v in sorted(answers.items())},
            "questions_with_all_answers_exact": exact}


def historical_contexts():
    contexts = set()
    for path in HISTORICAL_DATA:
        for line in (ROOT / path).read_text(encoding="utf8").splitlines():
            if line.strip():
                record = json.loads(line)
                contexts.add(record.get("source", record)["context"])
    return contexts


def load_sources(data):
    s, other, x = data["sberquad"], data["sberquad_other_splits"], data["xquad"]
    cache = ROOT / ".cache/sberquad-audit"
    splits = {"train": read_parquet(fetch(s["dataset"], s["revision"], s["file"], s["sha256"],
                                          cache / f"train-{s['revision']}.parquet"))}
    for split in ("validation", "test"):
        splits[split] = read_parquet(fetch(s["dataset"], s["revision"], f"sberquad/{split}-00000-of-00001.parquet",
                                           other[f"{split}_sha256"], cache / f"{split}-{s['revision']}.parquet"))
    xquad = read_parquet(fetch(x["dataset"], x["revision"], x["file"], x["sha256"],
                               XQUAD_CACHE / f"xquad.ru-validation-{x['revision']}.parquet"))
    return splits, xquad


def prepare_data():
    """З17: both main inputs, written once; hashes and counts go to the manifest addenda."""
    from nir1.inputs import iter_sources
    problems = verify()
    if problems:
        raise ValueError("Manifest not intact: " + "; ".join(problems))
    document = json.loads(MANIFEST.read_text(encoding="utf8"))
    data = document["frozen"]["data"]
    s, x = data["sberquad"], data["xquad"]
    if any((ROOT / spec["output"]).exists() for spec in (s, x)):
        raise ValueError("Main data exist; they are prepared once")
    splits, xquad = load_sources(data)
    main_rows = sberquad_main(splits["train"], s["ranks"])
    _, order = sberquad_order(splits["train"])
    development = set(order[:s["ranks"][0] - 1])
    main_contexts = {r["context"] for r in main_rows}
    kept, overlap = xquad_kept(xquad, splits)
    now = datetime.now(timezone.utc).isoformat()
    entries = []
    for spec, rows, extra in [
        (s, main_rows, {"ranks": s["ranks"],
                        "contexts_shared_with_ranks_1_500": len(main_contexts & development),
                        "contexts_shared_with_historical_data_files": len(main_contexts & historical_contexts())}),
        (x, kept, {"source_questions": len(xquad), "source_paragraphs": len({r["context"] for r in xquad}),
                   "expected_by_authors": x["expected"], "overlap_with_sberquad": overlap,
                   "columns": sorted(xquad[0])}),
    ]:
        path = ROOT / spec["output"]
        audit.write_atomic(path, jsonl(rows))
        readable = sum(1 for _ in iter_sources(path, "jsonl"))
        entries.append({"kind": "data", "task": "З17", "written_at_utc": now, "path": spec["output"],
                        "sha256": digest(path.read_bytes()), "bytes": path.stat().st_size,
                        "source_sha256_verified": spec["sha256"], "records_read_by_generator": readable,
                        "checks": automatic_checks(rows), **extra})
    entries[0]["other_splits_sha256_verified"] = {k: v for k, v in data["sberquad_other_splits"].items() if k.endswith("sha256")}
    document["addenda"].extend(entries)
    audit.write_atomic(MANIFEST, json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    return entries


RUNS = ROOT / "outputs/main_experiment"


def method_directory(method):
    return method.replace("+", "_")


def checker_report(allowed_path):
    """Every export checked by the standalone checker; violations are counted, not only the first one."""
    import subprocess
    from scripts.check_qa_export import validate
    records, annotations, violations = 0, 0, Counter()
    with Path(allowed_path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            records += 1
            try:
                annotations += validate(json.loads(line))
            except (ValueError, KeyError, TypeError, IndexError) as error:
                violations[str(error)] += 1  # checker messages are fixed strings, no text is shown
    cli = subprocess.run([sys.executable, "-I", "-S", str(ROOT / "scripts/check_qa_export.py"), str(allowed_path)],
                         capture_output=True, text=True, encoding="utf8")
    return {"records": records, "annotations": annotations, "violations": sum(violations.values()),
            "violation_messages": dict(sorted(violations.items())), "cli_exit_code": cli.returncode}


def run_corpus(corpus, task, canary_check=True):
    """Five methods on one registered main input (З18, З19); each run is registered in the addenda."""
    from scripts.measure_resources import run_measured
    problems = verify()
    if canary_check and not problems:
        frozen = json.loads(MANIFEST.read_text(encoding="utf8"))["frozen"]["canary"]
        if canary()["decision_digest"] != frozen["decision_digest"]:
            problems.append("canary decisions differ")
    if problems:
        raise ValueError("Manifest not intact: " + "; ".join(problems))
    document = json.loads(MANIFEST.read_text(encoding="utf8"))
    spec = document["frozen"]["data"][corpus]
    data = next(a for a in document["addenda"] if a.get("kind") == "data" and a["path"] == spec["output"])
    input_path = ROOT / spec["output"]
    if digest(input_path.read_bytes()) != data["sha256"]:
        raise ValueError(f"{spec['output']} differs from its registered hash")
    done = {(a["corpus"], a["method"]) for a in document["addenda"] if a.get("kind") == "run"}
    entries = []
    for method in METHODS:
        if (corpus, method) in done:
            continue
        output = RUNS / corpus / method_directory(method) / "run.jsonl"
        if output.parent.exists():
            raise ValueError(f"{output.parent} exists without a registered run; inspect it by hand")
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as name:
            args = [str(ROOT / "scripts/generate_qa.py"), str(input_path), "--output", str(output),
                    *METHODS[method], *COMMON]
            seconds, peak, code, stderr = run_measured(args, ROOT, Path(name) / "peak.json")
        if code != 0:
            raise RuntimeError(f"{corpus} {method} failed ({code}): {stderr}")
        identity = json.loads(output.with_suffix(".manifest.json").read_text(encoding="utf8"))
        expected = dict(document["frozen"]["methods"][method]["expected_identity"], input_sha256=data["sha256"])
        summary = json.loads(output.with_suffix(".summary.json").read_text(encoding="utf8"))
        entry = {"kind": "run", "task": task, "corpus": corpus, "method": method,
                 "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                 "path": output.relative_to(ROOT).as_posix(), "arguments": METHODS[method] + COMMON,
                 "identity_matches_frozen": identity == expected, "complete": summary.get("complete"),
                 "results_sha256": digest(output.read_bytes()),
                 "allowed_sha256": digest(output.with_suffix(".allowed.jsonl").read_bytes()),
                 "seconds": round(seconds, 2), "peak_memory_mb": round(peak / 2**20, 1) if peak else None,
                 "output_mb": round(sum(p.stat().st_size for p in output.parent.rglob("*") if p.is_file()) / 2**20, 1),
                 "parse_cache": summary.get("parse_cache"),
                 "checker": checker_report(output.with_suffix(".allowed.jsonl")),
                 "statistics": run_statistics(output)}
        document["addenda"].append(entry)
        audit.write_atomic(MANIFEST, json.dumps(document, ensure_ascii=False, indent=1) + "\n")
        entries.append(entry)
        if not entry["identity_matches_frozen"]:
            raise ValueError(f"{corpus} {method}: run fingerprint differs from the frozen one")
    return entries


SUMMARY = RUNS / "summary.json"
# Protocol §5 pairs; M0->M2 is the second comparison of criterion К3 (§9).
PAIRS = [("M0", "M1"), ("M1", "M2"), ("M0", "M2"), ("M2", "M2+S"), ("M2", "M2+L")]
DIGITS = 4


def compact_run(path):
    """Per-record facts needed by the metrics (protocol §5); texts are reduced to hashes."""
    records = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            records.append({"index": r["input_index"], "context": digest(r["source"]["context"]),
                            "input": r["input_check"]["status"], "input_reasons": r["input_check"]["reasons"],
                            "decision": r["decision"]["status"],
                            "candidates": [{"key": selection.test_key(r, c), "status": c["decision"]["status"],
                                            "family": c["family"], "reasons": c["decision"]["reason_codes"],
                                            "text": c["context_sha256"]} for c in r.get("candidates") or []]})
    return records


def record_tests(record):
    """Unique tests of one record: two derivations of one test count once, with the best status (protocol §5)."""
    tests = {}
    for c in record["candidates"]:
        if c["key"] not in tests or selection.RANK[c["status"]] < selection.RANK[tests[c["key"]]["status"]]:
            tests[c["key"]] = c
    return tests


def one_question_per_context(records):
    """The first question of each context in input order: minimal int(id) for SberQuAD, file order for XQuAD."""
    seen, subset = set(), []
    for r in sorted(records, key=lambda r: r["index"]):
        if r["context"] not in seen:
            seen.add(r["context"])
            subset.append(r)
    return subset


def resamples(contexts, seed=STATISTICS["bootstrap_seed"], count=STATISTICS["bootstrap_resamples"]):
    """Matrix of context multiplicities, one row per bootstrap resample (random.Random, protocol §5)."""
    import numpy as np
    import random
    rng, n = random.Random(seed), len(contexts)
    weights = np.zeros((count, n), dtype=np.int32)
    for row in range(count):
        weights[row] = np.bincount(rng.choices(range(n), k=n), minlength=n)
    return weights


def estimate(weights, numerator, denominator):
    """Point value and 95% percentile interval of sum(numerator) / sum(denominator) over resampled contexts."""
    import numpy as np
    num, den = np.asarray(numerator, dtype=float), np.asarray(denominator, dtype=float)
    values = (weights @ num) / (weights @ den)
    low, high = np.percentile(values, [2.5, 97.5])
    return {"value": round(float(num.sum() / den.sum()), DIGITS), "ci95": [round(float(low), DIGITS), round(float(high), DIGITS)]}


def difference(weights, a, b, denominator):
    """Paired difference b − a of two ratios with one resampling of contexts."""
    import numpy as np
    den = np.asarray(denominator, dtype=float)
    va, vb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    values = (weights @ vb - weights @ va) / (weights @ den)
    low, high = np.percentile(values, [2.5, 97.5])
    return {"value": round(float((vb.sum() - va.sum()) / den.sum()), DIGITS), "ci95": [round(float(low), DIGITS), round(float(high), DIGITS)]}


def context_vectors(records, contexts):
    """Per-context counts of one method: questions, questions with ALLOW, ALLOW tests, per family."""
    position = {c: i for i, c in enumerate(contexts)}
    n = len(contexts)
    vectors = {"questions": [0] * n, "questions_with_allow": [0] * n, "allow": [0] * n, "has_allow": [0] * n,
               "families": {}}
    for r in records:
        i = position[r["context"]]
        vectors["questions"][i] += 1
        allowed = [t for t in record_tests(r).values() if t["status"] == "ALLOW"]
        vectors["allow"][i] += len(allowed)
        vectors["questions_with_allow"][i] += bool(allowed)
        for t in allowed:
            family = vectors["families"].setdefault(t["family"], {"allow": [0] * n, "has_allow": [0] * n})
            family["allow"][i] += 1
            family["has_allow"][i] = 1
    vectors["has_allow"] = [int(q > 0) for q in vectors["questions_with_allow"]]
    return vectors


def method_metrics(records, contexts, weights):
    ones = [1] * len(contexts)
    candidates, reasons, families = Counter(), Counter(), {}
    tests, allowed_texts = Counter(), set()
    for r in records:
        for c in r["candidates"]:
            candidates[c["status"]] += 1
            reasons.update(c["reasons"])
            families.setdefault(c["family"], Counter())[c["status"]] += 1
        for t in record_tests(r).values():
            tests[t["status"]] += 1
            if t["status"] == "ALLOW":
                allowed_texts.add((r["context"], t["text"]))
    v = context_vectors(records, contexts)
    metrics = {"questions": len(records), "contexts": len(contexts),
               "record_decisions": dict(sorted(Counter(r["decision"] for r in records).items())),
               "candidates": sum(candidates.values()), "candidate_states": dict(sorted(candidates.items())),
               "tests": sum(tests.values()), "test_states": dict(sorted(tests.items())),
               "reason_codes": dict(sorted(reasons.items(), key=lambda x: (-x[1], x[0]))),
               "unique_allowed_texts": len(allowed_texts),
               "contexts_with_allow": sum(v["has_allow"]), "questions_with_allow": sum(v["questions_with_allow"]),
               "context_coverage": estimate(weights, v["has_allow"], ones),
               "question_coverage": estimate(weights, v["questions_with_allow"], v["questions"]),
               "allow_per_context": estimate(weights, v["allow"], ones),
               "families": {}}
    for family in sorted(families):
        f = v["families"].get(family, {"allow": [0] * len(contexts), "has_allow": [0] * len(contexts)})
        metrics["families"][family] = {"candidate_states": dict(sorted(families[family].items())),
                                       "allowed_tests": sum(f["allow"]), "contexts_with_allow": sum(f["has_allow"]),
                                       "context_coverage": estimate(weights, f["has_allow"], ones),
                                       "allow_per_context": estimate(weights, f["allow"], ones)}
    return metrics, v


def pair_metrics(a_records, b_records, a_vectors, b_vectors, weights):
    ones = [1] * len(weights[0])
    a_tests = {k: t["status"] for r in a_records for k, t in record_tests(r).items()}
    b_tests = {k: t["status"] for r in b_records for k, t in record_tests(r).items()}
    transitions = Counter(f"{a_tests.get(k, 'ABSENT')}->{b_tests.get(k, 'ABSENT')}" for k in set(a_tests) | set(b_tests))
    a_allow = {k for k, s in a_tests.items() if s == "ALLOW"}
    b_allow = {k for k, s in b_tests.items() if s == "ALLOW"}
    return {"allowed_by_both": len(a_allow & b_allow), "allowed_only_by_first": len(a_allow - b_allow),
            "allowed_only_by_second": len(b_allow - a_allow),
            "test_transitions": dict(sorted(transitions.items())),
            "context_coverage_difference": difference(weights, a_vectors["has_allow"], b_vectors["has_allow"], ones),
            "question_coverage_difference": difference(weights, a_vectors["questions_with_allow"],
                                                       b_vectors["questions_with_allow"], a_vectors["questions"]),
            "allow_per_context_difference": difference(weights, a_vectors["allow"], b_vectors["allow"], ones)}


def corpus_summary(corpus, runs, weights_cache=None):
    """All protocol §5 metrics of one corpus from its registered runs."""
    records = {m: compact_run(ROOT / runs[m]["path"]) for m in METHODS}
    first = records["M0"]
    for m in METHODS:  # one input: the same questions, contexts and input checks in every run
        if [(r["index"], r["context"], r["input"]) for r in records[m]] != [(r["index"], r["context"], r["input"]) for r in first]:
            raise ValueError(f"{corpus} {m}: records differ from M0")
    contexts = list(dict.fromkeys(r["context"] for r in first))
    weights = resamples(contexts)
    result = {"input": {"questions": len(first), "contexts": len(contexts),
                        "input_states": dict(sorted(Counter(r["input"] for r in first).items())),
                        "input_reasons": dict(sorted(Counter(x for r in first for x in r["input_reasons"]).items(),
                                                     key=lambda x: (-x[1], x[0])))},
              "runs": {m: {k: runs[m][k] for k in ("path", "results_sha256", "seconds", "peak_memory_mb", "output_mb")}
                       | {"exports": runs[m]["checker"]["records"], "checker_violations": runs[m]["checker"]["violations"]}
                       for m in METHODS}}
    for scope, select in [("all_questions", lambda rs: rs), ("one_question_per_context", one_question_per_context)]:
        chosen = {m: select(records[m]) for m in METHODS}
        methods, vectors = {}, {}
        for m in METHODS:
            methods[m], vectors[m] = method_metrics(chosen[m], contexts, weights)
        result[scope] = {"methods": methods,
                         "pairs": {f"{a}->{b}": pair_metrics(chosen[a], chosen[b], vectors[a], vectors[b], weights)
                                   for a, b in PAIRS}}
    return result


def build_summary():
    document = json.loads(MANIFEST.read_text(encoding="utf8"))
    runs = {}
    for a in document["addenda"]:
        if a.get("kind") == "run":
            runs.setdefault(a["corpus"], {})[a["method"]] = a
    for corpus, by_method in runs.items():
        for m, run in by_method.items():
            if digest((ROOT / run["path"]).read_bytes()) != run["results_sha256"]:
                raise ValueError(f"{run['path']} differs from its registered hash")
    return {"protocol_sha256": document["frozen"]["protocol_sha256"], "frozen_sha256": document["frozen_sha256"],
            "definitions": {"test": "source QA + transformed context + mapped answer starts; derivations merged, best status",
                            "coverage_unit": "context (SberQuAD context, XQuAD paragraph)",
                            "one_question_per_context": "first question of each context in input order",
                            "families": "family of the derivation the generator kept (a later identical text is dropped)",
                            "bootstrap": dict(STATISTICS, method="random.Random(seed) per corpus; numpy percentile, linear")},
            "corpora": {corpus: corpus_summary(corpus, runs[corpus]) for corpus in sorted(runs)}}


REVIEW_SUMMARY = RUNS / "review_summary.json"
MARGIN = STATISTICS["noninferiority_margin"]


def reviewed_items(corpus):
    """Reviews joined with the selection key (protocol §7: a separate step after all reviews are written)."""
    base = RUNS / corpus
    selection = json.loads((base / "selection.json").read_text(encoding="utf8"))
    reviews = json.loads((base / "reviews.json").read_text(encoding="utf8"))
    if reviews["packet_sha256"] != digest((base / "packet.jsonl").read_bytes()):
        raise ValueError(f"{corpus}: reviews do not belong to the packet")
    items = []
    for it in selection["items"]:
        r = reviews["reviews"][it["item"]]
        items.append({"item": it["item"], "samples": it["samples"], "methods": it["methods"], "family": it["family"],
                      "cluster": it["context_cluster"], "overall": r["overall_status"],
                      "transformation": r["transformation_status"], "errors": r["error_types"]})
    return items, selection


def cluster_estimates(groups, pairs, seed=STATISTICS["bootstrap_seed"]):
    """Shares of PLAUSIBLE per group with context-bootstrap intervals; paired differences use one resampling.

    Resampled units are the contexts that contain reviewed items of the groups (protocol §8)."""
    import numpy as np
    contexts = sorted({i["cluster"] for items in groups.values() for i in items})
    weights = resamples(contexts, seed=seed)
    position = {c: n for n, c in enumerate(contexts)}
    draws, result = {}, {}
    for name, items in groups.items():
        den = np.zeros(len(contexts))
        num = {k: np.zeros(len(contexts)) for k in ("overall", "transformation", "review")}
        for i in items:
            j = position[i["cluster"]]
            den[j] += 1
            num["overall"][j] += i["overall"] == "PLAUSIBLE"
            num["transformation"][j] += i["transformation"] == "PLAUSIBLE"
            num["review"][j] += i["overall"] == "REVIEW"
        totals = weights @ den
        with np.errstate(invalid="ignore", divide="ignore"):
            values = (weights @ num["overall"]) / totals
        draws[name] = values
        n = int(den.sum())
        entry = {"n": n, "contexts": int((den > 0).sum()),
                 "statuses": dict(sorted(Counter(i["overall"] for i in items).items()))}
        if n:
            share = lambda v: round(float(v.sum() / n), DIGITS)
            low, high = np.nanpercentile(values, [2.5, 97.5])
            entry |= {"plausible": share(num["overall"]), "ci95": [round(float(low), DIGITS), round(float(high), DIGITS)],
                      "review": share(num["review"]),
                      "bounds": [share(num["overall"]), share(num["overall"] + num["review"])],
                      "transformation_plausible": share(num["transformation"]),
                      "resamples_without_items": int(np.isnan(values).sum())}
        result[name] = entry
    differences = {}
    for a, b in pairs:
        if result[a]["n"] and result[b]["n"]:
            delta = draws[b] - draws[a]
            low, high = np.nanpercentile(delta, [2.5, 97.5])
            differences[f"{b} - {a}"] = {"value": round(result[b]["plausible"] - result[a]["plausible"], DIGITS),
                                         "ci95": [round(float(low), DIGITS), round(float(high), DIGITS)]}
    return result, differences, draws


def noninferiority(ci, margin=MARGIN):
    if ci[0] > -margin:
        return "confirmed"
    if ci[1] < -margin:
        return "refuted"
    return "insufficient data"


def corpus_review_summary(corpus, summary):
    items, selection = reviewed_items(corpus)
    main = [i for i in items if "main" in i["samples"]]
    in_stratum = lambda name: [i for i in items if name in i["samples"] or ("main" in i["samples"] and member(i, name))]

    def member(i, name):  # stratum membership of a main-sample item (protocol §6 definitions)
        m = i["methods"]
        if name == "lexicon":
            return m["M2+L"] == "ALLOW" and m["M2"] != "ALLOW"
        if name == "new_families":
            return i["family"] not in selection_module_historical()
        if name == "subtree":
            return m["M2"] == "ALLOW" and m["M2+S"] != "ALLOW"
        raise ValueError(name)

    groups = {m: [i for i in main if i["methods"][m] == "ALLOW"] for m in METHODS}
    groups["gained M0->M1"] = [i for i in main if i["methods"]["M1"] == "ALLOW" and i["methods"]["M0"] != "ALLOW"]
    groups["gained M1->M2"] = [i for i in main if i["methods"]["M2"] == "ALLOW" and i["methods"]["M1"] != "ALLOW"]
    for name in ("lexicon", "new_families", "subtree"):
        groups[f"stratum {name}"] = in_stratum(name)
    groups["controls DEFER"] = [i for i in items if "controls_defer" in i["samples"]]
    groups["controls REJECT"] = [i for i in items if "controls_reject" in i["samples"]]
    families = sorted({i["family"] for i in main})
    for family in families:
        if family in selection_module_historical():
            groups[f"family {family}"] = [i for i in main if i["family"] == family]
        else:
            groups[f"family {family}"] = [i for i in groups["stratum new_families"] if i["family"] == family]
    pairs = [("M0", "gained M0->M1"), ("M1", "gained M1->M2"), ("M0", "M1"), ("M1", "M2"), ("M0", "M2"),
             ("M2+S", "stratum subtree"), ("M2", "stratum lexicon"), ("M2", "M2+L"),
             # Descriptive only (protocol §8 controls; condition of the З4 formulation: DEFER compared with ALLOW).
             ("controls DEFER", "M2"), ("controls REJECT", "M2")]
    estimates, differences, draws = cluster_estimates(groups, pairs)
    methods = summary["corpora"][corpus]["all_questions"]["methods"]
    derived = {}
    for m in METHODS:
        allowed, contexts = methods[m]["test_states"].get("ALLOW", 0), methods[m]["contexts"]
        p, ci = estimates[m].get("plausible"), estimates[m].get("ci95")
        confirmed = {i["cluster"] for i in items if i["methods"][m] == "ALLOW" and i["overall"] == "PLAUSIBLE"}
        derived[m] = {"allowed_tests": allowed,
                      "expected_plausible_tests": round(allowed * p, 1) if p is not None else None,
                      "expected_plausible_tests_ci95": [round(allowed * ci[0], 1), round(allowed * ci[1], 1)] if ci else None,
                      "expected_plausible_per_context": round(allowed * p / contexts, DIGITS) if p is not None else None,
                      "contexts_with_allow": methods[m]["contexts_with_allow"],
                      "contexts_with_reviewed_plausible_lower_bound": len(confirmed)}
    errors = {}
    for name in ("M0", "M2", "M2+L", "controls DEFER", "controls REJECT", "stratum lexicon", "stratum subtree", "stratum new_families"):
        errors[name] = dict(sorted(Counter(e for i in groups[name] for e in i["errors"]).items(), key=lambda x: (-x[1], x[0])))
    lexicon = groups["stratum lexicon"]
    case_errors = sum("proper_name_case" in i["errors"] for i in lexicon)
    criteria = {
        "К2 M0->M1": noninferiority(differences["gained M0->M1 - M0"]["ci95"]),
        "К2 M1->M2": noninferiority(differences["gained M1->M2 - M1"]["ci95"]),
        "К4": ("confirmed" if differences["stratum subtree - M2+S"]["ci95"][1] < 0
               else "refuted" if differences["stratum subtree - M2+S"]["ci95"][0] > 0 else "not shown"),
        "К5": ("refuted" if differences["stratum lexicon - M2"]["ci95"][1] < -MARGIN or case_errors > 0.05 * len(lexicon)
               else "confirmed" if differences["stratum lexicon - M2"]["ci95"][0] > -MARGIN else "insufficient data"),
    }
    return ({"items": len(items), "main_sample": len(main), "groups": estimates, "differences": differences,
             "derived": derived, "error_types": errors,
             "lexicon_case_errors": {"items": len(lexicon), "proper_name_case": case_errors},
             "criteria": criteria}, draws)


def selection_module_historical():
    return set(selection.HISTORICAL_FAMILIES)


def build_review_summary():
    summary = json.loads(SUMMARY.read_text(encoding="utf8"))
    document = json.loads(MANIFEST.read_text(encoding="utf8"))
    corpora, draws = {}, {}
    for corpus in ("sberquad", "xquad"):
        corpora[corpus], draws[corpus] = corpus_review_summary(corpus, summary)
    import numpy as np
    transfer = {}
    for m in METHODS:
        delta = draws["xquad"][m] - draws["sberquad"][m]  # independent resamplings of the two corpora
        low, high = np.nanpercentile(delta, [2.5, 97.5])
        value = corpora["xquad"]["groups"][m]["plausible"] - corpora["sberquad"]["groups"][m]["plausible"]
        transfer[m] = {"value": round(value, DIGITS), "ci95": [round(float(low), DIGITS), round(float(high), DIGITS)]}
    runs = [a for a in document["addenda"] if a.get("kind") == "run"]
    violations = sum(a["checker"]["violations"] for a in runs)
    k3 = {c: {p: summary["corpora"][c]["all_questions"]["pairs"][p]["context_coverage_difference"]["ci95"][0] > 0
              for p in ("M0->M1", "M0->M2")} for c in corpora}
    criteria = {"К1": "confirmed" if violations == 0 and len(runs) == 10 else "refuted",
                "К3": {c: "confirmed" if all(v.values()) else "not shown" for c, v in k3.items()},
                "К6": {m: noninferiority(transfer[m]["ci95"]) for m in ("M0", "M2")}}
    for corpus, data in corpora.items():
        for name, verdict in data["criteria"].items():
            criteria.setdefault(name, {})[corpus] = verdict
    return {"protocol_sha256": document["frozen"]["protocol_sha256"], "frozen_sha256": document["frozen_sha256"],
            "reviews_sha256": {c: digest((RUNS / c / "reviews.json").read_bytes()) for c in corpora},
            "reviewer": "assistant", "independent": False,
            "definitions": {"plausible": "overall status PLAUSIBLE (source and transformation); REVIEW counts as not plausible, bounds give [PLAUSIBLE, PLAUSIBLE+REVIEW]",
                            "methods": "main sample items allowed by the method (protocol §8)",
                            "strata": "all reviewed items of the stratum, main sample and top-up",
                            "families": "family of the test as recorded in selection.json; new families use main sample + new_families stratum",
                            "bootstrap": dict(STATISTICS, units="contexts containing reviewed items of the compared groups; independent between corpora")},
            "checker_violations": violations, "corpora": corpora, "transfer": transfer, "criteria": criteria}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze", help="Write the manifest once, before the main data exist")
    freeze.add_argument("--development", type=Path, required=True,
                        help="Directory with the five method runs on ranks 1-500 (see protocol)")
    check = commands.add_parser("verify", help="Compare the project with the frozen manifest")
    check.add_argument("--canary", action="store_true", help="Also rerun the five methods on the canary input")
    commands.add_parser("data", help="Prepare both main inputs once and register them in the addenda (З17)")
    run = commands.add_parser("run", help="Run the five methods on one corpus and register the runs (З18, З19)")
    run.add_argument("corpus", choices=["sberquad", "xquad"])
    run.add_argument("--task", required=True, help="Plan task recorded with the runs, e.g. З18")
    commands.add_parser("summary", help="Automatic metrics of all registered runs -> outputs/main_experiment/summary.json (З20)")
    commands.add_parser("reviewed", help="Join reviews with methods, estimates and criteria -> outputs/main_experiment/review_summary.json (З23)")
    args = cli.parse_args()
    if args.command == "freeze":
        if MANIFEST.exists():
            cli.error(f"{MANIFEST} exists; the freeze is written once")
        if any((ROOT / spec["output"]).exists() for spec in DATA.values() if "output" in spec):
            cli.error("Main data already exist; freeze must precede data preparation")
        frozen = frozen_part(development_reference(args.development))
        document = {"prepared_at_utc": datetime.now(timezone.utc).isoformat(), "frozen": frozen,
                    "frozen_sha256": digest(canonical(frozen)), "addenda": []}
        audit.write_atomic(MANIFEST, json.dumps(document, ensure_ascii=False, indent=1) + "\n")
        print(f"frozen {document['frozen_sha256']}")
        return
    if args.command == "data":
        try:
            entries = prepare_data()
        except ValueError as error:
            cli.error(str(error))
        print(json.dumps([{k: e[k] for k in e if k not in {"written_at_utc"}} for e in entries], ensure_ascii=False, indent=1))
        return
    if args.command == "run":
        try:
            entries = run_corpus(args.corpus, args.task)
        except ValueError as error:
            cli.error(str(error))
        for e in entries:
            print(json.dumps({k: e[k] for k in ("method", "identity_matches_frozen", "seconds", "peak_memory_mb", "output_mb")}
                             | {"checker": {k: e["checker"][k] for k in ("records", "violations", "cli_exit_code")},
                                "states": e["statistics"]["candidate_states"]}, ensure_ascii=False))
        return
    if args.command == "reviewed":
        try:
            result = build_review_summary()
        except ValueError as error:
            cli.error(str(error))
        audit.write_atomic(REVIEW_SUMMARY, json.dumps(result, ensure_ascii=False, indent=1) + "\n")
        print(json.dumps(result["criteria"], ensure_ascii=False))
        return
    if args.command == "summary":
        try:
            summary = build_summary()
        except ValueError as error:
            cli.error(str(error))
        audit.write_atomic(SUMMARY, json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
        print(f"{SUMMARY.relative_to(ROOT).as_posix()} {digest(SUMMARY.read_bytes())}")
        return
    problems = verify()
    if args.canary:
        frozen = json.loads(MANIFEST.read_text(encoding="utf8"))["frozen"]["canary"]
        if canary()["decision_digest"] != frozen["decision_digest"]:
            problems.append("canary decisions differ")
    print("\n".join(problems) if problems else "intact")
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
