"""Generate restricted Russian QA variants from JSONL, with atomic checkpoints."""
from __future__ import annotations

import argparse
from collections import Counter
from importlib.metadata import version
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nir1.generator import Generator, HISTORICAL_FAMILIES, KNOWN_FAMILIES
from nir1.inputs import iter_sources, read_sources
from nir1.resources import Budget
from scripts.audit_sberquad import canonical, digest, write_atomic


def load_reviews(paths):
    reviews = {}
    for path in paths:
        document = json.loads(path.read_text(encoding="utf8"))
        for review in document["reviews"].values():
            key = review["source_sha256"]
            item = {k: v for k, v in review.items() if k != "candidates"}
            if key in reviews and reviews[key] != item:
                raise ValueError("Conflicting source reviews")
            reviews[key] = item
    return reviews


def fingerprint(input_path, review_paths, parser_check="none", input_format="auto", candidates="first",
                positions="start", families=HISTORICAL_FAMILIES, casing="strict"):
    from natasha.data import NEWS_EMBEDDING, NEWS_MORPH, NEWS_SYNTAX
    code = ["nir1/__init__.py", "nir1/generator.py", "nir1/inputs.py", "nir1/quality.py", "scripts/generate_qa.py", "scripts/audit_sberquad.py"]
    identity = {"input_sha256": digest(input_path.read_bytes()),
            "parser_check": parser_check,
            "input_format": input_format,
            "code_sha256": {p: digest((ROOT / p).read_bytes()) for p in code},
            "reviews_sha256": sorted(digest(p.read_bytes()) for p in review_paths),
            "python": sys.version.split()[0],
            "packages": {p: version(p) for p in ["natasha", "numpy", "razdel", "navec", "slovnet", "pymorphy3", "pymorphy3-dicts-ru"]},
            "models": {Path(p).name: digest(Path(p).read_bytes()) for p in [NEWS_EMBEDDING, NEWS_MORPH, NEWS_SYNTAX]}}
    if candidates == "all":
        # Key only for the new mode: default-mode manifests keep their historical structure.
        identity["candidates"] = candidates
        identity["code_sha256"]["nir1/candidates.py"] = digest((ROOT / "nir1/candidates.py").read_bytes())
    elif candidates != "first":
        raise ValueError("candidates must be first or all")
    if positions == "clause":
        identity["positions"] = positions
        for p in ["nir1/candidates.py", "nir1/placement.py"]:
            identity["code_sha256"][p] = digest((ROOT / p).read_bytes())
    elif positions != "start":
        raise ValueError("positions must be start or clause")
    if casing == "lexicon":
        identity["casing"] = casing
        identity["code_sha256"]["nir1/casing.py"] = digest((ROOT / "nir1/casing.py").read_bytes())
    elif casing != "strict":
        raise ValueError("casing must be strict or lexicon")
    if not families or any(f not in KNOWN_FAMILIES for f in families) or len(set(families)) != len(families):
        raise ValueError(f"families must be distinct names from {KNOWN_FAMILIES}")
    if tuple(families) != HISTORICAL_FAMILIES:
        # Key only for non-default families: default manifests keep their historical structure.
        identity["families"] = list(families)
        identity["code_sha256"]["nir1/families.py"] = digest((ROOT / "nir1/families.py").read_bytes())
    if parser_check == "subtree":
        from nir1.second_parser import DEFAULT_MODEL, MODEL_SHA256
        if not DEFAULT_MODEL.is_file():
            raise ValueError(f"UDPipe model missing: {DEFAULT_MODEL}; see GENERATOR.md")
        actual_hash = digest(DEFAULT_MODEL.read_bytes())
        if actual_hash != MODEL_SHA256:
            raise ValueError("UDPipe model checksum mismatch")
        identity["packages"]["ufal.udpipe"] = version("ufal.udpipe")
        identity["models"][DEFAULT_MODEL.name] = actual_hash
        for p in ["nir1/second_parser.py", "nir1/udpipe_adapter.py"]:
            identity["code_sha256"][p] = digest((ROOT / p).read_bytes())
    elif parser_check != "none":
        raise ValueError("parser_check must be none or subtree")
    return identity


def load_checkpoints(directory, sources, run_hash):
    """Verify the checkpoint prefix against the (streamed) sources; return how many records are done."""
    sources = iter(sources)
    done = 0
    for index, path in enumerate(sorted(directory.glob("*.json"))):
        source = next(sources, None)
        if path.name != f"{index:06d}.json" or source is None:
            raise ValueError("Checkpoint sequence is not a valid input prefix")
        record = json.loads(path.read_text(encoding="utf8"))
        checksum = digest(canonical({k: v for k, v in record.items() if k != "record_sha256"}))
        if checksum != record.get("record_sha256"):
            raise ValueError("Checkpoint checksum mismatch")
        if (record.get("input_index") != index or record.get("run_sha256") != run_hash
                or record.get("source_sha256") != digest(canonical(source))):
            raise ValueError("Checkpoint does not match this run/input")
        done += 1
    return done


def iter_checkpoints(directory):
    """Completed records one at a time, in input order (the run is never held in memory)."""
    for path in sorted(directory.glob("*.json")):
        yield json.loads(path.read_text(encoding="utf8"))


class AtomicLines:
    """Write canonical JSON lines to a temporary file and replace the target only on success."""

    def __init__(self, path):
        self.path = path
        self.pending = path.with_suffix(path.suffix + ".tmp")

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.pending.open("w", encoding="utf-8", newline="\n")
        return self

    def write(self, value):
        self.stream.write(canonical(value) + "\n")

    def __exit__(self, kind, value, trace):
        self.stream.close()
        if kind is None:
            self.pending.replace(self.path)
        else:
            self.pending.unlink(missing_ok=True)
        return False


def export_id(record, candidate):
    return f"{record['input_index']}:{candidate['family']}:{candidate['context_sha256']}"


def review_template_path(output):
    """Where to write the review template without overwriting a filled-in one (None: keep both)."""
    review_path = output.with_suffix(".review-template.jsonl")
    fields = ["reviewer", "source_qa_correct", "meaning_preserved", "grammar_acceptable", "answer_correct", "verdict", "note"]

    def edited(path):
        rows = [json.loads(x) for x in path.read_text(encoding="utf8").splitlines() if x.strip()]
        return any(any(x.get(f) is not None for f in fields) for x in rows)
    if review_path.exists() and edited(review_path):
        review_path = output.with_suffix(".review-template.generated.jsonl")
        # Preserve this alternate file too if it has already been edited.
        if review_path.exists() and edited(review_path):
            return None
    return review_path


class Views:
    """All run views, fed one record at a time; only counters are kept in memory.

    Records are added as they are produced, so fresh checkpoints are never read back (on Windows the
    first read of a just-written file is slowed by on-access scanning; З14 measured ~6 ms per file).
    close() atomically replaces the views and writes the summary, also after an interruption.
    """

    def __init__(self, output, total, candidates_mode="first", positions_mode="start", families=HISTORICAL_FAMILIES,
                 casing="strict", parse_cache=None):
        self.output, self.total, self.parse_cache = output, total, parse_cache
        self.candidates_mode, self.positions_mode, self.families, self.casing = candidates_mode, positions_mode, families, casing
        self.extended = (candidates_mode == "all" or positions_mode == "clause"
                         or tuple(families) != HISTORICAL_FAMILIES or casing == "lexicon")
        self.review_path = review_template_path(output)
        self.processed = 0
        self.source_states, self.candidate_states, self.candidate_reasons = Counter(), Counter(), Counter()
        self.before_quality, self.before_parser = Counter(), Counter()
        self.checked = self.disagreements = self.newly_deferred = 0
        self.casing_checked = self.casing_safe = self.casing_allowed = 0
        self.unsafe_reasons = Counter()
        self.family_states = {f: Counter() for f in families}
        self.present_families, self.position_states = {}, {}
        self.allowed_per_source = Counter()
        self.with_allow = self.within_duplicates = self.position_duplicates = 0
        self.run = AtomicLines(output).__enter__()
        self.allowed = AtomicLines(output.with_suffix(".allowed.jsonl")).__enter__()
        self.sheet = AtomicLines(self.review_path or output.with_suffix(".review-template.unused.jsonl")).__enter__()

    def add(self, r):
        self.processed += 1
        self.run.write(r)
        self.source_states[r["decision"]["status"]] += 1
        record_allowed = 0
        for c in r["candidates"]:
            status = c["decision"]["status"]
            self.candidate_states[status] += 1
            self.candidate_reasons.update(c["decision"]["reason_codes"])
            self.before_quality[c.get("pre_quality_decision", c["decision"])["status"]] += 1
            self.before_parser[c.get("pre_parser_decision", c["decision"])["status"]] += 1
            if "parser_check" in c:
                self.checked += 1
                self.disagreements += not c["parser_check"]["subtree_agrees"]
                self.newly_deferred += c["pre_parser_decision"]["status"] == "ALLOW" and status == "DEFER"
            if "casing_check" in c:
                self.casing_checked += 1
                self.casing_safe += c["casing_check"]["lexicon_safe"]
                self.casing_allowed += c["casing_check"]["lexicon_safe"] and status == "ALLOW"
                self.unsafe_reasons.update(reason for w in c["casing_check"]["words"] if not w["lexicon_safe"]
                                           for reason in (w["reason"] if isinstance(w["reason"], list) else [w["reason"]]))
            if c["family"] in self.family_states:
                self.family_states[c["family"]][status] += 1
            self.present_families.setdefault(c["family"], Counter())[status] += 1
            if self.positions_mode == "clause":
                self.position_states.setdefault(c["position"], Counter())[status] += 1
            if status == "ALLOW":
                record_allowed += 1
                export = {"schema": "qa_handoff", "id": export_id(r, c),
                          "input_index": r["input_index"], "source": r["source"],
                          "source_sha256": r["source_sha256"], "context": c["context"],
                          "question": r["source"]["question"],
                          "answers": c["answers"], "mapped_answers": c["mapped_answers"],
                          "character_map": c["character_map"], "capitalization_changes": c["capitalization_changes"],
                          "family": c["family"], "parser_check": c.get("parser_check", {}).get("mode", "none"),
                          "status": "AUTOMATIC_ALLOW_NOT_SEMANTICALLY_VERIFIED"}
                if "punctuation_changes" in c:
                    export["punctuation_changes"] = c["punctuation_changes"]
                self.allowed.write(export)
            if status in {"ALLOW", "DEFER"}:
                row = {"source_sha256": r["source_sha256"], "candidate_sha256": c["context_sha256"],
                       "source": r["source"], "transformed_context": c["context"], "transformed_answer": c["answer"],
                       "transformed_answers": c.get("mapped_answers"),
                       "automatic_status": status,
                       "automatic_reasons": c["decision"]["explanations"],
                       "baseline_status": c.get("pre_parser_decision", c["decision"])["status"],
                       "parser_check": c.get("parser_check"), "reviewer": None,
                       "source_qa_correct": None, "meaning_preserved": None, "grammar_acceptable": None,
                       "answer_correct": None, "verdict": None, "note": None}
                if self.extended:
                    # Several candidates per source: link each row to its export id, family rank and position.
                    row.update(candidate_id=export_id(r, c), family=c["family"])
                    row.update({k: c[k] for k in ("family_rank", "position", "casing_check") if k in c})
                self.sheet.write(row)
        self.with_allow += record_allowed > 0
        self.allowed_per_source[record_allowed] += 1
        self.within_duplicates += sum(p.get("duplicates", 0) for p in r.get("opportunities", {}).get("counts", {}).values())
        self.position_duplicates += r.get("opportunities", {}).get("positions", {}).get("duplicates", 0)

    def close(self, stopped=None):
        for writer in (self.run, self.allowed, self.sheet):
            writer.__exit__(None, None, None)
        if self.review_path is None:
            self.output.with_suffix(".review-template.unused.jsonl").unlink(missing_ok=True)
        # Same keys in the same order as the historical in-memory implementation.
        summary = {"input_records": self.total, "processed_records": self.processed,
                   "complete": self.total == self.processed, "source_states": dict(self.source_states),
                   "candidate_states": dict(self.candidate_states), "candidate_reasons": dict(self.candidate_reasons),
                   "independent_semantic_validation": False}
        summary["before_quality_checks"] = dict(self.before_quality)
        summary["before_parser_check"] = dict(self.before_parser)
        summary["parser_check"] = {"checked_candidates": self.checked, "disagreements": self.disagreements,
                                   "newly_deferred": self.newly_deferred}
        if self.casing == "lexicon":
            summary["casing_mode"] = "lexicon"
            # allowed_only_under_lexicon: strict casing would have deferred these; the stratum required by З16.
            summary["lexicon_casing"] = {"checked_candidates": self.casing_checked, "lexicon_safe": self.casing_safe,
                                         "allowed_only_under_lexicon": self.casing_allowed,
                                         "unsafe_reasons": dict(self.unsafe_reasons)}
        if tuple(self.families) != HISTORICAL_FAMILIES:
            summary["families"] = list(self.families)
            summary["family_candidate_states"] = {f: dict(self.family_states[f]) for f in self.families}
            summary["sources_with_allow"] = self.with_allow
        if self.candidates_mode == "all":
            summary["candidate_mode"] = "all"
            summary.setdefault("family_candidate_states",
                               {f: dict(self.present_families[f]) for f in sorted(self.present_families)})
            summary["sources_with_allow"] = self.with_allow
            summary["allowed_per_source"] = dict(sorted(self.allowed_per_source.items()))
            summary["within_source_duplicates"] = self.within_duplicates
        if self.positions_mode == "clause":
            summary["positions_mode"] = "clause"
            summary["position_candidate_states"] = {p: dict(self.position_states[p]) for p in sorted(self.position_states)}
            summary["sources_with_allow"] = self.with_allow
            summary["position_duplicates"] = self.position_duplicates
        if self.review_path is None:
            summary["review_template_preserved"] = True
        if self.parse_cache is not None:
            summary["parse_cache"] = self.parse_cache.stats()  # this process only; not recomputed on resume
        if stopped is not None:
            summary["stopped_by"] = stopped  # a budget stopped this invocation; continue with --resume
        write_atomic(self.output.with_suffix(".summary.json"), json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        return summary


def save_views(output, records, total, candidates_mode="first", positions_mode="start", families=HISTORICAL_FAMILIES,
               casing="strict", parse_cache=None):
    """Build all views from an iterable of records in one pass."""
    views = Views(output, total, candidates_mode, positions_mode, families, casing, parse_cache)
    for record in records:
        views.add(record)
    return views.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path, help="Raw QA JSONL or audit JSONL containing source")
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--input-format", choices=["auto", "jsonl", "squad"], default="auto")
    cli.add_argument("--source-reviews", nargs="*", default=[], type=Path)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--parser-check", choices=["none", "subtree"], default="none",
                     help="Optional UDPipe group-membership check; no semantic guarantee")
    cli.add_argument("--candidates", choices=["first", "all"], default="first",
                     help="first: historical one candidate per family; all: every movable group, deduplicated by text")
    cli.add_argument("--positions", choices=["start", "clause"], default="start",
                     help="start: historical insertion points; clause: also clause start and around the predicate block")
    cli.add_argument("--families", default=",".join(HISTORICAL_FAMILIES),
                     help="Comma-separated rule families; default: the two historical families")
    cli.add_argument("--casing", choices=["strict", "lexicon"], default="strict",
                     help="strict: historical casing deferral; lexicon: dictionary check may lift it (З12а)")
    cli.add_argument("--parse-cache", type=Path,
                     help="Directory of a persistent Natasha parse cache (e.g. .cache/parses); results are unchanged")
    cli.add_argument("--time-budget", type=float,
                     help="Stop before a new record once this invocation has run this many seconds (exit 75)")
    cli.add_argument("--max-memory", type=float,
                     help="Soft limit: stop before a new record once process memory reaches this many MB (exit 75)")
    cli.add_argument("--max-records", type=int, help="Maximum NEW records for this invocation")
    args = cli.parse_args()
    try:
        budget = Budget(args.time_budget, args.max_memory)  # the clock starts with the process work
    except ValueError as error:
        cli.error(str(error))
    if args.max_records is not None and args.max_records < 1:
        cli.error("--max-records must be positive")
    families = tuple(f.strip() for f in args.families.split(",") if f.strip())
    try:
        # A counting pass validates the whole input before a run is created; sources are then streamed.
        total = sum(1 for _ in iter_sources(args.input, args.input_format))
    except (ValueError, OSError) as error:
        cli.error(str(error))
    reviews = load_reviews(args.source_reviews)
    try:
        identity = fingerprint(args.input, args.source_reviews, args.parser_check, args.input_format, args.candidates,
                               args.positions, families, args.casing)
    except (ValueError, OSError, ImportError) as error:
        cli.error(str(error))
    run_hash = digest(canonical(identity))
    manifest = args.output.with_suffix(".manifest.json")
    checkpoints = args.output.with_suffix(".checkpoints")
    if args.resume:
        if not manifest.exists() or not checkpoints.is_dir():
            cli.error("No run to resume")
        if json.loads(manifest.read_text(encoding="utf8")) != identity:
            cli.error("Input, rules, reviews or environment changed; use a new output path")
    else:
        if args.output.exists() or manifest.exists() or checkpoints.exists():
            cli.error("Run exists; use --resume or a new output path")
        checkpoints.mkdir(parents=True)
        write_atomic(manifest, canonical(identity) + "\n")
    done = load_checkpoints(checkpoints, iter_sources(args.input, args.input_format), run_hash)
    parser, cache = None, None
    if args.parse_cache is not None:
        from nir1.generator import CachedParser
        from nir1.parse_cache import DiskParseCache, parse_fingerprint
        natasha = {p: identity["packages"][p] for p in ["natasha", "navec", "slovnet", "razdel", "numpy"]}
        models = {name: value for name, value in identity["models"].items() if not name.endswith(".udpipe")}
        cache = DiskParseCache(args.parse_cache, parse_fingerprint(natasha, models))
        parser = CachedParser(disk=cache)
    try:
        generator = Generator(source_reviews=reviews, parser=parser, parser_check=args.parser_check,
                              candidates=args.candidates, positions=args.positions, families=families, casing=args.casing)
    except ValueError as error:
        cli.error(str(error))
    stop = total if args.max_records is None else min(total, done + args.max_records)
    interrupted, stopped = False, None
    views = Views(args.output, total, args.candidates, args.positions, families, args.casing, cache)
    try:
        # Earlier invocations' records come from their checkpoints; new ones are added as they are produced.
        for record in itertools.islice(iter_checkpoints(checkpoints), done):
            views.add(record)
        pending = itertools.islice(iter_sources(args.input, args.input_format), done, stop)
        for index, source in enumerate(pending, done):
            stopped = budget.exceeded()
            if stopped is not None:
                stopped["new_records"] = index - done
                break
            record = generator.generate(source)
            record.update(input_index=index, run_sha256=run_hash)
            record["record_sha256"] = digest(canonical(record))
            write_atomic(checkpoints / f"{index:06d}.json", canonical(record) + "\n")
            views.add(record)
            print(f"[{index+1}/{total}] {record['decision']['status']}", flush=True)
    except KeyboardInterrupt:
        interrupted = True
        print("Interrupted; completed records are saved. Continue with --resume.", file=sys.stderr)
    finally:
        summary = views.close(stopped)
        print(canonical(summary))
    if interrupted:
        raise SystemExit(130)
    if stopped is not None:
        print(f"Stopped by {stopped['reason']} after {stopped['new_records']} new records; "
              "completed records are saved. Continue with --resume.", file=sys.stderr)
        raise SystemExit(75)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
