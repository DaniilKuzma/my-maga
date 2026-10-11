"""Fixes of the independent review of the project (REVIEW.md, 08.10.2026; PLAN_REVIEW_FIXES.md).

revise --path P --task T --reason R — record a code revision of P (relative to the project) in every manifest that
           freezes it: the manifests of semester 4, of NIR-2 and of its extension, of NIR-3 — those whose frozen code
           holds P, or whose code list holds it as a new file. The manifest of semester 4 is written first, so the
           entries of the earlier manifests always have their match there (scripts/nir4_protocol.py::
           earlier_manifest_problems). The core of NIR-1 does not change: a path frozen by the manifest of its main
           experiment, or under nir1/, is refused. A file of nir4/data/ (the demonstration corpus, its settings and
           reference — code for the test of the snapshot, scripts/nir4_snapshot.py::code_files, outside the code of the
           protocol) is recorded in the manifest of semester 4.
reference --task T — the reference of the demonstration run made again (scripts/nir4_install_check.py reference)
           after a change of the code of the stages (decision of the user 08.10.2026): the outputs of every stage must
           be byte for byte those of the former reference, else the former file is put back and the command stops; the
           new file is recorded by `revise` with the task and the stages whose code hash changed. --line-endings
           (Задача 4): the outputs of search and minimize may differ by line endings only (line_ending_check).
scan-r1-case [--output FILE] — REVIEW.md, finding 1 (Задача 3): every R1 move of the stored spaces of the protocol of
           NIR-3 (outputs/nir3/eval/runs/spaces/<corpus>/<index>.pkl.z, the moves of the source) and every move record of
           the R1 states of the records (states.jsonl, minimal_states.jsonl of NIR-3, of its dev runs, of the runs of
           semester 4, their twins and the equivalence run) checked for the sign of the defect: a case change of the move
           outside its window by the former formula (by the map only). Counts only -> outputs/nir4/review_fixes/
           r1_case_scan.json; no text is printed or written. --register adds the entry kind "correction", key
           "r1_case_window" to the addenda of the manifest of semester 4 with the counts and files_sha256 of the file
           (the test of the snapshot accepts a result file written after the snapshot by files_sha256 of an entry).
cache-legacy [--root R] [--register] — Задача 5: the directories of the prediction caches of the former layout (without
           the adapter in the path) under R/outputs: the cache (runner or oracle), reader, model, chunks and their
           composition, the revisions of the adapter that wrote them by the dates of the chunks (git and the code
           revisions), the basis of their equivalence with the current code; printed as a plan, with --register — the
           addenda entries cache_legacy (one per directory) and review_fix «prediction_cache_directory». Nothing is
           renamed or moved (decision of the user 08.10.2026).
documents --task T --reason R — Задача 13 (decision of the user 08.10.2026): after the snapshot the documents and the
           tests change only with an addenda entry of kind "documents" — one per task, with every document and test it
           changed (files_sha256) and the number of tests discovered; the test of the snapshot takes the last entry of
           a path recorded after its checked_at_utc.
definitions --task T --reason R — Задача 14: an addenda entry of kind "definitions" with the SHA-256 of
           research/method.md and research/NIR2.md; scripts/nir4_protocol.py verify compares them with the last one, so
           a definition changes only by a new entry with its reason.
reading-recheck [--output FILE] [--register] — Задача 18 (REVIEW.md, finding 10): В3, В4, В5 of NIR-2 and of its
           extension and Ц6 of NIR-3 read again by the corrected code (REFUTED; the small-events rule of Ц6) on the stored
           readings and records, against the registered words -> outputs/nir4/review_fixes/reading_recheck.json (verdict
           words and counts only); the conclusions and readings of NIR-2 and NIR-3 are not rewritten. --register adds the
           entry kind "correction", key "reading_vocabulary" with files_sha256 of the file.
c2-budget [--output FILE] [--register] — Задача 19 (REVIEW.md, finding 5): over the saved searches.jsonl of NIR-3
           (three corpora, the models of the protocol, R1 / P-base and R2 / P-wide) at the budgets 8, 16, 32, 64: the
           questions whose space exceeds the budget with equal records of S3 and S4, the room of the budget after the layer
           of depth 1 and its zero share; the equality of the aggregates S4 − S1 and S3 − S1 of outputs/nir3/reading.json
           -> outputs/nir4/review_fixes/c2_budget.json (counts only). --register adds the entry kind "correction", key
           "c2_budget_8". The verdict of Ц2 does not change.
equivalence-after-fixes [--run] [--register] — Задача 21: the equivalence run of Задача 6 of semester 4 (mbert_squad1,
           sberquad_val_eval, generate … minimize) by the corrected code in outputs/nir4/review_fixes/equivalence_run/
           (not in git), the loading of a model refused: every answer from the prediction cache; compared with the records of NIR-2 and
           NIR-3 by the logic of scripts/nir4_equivalence.py compare and with the run of Задача 6 (equal bytes or line
           endings only) -> outputs/nir4/review_fixes/equivalence_after_fixes.json. --register adds the entry kind
           "review_fix", key "equivalence_after_fixes". outputs/nir4/equivalence.json is not changed.
case-codes [--register] — Задача 24: the generator records of the equivalence run that differ from NIR-2 by the
           strict criterion «only the codes of the case rule», candidate by candidate and for the decision of the record
           -> outputs/nir4/review_fixes/equivalence_after_fixes_case_codes.json (equivalence_after_fixes.json is not
           changed); --register — the entry kind "correction", key "equivalence_case_codes".
c6-baseline [--register] — Задача 24: the events of the baseline side of Ц6, the verdict read again from them
           -> outputs/nir4/review_fixes/reading_recheck_c6_baseline.json (reading_recheck.json is not changed);
           --register — the entry kind "correction", key "c6_baseline_events".
Only paths, hashes and counts are printed.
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
from scripts import nir2_protocol, nir3_protocol, nir4_protocol  # noqa: E402
from scripts.audit_sberquad import digest  # noqa: E402

TASK = "Исправления по ревью"
# manifest -> its code list (a new file of the list is frozen by the manifest as well); semester 4 first
MANIFESTS = {"research/nir4_manifest.json": nir4_protocol.code_files,
             "research/nir2_manifest.json": nir2_protocol.code_files,
             "research/nir2_extension_manifest.json": nir2_protocol.code_files,
             "research/nir3_manifest.json": nir3_protocol.code_files}
NIR4_MANIFEST = "research/nir4_manifest.json"
NIR1_MANIFEST = "research/main_experiment_manifest.json"
CORE = ("nir1/", "scripts/generate_qa.py", "scripts/check_qa_export.py", "scripts/audit_sberquad.py")
SNAPSHOT_CODE = "nir4/data/"  # code for the test of the snapshot only: recorded in the manifest of semester 4
REFERENCE = "nir4/data/demo_reference.json"  # = scripts/nir4_install_check.py::REFERENCE (tested)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def freezing(path, root=ROOT):
    """The manifests under `root` that freeze `path`, in the order of MANIFESTS."""
    found = []
    for manifest, listed in MANIFESTS.items():
        file = Path(root) / manifest
        if file.exists() and (path in load(file)["frozen"]["code_sha256"] or path in listed()
                              or (manifest == NIR4_MANIFEST and path.startswith(SNAPSHOT_CODE))):
            found.append(manifest)
    return found


def revise(path, task, reason, root=ROOT):
    """The code revision of `path` (its current hash in the project) in every manifest under `root` that freezes it."""
    path = Path(path).as_posix()
    if path in load(Path(root) / NIR1_MANIFEST)["frozen"]["code_sha256"] or path.startswith(CORE):
        raise SystemExit(f"{path}: the core of NIR-1 does not change (PLAN_REVIEW_FIXES.md, rule 3)")
    if not (ROOT / path).is_file():
        raise SystemExit(f"{path}: no such file in the project")
    manifests = freezing(path, root)
    if not manifests:
        raise SystemExit(f"{path}: frozen by no manifest, there is no revision to record")
    entries = {m: nir3_protocol.revise(path, task, reason, manifest=Path(root) / m) for m in manifests}
    revised = {e["revised_sha256"] for e in entries.values()}
    return {"path": path, "revised_sha256": revised.pop(),
            "manifests": {m: {"frozen_sha256": e["frozen_sha256"]} for m, e in entries.items()}}


def compare_references(old, new):
    """(stages whose code changed: {stage: [files]}, outputs that differ: {stage: [files]}) of two references."""
    code, outputs = {}, {}
    for stage in sorted(set(old["stages"]) | set(new["stages"])):
        a, b = old["stages"].get(stage) or {}, new["stages"].get(stage) or {}
        for key, found in (("code", code), ("outputs", outputs)):
            x, y = a.get(key) or {}, b.get(key) or {}
            differ = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))
            if differ or (key == "outputs" and (not a or not b)):
                found[stage] = differ
    return code, outputs


LINE_ENDING_STAGES = ("search", "minimize")  # Задача 4: their appended JSONL were written with CRLF on Windows


def line_ending_check(old, new, files):
    """Задача 4 (decision of the user 08.10.2026): {output: how it equals the former one} for the outputs of
    LINE_ENDING_STAGES that differ from the former reference, `files` — {output: bytes of the new run}. An output is
    equal line by line when its bytes with CRLF for LF have the former hash ("line_endings"); a JSON output that holds
    the hash of such a file, when the hash of its CRLF form in its place gives the former hash ("hash_of_line_endings").
    Anything else -> ValueError."""
    _, differ = compare_references(old, new)
    if set(differ) - set(LINE_ENDING_STAGES):
        raise ValueError(f"outputs of other stages differ: {differ}")
    former = {path: value for stage in differ for path, value in old["stages"][stage]["outputs"].items()}
    found, swapped = {}, {}
    paths = [path for stage in differ for path in differ[stage]]
    for path in paths:
        crlf = files[path].replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        if digest(crlf) == former.get(path):
            found[path] = "line_endings"
            swapped[digest(files[path])] = digest(crlf)
    for path in paths:
        if path in found:
            continue
        text = files[path].decode("utf-8")
        for lf, crlf in swapped.items():
            text = text.replace(lf, crlf)
        if digest(text.encode("utf-8")) != former.get(path):
            raise ValueError(f"{path}: differs from the former reference by more than line endings")
        found[path] = "hash_of_line_endings"
    return found


def reference(task, line_endings=False):
    """The reference of the demonstration run made again, its outputs equal to the former ones (with line_endings: the
    outputs of search and minimize equal line by line, line_ending_check), recorded."""
    from scripts import nir4_install_check
    import tempfile
    path = ROOT / REFERENCE
    before = path.read_bytes()
    old = json.loads(before.decode("utf-8"))
    files = {}
    if line_endings:  # the bytes of the outputs: one more demonstration run, its records those of the new reference
        with tempfile.TemporaryDirectory(prefix="nir4-reference-") as temp:
            code_, output, _, records = nir4_install_check.demo_run(sys.executable, temp, Path(temp) / "demo.log")
            if code_:
                raise SystemExit(f"the demonstration run failed:\n{output[-2000:]}")
            files = {p: (Path(temp) / p).read_bytes() for stage in LINE_ENDING_STAGES
                     for p in records[stage]["outputs"]}
    nir4_install_check.make_reference()
    new = load(path)
    code, outputs = compare_references(old, new)
    equal = {}
    try:
        if old["settings_sha256"] != new["settings_sha256"]:
            raise ValueError("settings differ")
        if outputs and not line_endings:
            raise ValueError(str(outputs))
        if outputs:
            if any(digest(files[p]) != new["stages"][s]["outputs"][p] for s in LINE_ENDING_STAGES
                   for p in new["stages"][s]["outputs"]):
                raise ValueError("the second demonstration run gave other outputs")
            equal = line_ending_check(old, new, files)
    except ValueError as error:
        path.write_bytes(before)
        raise SystemExit(f"outputs of the demonstration differ from the former reference: {error}; "
                         "the former reference is put back")
    if not code:
        path.write_bytes(before)
        return {"reference": REFERENCE, "code_changed": {}, "recorded": False}
    changed = "; ".join(f"{stage}: {', '.join(files_)}" for stage, files_ in code.items())
    if equal:
        kinds = Counter(equal.values())
        outputs_text = (f"выходы этапов {', '.join(LINE_ENDING_STAGES)} отличаются только концами строк — "
                        f"{kinds['line_endings']} файлов равны прежним с CRLF вместо LF, "
                        f"{kinds['hash_of_line_endings']} JSON равны прежним с хешем CRLF-формы вместо хеша "
                        "LF-формы; выходы остальных этапов байт в байт равны прежнему эталону")
    else:
        outputs_text = f"выходы всех {len(new['stages'])} этапов байт в байт равны прежнему эталону"
    entry = revise(REFERENCE, task, f"{task}: эталон демонстрационного прогона снят заново после правки кода этапов "
                   f"(scripts/review_fixes.py reference); сменился хеш кода этапов — {changed}; {outputs_text}")
    return {"reference": REFERENCE, "code_changed": code, "outputs_equal": not equal, "line_endings": equal,
            "revised_sha256": entry["revised_sha256"], "manifests": list(entry["manifests"])}


# ---- Задача 3: the scan of the records for the defect of the window of R1 -------------------------------------------

SCAN = ROOT / "outputs/nir4/review_fixes/r1_case_scan.json"
SPACES = ROOT / "outputs/nir3/eval/runs/spaces"
STATE_FILES = ("states.jsonl", "minimal_states.jsonl")
STATE_ROOTS = ("outputs/nir3/eval/runs", "outputs/nir3/search/dev", "outputs/nir3/minimize/dev",
               "outputs/nir4/eval/runs", "outputs/nir4/eval/cli", "outputs/nir4/equivalence/run")


def former_window(move, source):
    """[L, R) of the source by nir3/chain.py::window before Задача 2: by the map only (None: the map is the identity)."""
    from nir3 import chain
    step = chain.positions_of(move["character_map"])
    delta = len(move["context"]) - len(source)
    left = [i for i in range(len(source)) if step.get(i) != i]
    right = [i for i in range(len(source)) if step.get(i) != i + delta]
    return (left[0], right[-1] + 1) if left else None


def move_affected(move, source):
    """A move of the source with a case change outside its former window (the sign of the defect)."""
    window_ = former_window(move, source)
    return window_ is not None and any(not window_[0] <= c["source_index"] < window_[1]
                                       for c in move["capitalization_changes"])


def record_affected(record):
    """(affected, start) of a move record of an R1 state written by the former code: its window in the coordinates of
    the text it was applied to starts at the first character its step moves (the former window starts at the first
    character the move moves), and has the length of the recorded window; a case record of the step outside it is the
    sign of the defect."""
    from nir3 import chain
    certificate = record["step_certificate"]
    step = chain.positions_of(certificate["character_map"])
    limit = max(step, default=-1) + 2
    at = next(p for p in range(limit + 1) if step.get(p) != p)
    if "window" not in record:  # records written before the window was recorded (the swaps, NIR-3 Задача 14в): the
        # case of a character that keeps its place changes only at the start of a sentence, left of the move
        return any(c["source_index"] < at for c in certificate["capitalization_changes"]), at
    begin, end = record["window"]
    return any(not at <= c["source_index"] < at + end - begin for c in certificate["capitalization_changes"]), at


def scan_spaces(corpus, directory=SPACES):
    """Counts of the R1 moves of the stored spaces of a corpus: per combination and distinct per question."""
    from scripts import nir3_eval  # noqa: F401  (the classes of the pickled spaces)
    import pickle
    import zlib
    by_combo, distinct, affected_distinct, questions = Counter(), 0, 0, 0
    affected_combo = Counter()
    for path in sorted((Path(directory) / corpus).glob("*.pkl.z"), key=lambda p: int(p.name.split(".")[0])):
        spaces_ = pickle.loads(zlib.decompress(path.read_bytes()))
        questions += 1
        seen = {}
        for key, space in spaces_.items():
            if space.mode != "R1":
                continue
            context = space.source["context"]
            for move in space.source_moves:
                if move.get("family") == "sentence_swap":
                    continue
                by_combo[key] += 1
                hit = move_affected(move, context)
                affected_combo[key] += hit
                seen[move["move_id"]] = seen.get(move["move_id"], False) or hit
        distinct += len(seen)
        affected_distinct += sum(seen.values())
    return {"kind": "spaces", "corpus": corpus, "questions": questions, "moves_by_combo": dict(sorted(by_combo.items())),
            "affected_by_combo": dict(sorted(affected_combo.items())), "distinct_moves": distinct,
            "affected_distinct_moves": affected_distinct}


def scan_states(path):
    """Counts of the R1 states of a file of exports and of their move records (swaps are not moves of a window)."""
    states = records = affected_records = affected_states = first_checked = first_mismatch = without_window = 0
    with open(path, encoding="utf8") as stream:
        for line in stream:
            if not line.strip():
                continue
            chain_ = json.loads(line)["chain"]
            if chain_["mode"] != "R1":
                continue
            states += 1
            hit_state, swapped = False, False
            for record in chain_["moves"]:
                if record.get("family") == "sentence_swap":
                    swapped = True
                    continue
                records += 1
                without_window += "window" not in record
                hit, at = record_affected(record)
                affected_records += hit
                hit_state = hit_state or hit
                if record["step"] == 1 and not swapped and "window" in record:  # applied to the source: the start is the recorded one
                    first_checked += 1
                    first_mismatch += at != record["window"][0]
            affected_states += hit_state
    return {"states": states, "move_records": records, "records_without_window": without_window,
            "affected_records": affected_records,
            "affected_states": affected_states, "first_steps_checked": first_checked,
            "first_steps_start_mismatch": first_mismatch}


def state_files(root=ROOT):
    found = []
    for base in STATE_ROOTS:
        for name in STATE_FILES:
            found += sorted((Path(root) / base).rglob(name))
    return [p for p in found if SPACES not in p.parents]


def scan_r1_case(output=SCAN, corpora=None):
    from nir3 import search  # noqa: F401
    corpora = corpora or sorted(p.name for p in SPACES.iterdir() if p.is_dir())
    spaces_ = [scan_spaces(c) for c in corpora]
    files = []
    for path in state_files():
        files.append({"kind": path.name.split(".")[0], "file": path.relative_to(ROOT).as_posix(), **scan_states(path)})
    totals = {"space_moves": sum(sum(s["moves_by_combo"].values()) for s in spaces_),
              "space_distinct_moves": sum(s["distinct_moves"] for s in spaces_),
              "space_affected_moves": sum(sum(s["affected_by_combo"].values()) for s in spaces_),
              "space_affected_distinct_moves": sum(s["affected_distinct_moves"] for s in spaces_),
              "state_files": len(files), "states": sum(f["states"] for f in files),
              "move_records": sum(f["move_records"] for f in files),
              "records_without_window": sum(f["records_without_window"] for f in files),
              "affected_records": sum(f["affected_records"] for f in files),
              "affected_states": sum(f["affected_states"] for f in files),
              "first_steps_start_mismatch": sum(f["first_steps_start_mismatch"] for f in files)}
    document = {"schema": "review_fixes_r1_case_scan", "task": "Задача 3", "written_at_utc": nir4_protocol.now(),
                "finding": "REVIEW.md, 1", "rule": former_window.__doc__ + " " + move_affected.__doc__,
                "records_rule": record_affected.__doc__, "spaces": spaces_, "state_files": files, "totals": totals}
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def register_scan(document, output=SCAN):
    """The addenda entry of the scan (kind "correction", key "r1_case_window") with the hash of its file."""
    path = Path(output).relative_to(ROOT).as_posix()
    totals = document["totals"]
    entry = {"kind": "correction", "key": "r1_case_window", "finding": "REVIEW.md, 1",
             "fix": "nir3/chain.py (Задача 2): the window of an R1 move holds a character that keeps its place but "
                    "changes; a change outside the window is refused; one R1 move equals the single-step test",
             "scan": "scripts/review_fixes.py scan-r1-case: the sign of the defect — a case change of an R1 move "
                     "outside its window by the former formula (by the map only)",
             "space_distinct_moves": totals["space_distinct_moves"], "space_moves": totals["space_moves"],
             "space_affected_moves": totals["space_affected_moves"], "states": totals["states"],
             "move_records": totals["move_records"], "affected_states": totals["affected_states"],
             "affected_records": totals["affected_records"],
             "conclusion": "no record of NIR-3 and of semester 4 is affected; their verdicts do not change"
             if not (totals["space_affected_moves"] or totals["affected_records"]) else "records affected",
             "file": path, "files_sha256": {path: digest(Path(output).read_bytes())}}
    return nir4_protocol.add_addenda([entry], f"{TASK}, Задача 3")


# ---- Задача 5: the legacy directories of the prediction caches ---------------------------------------------------

# Why the revisions that wrote a legacy directory are taken as equivalent to the current adapter code (judgements of
# the assistant from the diffs, independent: false; a model is not run to check them, PLAN_REVIEW_FIXES.md rule 6).
EQUIVALENCE = {
    ("nir3/adapter.py", "9732267f"): "commit 7b9ce8d (NIR-3, Задача 11) splits Reader.predict into logits and "
        "predict_with_signal: the windows (encode), best_span, the best window, the abstention score at CLS and "
        "models.choose are the same expressions; predict returns the same answers without the signal",
    ("nir2/models.py", "f52f68a4"): "the revision of NIR-2 Задача 21 adds the registry TRAINED (mdeberta_ctrl) and "
        "spec_of / model_dir / download for trained models; Reader, its windows, choose and scripts/qa_pilot.py::"
        "best_span (unchanged since 27.09.2026) are not touched",
    ("nir2/models.py", None): "chunks written before the first commit of nir2/models.py (28.09.2026 08:18 UTC): the "
        "code that wrote them is not kept in git, their equivalence is not established; scripts/qa_pilot.py::best_span "
        "of that time is the current one; their answers (773 keys of mbert_squad1) feed only the development check "
        "outputs/nir2/runs/task4_check/dev_sources_mbert (dev part, NIR-2 Задача 4), no record of a protocol",
}


def git_history(path):
    """[(since UTC, content SHA-256, source)] of a file: its commits and the code revisions of the manifests; a
    content takes the earliest moment any of them shows it."""
    import subprocess
    from datetime import datetime, timezone
    since = {}
    log = subprocess.run(["git", "-C", str(ROOT), "log", "--format=%H %ct", "--", path], capture_output=True,
                         text=True, encoding="utf-8").stdout.split()
    for commit, stamp in zip(log[::2], log[1::2]):
        data = subprocess.run(["git", "-C", str(ROOT), "show", f"{commit}:{path}"], capture_output=True).stdout
        moment = datetime.fromtimestamp(int(stamp), timezone.utc)
        value = digest(data)
        if value not in since or moment < since[value][0]:
            since[value] = (moment, f"commit {commit[:7]}")
    for manifest in MANIFESTS:
        for entry in load(ROOT / manifest)["addenda"]:
            if entry.get("kind") == "code_revision" and entry["path"] == path:
                moment = datetime.fromisoformat(entry["recorded_at_utc"])
                if entry["revised_sha256"] not in since or moment < since[entry["revised_sha256"]][0]:
                    since[entry["revised_sha256"]] = (moment, f"code_revision {Path(manifest).name}")
    return sorted((moment, value, source) for value, (moment, source) in since.items())


def classify(model, name):
    """(cache, reader, adapter file) of a directory <root>/<model>/<name> of the former layout, or None."""
    from nir2 import models
    from nir3 import adapter, oracle as nir3_oracle
    from nir4 import registry
    from scripts.audit_sberquad import canonical
    if name == models.settings_sha256()[:16]:
        return "runner", "nir2", "nir2/models.py"
    if name == adapter.settings_sha256()[:16]:
        return "runner", "nir3", "nir3/adapter.py"
    if name == registry.stub_settings_sha256()[:16]:
        return "runner", "stub", None
    try:
        identity = registry.oracle_identity(model)
    except Exception:  # a model the registry of the complex does not hold (the copies of the control model)
        try:
            identity = nir3_oracle.identity_of(model)
        except Exception:
            return None
    if name == digest(canonical(identity))[:16]:
        return ("oracle", "stub", None) if identity["model"] == "stub" else ("oracle", "nir3", "nir3/adapter.py")
    return None


def legacy_directories(root=ROOT):
    """The directories <cache root>/<model>/<name> under root/outputs that hold chunk files directly, with their
    classification (None: not of the former layout — a directory of the new one or unknown)."""
    found = []
    for chunk in sorted((Path(root) / "outputs").rglob("chunk-*.jsonl")):
        directory = chunk.parent
        if found and found[-1][0] == directory:
            continue
        found.append((directory, classify(directory.parent.name, directory.name)))
    return found


def legacy_entry(directory, kind, root=ROOT):
    """The addenda entry cache_legacy of a directory: path, model, reader, chunks and their composition, the revisions
    that wrote the chunks by their dates, the current adapter and the basis of the equivalence."""
    from datetime import datetime, timezone
    from nir2 import runner
    cache, reader, adapter_file = kind
    _, hashes = runner.read_chunks(directory)
    moments = sorted(datetime.fromtimestamp((Path(directory) / n).stat().st_mtime, timezone.utc) for n in hashes)
    current = digest((ROOT / adapter_file).read_bytes()) if adapter_file else "stub"
    written, basis = [], []
    if adapter_file:
        history = git_history(adapter_file)
        periods = Counter()
        for moment in moments:
            earlier = [h for h in history if h[0] <= moment]
            periods[(earlier[-1][1], earlier[-1][2]) if earlier else (None, "before the first record of the file")] += 1
        for (value, source), count in sorted(periods.items(), key=lambda x: str(x[0][0])):
            since = next((h[0].isoformat() for h in history if h[1] == value), None)
            written.append({"adapter_sha256": value, "since_utc": since, "source": source, "chunks": count})
            if value != current:
                basis.append(EQUIVALENCE.get((adapter_file, value[:8] if value else None),
                                             "no basis recorded: the directory should not be read"))
    else:
        written.append({"adapter_sha256": "stub", "chunks": len(hashes)})
    path = runner.shown(directory)
    return {"kind": runner.LEGACY_KIND, "key": path, "path": path, "model": Path(directory).parent.name,
            "cache": cache, "reader": reader, "adapter_file": adapter_file, "current_adapter_sha256": current,
            "chunks": len(hashes), "composition_sha256": runner.composition_sha256(hashes),
            "first_chunk_utc": moments[0].isoformat(timespec="seconds"),
            "last_chunk_utc": moments[-1].isoformat(timespec="seconds"),
            "written_by": written, "same_as_current": not basis,
            "equivalence": basis or ["written by the current adapter code"], "independent": False,
            "rule": "read only while path, chunk count and composition are those of this entry; new chunks go to the "
                    "directory of the current adapter (PLAN_REVIEW_FIXES.md, Задача 5; decision of the user "
                    "08.10.2026)"}


def cache_legacy(root=ROOT, register=False):
    """The entries cache_legacy of every legacy directory under root; with register — into the addenda."""
    plan, unknown = [], []
    for directory, kind in legacy_directories(root):
        if kind is None:
            parent = directory.parent
            if parent.parent and classify(parent.parent.name, parent.name):
                continue  # <model>/<settings>/<adapter>: a runner directory of the new layout
            unknown.append(directory.as_posix())
            continue
        plan.append(legacy_entry(directory, kind, root))
    if register:
        if unknown:
            raise SystemExit(f"directories of an unknown layout: {unknown}")
        added = nir4_protocol.add_addenda(plan, f"{TASK}, Задача 5")
        summary = {"kind": "review_fix", "key": "prediction_cache_directory", "finding": "REVIEW.md, 4",
                   "rule": "nir2/runner.py::Cache — <cache>/<model>/<settings[:16]>/<adapter[:8]>; nir3/oracle.py::"
                           "Oracle — <cache>/<model>/<SHA-256(identity + adapter_sha256)[:16]>; the keys of the entries "
                           "do not change; a directory of the former layout is read only by its entry cache_legacy",
                   "decision": "of the user 08.10.2026: the legacy directories are neither renamed nor split",
                   "directories": len(plan),
                   "by_cache": dict(Counter(f"{e['cache']}|{e['reader']}" for e in plan)),
                   "not_of_the_current_adapter": sorted(e["path"] for e in plan if not e["same_as_current"]),
                   "chunks": sum(e["chunks"] for e in plan)}
        added += nir4_protocol.add_addenda([summary], f"{TASK}, Задача 5")
        return {"registered": len(added), "unknown": unknown}
    return {"plan": [{k: e[k] for k in ("path", "cache", "reader", "chunks", "written_by", "same_as_current")}
                     for e in plan], "unknown": unknown}


# ---- Задача 18: the reading rules recomputed by the corrected code ----------------------------------------------

RECHECK = ROOT / "outputs/nir4/review_fixes/reading_recheck.json"


def recheck_nir2():
    """В3, В4, В5 of the main experiment of NIR-2 and of its extension: the words of the registered conclusions
    against the corrected mapping (one_sided, defer_rule, summary_of) of the same stored readings."""
    from nir2 import extension_reading as er
    from scripts import nir2_eval as ev, nir2_extension as ext
    rows = []

    def row(part, question, where, interval, was, now):
        rows.append({"part": part, "question": question, "where": where, "interval": interval, "was": was,
                     "now": now, "same": was == now})

    words = json.loads((ev.OUTPUT / "conclusions.json").read_text(encoding="utf8"))["questions"]
    fa = json.loads((ev.OUTPUT / "false_alarms.json").read_text(encoding="utf8"))["corpora"]
    read = json.loads((ev.OUTPUT / "reading.json").read_text(encoding="utf8"))["corpora"]
    for corpus in fa:
        for key, field in (("allow_vs_B", "B3_allow_vs_B"), ("guards", "B3_guards")):
            interval = fa[corpus]["reading"][field]["verdict"]
            row("nir2", "B3", f"{corpus}: {key}", interval, words["B3"][corpus][key], ev.one_sided(interval))
        interval = fa[corpus]["reading"]["B5_defer_vs_allow"]["verdict"]
        row("nir2", "B5", corpus, interval, words["B5"][corpus]["verdict"], ev.defer_rule(interval))
    for corpus in read:
        for model, t in read[corpus]["B4"]["models"].items():
            interval = t["most_frequent"]["verdict"]
            row("nir2", "B4", f"{corpus}: {model}", interval, words["B4"][corpus]["models"][model]["verdict"],
                ev.one_sided(interval))
    main = ev.MAIN
    row("nir2", "B3", "question: allow_vs_B", None, words["B3"]["verdict"]["allow_vs_B"],
        ev.one_sided(fa[main]["reading"]["B3_allow_vs_B"]["verdict"]))
    row("nir2", "B3", "question: guards", None, words["B3"]["verdict"]["guards"],
        ev.one_sided(fa[main]["reading"]["B3_guards"]["verdict"]))
    row("nir2", "B4", "question", None, words["B4"]["verdict"],
        ev.summary_of([ev.one_sided(t["most_frequent"]["verdict"]) for t in read[main]["B4"]["models"].values()]))
    row("nir2", "B5", "question", None, words["B5"]["verdict"],
        ev.defer_rule(fa[main]["reading"]["B5_defer_vs_allow"]["verdict"]))

    words = json.loads(ext.CONCLUSIONS.read_text(encoding="utf8"))["questions"]
    f = json.loads(ext.FALSE_ALARMS.read_text(encoding="utf8"))[er.E]
    e = json.loads(ext.READING.read_text(encoding="utf8"))[er.E]
    interval = f["reading"]["B3_allow_vs_B"]["verdict"]
    row("extension", "B3", er.E, interval, words["B3"]["verdict"], er.one_sided(interval))
    per = {}
    for model, t in e["B4"]["models"].items():
        interval = t["most_frequent"]["verdict"]
        per[model] = er.one_sided(interval)
        row("extension", "B4", f"{er.E}: {model}", interval, words["B4"]["models"][model]["verdict"], per[model])
    row("extension", "B4", "question", None, words["B4"]["verdict"], er.summary_of(list(per.values())))
    interval = f["reading"]["B5_defer_vs_allow"]["verdict"]
    row("extension", "B5", er.E, interval, words["B5"]["verdict"], er.defer_rule(interval))
    return rows


def recheck_c6(corpora=None):
    """Ц6 of NIR-3: the verdicts of outputs/nir3/reading.json against read_c6 of the corrected code on the same
    records (the runs are read, nothing is written); the difference and its interval must be the stored ones."""
    from scripts import nir3_eval as ev
    stored = json.loads((ROOT / "outputs/nir3/reading.json").read_text(encoding="utf8"))
    rows, combos = [], (ev.SETTINGS["main_combo"], ev.SETTINGS["second_combo"])
    for corpus in corpora or ev.EVAL:
        data = ev.corpus_data(corpus)
        for combo in combos:
            was, now = stored["corpora"][corpus]["c6"][combo], ev.read_c6(data, combo)
            for model, entry in now["per_model"].items():
                old = was["per_model"][model]
                rows.append({"corpus": corpus, "combo": combo, "model": model, "pairs": entry["pairs"],
                             "transfers": entry.get("transfers"), "was": old["verdict"], "now": entry["verdict"],
                             "same": old["verdict"] == entry["verdict"],
                             "same_difference": old.get("difference") == entry.get("difference")})
            rows.append({"corpus": corpus, "combo": combo, "model": "corpus", "was": was["corpus_verdict"],
                         "now": now["corpus_verdict"], "same": was["corpus_verdict"] == now["corpus_verdict"]})
    return rows


def reading_recheck(output=RECHECK, corpora=None):
    """The table «was / now» of Задача 18 -> output (verdict words and counts only, no text)."""
    nir2 = recheck_nir2()
    c6 = recheck_c6(corpora)
    rows = nir2 + c6
    document = {"schema": "review_fixes_reading_recheck", "task": "Задача 18", "written_at_utc": nir4_protocol.now(),
                "finding": "REVIEW.md, 10",
                "rules": {"one_sided, defer_rule": "below_0 -> «опровергнуто» (nir2_protocol.md §8, nir2_extension_"
                                                   "protocol.md §8); before: «не подтверждено»",
                          "read_c6": "the small-events rule through nir3/reading.py::share_verdict (nir3_protocol.md "
                                     "§8); before: «few_events» whenever the transfers had fewer than 5 events, the "
                                     "baseline side unchecked"},
                "written_records_untouched": ["outputs/nir2/eval/conclusions.json",
                                              "outputs/nir2/extension/conclusions.json", "outputs/nir3/reading.json"],
                "nir2": nir2, "c6": c6,
                "totals": {"rows": len(rows), "changed": sum(not r["same"] for r in rows),
                           "c6_difference_changed": sum(not r.get("same_difference", True) for r in c6)}}
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def register_recheck(document, output=RECHECK):
    """The addenda entry kind "correction", key "reading_vocabulary" with the totals and the hash of the file."""
    path = Path(output).relative_to(ROOT).as_posix()
    totals = document["totals"]
    entry = {"kind": "correction", "key": "reading_vocabulary", "finding": "REVIEW.md, 10",
             "fix": "scripts/nir2_eval.py, nir2/extension_reading.py: REFUTED for an interval below 0 in one_sided and "
                    "defer_rule; scripts/nir3_eval.py::read_c6: the small-events rule through share_verdict",
             "recheck": "scripts/review_fixes.py reading-recheck: the registered words against the corrected code on "
                        "the stored readings and records, nothing of NIR-2 and NIR-3 rewritten",
             **totals, "conclusion": "the verdicts of NIR-2, of its extension and of NIR-3 do not change"
             if not totals["changed"] and not totals["c6_difference_changed"] else "verdicts changed",
             "b4": "В4 has no majority rule in the protocols (nir2_protocol.md §8, nir2_extension_protocol.md §8): its "
                   "summary over the models is descriptive",
             "file": path, "files_sha256": {path: digest(Path(output).read_bytes())}}
    return nir4_protocol.add_addenda([entry], f"{TASK}, Задача 18")


# ---- Задача 19: the structural remark to Ц2 -----------------------------------------------------------------------

C2_BUDGET = ROOT / "outputs/nir4/review_fixes/c2_budget.json"
DIRECTED = ("S3", "S4")


def directed_records(path, combos):
    """{strategy: {combo: {index: (queries, [(query_index, state_id)])}}} of the searched questions of S3 and S4 in a
    searches.jsonl (the run of the largest budget: a smaller budget is its prefix)."""
    found = {s: {c: {} for c in combos} for s in DIRECTED}
    with open(path, encoding="utf8") as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            combo = f"{r['mode']}|{r['profile']}"
            if r["strategy"] in DIRECTED and combo in combos and r["searched"]:
                found[r["strategy"]][combo][r["input_index"]] = (
                    r["queries"], sorted((v["query_index"], v["state_id"]) for v in r["violations"]))
    return found


def same_at(a, b, budget, states=True):
    """Two records equal at a budget: the queries spent within it and the violations queried within it (their query
    indices and states; with states=False the query indices only, as the replica of REVIEW.md, finding 5)."""
    def cut(run):
        return min(run[0], budget), [v if states else v[0] for v in run[1] if v[0] <= budget]
    return cut(a) == cut(b)


def budget_counts(s3, s4, layers, budgets):
    """Per budget, over the questions searched by S3 and S4 whose space S(D) has more states than the budget: how many
    have S3 and S4 records equal at it, and the room of the budget after the layer of depth 1 (S3 and S4 first query
    every state of depth 1: the room is B − |S(1)|, at least 0)."""
    out = {}
    for budget in budgets:
        over = sorted(i for i in s3 if i in s4 and sum(layers[i]) > budget)
        same = sum(same_at(s3[i], s4[i], budget) for i in over)
        same_q = sum(same_at(s3[i], s4[i], budget, states=False) for i in over)
        rooms = [max(0, budget - layers[i][0]) for i in over]
        out[str(budget)] = {"over_budget": len(over), "s3_equals_s4": same,
                            "s3_equals_s4_share": round(same / len(over), 4) if over else None,
                            "s3_equals_s4_by_query_index": same_q,
                            "room_mean": round(sum(rooms) / len(rooms), 4) if rooms else None,
                            "room_zero": sum(r == 0 for r in rooms),
                            "room_zero_share": round(sum(r == 0 for r in rooms) / len(rooms), 4) if rooms else None}
    return out


def c2_budget(output=C2_BUDGET, corpora=None):
    """Задача 19 (REVIEW.md, finding 5): counts of the saved searches of NIR-3 at the budgets of the protocol and the
    equality of the aggregates S4 − S1 and S3 − S1 of outputs/nir3/reading.json -> output (counts only)."""
    from scripts import nir3_eval as ev
    combos = (ev.SETTINGS["main_combo"], ev.SETTINGS["second_combo"])
    stored = json.loads((ROOT / "outputs/nir3/reading.json").read_text(encoding="utf8"))
    parts = []
    for corpus in corpora or ev.EVAL:
        layers = {r["input_index"]: {c: r["combos"][c]["layers"] for c in combos}
                  for r in ev.done_of(ev.OUTPUT / "spaces" / f"{corpus}.jsonl").values()}
        for model in ev.SETTINGS["corpora"][corpus]["models"]:
            found = directed_records(ev.RUNS / corpus / model / "searches.jsonl", combos)
            for combo in combos:
                parts.append({"corpus": corpus, "model": model, "combo": combo,
                              "budgets": budget_counts(found["S3"][combo], found["S4"][combo],
                                                       {i: v[combo] for i, v in layers.items()}, ev.BUDGETS)})
    aggregates = []
    for corpus in corpora or ev.EVAL:
        for combo in combos:
            comparisons = stored["corpora"][corpus]["c2"][combo]["comparisons"]
            for budget in ev.BUDGETS:
                equal, models_ = 0, 0
                for model, entry in comparisons["S4 - S1"]["per_model"].items():
                    a = entry["budgets"][str(budget)]["over_budget"]["difference"]
                    b = comparisons["S3 - S1"]["per_model"][model]["budgets"][str(budget)]["over_budget"]["difference"]
                    models_ += 1
                    equal += a == b
                aggregates.append({"corpus": corpus, "combo": combo, "budget": budget, "models": models_,
                                   "s4_minus_s1_equals_s3_minus_s1": equal})
    document = {"schema": "review_fixes_c2_budget", "task": "Задача 19", "written_at_utc": nir4_protocol.now(),
                "finding": "REVIEW.md, 5", "budget_of_c2": ev.SETTINGS["reading"]["c2_budget"],
                "rules": {"same_at": same_at.__doc__, "budget_counts": budget_counts.__doc__,
                          "aggregates": "the difference (value and ci95) of S4 − S1 and of S3 − S1 at a budget, per "
                                        "model, in outputs/nir3/reading.json"},
                "per_model": parts, "aggregates": aggregates}
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def c2_summary(document, budget=8):
    """{corpus|combo: ranges over the models at a budget} of a c2_budget document."""
    out = {}
    for part in document["per_model"]:
        entry = part["budgets"][str(budget)]
        key = f"{part['corpus']}|{part['combo']}"
        out.setdefault(key, {"share": [], "room_mean": [], "room_zero_share": []})
        for field, name in (("s3_equals_s4_share", "share"), ("room_mean", "room_mean"),
                            ("room_zero_share", "room_zero_share")):
            out[key][name].append(entry[field])
    ranges = {k: {n: [min(v), max(v)] for n, v in fields.items()} for k, fields in out.items()}
    for item in document["aggregates"]:
        if item["budget"] == budget:
            ranges[f"{item['corpus']}|{item['combo']}"]["aggregates_equal"] = [item["s4_minus_s1_equals_s3_minus_s1"],
                                                                              item["models"]]
    return ranges


def register_c2(document, output=C2_BUDGET):
    """The addenda entry kind "correction", key "c2_budget_8" with the ranges at B = 8 and the hash of the file."""
    path = Path(output).relative_to(ROOT).as_posix()
    entry = {"kind": "correction", "key": "c2_budget_8", "finding": "REVIEW.md, 5",
             "remark": "at the budget of Ц2 (B = 8) S3 and S4 query the layer of depth 1 first and have little room to "
                       "be directed: their records are equal on most questions whose space exceeds the budget, and the "
                       "two comparisons of the protocol (S4 − S1, S3 − S1) nearly coincide; «the directed strategies are "
                       "not better than the random one» holds for this budget",
             "verdict": "Ц2 does not change", "budget_8": c2_summary(document, 8),
             "budget_16": c2_summary(document, 16),
             "file": path, "files_sha256": {path: digest(Path(output).read_bytes())}}
    return nir4_protocol.add_addenda([entry], f"{TASK}, Задача 19")


# ---- Задача 21: the equivalence of Задача 6 of semester 4 on the corrected engine --------------------------------

EQUIVALENCE_AFTER = ROOT / "outputs/nir4/review_fixes/equivalence_after_fixes.json"
EQUIVALENCE_RUN = "outputs/nir4/review_fixes/equivalence_run"  # the run directory, not in git (.gitignore)
FORMER_RUN = ROOT / "outputs/nir4/equivalence/run"
EQUIVALENCE_STAGES = ("generate", "test", "search", "minimize")


def equivalence_settings():
    """The settings of Задача 6 (scripts/nir4_equivalence.py::SETTINGS) with the new run directory; the prediction cache
    is the same: its directories of the former layout are read by their entries cache_legacy (Задача 5)."""
    from scripts import nir4_equivalence as eq
    from nir4 import settings
    return settings.normalize({**eq.SETTINGS, "output": EQUIVALENCE_RUN})


class ModelNeeded(SystemExit):
    pass


def refuse_model(*args, **kwargs):
    raise ModelNeeded("an answer is missing from the prediction cache: the model would be loaded — stopped "
                      "(PLAN_REVIEW_FIXES.md, rule 6)")


def run_equivalence():
    """The stages generate … minimize of the equivalence run; every answer must come from the prediction cache: the
    loading of a model (nir4/registry.py::make_reader, the only way the stages load one) is refused, so a missing answer
    stops the stage (PLAN_REVIEW_FIXES.md, rule 6). The card stays visible: the stage test records its name (device_info)
    as in Задача 6 without loading a model."""
    from nir4 import pipeline, registry
    registry.make_reader = refuse_model
    target = pipeline.Run(equivalence_settings()).open()
    done = {}
    for name in EQUIVALENCE_STAGES:
        manifest = pipeline.STAGES[name](target)
        done[name] = manifest["status"]
        print(f"{name}: {manifest['status']} {manifest['seconds']} с", flush=True)
        if manifest["status"] != "complete":
            raise SystemExit(f"the stage {name} is not complete")
    return done


def inside(path, stage):
    """The path of an output inside its run directory: from the directory of its stage on."""
    parts = Path(path).parts
    return Path(*parts[len(parts) - 1 - parts[::-1].index(stage):]).as_posix()


def against_former_run(directory, former=FORMER_RUN):
    """{stage: {output: how it equals the output of the run of Задача 6}} — "bytes", "line_endings" (equal with CRLF
    for LF, Задача 4) or "differs"; and the stages whose code hash changed."""
    outputs, code = {}, {}
    for stage in EQUIVALENCE_STAGES:
        ours = json.loads((directory / stage / "stage.json").read_text(encoding="utf8"))
        theirs = json.loads((former / stage / "stage.json").read_text(encoding="utf8"))
        code[stage] = sorted(p for p in set(ours["code"]) | set(theirs["code"])
                             if ours["code"].get(p) != theirs["code"].get(p))
        outputs[stage] = {}
        # the outputs are named by their path in the project, the run directory included: matched by the path inside
        # the run directory
        former_by = {inside(p, stage): v for p, v in theirs["outputs"].items()}
        for path, value in sorted(ours["outputs"].items()):
            path = inside(path, stage)
            former_value = former_by.get(path)
            if value == former_value:
                outputs[stage][path] = "bytes"
                continue
            data = (directory / path).read_bytes() if (directory / path).is_file() else None
            crlf = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n") if data is not None else None
            outputs[stage][path] = "line_endings" if crlf is not None and digest(crlf) == former_value else "differs"
    return outputs, code


LINE_ENDING_OUTPUTS = ("search/searches.jsonl", "minimize/minimizations.jsonl")  # appended with CRLF before Задача 4
STAGE_TIMES = ("started_utc", "finished_utc", "seconds")
ALLOWED_STAGE_FIELDS = ("code", "cache_directory")  # decision of the user 08.10.2026


def against_pre_review(directory, other):
    """The run of the corrected code against the same run of the code before the review fixes (decision of the user
    08.10.2026): every output of every stage byte for byte equal, except the appended JSONL of the former code with
    CRLF (Задача 4) and the hashes of them; stage.json equal except the times, the code hashes and cache_directory.
    -> {"outputs": {stage: {output: how}}, "stage_fields": {stage: [fields that differ otherwise]}, "equal": bool}."""
    outputs, fields, swapped = {}, {}, {}
    for stage in EQUIVALENCE_STAGES:
        ours = json.loads((directory / stage / "stage.json").read_text(encoding="utf8"))
        outputs[stage] = {}
        for path in sorted(ours["outputs"]):
            name = inside(path, stage)
            a, b = (directory / name).read_bytes(), (other / name).read_bytes()
            if a == b:
                outputs[stage][name] = "bytes"
            elif name in LINE_ENDING_OUTPUTS and a.replace(b"\n", b"\r\n") == b and b"\r\n" not in a:
                outputs[stage][name] = "line_endings"
                swapped[digest(a)] = digest(b)
            else:
                outputs[stage][name] = "differs"
    for stage in EQUIVALENCE_STAGES:  # the hashes of the CRLF files, where an output or a stage.json names them
        for name, how in outputs[stage].items():
            if how == "differs":
                text = (directory / name).read_text(encoding="utf8")
                for new, old in swapped.items():
                    text = text.replace(new, old)
                if text.encode("utf8") == (other / name).read_bytes():
                    outputs[stage][name] = "hash_of_line_endings"
                    # its own hash, named by stage.json, follows the line endings too
                    swapped[digest((directory / name).read_bytes())] = digest((other / name).read_bytes())

    def normalized(document):
        text = json.dumps({k: v for k, v in document.items() if k not in STAGE_TIMES + ALLOWED_STAGE_FIELDS},
                          sort_keys=True, ensure_ascii=False)
        for new, old in swapped.items():
            text = text.replace(new, old)
        return json.loads(text)
    for stage in EQUIVALENCE_STAGES:
        ours = normalized(json.loads((directory / stage / "stage.json").read_text(encoding="utf8")))
        theirs = normalized(json.loads((other / stage / "stage.json").read_text(encoding="utf8")))
        from scripts import nir4_equivalence as eq
        fields[stage] = eq.differing_fields(ours, theirs)
    equal = all(how != "differs" for items in outputs.values() for how in items.values()) and \
        not any(fields.values())
    return {"outputs": outputs, "stage_fields": fields, "equal": equal,
            "allowed": "the code hashes and cache_directory of stage.json, the times; the CRLF of "
                       f"{', '.join(LINE_ENDING_OUTPUTS)} of the former code and the hashes of these files"}


CASE_CODES = {"capitalization_conflict", "uncertain_capital", "uncertain_lowercase"}  # method.md §17


def recase_breakdown(directory):
    """The generator records of the run that differ from those of NIR-2: the reason codes added and removed, the
    decisions that changed, and how many records change a code of the case rule (method.md §17, the patch
    recase_2026_10_05 of the core, semester 4 Задача 8) — such a record is explained by the patch."""
    from scripts import nir4_equivalence as eq

    def records(path):
        return {json.loads(line)["input_index"]: json.loads(line) for line in eq.lines_of(path)}
    ours, theirs = records(directory / "generate/run.jsonl"), records(eq.NIR2["generator"] / "run.jsonl")
    added, removed, statuses, explained, differing = Counter(), Counter(), Counter(), 0, 0
    for index in sorted(set(ours) & set(theirs)):
        a = {k: v for k, v in ours[index].items() if k not in eq.CODE_FIELDS}
        b = {k: v for k, v in theirs[index].items() if k not in eq.CODE_FIELDS}
        if a == b:
            continue
        differing += 1

        def codes(record):
            return Counter(c for candidate in record.get("candidates", [])
                           for c in candidate.get("decision", {}).get("reason_codes", [])) + \
                Counter(record["decision"].get("reason_codes", []))
        plus, minus = codes(a) - codes(b), codes(b) - codes(a)
        added.update(plus)
        removed.update(minus)
        if a["decision"].get("status") != b["decision"].get("status"):
            statuses[f"{b['decision'].get('status')} -> {a['decision'].get('status')}"] += 1
        explained += bool((set(plus) | set(minus)) & CASE_CODES)
    return {"differing_records": differing, "explained_by_the_case_rule": explained,
            "codes_added": dict(added.most_common()), "codes_removed": dict(removed.most_common()),
            "decisions_changed": dict(statuses), "case_codes": sorted(CASE_CODES),
            "patch": "recase_2026_10_05 (post_freeze_patches of research/main_experiment_manifest.json, semester 4 "
                     "Задача 8): after the run of Задача 6 on the untouched core"}


PRE_REVIEW_COMMIT = "7e1d7d1"  # HEAD of the review (REVIEW.md): semester 4 complete, the core with recase_2026_10_05


def pre_review_calls(other):
    """The model calls of the stages of the run of the code before the review (stage.json counts, run.json)."""
    test = json.loads((other / "test/run/run.json").read_text(encoding="utf8"))
    return {"test": sum(i["model_calls"] for i in test["invocations"]),
            **{s: json.loads((other / s / "stage.json").read_text(encoding="utf8"))["counts"]["model_calls"]
               for s in ("search", "minimize")}}


def equivalence_after_fixes(pre_review, output=EQUIVALENCE_AFTER):
    """Задача 21 (decision of the user 08.10.2026): the run of the corrected code against (1) the records of NIR-2 and
    NIR-3 by the logic of scripts/nir4_equivalence.py compare, the differences of the generator broken down by reason
    codes (the patch of the case rule came after Задача 6); (2) the same run of the code before the review fixes
    (`pre_review` — its run directory in a clone at PRE_REVIEW_COMMIT), equal but for the allowed fields; (3) the run of
    Задача 6, descriptively. The model calls of both runs must be 0 -> output."""
    from scripts import nir4_equivalence as eq
    from nir4 import settings
    s = equivalence_settings()
    directory, other = ROOT / s["output"], Path(pre_review)
    stages = {n: json.loads((directory / n / "stage.json").read_text(encoding="utf8")) for n in EQUIVALENCE_STAGES}
    if any(m["status"] != "complete" for m in stages.values()):
        raise SystemExit("the run is not complete: python scripts/review_fixes.py equivalence-after-fixes --run")
    nir2, nir3 = eq.nir2_part(directory), eq.nir3_part(directory)
    calls = {"corrected": {"test": nir2["model_calls"], **nir3["model_calls"]}, "pre_review": pre_review_calls(other)}
    breakdown = recase_breakdown(directory)
    states_equal = (nir3["states"]["found_in_nir3"] == nir3["states"]["ours"]
                    and nir3["minimal_states"]["found_in_nir3"] == nir3["minimal_states"]["ours"]
                    and not nir3["min"]["differing"] and not nir3["min"]["only_ours"] and nir3["qmin"]["equal"])
    explained = eq.explanations(nir2)
    nir_part = {"nir2": nir2, "nir3": nir3, "mismatches": eq.mismatches(nir2, nir3),
                "explained_differences": explained, "generator_by_reason_codes": breakdown,
                "violating_and_minimal_states_equal": states_equal,
                "explained_by_the_patch": breakdown["explained_by_the_case_rule"] == breakdown["differing_records"]
                and all(e.get("documented", True) for e in explained)}
    pre = against_pre_review(directory, other)
    pre.update({"commit": PRE_REVIEW_COMMIT, "run": "a clone of the project at the commit in a scratch directory, the "
                "cache of the former layout copied, the loading of a model refused (scripts at the commit)"})
    outputs, code = against_former_run(directory)
    problems = [f"вызовы модели: {calls}"] if any(v for part in calls.values() for v in part.values()) else []
    problems += [] if pre["equal"] else ["отличается от прогона кода до ревью"]
    problems += [] if nir_part["explained_by_the_patch"] else ["отличия от НИР-2 не объяснены патчем регистра"]
    problems += [] if states_equal else ["нарушающие или минимальные состояния отличаются от НИР-3"]
    document = {"schema": "review_fixes_equivalence_after_fixes", "task": "Задача 21",
                "written_at_utc": nir4_protocol.now(), "model": eq.MODEL, "corpus": eq.CORPUS, "settings": s,
                "settings_sha256": settings.settings_sha256(s), "run": s["output"], "run_in_git": False,
                "chain": ["Задача 6 of semester 4: the pipeline equals the records of NIR-2 and NIR-3 on the untouched "
                          "core (outputs/nir4/equivalence.json)",
                          "semester 4 Задача 8: the documented patch recase_2026_10_05 of the core — the differences "
                          "from the records of NIR-2 and NIR-3 below are its differences",
                          "the review fixes: the run of the corrected code equals the run of the code before them"],
                "stages": {n: {"outputs": m["outputs"], "code": m["code"], "seconds": m["seconds"]}
                           for n, m in stages.items()},
                "model_calls": calls, "against_nir2_nir3": nir_part, "against_pre_review": pre,
                "against_task_6_run": {"file": "outputs/nir4/equivalence.json",
                                       "run": FORMER_RUN.relative_to(ROOT).as_posix(), "outputs": outputs,
                                       "code_changed": code,
                                       "note": "descriptive: the run of Задача 6 was on the core before the patch"},
                "problems": problems, "equal": not problems}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def register_equivalence(document, output=EQUIVALENCE_AFTER):
    """The addenda entry kind "review_fix", key "equivalence_after_fixes" with the hash of the file."""
    path = Path(output).relative_to(ROOT).as_posix()
    pre = document["against_pre_review"]
    reasons = document["against_nir2_nir3"]["generator_by_reason_codes"]
    entry = {"kind": "review_fix", "key": "equivalence_after_fixes",
             "decision": "of the user 08.10.2026: two comparisons — with the records of NIR-2 and NIR-3 (differences "
                         "broken down by reason codes) and with the run of the code before the review fixes (records "
                         "equal)",
             "what": "the equivalence run of Задача 6 of semester 4 (mbert_squad1, sberquad_val_eval, generate … "
                     "minimize) by the corrected code in a new run directory, the answers from the prediction cache",
             "equal": document["equal"], "problems": document["problems"], "model_calls": document["model_calls"],
             "against_pre_review": {"commit": pre["commit"], "equal": pre["equal"],
                                    "outputs": dict(Counter(h for i in pre["outputs"].values() for h in i.values()))},
             "against_nir2_nir3": {k: reasons[k] for k in ("differing_records", "explained_by_the_case_rule",
                                                           "decisions_changed")}
             | {"violating_and_minimal_states_equal":
                document["against_nir2_nir3"]["violating_and_minimal_states_equal"]},
             "run": document["run"], "run_in_git": False, "former": "outputs/nir4/equivalence.json is not changed",
             "file": path, "files_sha256": {path: digest(Path(output).read_bytes())}}
    return nir4_protocol.add_addenda([entry], f"{TASK}, Задача 21")


# ---- Задача 24: the remainders of the second check of the review --------------------------------------------------

CASE_CODES_FILE = ROOT / "outputs/nir4/review_fixes/equivalence_after_fixes_case_codes.json"
DECISION_PARTS = ("decision", "pre_quality_decision", "quality_check")  # the reason codes of a candidate
CASED_TEXTS = ("context", "answer", "answers", "mapped_answers")  # texts the case rule may recase


def cased_view(candidate):
    """The texts of a candidate without the case of letters; the counts of exact (case-sensitive) occurrences of an
    answer follow the case and are left out."""
    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if k != "exact_occurrences"}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value.lower() if isinstance(value, str) else value
    return strip({f: candidate.get(f) for f in CASED_TEXTS})
C6_BASELINE = ROOT / "outputs/nir4/review_fixes/reading_recheck_c6_baseline.json"


def case_codes_strict(directory=None):
    """The generator records of the equivalence run that differ from those of NIR-2, by the strict criterion «only the
    codes of the case rule» (method.md §17): for every candidate that differs the reason codes added and removed (its
    decision, the decision before the quality checks, the quality checks) are codes of the case rule, and its context
    and answers differ only in the case of letters (the fields that follow from them — capitalization_changes, the
    hashes, the explanations, the counts of exact occurrences, the reparse of the recased text — are listed); its status
    may change; the same for the codes of the decision of the record. A record whose decision collects the
    codes of its candidates (ALLOW -> DEFER) may gain the unchanged codes of a rejected candidate — listed apart."""
    from scripts import nir4_equivalence as eq
    directory = Path(directory or ROOT / EQUIVALENCE_RUN)

    def records(path):
        return {json.loads(line)["input_index"]: json.loads(line) for line in eq.lines_of(path)}

    def codes(decision):
        return Counter((decision or {}).get("reason_codes", []))
    ours, theirs = records(directory / "generate/run.jsonl"), records(eq.NIR2["generator"] / "run.jsonl")
    rows = []
    for index in sorted(set(ours) & set(theirs)):
        a = {k: v for k, v in ours[index].items() if k not in eq.CODE_FIELDS}
        b = {k: v for k, v in theirs[index].items() if k not in eq.CODE_FIELDS}
        if a == b:
            continue
        candidates, candidates_only_case = [], len(a["candidates"]) == len(b["candidates"])
        for number, (x, y) in enumerate(zip(a["candidates"], b["candidates"])):
            if x == y:
                continue
            plus, minus = Counter(), Counter()
            for part in DECISION_PARTS:  # the reason codes of every decision of the candidate
                plus += codes(x.get(part)) - codes(y.get(part))
                minus += codes(y.get(part)) - codes(x.get(part))
            texts = cased_view(x) == cased_view(y)
            only_case = set(plus) | set(minus) <= CASE_CODES and texts
            candidates_only_case = candidates_only_case and only_case
            candidates.append({"candidate": number, "status": [y["decision"]["status"], x["decision"]["status"]],
                               "added": sorted(plus), "removed": sorted(minus), "kept": sorted(
                                   (codes(x.get("decision")) & codes(y.get("decision")))),
                               "texts_differ_only_in_case": texts, "fields": eq.differing_fields(x, y),
                               "only_case_codes": only_case})
        plus, minus = codes(a["decision"]) - codes(b["decision"]), codes(b["decision"]) - codes(a["decision"])
        record_only_case = set(plus) | set(minus) <= CASE_CODES
        rest = {k for k in set(a) | set(b) if k not in ("candidates", "decision") and a.get(k) != b.get(k)}
        rows.append({"input_index": index, "status": [b["decision"]["status"], a["decision"]["status"]],
                     "record_added": sorted(plus), "record_removed": sorted(minus),
                     "record_only_case_codes": record_only_case, "candidates_only_case_codes": candidates_only_case,
                     "other_fields": sorted(rest), "candidates": candidates})
    record_exceptions = [r["input_index"] for r in rows if not r["record_only_case_codes"]]
    document = {"schema": "review_fixes_equivalence_case_codes", "task": "Задача 24", "written_at_utc":
                nir4_protocol.now(), "of": "outputs/nir4/review_fixes/equivalence_after_fixes.json (Задача 21)",
                "criterion": case_codes_strict.__doc__, "case_codes": sorted(CASE_CODES),
                "totals": {"differing_records": len(rows),
                           "candidates_only_case_codes": sum(r["candidates_only_case_codes"] for r in rows),
                           "records_only_case_codes": sum(r["record_only_case_codes"] for r in rows),
                           "record_exceptions": record_exceptions,
                           "other_fields": sorted({f for r in rows for f in r["other_fields"]}),
                           "decisions_changed": dict(Counter(" -> ".join(r["status"]) for r in rows
                                                             if r["status"][0] != r["status"][1]))},
                "records": rows}
    return document


def c6_baseline(corpora=None):
    """The events of the baseline side of Ц6 per corpus, combination and recipient model, as read_c6 forms them (the
    violations of the recipient's S2 on the states asked at the depths of the pairs, pooled), with the transfers; the
    verdict read again from them by share_verdict must be the stored one (scripts/nir3_eval.py::read_c6)."""
    import numpy as np
    from nir3 import reading
    from scripts import nir3_eval as ev
    stored = json.loads((ROOT / "outputs/nir3/reading.json").read_text(encoding="utf8"))
    rows = []
    for corpus in corpora or ev.EVAL:
        data = ev.corpus_data(corpus)
        boot, cluster = data["boot"], data["cluster"]
        for combo in (ev.SETTINGS["main_combo"], ev.SETTINGS["second_combo"]):
            chains = ev.minimal_chains(data, combo)
            by_state = {t["state_id"]: t for t in data["transfer"]}
            for recipient in data["models"]:
                s2 = data["runs"][recipient][(combo, "S2")]
                asked = {int(d) for r in s2.values() if r["searched"] for d, k in r["by_depth"].items() if k}
                pairs = []
                for chain_ in chains.values():
                    sources = chain_["found_by"] - {recipient}
                    answer = by_state[chain_["state_id"]]["answers"].get(recipient)
                    run = s2.get(chain_["input_index"])
                    if not sources or answer is None or run is None or not run["source_correct"] \
                            or chain_["length"] not in asked:
                        continue
                    pairs += [(chain_["context_cluster"], chain_["length"], not answer["correct"])] * len(sources)
                depths = sorted({d for _, d, _ in pairs})
                was = stored["corpora"][corpus]["c6"][combo]["per_model"][recipient]
                row = {"corpus": corpus, "combo": combo, "model": recipient, "pairs": len(pairs),
                       "transfers": sum(v for _, _, v in pairs), "depths": depths}
                if pairs:
                    q = {d: boot.vector((cluster[i], float(r["by_depth"].get(str(d), 0))) for i, r in s2.items()
                                        if r["searched"]) for d in depths}
                    v = {d: boot.vector((cluster[i], float(sum(x == d for x in r["d"]))) for i, r in s2.items()
                                        if r["searched"]) for d in depths}
                    weights = {d: boot.vector((c, 1.0) for c, dd, _ in pairs if dd == d) for d in depths}
                    n = boot.vector((c, 1.0) for c, _, _ in pairs)
                    t = boot.vector((c, float(x)) for c, _, x in pairs)
                    w = boot.weights
                    with np.errstate(divide="ignore", invalid="ignore"):
                        transfer_draws = (w @ t) / (w @ n)
                        baseline_draws = sum(((w @ v[d]) / (w @ q[d])) * (w @ weights[d]) for d in depths) / (w @ n)
                    baseline = {"events": float(sum(v[d].sum() for d in depths)),
                                "n": int(sum(q[d].sum() for d in depths)), "ci95": reading.interval(baseline_draws)}
                    transfer = {"events": float(t.sum()), "n": int(n.sum()), "ci95": reading.interval(transfer_draws)}
                    verdict = reading.share_verdict(baseline, transfer, was["difference"], len(pairs))
                    row.update({"baseline_events": int(baseline["events"]), "baseline_states": baseline["n"],
                                "baseline_side_small": baseline["events"] < reading.SMALL,
                                "transfer_side_small": transfer["events"] < reading.SMALL,
                                "verdict": verdict, "stored_verdict": was["verdict"],
                                "same": verdict == was["verdict"] and len(pairs) == was["pairs"]
                                and int(t.sum()) == was.get("transfers")})
                else:
                    row.update({"verdict": was["verdict"], "stored_verdict": was["verdict"], "same": True})
                rows.append(row)
    readable = [r for r in rows if r["pairs"]]
    return {"schema": "review_fixes_c6_baseline", "task": "Задача 24", "written_at_utc": nir4_protocol.now(),
            "of": "outputs/nir4/review_fixes/reading_recheck.json (Задача 18), Ц6", "rule": c6_baseline.__doc__,
            "totals": {"rows": len(rows), "baseline_events_min": min(r["baseline_events"] for r in readable),
                       "baseline_events_max": max(r["baseline_events"] for r in readable),
                       "baseline_side_small": sum(r["baseline_side_small"] for r in readable),
                       "transfer_side_small": sum(r["transfer_side_small"] for r in readable),
                       "verdicts_as_stored": sum(r["same"] for r in rows)},
            "rows": rows}


def write_remainder(document, output):
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    nir4_protocol.write_atomic(Path(output), nir4_protocol.dump(document))
    return document


def register_remainder(key, document, output, **fields):
    path = Path(output).relative_to(ROOT).as_posix()
    entry = {"kind": "correction", "key": key, "finding": "the second check of the review (11.10.2026)",
             **fields, "totals": document["totals"], "file": path,
             "files_sha256": {path: digest(Path(output).read_bytes())}}
    return nir4_protocol.add_addenda([entry], f"{TASK}, Задача 24")


# ---- Задача 13: the documents and the tests after the snapshot ----------------------------------------------------

DOCUMENTS_KIND = "documents"


def after_snapshot(moment, document=None):
    """The addenda of the manifest of semester 4 recorded after `moment`, in their order."""
    from datetime import datetime
    document = document or load(ROOT / NIR4_MANIFEST)
    limit = datetime.fromisoformat(moment)
    return [e for e in document["addenda"] if datetime.fromisoformat(e["recorded_at_utc"]) > limit]


def last_recorded(entries):
    """{path: SHA-256} of the files_sha256 of the entries, the last entry for a path counting."""
    found = {}
    for entry in entries:
        found.update(entry.get("files_sha256") or {})
    return found


def document_files():
    """{path: (the snapshot, its SHA-256 there)} of the documents and tests the snapshots hold: those of semester 4
    (documents without its manifest, tests) and the documents of NIR-3 that only its snapshot holds (not its
    manifest)."""
    from scripts import nir3_snapshot, nir4_snapshot
    verification = json.loads(nir4_snapshot.VERIFICATION.read_text(encoding="utf8"))
    top, archived = verification, verification[nir4_snapshot.ARCHIVE]
    files = {p: (top, top["files"].get(p)) for p in nir4_snapshot.DOCUMENTS + nir4_snapshot.test_files()
             if p != nir4_snapshot.MANIFEST}
    files.update({p: (archived, archived["files"].get(p)) for p in nir3_snapshot.DOCUMENTS
                  if p not in nir4_snapshot.DOCUMENTS and p != "research/nir3_manifest.json"})
    return files, top


def changed_documents():
    """({path: current SHA-256} of the documents and tests that differ from their snapshot and from their last entry
    after it, the number of tests discovered now, the number expected)."""
    from scripts import nir4_snapshot
    files, top = document_files()
    changed = {}
    for path, (snapshot, stored) in files.items():
        current = digest((ROOT / path).read_bytes()) if (ROOT / path).is_file() else None
        expected = last_recorded(after_snapshot(snapshot["checked_at_utc"])).get(path, stored)
        if current != expected:
            changed[path] = current
    entries = [e for e in after_snapshot(top["checked_at_utc"]) if "tests_discovered" in e]
    expected_tests = entries[-1]["tests_discovered"] if entries else top["tests"].get("discovered")
    return changed, nir4_snapshot.discovered(), expected_tests


def register_documents(task, reason):
    """One addenda entry of kind "documents" for a task (decision of the user 08.10.2026): the documents and tests it
    changed after the snapshot, with their SHA-256, and the number of tests discovered; nothing when nothing changed."""
    changed, count, expected = changed_documents()
    if any(value is None for value in changed.values()):
        raise SystemExit(f"documents or tests of the snapshot are missing: {[p for p, v in changed.items() if v is None]}")
    if not changed and count == expected:
        return {"registered": False, "changed": {}, "tests_discovered": count}
    entry = {"kind": DOCUMENTS_KIND, "key": task, "reason": f"{task}: {reason}", "files_sha256": changed,
             "tests_discovered": count}
    if nir4_protocol.add_addenda([entry], task) == []:
        raise SystemExit(f"the addenda already hold the entry of {task}: one entry per task")
    return {"registered": True, "changed": sorted(changed), "tests_discovered": count}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest="command", required=True)
    command = commands.add_parser("revise", help="записать ревизию кода во все манифесты, которые его замораживают")
    command.add_argument("--path", required=True, help="изменённый файл кода относительно проекта")
    command.add_argument("--task", required=True, help="задача плана исправлений, например «Задача 2»")
    command.add_argument("--reason", required=True, help="почему изменён код")
    command = commands.add_parser("reference", help="переснять эталон демонстрации после правки кода этапов: выходы "
                                                    "должны совпасть с прежними; запись code_revision")
    command.add_argument("--task", required=True, help="задача плана исправлений, например «Задача 2»")
    command.add_argument("--line-endings", action="store_true",
                         help="Задача 4: выходы search и minimize равны прежним построчно (CRLF → LF)")
    command = commands.add_parser("scan-r1-case", help="скан записей на дефект окна R1 (только счётчики)")
    command.add_argument("--output", default=str(SCAN), help="файл результата")
    command.add_argument("--register", action="store_true", help="запись addenda r1_case_window с хешем файла")
    command = commands.add_parser("cache-legacy", help="записи cache_legacy каталогов кэша прежней раскладки")
    command.add_argument("--root", default=str(ROOT), help="корень, в котором искать каталоги кэша")
    command.add_argument("--register", action="store_true", help="записать в addenda (иначе — только план)")
    command = commands.add_parser("documents", help="запись addenda с документами и тестами, изменёнными после снимка")
    command.add_argument("--task", required=True, help="задача плана исправлений, например «Задача 14»")
    command.add_argument("--reason", required=True, help="что изменено в документах и тестах")
    command = commands.add_parser("definitions", help="записать хеши определений (research/method.md, NIR2.md)")
    command.add_argument("--task", required=True, help="задача плана исправлений, например «Задача 14»")
    command.add_argument("--reason", required=True, help="почему записываются (или изменены) определения")
    command = commands.add_parser("reading-recheck", help="Задача 18: вердикты В3–В5 и Ц6 исправленным кодом против "
                                                          "записанных (только слова и счётчики)")
    command.add_argument("--output", default=str(RECHECK), help="файл результата")
    command.add_argument("--register", action="store_true", help="запись addenda reading_vocabulary с хешем файла")
    command = commands.add_parser("c2-budget", help="Задача 19: S3 и S4 при бюджетах протокола по сохранённым поискам "
                                                    "НИР-3 (только счётчики)")
    command.add_argument("--output", default=str(C2_BUDGET), help="файл результата")
    command.add_argument("--register", action="store_true", help="запись addenda c2_budget_8 с хешем файла")
    command = commands.add_parser("equivalence-after-fixes", help="Задача 21: эквивалентность Задачи 6 исправленным "
                                                                  "кодом из кэша, без GPU")
    command.add_argument("--run", action="store_true", help="сначала выполнить этапы generate … minimize")
    command.add_argument("--pre-review", required=True, help="каталог того же прогона кода до ревью (клон на коммите "
                                                             "7e1d7d1): outputs/nir4/review_fixes/equivalence_run клона")
    command.add_argument("--register", action="store_true", help="запись addenda equivalence_after_fixes с хешем файла")
    command = commands.add_parser("case-codes", help="Задача 24: строгий разбор отличий генератора от НИР-2 — только "
                                                     "коды регистра")
    command.add_argument("--register", action="store_true", help="запись addenda equivalence_case_codes с хешем файла")
    command = commands.add_parser("c6-baseline", help="Задача 24: число событий базы Ц6")
    command.add_argument("--register", action="store_true", help="запись addenda c6_baseline_events с хешем файла")
    args = cli.parse_args(argv)
    if args.command == "case-codes":
        document = write_remainder(case_codes_strict(), CASE_CODES_FILE)
        if args.register:
            register_remainder("equivalence_case_codes", document, CASE_CODES_FILE,
                               remark="the 61 records that differ from NIR-2 change only codes of the case rule "
                                      "candidate by candidate; the decision of record 243 (ALLOW -> DEFER) collects "
                                      "the unchanged codes of its rejected candidate")
        print(json.dumps(document["totals"], ensure_ascii=False, indent=1))
    elif args.command == "c6-baseline":
        document = write_remainder(c6_baseline(), C6_BASELINE)
        if args.register:
            register_remainder("c6_baseline_events", document, C6_BASELINE,
                               remark="the baseline side of Ц6 never has fewer than 5 events; the few-events "
                                      "verdicts are those of the transfer side")
        print(json.dumps(document["totals"], ensure_ascii=False, indent=1))
    elif args.command == "equivalence-after-fixes":
        if args.run:
            run_equivalence()
        document = equivalence_after_fixes(Path(args.pre_review))
        if args.register:
            register_equivalence(document)
        print(json.dumps({"equal": document["equal"], "problems": document["problems"],
                          "model_calls": document["model_calls"]}, ensure_ascii=False, indent=1))
    elif args.command == "c2-budget":
        document = c2_budget(Path(args.output))
        if args.register:
            register_c2(document, Path(args.output))
        print(json.dumps({"budget_8": c2_summary(document, 8), "budget_16": c2_summary(document, 16)},
                         ensure_ascii=False, indent=1))
    elif args.command == "reading-recheck":
        document = reading_recheck(Path(args.output))
        if args.register:
            register_recheck(document, Path(args.output))
        changed = [r for r in document["nir2"] + document["c6"] if not r["same"]]
        print(json.dumps({"totals": document["totals"], "changed": changed}, ensure_ascii=False, indent=1))
    elif args.command == "definitions":
        added = nir4_protocol.record_definitions(f"{args.task}: {args.reason}", f"{TASK}, {args.task}")
        print(json.dumps([{k: e[k] for k in ("key", "definitions_sha256")} for e in added], ensure_ascii=False,
                         indent=1))
    elif args.command == "documents":
        print(json.dumps(register_documents(f"{TASK}, {args.task}", args.reason), ensure_ascii=False, indent=1))
    elif args.command == "cache-legacy":
        print(json.dumps(cache_legacy(Path(args.root), args.register), ensure_ascii=False, indent=1))
    elif args.command == "scan-r1-case":
        document = scan_r1_case(Path(args.output))
        if args.register:
            register_scan(document, Path(args.output))
        print(json.dumps({"spaces": [{k: s[k] for k in ("corpus", "questions", "distinct_moves",
                                                        "affected_distinct_moves")} for s in document["spaces"]],
                          "totals": document["totals"]}, ensure_ascii=False, indent=1))
    elif args.command == "revise":
        print(json.dumps(revise(args.path, f"{TASK}, {args.task}", args.reason), ensure_ascii=False, indent=1))
    elif args.command == "reference":
        print(json.dumps(reference(f"{TASK}, {args.task}", args.line_endings), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
