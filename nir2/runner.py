"""Model runs of NIR-2 (PLAN_NIR2.md, Задача 4; contract research/NIR2.md §7).

One run = one model on one input: a test suite (JSONL of `nir2_test` records, §5) or source QA rows (JSONL of
SberQuAD/XQuAD rows: id, context, question, answers). The model is asked once per distinct (context, question)
pair; answers go to a prediction cache shared by all runs of the model:
  key = SHA-256(canonical {model, revision, context_sha256, question_sha256, settings_sha256}).
The cache is written in atomic chunk files, which are also the checkpoints: a stopped run (interrupt, --time-budget,
--max-memory) loses at most the chunk in progress and is continued with --resume. When all pairs are cached the run
writes predictions.jsonl (canonical lines in input order; no volatile fields, so a rerun is byte-identical) and
run.json (fingerprint, hashes, device, time, memory). The device is not part of the cache key: runs on different
devices are compared by predicted spans, not by logits; the device of every cached answer is kept.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

from nir1.resources import Budget, current_memory_mb
from nir2 import models, oracle
from scripts.audit_sberquad import canonical, digest, write_atomic

ROOT = models.ROOT
CACHE = ROOT / "outputs/nir2/cache"
CODE = ["nir2/runner.py", "nir2/models.py", "nir2/oracle.py", "scripts/qa_pilot.py"]
CHUNK = 256          # pairs per cache chunk (checkpoint)
BATCH = 16           # pairs per call of the reader
CORPORA = {"sberquad_val_eval": "sberquad_metrics", "sberquad_val_dev": "sberquad_metrics",
           "xquad_ru": "xquad_metrics", "smoke_train_1_100": None,
           # checks of the system only (Задача 9): the NIR-1 M2 runs, to compare with the QA pilot
           "nir1_m2_sberquad": None, "nir1_m2_xquad": None,
           # extension of PLAN_NIR2.md block 6 (research/nir2_extension_protocol.md §5): corpus E; the control model
           # is run only on E_A (tests and sources of E_A keep the corpus field of E), checked by
           # scripts/nir2_extension.py
           "sberquad_train_free": "extension_E"}
EXTENSION_E = ("mbert_squad1", "xlmr_large_squad2", "mdeberta_squad2", "mbert_tydiqa", "mdeberta_ctrl")


class RunError(Exception):
    pass


# ---- inputs ------------------------------------------------------------------------------------------------

TEST_FIELDS = ("test_id", "corpus", "context_cluster", "source", "question", "new_context", "mapped_answers",
               "status", "layers", "primary", "certificate")


def read_input(path, kind):
    """[(item, [pair, ...])]: the items of the input in order and the (context, question) pairs each needs."""
    items = []
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if kind == "suite":
                missing = [f for f in TEST_FIELDS if f not in record]
                if missing or record.get("schema") != "nir2_test":
                    raise RunError(f"{path}:{number}: not a nir2_test record (missing {missing})")
                if record["question"] != record["source"]["question"]:
                    raise RunError(f"{path}:{number}: question differs from the source question")
                if not record["mapped_answers"]:
                    raise RunError(f"{path}:{number}: test without mapped answers")
                pairs = [(record["source"]["context"], record["question"]), (record["new_context"], record["question"])]
            elif kind == "sources":
                if not all(k in record for k in ("id", "context", "question", "answers")):
                    raise RunError(f"{path}:{number}: not a source QA row")
                pairs = [(record["context"], record["question"])]
            else:
                raise RunError(f"unknown input kind {kind}")
            items.append((record, pairs))
    if not items:
        raise RunError(f"{path}: empty input")
    return items


# ---- cache -------------------------------------------------------------------------------------------------

# The code of the adapter is a part of the directory of a cache (REVIEW.md, finding 4; PLAN_REVIEW_FIXES.md, Задача 5):
# new chunks go only to the directory of the current adapter. A directory of the former layout (without the adapter)
# is legacy: it is read only by an addenda entry of kind "cache_legacy" of the manifest of semester 4 that pins its
# path and its chunks (count and SHA-256 of their composition) and records which revisions wrote it and why they are
# taken as equivalent (decision of the user 08.10.2026). A directory without such an entry is not read.
LEGACY_REGISTRY = ROOT / "research/nir4_manifest.json"
LEGACY_KIND = "cache_legacy"


def adapter_tag(identity, adapter_sha256=None):
    """The first 8 characters of the hash of the code of the adapter the answers come from: `adapter_sha256` or
    identity["adapter_sha256"] (the adapter of NIR-3, the stub), else nir2/models.py (the reader of NIR-2)."""
    value = adapter_sha256 or identity.get("adapter_sha256") or digest((ROOT / "nir2/models.py").read_bytes())
    return value[:8]


def shown(path, base=ROOT):
    """A path relative to `base`, else to the project, else absolute: the project-relative form names a directory
    in the cache_legacy entries; run.json takes it relative to the working directory (the root of a run)."""
    resolved = Path(path).resolve()
    for start in (Path(base), ROOT):
        try:
            return resolved.relative_to(start.resolve()).as_posix()
        except ValueError:
            continue
    return resolved.as_posix()


def legacy_entries():
    """{path: entry} of the addenda entries of kind cache_legacy (the manifest of semester 4)."""
    if not LEGACY_REGISTRY.exists():
        return {}
    document = json.loads(LEGACY_REGISTRY.read_text(encoding="utf-8"))
    return {e["path"]: e for e in document["addenda"] if e.get("kind") == LEGACY_KIND}


def read_chunks(directory):
    """({key: entry}, {chunk name: SHA-256}) of the chunk files directly in `directory`."""
    entries, hashes = {}, {}
    for chunk in sorted(Path(directory).glob("chunk-*.jsonl")):
        data = chunk.read_bytes()
        hashes[chunk.name] = digest(data)
        for line in data.decode("utf-8").splitlines():
            entry = json.loads(line)
            entries[entry["key"]] = entry
    return entries, hashes


def composition_sha256(hashes):
    return digest(canonical(hashes))


def read_legacy(directory, entries=None):
    """({key: entry}, status) of a legacy directory: its entries only when an entry of `entries` (by default
    legacy_entries()) names its path with the same number and composition of chunks."""
    if not Path(directory).is_dir():
        return {}, {"directory": shown(directory), "status": "absent"}
    found, hashes = read_chunks(directory)
    if not hashes:
        return {}, {"directory": shown(directory), "status": "absent"}
    entry = (legacy_entries() if entries is None else entries).get(shown(directory))
    status = {"directory": shown(directory), "chunks": len(hashes)}
    if entry is None:
        return {}, {**status, "status": "no_entry"}
    if entry.get("chunks") != len(hashes) or entry.get("composition_sha256") != composition_sha256(hashes):
        return {}, {**status, "status": "changed"}
    return found, {**status, "status": "read"}


class Cache:
    """Prediction cache of one model and settings: atomic chunk files <dir>/chunk-NNNNNN.jsonl, where <dir> is
    <cache>/<model>/<settings_sha256[:16]>/<adapter_tag>; the chunks directly in <cache>/<model>/<settings[:16]> (the
    former layout) are read by read_legacy. The key does not hold the adapter: the records keep their keys."""

    def __init__(self, directory, identity, adapter_sha256=None, legacy=None):
        base = Path(directory) / identity["model"] / identity["settings_sha256"][:16]
        self.directory, self.legacy_directory = base / adapter_tag(identity, adapter_sha256), base
        self.identity = identity
        self.entries, self.legacy = read_legacy(base, legacy)
        self.entries.update(read_chunks(self.directory)[0] if self.directory.is_dir() else {})

    def key(self, context, question):
        return digest(canonical({"model": self.identity["model"], "revision": self.identity["revision"],
                                 "context_sha256": digest(context), "question_sha256": digest(question),
                                 "settings_sha256": self.identity["settings_sha256"]}))

    def add(self, entries):
        """Write one chunk atomically; a crash leaves either the whole chunk or nothing."""
        if not entries:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        number = len(list(self.directory.glob("chunk-*.jsonl")))
        path = self.directory / f"chunk-{number:06d}.jsonl"
        while path.exists():
            number += 1
            path = self.directory / f"chunk-{number:06d}.jsonl"
        write_atomic(path, "".join(canonical(e) + "\n" for e in entries))
        for entry in entries:
            self.entries[entry["key"]] = entry


# ---- records -----------------------------------------------------------------------------------------------

def prediction_view(entry):
    return {k: entry[k] for k in ("text", "start", "end", "score", "empty")} | {"cache_key": entry["key"]}


def record_for(item, kind, model, answers):
    """One line of predictions.jsonl (research/NIR2.md §7)."""
    if kind == "sources":
        source = answers[0]
        em, f1 = oracle.score(source["text"], item["answers"]["text"])
        return {"schema": "nir2_prediction", "model": model, "id": str(item["id"]),
                "context_cluster": digest(item["context"]), "source_prediction": prediction_view(source),
                "source_em": em, "source_f1": f1, "source_correct": oracle.correct(em, f1)}
    source, test = answers
    events = oracle.pair_events(source["text"], item["source"]["answers"]["text"], test["text"],
                                [a["text"] for a in item["mapped_answers"]])
    return {"schema": "nir2_prediction", "model": model, "test_id": item["test_id"], "corpus": item["corpus"],
            "context_cluster": item["context_cluster"], "family": item["primary"]["family"],
            "position": item["primary"]["position"], "status": item["status"], "layers": item["layers"],
            "source_prediction": prediction_view(source), "test_prediction": prediction_view(test), **events,
            "divergence": oracle.divergence(item, test, events)}


# ---- run ---------------------------------------------------------------------------------------------------

def code_hashes():
    return {path: digest((ROOT / path).read_bytes()) for path in CODE}


def fingerprint(identity, input_path, kind, corpus):
    return {"model": identity, "input_sha256": digest(Path(input_path).read_bytes()), "input_kind": kind,
            "corpus": corpus, "code": code_hashes()}


def admitted(model, corpus):
    field = CORPORA.get(corpus)
    if corpus not in CORPORA:
        raise RunError(f"unknown corpus {corpus}; expected one of {sorted(CORPORA)}")
    if field == "extension_E":
        return model in EXTENSION_E
    return field is None or bool(models.spec_of(model)[field])


def run(input_path, kind, output, identity, make_reader, corpus, resume=False, budget=None, cache_dir=CACHE,
        device_info=None, chunk=CHUNK, adapter_sha256=None):
    """Run one model on one input; returns the manifest. `make_reader()` is called only if a pair is missing. The
    manifest names the directory of the cache and the state of its legacy directory (PLAN_REVIEW_FIXES.md, Задача 5)."""
    output = Path(output)
    manifest_path, predictions_path = output / "run.json", output / "predictions.jsonl"
    items = read_input(input_path, kind)
    if kind == "suite" and any(item["corpus"] != corpus for item, _ in items):
        raise RunError("the suite holds tests of another corpus")
    print_ = fingerprint(identity, input_path, kind, corpus)
    if resume:
        if not manifest_path.exists():
            raise RunError("no run to resume")
        manifest = json.loads(manifest_path.read_text(encoding="utf8"))
        if manifest["fingerprint"] != print_:
            raise RunError("the run was started with another model, input, settings or code; start a new run")
    else:
        if output.exists() and any(output.iterdir()):
            raise RunError("run exists; use --resume or a new output directory")
        manifest = {"schema": "nir2_run", "fingerprint": print_, "fingerprint_sha256": digest(canonical(print_)),
                    "input_path": Path(input_path).as_posix(), "status": "partial", "invocations": []}
        output.mkdir(parents=True, exist_ok=True)
        write_atomic(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    cache = Cache(cache_dir, identity, adapter_sha256)
    manifest.update({"cache_directory": shown(cache.directory, Path.cwd()),
                     "cache_legacy": {**cache.legacy, "directory": shown(cache.legacy_directory, Path.cwd())}})
    order, seen = [], set()
    for _, pairs in items:
        for pair in pairs:
            key = cache.key(*pair)
            if key not in seen:
                seen.add(key)
                order.append((key, pair))
    pending = [(k, p) for k, p in order if k not in cache.entries]
    invocation = {"started_pairs_cached": len(order) - len(pending), "device": device_info, "model_calls": 0,
                  "stopped_by": None}
    started, reader, peak = time.perf_counter(), None, current_memory_mb() or 0.0
    try:
        for begin in range(0, len(pending), chunk):
            stop = budget.exceeded() if budget else None
            if stop:
                invocation["stopped_by"] = stop
                break
            part = pending[begin:begin + chunk]
            reader = reader or make_reader()
            answers = []
            for start in range(0, len(part), BATCH):
                answers += reader.predict([p for _, p in part[start:start + BATCH]])
            invocation["model_calls"] += len(part)
            device = (device_info or {}).get("device")
            cache.add([{"key": k, "device": device, **{f: a[f] for f in ("text", "start", "end", "score", "empty")}}
                       for (k, _), a in zip(part, answers)])
            peak = max(peak, current_memory_mb() or 0.0)
    finally:
        invocation["seconds"] = round(time.perf_counter() - started, 2)
        invocation["peak_ram_mb"] = round(peak, 1)
        invocation["peak_vram_mb"] = vram_peak()
        manifest["invocations"].append(invocation)
        complete = all(k in cache.entries for k, _ in order)
        if complete:
            lines = [canonical(record_for(item, kind, identity["model"], [cache.entries[cache.key(*p)] for p in pairs]))
                     + "\n" for item, pairs in items]
            write_atomic(predictions_path, "".join(lines))
            devices = sorted({str(cache.entries[k]["device"]) for k, _ in order})
            manifest.update({"status": "complete", "items": len(items), "pairs": len(order),
                             "predictions_sha256": digest(predictions_path.read_bytes()),
                             "answer_devices": devices})
        else:
            manifest.update({"status": "partial", "pairs": len(order),
                             "pairs_cached": sum(k in cache.entries for k, _ in order)})
        write_atomic(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    return manifest


def vram_peak():
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            return round(torch.cuda.max_memory_allocated() / 2 ** 20)
    except ImportError:
        pass
    return None


def model_identity(name):
    """Model name, revision, file hashes and extraction settings: the model part of the cache key and fingerprint."""
    record = json.loads(models.record_path(name).read_text(encoding="utf8"))
    return {"model": name, "revision": record["revision"], "hf_id": record["hf_id"],
            "files_sha256": {f: v["sha256"] for f, v in record["files"].items()},
            "settings_sha256": models.settings_sha256()}
