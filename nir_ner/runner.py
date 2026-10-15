"""Runs of the NER models (PLAN_NER.md, задачи 4 и 6; research/NER.md §5).

Cache — the predictions of one model: atomic chunk files outputs/ner/cache/<model>/<identity[:16]>/chunk-NNNNNN.jsonl
(nir2/runner.py::read_chunks), an entry {key, predictions}; the key is the SHA-256 of the identity of the model (name,
version, settings of the adapter, SHA-256 of the weights; nir_ner/models.py::identity) with the SHA-256 of the text. A
text is asked once for all the tests and windows that hold it. A stopped run is continued from the chunks: the new
entries are written every CHUNK texts.

run() — one model on the windows (the sources) and the tests of one part: the oracle (nir_ner/oracle.py) on every test,
records in the order of the tests; the record of the run holds the model, version, SHA-256 of the inputs and of the
code, device, the occupancy of the GPU, time, calls and cache hits.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

from nir2.runner import read_chunks
from nir_ner import oracle
from scripts.audit_sberquad import canonical, digest, write_atomic

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "outputs/ner/cache"
CHUNK = 256
CODE = ("nir_ner/definitions.py", "nir_ner/models.py", "nir_ner/oracle.py", "nir_ner/runner.py", "nir_ner/suites.py",
        "nir_ner/data.py")


class Cache:
    def __init__(self, name, identity, directory=CACHE, chunk=CHUNK):
        self.identity, self.chunk = identity, chunk
        self.directory = Path(directory) / name / digest(canonical(identity))[:16]
        self.entries = read_chunks(self.directory)[0] if self.directory.is_dir() else {}
        self.pending, self.calls, self.hits = [], 0, 0

    def key(self, text):
        return digest(canonical({**self.identity, "text_sha256": digest(text)}))

    def predict(self, texts, model_of):
        """{text: predictions} of the texts, from the cache or the model (`model_of()` loads it when first needed)."""
        result = {}
        for text in texts:
            if text in result:
                continue
            key = self.key(text)
            if key in self.entries:
                self.hits += 1
            else:
                predicted = [list(p) for p in model_of().predict(text)]
                self.calls += 1
                self.entries[key] = {"key": key, "predictions": predicted}
                self.pending.append(self.entries[key])
                if len(self.pending) >= self.chunk:
                    self.flush()
            result[text] = [tuple(p) for p in self.entries[key]["predictions"]]
        return result

    def flush(self):
        if not self.pending:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        number = len(list(self.directory.glob("chunk-*.jsonl")))
        path = self.directory / f"chunk-{number:06d}.jsonl"
        while path.exists():
            number += 1
            path = self.directory / f"chunk-{number:06d}.jsonl"
        write_atomic(path, "".join(canonical(e) + "\n" for e in self.pending))
        self.pending = []


def run(name, identity, windows, tests, model_of, cache_dir=CACHE):
    """(records, stats) of one model on the windows and tests of one part."""
    cache = Cache(name, identity, cache_dir)
    began = time.time()
    try:
        texts = [w["context"] for w in windows] + [t["context"] for t in tests]
        predicted = cache.predict(texts, model_of)
    finally:
        cache.flush()
    by_id = {w["id"]: w for w in windows}
    records = [oracle.pair(by_id[t["window"]], t, predicted[by_id[t["window"]]["context"]], predicted[t["context"]],
                           name) for t in tests]
    return records, {"calls": cache.calls, "hits": cache.hits, "texts": len(set(texts)),
                     "seconds": round(time.time() - began, 1), "cache": cache.directory.relative_to(ROOT).as_posix()
                     if cache.directory.is_relative_to(ROOT) else str(cache.directory)}


def jsonl(records):
    return "".join(canonical(r) + "\n" for r in records)


def code_sha256():
    return {p: digest((ROOT / p).read_bytes()) for p in CODE}


def manifest(name, identity, part, inputs, records_path, stats, device, gpu):
    """The record of a run (run.json)."""
    return {"schema": "ner_run", "model": name, "identity": identity, "part": part, "inputs": inputs,
            "code_sha256": code_sha256(), "device": device, "gpu_before_loading": gpu, **stats,
            "records": {"path": records_path.relative_to(ROOT).as_posix(), "sha256": digest(records_path.read_bytes())},
            "status": "complete"}


def load_records(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines() if line.strip()]
