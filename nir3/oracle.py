"""Queries to a model and their accounting (PLAN_NIR3.md, Задача 11; research/method.md §16.5, §16.8).

Oracle — one model through the adapter of NIR-3 (nir3/adapter.py): for a QA row (context, question, reference
annotations) the answer, its EM / F1 / correctness against the references (NIR-2 §6.2–6.3) and the signal of §16.8,
all from one forward pass. A persistent cache (atomic chunk files under outputs/nir3/cache/<model>/<identity>/;
since the fixes of the review the identity of the directory holds the hash of the adapter code, see Oracle)
is keyed by the model, revision, adapter settings, context, question and references (the signal depends on the
references); physical model calls and cache hits are counted for resources only.

Session — one strategy for one question and one model. The source is queried once and is not counted; its
signal comes from the same query (user decision 01.10.2026). The logical count is the number of distinct states
(by state id) other than the source that the strategy asked for, independent of hits in the shared cache;
asking again for a state already asked does not count. At the budget the session refuses new states
(BudgetExhausted; query_many stops there). A violation is a correct source and an incorrect answer on the state.
"""
from __future__ import annotations

import json
from pathlib import Path

from nir2 import models, runner
from nir2 import oracle as nir2_oracle
from nir3 import adapter
from scripts.audit_sberquad import canonical, digest, write_atomic

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "outputs/nir3/cache"
SIGNAL = "research/method.md §16.8"
PAIRS_PER_CALL = 16  # as nir2/runner.py::BATCH
CHUNK = 256


class BudgetExhausted(Exception):
    pass


def references(row):
    return [(text, start) for text, start in zip(row["answers"]["text"], row["answers"]["answer_start"])]


def identity_of(name):
    """The model part of the cache key: name, revision, settings of the NIR-3 adapter, signal definition."""
    record = json.loads(models.record_path(name).read_text(encoding="utf8"))
    return {"model": name, "revision": record["revision"], "settings_sha256": adapter.settings_sha256(), "signal": SIGNAL}


class Oracle:
    """The cache directory is <cache>/<model>/<SHA-256 of the identity with the hash of the adapter code>[:16]; the key
    of an entry does not hold the adapter (the records keep their keys). The directory of the former layout (the
    identity alone) is read only by an entry cache_legacy (nir2/runner.py::read_legacy; PLAN_REVIEW_FIXES.md,
    Задача 5). `adapter_sha256` — the hash of the code of the adapter: nir3/adapter.py by default, "stub" for the stub
    of the complex."""

    def __init__(self, name, device="cuda", cache_dir=CACHE, reader=None, identity=None, chunk=CHUNK,
                 adapter_sha256=None, legacy=None):
        self.name, self.device, self._reader, self.chunk = name, device, reader, chunk
        self.identity = identity or identity_of(name)
        self.adapter_sha256 = adapter_sha256 or digest((ROOT / "nir3/adapter.py").read_bytes())
        self.legacy_directory = Path(cache_dir) / name / digest(canonical(self.identity))[:16]
        self.directory = Path(cache_dir) / name / digest(canonical({**self.identity,
                                                                    "adapter_sha256": self.adapter_sha256}))[:16]
        self.pending = []
        self.calls = self.hits = 0
        self.entries, self.legacy = runner.read_legacy(self.legacy_directory, legacy)
        if self.directory.is_dir():
            self.entries.update(runner.read_chunks(self.directory)[0])

    @property
    def reader(self):
        if self._reader is None:
            self._reader = adapter.Reader(self.name, self.device)
        return self._reader

    def key(self, row):
        return digest(canonical({**self.identity, "context_sha256": digest(row["context"]),
                                 "question_sha256": digest(row["question"]), "references": references(row)}))

    def ask(self, rows):
        """Entries {key, answer, em, f1, correct, signal} for the rows, from the cache or the model."""
        keys = [self.key(row) for row in rows]
        missing, seen = [], set()
        for key, row in zip(keys, rows):
            if key in self.entries or key in seen:
                self.hits += 1
                continue
            seen.add(key)
            missing.append((key, row))
        for begin in range(0, len(missing), PAIRS_PER_CALL):
            part = missing[begin:begin + PAIRS_PER_CALL]
            results = self.reader.predict_with_signal([(r["context"], r["question"]) for _, r in part],
                                                      [references(r) for _, r in part])
            self.calls += len(part)
            for (key, row), (answer, signal) in zip(part, results):
                em, f1 = nir2_oracle.score(answer["text"], row["answers"]["text"])
                entry = {"key": key, "answer": answer, "em": em, "f1": f1, "correct": nir2_oracle.correct(em, f1),
                         "signal": signal, "device": self.device}
                self.entries[key] = entry
                self.pending.append(entry)
            if len(self.pending) >= self.chunk:
                self.flush()
        return [self.entries[key] for key in keys]

    def flush(self):
        """Write the new entries as one chunk file atomically (a checkpoint)."""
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


class Session:
    def __init__(self, oracle, source_row, budget=None):
        self.oracle, self.budget = oracle, budget
        self.source = oracle.ask([source_row])[0]
        self.queried = {}
        self.exhausted = False

    @property
    def source_correct(self):
        return self.source["correct"]

    @property
    def queries(self):
        return len(self.queried)

    @property
    def remaining(self):
        return None if self.budget is None else self.budget - self.queries

    @property
    def order(self):
        return list(self.queried)

    def violation(self, entry):
        return self.source_correct and not entry["correct"]

    def query(self, key, row):
        """The entry of one state; a new state beyond the budget raises BudgetExhausted."""
        if key in self.queried:
            return self.queried[key]
        if self.budget is not None and self.queries >= self.budget:
            self.exhausted = True
            raise BudgetExhausted(key)
        entry = self.oracle.ask([row])[0]
        self.queried[key] = entry
        return entry

    def query_many(self, items):
        """[(key, entry)] for (key, row) items in order, new states up to the budget (one physical batch);
        items after the budget is reached are left out and the session is marked exhausted."""
        result, new = [], []
        for key, row in items:
            if key in self.queried or any(key == k for k, _ in new):
                continue
            if self.budget is not None and self.queries + len(new) >= self.budget:
                self.exhausted = True
                break
            new.append((key, row))
        for (key, _), entry in zip(new, self.oracle.ask([row for _, row in new])):
            self.queried[key] = entry
        for key, _ in items:
            if key in self.queried and all(key != k for k, _ in result):
                result.append((key, self.queried[key]))
        return result

    def queried_sha256(self):
        return digest(canonical(self.order))
