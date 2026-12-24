"""Pipeline of the complex (PLAN_NIR4.md, задачи 3–5; contract research/NIR4.md §4.3).

A run is the directory <output> of normalized settings (nir4/settings.py) with settings.json and one directory per
stage. Every stage writes stage.json (nir4_stage): the hashes of its inputs, of the code it calls and, once complete,
of its outputs; its progress and checkpoint. A complete stage with the same settings, inputs and code is not repeated;
a partial one continues from its checkpoint; a stage whose settings, inputs or code changed refuses to run in the
same directory (a new run goes to a new <output>).

generate — the sample of the corpus (protocol of NIR-3 §2: context hash against `sample.fraction`, then the first
  `sample.limit` questions) is written as the original lines of the corpus file; the generator of NIR-1 runs on it in
  the configuration `generator` (scripts/generate_qa.py, or scripts/generate_ext.py for the options after the freeze),
  as a separate process exactly as scripts/nir2_eval.py calls it, and continues with --resume after a stop; the whole
  ALLOW export goes through the standalone checkers scripts/check_qa_export.py and scripts/check_word_integrity.py
  (research/method.md §20; second review, Задача 10) — 0 failures, a failure stops the stage.
test — the suite of NIR-2 from the generator run (nir2/suite.py); the model on the source questions of the sample and
  on the suite through the runner of NIR-2 (nir2/runner.py: prediction cache in chunks = checkpoints, --resume); the
  reader is the NIR-3 adapter or, for the equivalence with the records of NIR-2, the adapter of NIR-2 (`reader`); the
  metrics of NIR-2 per layer, family and position with bootstrap intervals over the source contexts (nir2/metrics.py,
  the same functions as the summary of NIR-2) and the divergence types; the excluded contexts of the model dropped.
search — for every question of the sample the space S(D) of nir3/search.py with the cap of heavy questions, built as
  scripts/nir3_eval.py builds it; the strategies run once with the largest budget (smaller budgets are its prefixes)
  through the oracle of NIR-3; one whole question at a time (the checkpoint).
minimize — every distinct violating state minimized with re-certification (nir4/minimize.py: the minimizer of
           nir3/minimize.py with the re-derivation of R2 subchains of research/method.md §19), every search with a
  violation repeated from the cache, Q_min at every budget; the lines of scripts/nir3_eval.py.
packet, read, report — nir4/review.py, nir4/reading.py, nir4/report.py.
The kind single_step skips search and minimize (status skipped).
A run with "task": "ner" (PLAN_NER.md, Задача 14) runs the stages of nir4/ner_stages.py instead: single-step tests of
NER by the code of nir_ner/, search, minimize and packet skipped; the stages of QA above do not change.
A generative model (PLAN_NIR4_FINISH.md, Задача 2; nir4/registry.py) is read by the reader llm (nir4/llm_reader.py): its
raw answers in <prediction_cache>/llm_raw with the key of nir4/llm.py, the raw answers of the check of the second review
read too; the model is loaded on the first missing answer, after the check of the card against the larger of
--min-free-vram and the free memory its record names. In test the runner of NIR-2 writes test/llm_run/, and
test/run/predictions.jsonl holds its records with the type of divergence of research/llm_protocol.md §4 (outside_text,
counted as wrong_span; nir4/llm_reader.py::outside_text). search runs S0–S2 only (the settings refuse S3, S4).
One process at a time works in a run directory (second review, finding 10; PLAN_SECOND_REVIEW.md, Задача 16): run_stages
and scripts/nir4.py hold the exclusive lock <run>/run.lock (RunLock, the way of nir4/web/app.py::ServerLock) while the
stages run; a second process is refused with the pid of the first, and the queue keeps its job waiting. stage.json is
read with retries, as it is written (a reader meeting the atomic replace on Windows gets PermissionError for a moment).
A continuation of search and minimize first cuts states.jsonl, spaces.jsonl and minimal_states.jsonl back to the lines
of the complete questions; a line that does not parse (cut by a stop) is dropped, as in scripts/nir3_eval.py.

Only counts are printed; the texts of the corpora stay in the records.
"""
from __future__ import annotations

from collections import Counter
from contextlib import chdir, contextmanager
from datetime import datetime, timezone
from functools import lru_cache
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from nir2 import metrics, runner, suite
from nir4 import registry, settings as settings_module
from scripts.audit_sberquad import canonical, digest
from scripts.audit_sberquad import write_atomic as write_once

ROOT = registry.ROOT
PYTHON = sys.executable
PARSE_CACHE = ROOT / ".cache/parses"
IMPLEMENTED = ("generate", "test", "search", "minimize", "packet", "read", "report")
CHUNK = runner.CHUNK  # pairs per cache chunk of the runner: its checkpoints
FLUSH_EVERY = 50  # questions between flushes of the oracle cache of NIR-3 (it also flushes every 256 new answers)
# Free video memory needed to load a model (peak of torch in NIR-2 and NIR-3: 2.9 GB, the largest models); the default
# of user decision 05.10.2026, scripts/nir4.py --min-free-vram changes it for one invocation (research/NIR4.md §4.4)
MIN_FREE_VRAM_MIB = 3072
WRITE_ATTEMPTS = 20  # renames of an atomic write before giving up (about 10 s in all)
LOCK_NAME = "run.lock"  # the lock of a run directory (RunLock); not a record of the run
LOCK_BYTE = 1 << 20  # the locked byte lies past the end of the file: the pid written at its start stays readable
PROGRESS_SECONDS = 1.0  # stage.json is rewritten for progress at most this often (the records are the checkpoints)
NIR4_CODE = ("nir4/__init__.py", "nir4/pipeline.py", "nir4/registry.py", "nir4/settings.py")
# The readers of the registry: the copies of the control model are registered by scripts/nir3_ctrl_seeds.py with the
# training settings of nir2/extension.py (registry.make_reader; PLAN_REVIEW_FIXES.md, Задача 6)
READER_CODE = ("nir2/extension.py", "scripts/nir3_ctrl_seeds.py")
# nir2/suite.py: chain.certificate_sha256 of the states; nir2/runner.py: the legacy caches of the oracle (Задача 5)
CHAIN_CODE = ("nir1/*.py", "nir1/ext/*.py", "nir2/oracle.py", "nir2/models.py", "nir3/*.py", "scripts/check_qa_export.py",
              "scripts/check_word_integrity.py", "scripts/audit_sberquad.py", "scripts/qa_pilot.py", "scripts/nir3_eval.py", *NIR4_CODE,
              "nir4/minimize.py", "nir2/suite.py", "nir2/runner.py", *READER_CODE)
# the detectors of generator.guards enter the code of a stage only when the option is on (stage_code): runs without it
# keep the code hashes they had before the detectors were written; with it, also the code the detectors and
# guard_generator_run call (the core, the moves, profiles and parse cache of NIR-3; REVIEW.md, finding 14)
DETECTOR_CODE = ("nir4/detectors/*.py", "nir1/*.py", "nir1/ext/*.py", "nir3/moves.py", "nir3/profiles.py",
                 "nir3/parse_cache.py", "scripts/check_word_integrity.py")
SEARCH_CODE = CHAIN_CODE
MINIMIZE_CODE = CHAIN_CODE
GENERATE_CODE = ("nir1/*.py", "nir1/ext/*.py", "scripts/generate_qa.py", "scripts/generate_ext.py",
                 "scripts/audit_sberquad.py", "scripts/check_qa_export.py", "scripts/check_word_integrity.py",
                 *NIR4_CODE)
TEST_CODE = ("nir2/suite.py", "nir2/runner.py", "nir2/models.py", "nir2/oracle.py", "nir2/metrics.py",
             "nir1/resources.py", "nir3/adapter.py", "nir3/signal.py", "scripts/check_qa_export.py",
             "scripts/qa_pilot.py", "scripts/main_experiment.py", "scripts/audit_sberquad.py", *NIR4_CODE, *READER_CODE)
# run.summary.json stays next to them but is not hashed: it counts the parse-cache hits of the last invocation
GENERATOR_OUTPUTS = ("input.jsonl", "run.jsonl", "run.allowed.jsonl", "run.manifest.json", "checker.json")
GENERATOR_DEFAULTS = {"casing": "strict", "parser_check": "none"}  # flags given only when they differ (as in NIR-2)


class PipelineError(RuntimeError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stage_code(patterns, s):
    """The code hashes of a stage: its patterns and, with generator.guards, the detectors; with a generative model, the
    reader llm (runs of other models keep the code hashes they had)."""
    return code_hashes(tuple(patterns) + (DETECTOR_CODE if s["generator"]["guards"] else ())
                       + (registry.LLM_CODE if registry.generative(s["model"]) else ()))


def code_hashes(patterns):
    paths = sorted({p.relative_to(ROOT).as_posix() for pattern in patterns for p in ROOT.glob(pattern)})
    return {path: digest((ROOT / path).read_bytes()) for path in paths}


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=1) + "\n"


def write_atomic(path, text, attempts=WRITE_ATTEMPTS):
    """scripts/audit_sberquad.py::write_atomic with retries: on Windows a process holding the file for a moment (an
    antivirus, the indexer, a page reading the progress) makes the final rename fail with PermissionError."""
    for attempt in range(1, attempts + 1):
        try:
            return write_once(Path(path), text)
        except PermissionError:
            if attempt == attempts:
                raise
            time.sleep(0.05 * attempt)


def read_json(path, attempts=WRITE_ATTEMPTS):
    """A JSON file read with the retries of write_atomic: on Windows a reader that meets the atomic replace of the file
    gets PermissionError for a moment (second review, finding 10; PLAN_SECOND_REVIEW.md, Задача 16)."""
    for attempt in range(1, attempts + 1):
        try:
            return json.loads(Path(path).read_text(encoding="utf8"))
        except PermissionError:
            if attempt == attempts:
                raise
            time.sleep(0.05 * attempt)


class RunLockError(RuntimeError):
    pass


class RunLock:
    """The exclusive lock of a run directory, <run>/run.lock (msvcrt.locking on Windows, else fcntl.flock), held for the
    whole work of a process on the run; the file holds its pid. The system drops the lock when the process ends."""

    def __init__(self, directory):
        self.path = Path(directory) / LOCK_NAME
        self.stream = None

    def holder(self):
        try:
            return self.path.read_text(encoding="ascii").strip() or "?"
        except OSError:
            return "?"

    def acquire(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(LOCK_BYTE)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            stream.close()
            raise RunLockError(self.holder()) from None
        stream.seek(0)
        stream.truncate()
        stream.write(f"{os.getpid()}\n".encode("ascii"))
        stream.flush()
        self.stream = stream
        return self

    def release(self):
        if self.stream is None:
            return
        try:
            if os.name == "nt":
                import msvcrt
                self.stream.seek(LOCK_BYTE)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        finally:
            self.stream.close()
            self.stream = None


def lock_holder(directory):
    """The pid in the lock of a run directory held by another process, or None when it is free (the queue asks this
    before it starts a job; the lock is taken and given back at once)."""
    if not (Path(directory) / LOCK_NAME).exists():
        return None
    lock = RunLock(directory)
    try:
        lock.acquire()
    except RunLockError as held:
        return str(held)
    lock.release()
    return None


def free_gb(path):
    probe = Path(path)
    while not probe.exists():
        probe = probe.parent
    return shutil.disk_usage(probe).free / 2 ** 30


def visible_card(rows, visible):
    """The row of nvidia-smi of the card the process sees first (second review, finding 12): CUDA_VISIBLE_DEVICES — an
    index or a UUID (or its prefix) — names it; without the variable, card 0; an empty value, -1 or a name of no card —
    None (no card is visible)."""
    if visible is None:
        return rows[0] if rows else None
    first = visible.split(",")[0].strip()
    if not first or first.startswith("-"):
        return None
    for row in rows:
        if (first.isdigit() and row["index"] == first) or (not first.isdigit() and row["uuid"].startswith(first)):
            return row
    return None


def gpu_state(environ=None):
    """The card by nvidia-smi — the one CUDA_VISIBLE_DEVICES makes the first card of the process (visible_card): name,
    memory used and total (MiB), utilization (%), driver, its index, number of compute processes on it (their names
    are not kept); None without nvidia-smi or without a visible card."""
    environ = os.environ if environ is None else environ
    try:
        card = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu,"
                               "driver_version", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                              timeout=30)
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if card.returncode or not card.stdout.strip():
        return None
    rows = []
    for line in card.stdout.strip().splitlines():
        index, uuid, name, used, total, utilization, driver = [x.strip() for x in line.split(",")]
        rows.append({"index": index, "uuid": uuid, "gpu": name, "used": used, "total": total,
                     "utilization": utilization, "driver": driver})
    row = visible_card(rows, environ.get("CUDA_VISIBLE_DEVICES"))
    if row is None:
        return None
    processes = [l for l in apps.stdout.splitlines() if l.strip() and l.split(",")[-1].strip() == row["uuid"]]
    return {"gpu": row["gpu"], "index": int(row["index"]), "memory_used_mib": int(row["used"]),
            "memory_total_mib": int(row["total"]), "memory_free_mib": int(row["total"]) - int(row["used"]),
            "utilization_percent": int(row["utilization"]), "driver": row["driver"], "processes": len(processes)}


def require_gpu(s, minimum=MIN_FREE_VRAM_MIB):
    """Before a stage that asks a model on the GPU (rule 8 of PLAN_NIR4.md, research/NIR4.md §4.4): the state of the
    card, recorded in the stage; the stage refuses when nvidia-smi is missing or less than `minimum` MiB is free.
    The load of the card alone does not stop it (it is recorded). None for the stub and for the CPU."""
    if not registry.needs_gpu(s["model"]) or s["device"] != "cuda":
        return None
    state = gpu_state()
    if state is None:
        raise PipelineError("nvidia-smi недоступен: GPU не найден; для CPU укажите \"device\": \"cpu\"")
    if state["memory_free_mib"] < minimum:
        raise PipelineError(f"карта занята: свободно {state['memory_free_mib']} МиБ видеопамяти из "
                            f"{state['memory_total_mib']}, нужно не меньше {minimum} (загрузка "
                            f"{state['utilization_percent']} %); освободите карту и повторите запуск")
    return state


# One loaded reader per process (decision of the user 07.10.2026, research/NIR4.md §30): the stages of one invocation
# (test on the sources and on the suite, search, minimize) share it. Before, every lazy reader loaded its own copy of
# the model, and the check of the card before the second load counted the memory of this very process (§27). The
# check now runs before the one load; a reader of another kind or model replaces the loaded one, released first.
LOADED = {}


def release_reader():
    """Drop the reader loaded in this process and return its memory to the card."""
    if not LOADED:
        return
    LOADED.clear()
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def process_reader(s, kind, stage, rows=()):
    """A lazy reader of the model of `s` for `stage`: on the first pair it must answer, the reader already loaded in
    this process if it is of the same model, kind and device (Stage.note_reused_reader); otherwise the loaded one is
    released, the card checked (Stage.check_gpu) and the model loaded. The stub (no GPU; its answers depend on the rows
    of the corpus) is loaded for every reader, as before."""
    key = (s["model"], kind, s["device"])
    if registry.generative(s["model"]):
        return llm_process_reader(s, stage, key, rows)

    def load():
        if not registry.needs_gpu(s["model"]):
            stage.check_gpu()
            return registry.make_reader(s["model"], kind, s["device"], rows)
        if key in LOADED:
            stage.note_reused_reader()
            return LOADED[key]
        release_reader()
        stage.check_gpu()
        LOADED[key] = registry.make_reader(s["model"], kind, s["device"], rows)
        return LOADED[key]

    return registry.LazyReader(load)


def llm_process_reader(s, stage, key, rows=()):
    """The reader llm of a generative model (PLAN_NIR4_FINISH.md, Задача 2): made at once (it loads nothing), shared by
    the stages of this process like the other readers; its model is loaded on the first answer missing in the caches,
    after the check of the card of the current stage against the larger of --min-free-vram and the memory of the
    record of the model. A reader whose model is loaded already is noted as reused."""
    key = (*key, str(stage.run.cache))
    if key not in LOADED:
        release_reader()
        LOADED[key] = registry.make_reader(s["model"], "llm", s["device"], cache_dir=stage.run.cache)
    reader = LOADED[key]
    if reader.generator is not None:
        stage.note_reused_reader()
    reader.before_load = lambda: stage.check_gpu(registry.min_free_mib(s["model"]))
    reader.question_ids = {row["question"]: str(row["id"]) for row in rows}  # THIRD_REVIEW.md, finding 5
    return registry.LazyReader(lambda: reader)


def oracle_of(s, run, stage, rows=()):
    """registry.oracle with the reader of process_reader (the NIR-3 adapter): the oracle of NIR-3 for the stages search
    and minimize, its cache under the prediction cache of the run."""
    from nir3 import oracle as nir3_oracle
    kind = "llm" if registry.generative(s["model"]) else "nir3"
    reader = process_reader(s, kind, stage, rows)
    return nir3_oracle.Oracle(s["model"], s["device"], cache_dir=run.cache, reader=reader,
                              identity=registry.oracle_identity(s["model"]),
                              adapter_sha256=registry.adapter_sha256(s["model"], kind))


class Run:
    """One run: normalized settings, its directory under `root` (the project unless tests give another one)."""

    def __init__(self, normalized, root=None, min_free_vram_mib=MIN_FREE_VRAM_MIB):
        self.settings, self.min_free_vram_mib = normalized, min_free_vram_mib
        self.root = Path(root) if root else ROOT
        self.dir = self.root / normalized["output"]
        self.sha256 = settings_module.settings_sha256(normalized)
        self.cache = self.root / normalized["prediction_cache"]

    def relative(self, path):
        return Path(path).relative_to(self.root).as_posix()

    @contextmanager
    def locked(self):
        """Hold the lock of the run directory (RunLock) for the block; a run directory locked by another process is
        refused with its pid."""
        lock = RunLock(self.dir)
        try:
            lock.acquire()
        except RunLockError as held:
            raise PipelineError(f"каталог прогона {self.relative(self.dir)} занят другим процессом (pid {held}): "
                                "дождитесь его конца или остановите его; два процесса в одном каталоге испортили бы "
                                "записи") from None
        try:
            yield self
        finally:
            lock.release()

    def open(self):
        """settings.json of the run; a directory holding other settings is refused."""
        path = self.dir / "settings.json"
        if path.exists():
            stored = json.loads(path.read_text(encoding="utf8"))
            if settings_module.settings_sha256(stored) != self.sha256:
                # compared as the hash compares them — canonical JSON, where 1 != 1.0 — so the list is never empty
                # when the hashes differ (FOURTH_REVIEW.md, О3)
                changed = sorted(k for k in set(stored) | set(self.settings) if k not in ("name", "output")
                                 and canonical(stored.get(k)) != canonical(self.settings.get(k)))
                raise PipelineError(f"каталог {self.relative(self.dir)} занят прогоном с другими настройками "
                                    f"(различаются: {', '.join(changed)}); укажите другой `output` или `name`")
        else:
            if self.dir.exists() and any(p.name != LOCK_NAME for p in self.dir.iterdir()):
                raise PipelineError(f"каталог {self.relative(self.dir)} не пуст и не является прогоном")
            write_atomic(path, settings_module.dumps(self.settings))
        return self

    def stage(self, name):
        return Stage(self, name)


class Stage:
    def __init__(self, run, name):
        self.run, self.name = run, name
        self.dir = run.dir / name
        self.path = self.dir / "stage.json"
        self.manifest = read_json(self.path) if self.path.exists() else None
        self.started, self.written = None, 0.0

    @property
    def complete(self):
        return bool(self.manifest) and self.manifest["status"] == "complete"

    def write(self):
        write_atomic(self.path, dump(self.manifest))
        self.written = time.perf_counter()

    def begin(self, inputs, code, total=None, derived=False):
        """True if the stage is complete with these settings, inputs and code; else it is (re)started as partial.
        A derived stage (read, report: pure functions of earlier records and of the labels) is computed again when only
        its inputs changed, instead of refusing."""
        if self.manifest:
            changed = [field for field, value in (("settings_sha256", self.run.sha256), ("inputs", inputs),
                                                  ("code", code)) if self.manifest[field] != value]
            if derived and changed == ["inputs"]:
                self.manifest, changed = None, []
                shutil.rmtree(self.dir)
        if self.manifest:
            if changed:
                detail = []
                for field in ("inputs", "code"):
                    if field in changed:
                        old, new = self.manifest[field], {"inputs": inputs, "code": code}[field]
                        detail += sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
                raise PipelineError(f"этап {self.name}: изменились {', '.join(changed)}"
                                    f"{' (' + ', '.join(detail) + ')' if detail else ''}; запустите прогон в новый "
                                    "каталог")
            if self.complete:
                return True
        else:
            if self.dir.exists() and any(self.dir.iterdir()):
                raise PipelineError(f"этап {self.name}: каталог {self.run.relative(self.dir)} не пуст, а stage.json нет")
            self.manifest = {"schema": "nir4_stage", "stage": self.name, "run": self.run.settings["name"],
                             "status": "partial", "settings_sha256": self.run.sha256, "inputs": inputs, "code": code,
                             "outputs": {}, "progress": {"done": 0, "total": total}, "checkpoint": None, "counts": {},
                             "device": None, "started_utc": now(), "finished_utc": None, "seconds": 0.0}
        free = free_gb(self.dir)
        if free < self.run.settings["min_free_disk_gb"]:
            raise PipelineError(f"этап {self.name}: свободно {free:.1f} ГБ, нужно не меньше "
                                f"{self.run.settings['min_free_disk_gb']} ГБ")
        self.started = time.perf_counter()
        self.run.current = self
        self.write()
        return False

    def skip(self, reason):
        """A stage the kind of the run does not have (research/NIR4.md §4.3)."""
        if self.manifest and self.manifest["settings_sha256"] != self.run.sha256:
            raise PipelineError(f"этап {self.name}: изменились settings_sha256; запустите прогон в новый каталог")
        if not self.manifest:
            self.manifest = {"schema": "nir4_stage", "stage": self.name, "run": self.run.settings["name"],
                             "status": "skipped", "reason": reason, "settings_sha256": self.run.sha256, "inputs": {},
                             "code": {}, "outputs": {}, "progress": {"done": 0, "total": 0}, "checkpoint": None,
                             "counts": {}, "device": None, "started_utc": now(), "finished_utc": now(), "seconds": 0.0}
            self.write()
        return self.manifest

    def check_gpu(self, minimum=None):
        """require_gpu right before the model is loaded (never for answers from the cache); the state of the card goes
        into the manifest (gpu_before). `minimum` — the memory the model itself needs (a generative model: its record),
        the larger of it and --min-free-vram is required."""
        self.manifest["gpu_before"] = require_gpu(self.run.settings, max(self.run.min_free_vram_mib, minimum or 0))
        self.write()

    def note_reused_reader(self):
        """The stage answers with the reader this process has already loaded (process_reader): the state of the card
        is recorded without the requirement — its memory includes the loaded model itself."""
        s = self.run.settings
        self.manifest["gpu_before"] = gpu_state() if registry.needs_gpu(s["model"]) and s["device"] == "cuda" else None
        self.manifest["reader_reused"] = True
        self.write()

    def elapsed(self):
        seconds = self.manifest["seconds"] + (time.perf_counter() - self.started)
        self.started = time.perf_counter()
        return round(seconds, 2)

    def progress(self, done, total, checkpoint=None):
        """Record the progress; stage.json is rewritten at most every PROGRESS_SECONDS and when the stage reaches its
        total (the records of the stage, not this file, are what a continuation reads)."""
        self.manifest.update({"progress": {"done": done, "total": total}, "seconds": self.elapsed()})
        if checkpoint is not None:
            self.manifest["checkpoint"] = checkpoint
        moment = time.perf_counter()
        if done == total or moment - self.written >= PROGRESS_SECONDS:
            self.write()

    def finish(self, outputs, counts, device=None):
        hashes = {self.run.relative(p): digest(Path(p).read_bytes()) for p in sorted(outputs)}
        self.manifest.update({"status": "complete", "outputs": hashes, "counts": counts, "device": device,
                              "finished_utc": now(), "seconds": self.elapsed()})
        self.write()
        return self.manifest


def flushed(stage_function):
    """A long stage writes its last progress into stage.json when it stops on an exception (the progress is written
    at most every PROGRESS_SECONDS while it runs); the exception is raised again."""
    def wrapper(run, *args, **kwargs):
        try:
            return stage_function(run, *args, **kwargs)
        except BaseException:
            current = getattr(run, "current", None)
            if current is not None and current.manifest and current.manifest["status"] == "partial":
                try:
                    current.write()
                except OSError:
                    pass
            raise
    wrapper.__name__, wrapper.__doc__ = stage_function.__name__, stage_function.__doc__
    return wrapper


# ---- sample ------------------------------------------------------------------------------------------------

def in_sample(context, sample):
    if sample["fraction"] >= 1:
        return True
    return int(digest(sample["seed"] + "\n" + context)[:16], 16) / 2 ** 64 < sample["fraction"]


def sample_items(corpus, sample):
    """[(index in the corpus file, original line)] of the questions in the sample, in file order; the index counts the
    non-empty lines, as the input index of NIR-3 (scripts/nir3_eval.py::rows_of)."""
    lines = [line for line in registry.corpus_path(corpus).read_bytes().splitlines(keepends=True) if line.strip()]
    chosen = [(i, line) for i, line in enumerate(lines) if in_sample(json.loads(line)["context"], sample)]
    if sample["limit"] is not None:
        chosen = chosen[:sample["limit"]]
    if not chosen:
        raise PipelineError("в выборке нет ни одного вопроса: увеличьте sample.fraction")
    return chosen


def sample_rows(corpus, sample):
    return [(i, json.loads(line)) for i, line in sample_items(corpus, sample)]


def sample_lines(corpus, sample):
    """The original lines (bytes, with their line ends) of the questions in the sample, in file order."""
    chosen = [line for _, line in sample_items(corpus, sample)]
    if not chosen[-1].endswith(b"\n"):
        chosen[-1] += b"\n"
    return chosen


# ---- generate ----------------------------------------------------------------------------------------------

def generator_command(options, input_path, output_path, resume, max_records=None):
    after_freeze = options["locality"] != "none" or options["attachment_guards"] != "none"
    script = "scripts/generate_ext.py" if after_freeze else "scripts/generate_qa.py"
    command = [str(ROOT / script), input_path, "--output", output_path, "--candidates", options["candidates"],
               "--positions", options["positions"], "--families", ",".join(options["families"])]
    for key, default in GENERATOR_DEFAULTS.items():
        if options[key] != default:
            command += [f"--{key.replace('_', '-')}", options[key]]
    if after_freeze:
        command += ["--locality", options["locality"], "--attachment-guards", options["attachment_guards"]]
    command += ["--parse-cache", str(PARSE_CACHE), *(["--resume"] if resume else [])]
    if max_records is not None:  # a soft stop after so many new records (tests of the continuation)
        command += ["--max-records", str(max_records)]
    return command


def call(command, cwd):
    """A command-line step as a separate process (no shell); only the tail of stderr is reported on failure."""
    done = subprocess.run([PYTHON, *command], capture_output=True, text=True, encoding="utf-8", cwd=cwd,
                          env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if done.returncode:
        raise PipelineError(f"{Path(command[0]).name} завершился с кодом {done.returncode}:\n{done.stderr[-2000:]}")
    return done.stdout


def check_export(directory):
    """The standalone checkers of the ALLOW export run.allowed.jsonl of `directory`, each as a separate process:
    scripts/check_qa_export.py (its summary is checker.json) and the integrity of words scripts/check_word_integrity.py
    (research/method.md §20; second review, Задача 10); a failure of either stops the stage."""
    checked = json.loads(call([str(ROOT / "scripts/check_qa_export.py"), "run.allowed.jsonl"], cwd=directory))
    call([str(ROOT / "scripts/check_word_integrity.py"), "run.allowed.jsonl"], cwd=directory)
    return checked


def generator_complete(stage):
    summary = stage.dir / "run.summary.json"
    return summary.exists() and json.loads(summary.read_text(encoding="utf8"))["complete"]


@flushed
def generate(run, max_records=None):
    s = run.settings
    stage = run.stage("generate")
    inputs = {registry.corpus_entry(s["corpus"])["file"]: registry.check_corpus(s["corpus"])}
    if stage.begin(inputs, code_hashes(GENERATE_CODE)):
        return stage.manifest
    input_path = stage.dir / "input.jsonl"
    if not input_path.exists():
        lines = sample_lines(s["corpus"], s["sample"])
        input_path.parent.mkdir(parents=True, exist_ok=True)
        pending = input_path.with_suffix(".jsonl.tmp")
        pending.write_bytes(b"".join(lines))
        pending.replace(input_path)
    questions = sum(1 for line in input_path.read_bytes().splitlines() if line.strip())
    stage.progress(0, questions, {"generator": "started"})
    resume = (stage.dir / "run.manifest.json").exists()
    call(generator_command(s["generator"], "input.jsonl", "run.jsonl", resume, max_records), cwd=stage.dir)
    if not generator_complete(stage):
        raise PipelineError("генератор остановился до конца входа; повторите запуск, он продолжит с контрольной точки")
    checked = check_export(stage.dir)
    write_atomic(stage.dir / "checker.json", dump(checked))
    summary = json.loads((stage.dir / "run.summary.json").read_text(encoding="utf8"))
    counts = {"questions": questions, "generator_records": summary["processed_records"],
              "sources_with_allow": summary["sources_with_allow"], "candidate_states": summary["candidate_states"],
              "allowed_exported": checked["records"], "checker_failures": 0}
    stage.progress(questions, questions, {"generator": "complete"})
    return stage.finish([stage.dir / f for f in GENERATOR_OUTPUTS], counts)


# ---- test --------------------------------------------------------------------------------------------------

class Heartbeat:
    """Passed to nir2/runner.py as its budget: asked before every cache chunk, it records the progress of the stage
    (pairs cached so far) and never stops the run."""

    def __init__(self, stage, part, cached, total, offset=0, overall=None):
        self.stage, self.part, self.done, self.total = stage, part, cached, total
        self.offset, self.overall = offset, overall

    def exceeded(self):
        self.stage.progress(self.offset + min(self.done, self.total), self.overall,
                            {"part": self.part, "pairs_cached": min(self.done, self.total), "pairs": self.total})
        self.done += CHUNK
        return None


def device_info(model, device):
    if not registry.needs_gpu(model) or registry.generative(model):  # the card of a generative model: gpu_before
        return {"device": device, "model": model}
    from nir2 import models
    return models.device_info(device)


def pairs_of(input_path, kind):
    """The distinct (context, question) pairs the runner asks for this input."""
    return {pair for _, pairs in runner.read_input(input_path, kind) for pair in pairs}


def model_run(run, stage, kind, input_path, output, reader_factory, offset, overall):
    s = run.settings
    identity = registry.runner_identity(s["model"], s["reader"])
    manifest_path = output / "run.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf8"))["status"] == "complete":
        return json.loads(manifest_path.read_text(encoding="utf8"))
    pairs = pairs_of(input_path, kind)
    adapter = registry.adapter_sha256(s["model"], s["reader"])
    cache = runner.Cache(run.cache, identity, adapter)
    cached = sum(cache.key(c, q) in cache.entries for c, q in pairs)
    with chdir(run.root):  # run.json keeps the input path: relative, not machine-dependent
        manifest = runner.run(run.relative(input_path), kind, run.relative(output), identity, reader_factory,
                              s["corpus"], resume=manifest_path.exists(), cache_dir=run.cache, chunk=CHUNK,
                              budget=Heartbeat(stage, kind, cached, len(pairs), offset, overall),
                              device_info=device_info(s["model"], s["device"]), adapter_sha256=adapter)
    if manifest["status"] != "complete":
        raise PipelineError(f"прогон модели ({kind}) остановлен; повторите запуск, он продолжит с кэша")
    return manifest


def text_lines(text):
    """The lines of a JSONL text split at the line feed only (registry.jsonl_lines): a record that holds U+2028, U+2029
    or U+0085 of a corpus text stays one line (THIRD_REVIEW.md, finding 4)."""
    return [line for _, line in registry.jsonl_lines(text)]


def records_of(path):
    return [json.loads(line) for line in text_lines(Path(path).read_text(encoding="utf8")) if line.strip()]


def layer_group(corpus, members):
    """The group of one model in one layer as in nir2.metrics.summarize: the measures, by family, by position and the
    differences between families, on the resampling of the corpus."""
    result, draws = metrics.group(corpus, members)
    for field in ("family", "position"):
        parts = {v: metrics.group(corpus, [x for x in members if x[field] == v])
                 for v in sorted({x[field] for x in members})}
        result[f"by_{field}"] = {v: p[0] for v, p in parts.items()}
        if field == "family":
            result["family_differences"] = metrics.differences({v: p[0] for v, p in parts.items()},
                                                               {v: p[1] for v, p in parts.items()})
    return result, draws


def source_measures(records, seed, count):
    """Share of correct sources and the mean EM and F1 on the source questions, intervals over their contexts."""
    import numpy as np
    if not records:
        return None
    corpus = metrics.Corpus({r["context_cluster"] for r in records}, seed, count)
    tests = corpus.vector(records, "tests")
    result = {"questions": len(records), "contexts": len(corpus.contexts)}
    for name, field in (("correct_share", "source_correct"), ("em", "source_em"), ("f1", "source_f1")):
        values = corpus.vector(records, field)
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = (corpus.weights @ values) / (corpus.weights @ tests)
        result[name] = {"value": round(float(values.sum() / tests.sum()), metrics.DIGITS),
                        "ci95": metrics.interval(draws)}
        if len(records) < metrics.LOW_DATA:
            result[name]["low_data"] = True
    return result


def test_metrics(s, suite_records, source_records):
    excluded = registry.excluded_contexts(s["model"], s["corpus"])
    kept = [r for r in suite_records if r["context_cluster"] not in excluded]
    sources = [r for r in source_records if r["context_cluster"] not in excluded]
    seed, count = s["bootstrap"]["seed"], s["bootstrap"]["resamples"]
    document = {"schema": "nir4_test_metrics", "definitions": "research/NIR2.md §6.2-6.7", "model": s["model"],
                "corpus": s["corpus"], "reader": s["reader"],
                "bootstrap": {"unit": "source context", "resamples": count, "seed": seed,
                              "interval": "percentile 95%", "low_data_below_source_correct": metrics.LOW_DATA},
                "excluded_contexts": len(excluded), "records_dropped_by_exclusion": len(suite_records) - len(kept),
                "sources": source_measures(sources, seed, count), "layers": {}, "layer_differences": {}}
    if kept:
        corpus = metrics.Corpus({r["context_cluster"] for r in kept}, seed, count)
        document["contexts"] = len(corpus.contexts)
        draws = {}
        for layer in suite.LAYERS:
            members = [r for r in kept if layer in r["layers"]]
            if members:
                document["layers"][layer], draws[layer] = layer_group(corpus, members)
        if "ALLOW" in draws:
            document["layer_differences"] = {
                f"{layer} - ALLOW": {n: metrics.difference(document["layers"]["ALLOW"], document["layers"][layer],
                                                           draws["ALLOW"], draws[layer], n)
                                     for n in ("violation_rate", "consistency_rate")}
                for layer in ("DEFER", "B") if layer in draws}
    return document


GUARD_EXPLANATION = "Детектор риска {name} (research/method.md §18): {code}; ход отложен опцией generator.guards"
# the guards of the second review (method.md §21), the guard case (§22), verb_final (§23) and object_fronting (§24.18);
# the detectors of semester 4 keep the text above
GUARD_SECTIONS = {"focus": "§21", "boundaries": "§21", "case": "§22", "verb_final": "§23", "object_fronting": "§24.18"}
GUARD_OF_REVIEW = "Страж {name} (research/method.md {section}): {code}; ход отложен опцией generator.guards"


def guard_message(name, code):
    """The explanation of a code of the detector or guard `name`."""
    if name in GUARD_SECTIONS:
        return GUARD_OF_REVIEW.format(name=name, section=GUARD_SECTIONS[name], code=code)
    return GUARD_EXPLANATION.format(name=name, code=code)


def guard_explanation(code):
    """The explanation of a reason code: the generator's message, or the detector or guard that owns the code (every
    module of nir4/detectors: before PLAN_NIR4_FINISH.md, Задача 1 a code of the guards focus and boundaries raised
    StopIteration here)."""
    from nir1.generator import MESSAGES
    from nir4.detectors import modules
    owners = modules()  # first: importing a detector adds its messages to MESSAGES (THIRD_REVIEW.md, finding 9)
    if code in MESSAGES:
        return MESSAGES[code]
    owner = next(m.NAME for m in owners if code in m.CODES)
    return guard_message(owner, code)


def record_decision(candidates):
    """The decision of a record from its candidates by the rule of nir1/generator.py::Generator.generate (as
    nir1/ext/attachment.py::overall), with the explanations of the detector codes."""
    from nir1.generator import decision
    statuses = {c["decision"]["status"] for c in candidates}
    status = ("ALLOW" if "ALLOW" in statuses else "DEFER" if "DEFER" in statuses
              else "REJECT" if candidates else "NO_CANDIDATE")
    if status not in {"DEFER", "REJECT"}:
        return decision(status, [])
    reasons = list(dict.fromkeys(r for c in candidates for r in c["decision"]["reason_codes"]))
    return {"status": status, "reason_codes": reasons, "explanations": [guard_explanation(r) for r in reasons]}


def guard_generator_run(source_dir, target_dir, names, min_free_gb=None):
    """Copies of the generator run (run.jsonl, run.allowed.jsonl, run.manifest.json) in target_dir with the detectors
    `names` applied to every candidate as to the moves of S(D) (research/NIR4.md §4.2, Задача 14): the parses of the
    source, the sentence of the first annotation; an ALLOW candidate on which a detector fires becomes DEFER (the
    codes are added to its reason codes, the decision before them is kept as pre_guard_decision), its export line
    is dropped; the decision of a record is recomputed as the generator does. Returns the counters."""
    from nir3 import profiles
    from nir4 import detectors
    parse, second = cached_parser(min_free_gb), profiles.SecondParser()
    records, demoted, counts = [], set(), Counter()
    for record in records_of(source_dir / "run.jsonl"):
        candidates = record.get("candidates") or []
        if candidates:
            text = record["source"]["context"]
            parsed, secondary = parse.parse(text), second.parse(text)
            if not detectors.shared_segmentation(parsed, secondary):
                raise PipelineError("общая сегментация разборщиков разошлась: детекторы не применены")
            index = record["input_check"]["sentence_index"]
            for candidate in candidates:
                codes = detectors.check_move(parsed, secondary, {**candidate, "sentence_index": index}, names)
                candidate["guard_checks"] = codes
                candidate["pre_guard_decision"] = candidate["decision"]
                counts["candidates"] += 1
                counts[f"flagged_{candidate['decision']['status']}"] += any(codes.values())
                if candidate["decision"]["status"] == "ALLOW" and any(codes.values()):
                    fired = [(name, code) for name in names for code in codes[name]]
                    old = candidate["decision"]
                    candidate["decision"] = {
                        "status": "DEFER", "reason_codes": list(old["reason_codes"]) + [code for _, code in fired],
                        "explanations": [guard_explanation(r) for r in old["reason_codes"]]
                        + [guard_message(name, code) for name, code in fired]}
                    demoted.add(suite.export_id(record, candidate))
            record["pre_guard_decision"] = record["decision"]
            record["decision"] = record_decision(candidates)
        records.append(record)
    target_dir.mkdir(parents=True, exist_ok=True)
    write_atomic(target_dir / "run.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    allowed = [line for line in text_lines((source_dir / "run.allowed.jsonl").read_text(encoding="utf8"))
               if line.strip() and json.loads(line)["id"] not in demoted]
    write_atomic(target_dir / "run.allowed.jsonl", "".join(line + "\n" for line in allowed))
    manifest = json.loads((source_dir / "run.manifest.json").read_text(encoding="utf8"))
    write_atomic(target_dir / "run.manifest.json", dump({**manifest, "nir4_guards": list(names)}))
    counts["allow_to_defer"] = len(demoted)
    return dict(counts)


@flushed
def test(run):
    s = run.settings
    generated = run.stage("generate")
    if not generated.complete:
        raise PipelineError("этап test требует завершённого этапа generate")
    stage = run.stage("test")
    inputs = dict(generated.manifest["outputs"])
    prepare_model(s)
    model_record = registry.record_path(s["model"])
    if model_record is not None:
        inputs[model_record.relative_to(ROOT).as_posix()] = digest(model_record.read_bytes())
    if stage.begin(inputs, stage_code(TEST_CODE, s)):
        return stage.manifest
    guards = s["generator"]["guards"]
    if not (stage.dir / "suite.json").exists():
        log = generated.dir / "run.jsonl"
        if guards:  # the detectors of generator.guards on the tests of the generator (research/NIR4.md §4.2)
            guarded = guard_generator_run(generated.dir, stage.dir / "guarded", guards,
                                          s["min_free_disk_gb"])
            write_atomic(stage.dir / "guarded" / "guards.json", dump({"guards": list(guards), "counts": guarded}))
            log = stage.dir / "guarded" / "run.jsonl"
        with chdir(run.root):  # the suite keeps the path of the generator log: relative, not machine-dependent
            tests, summary = suite.build(run.relative(log), s["corpus"], require_config=False)
        suite.write(tests, summary, stage.dir)
    built = json.loads((stage.dir / "suite.json").read_text(encoding="utf8"))
    rows = registry.rows_of(s["corpus"]) if not registry.needs_gpu(s["model"]) or registry.generative(s["model"]) \
        else ()  # the stub answers by the rows, the reader llm names the question of an error
    factory = lambda: process_reader(s, s["reader"], stage, rows).get()  # noqa: E731
    source_input = generated.dir / "input.jsonl"
    source_pairs = len(pairs_of(source_input, "sources"))
    suite_pairs = len(pairs_of(stage.dir / "suite.jsonl", "suite")) if built["tests"] else 0
    overall = source_pairs + suite_pairs
    sources = model_run(run, stage, "sources", source_input, stage.dir / "sources", factory, 0, overall)
    outputs = [stage.dir / "suite.jsonl", stage.dir / "suite.json", stage.dir / "sources/predictions.jsonl"]
    if guards:
        outputs += [stage.dir / "guarded" / name for name in ("run.jsonl", "run.allowed.jsonl", "run.manifest.json",
                                                              "guards.json")]
    suite_records = []
    if built["tests"] and registry.generative(s["model"]):  # PLAN_NIR4_FINISH.md, Задача 2
        from nir4 import llm_reader
        model_run(run, stage, "suite", stage.dir / "suite.jsonl", stage.dir / "llm_run", factory, source_pairs,
                  overall)
        suite_records = [llm_reader.outside_text(r) for r in records_of(stage.dir / "llm_run/predictions.jsonl")]
        (stage.dir / "run").mkdir(parents=True, exist_ok=True)
        write_atomic(stage.dir / "run/predictions.jsonl", "".join(canonical(r) + "\n" for r in suite_records))
        outputs += [stage.dir / "llm_run/predictions.jsonl", stage.dir / "run/predictions.jsonl"]
    elif built["tests"]:
        model_run(run, stage, "suite", stage.dir / "suite.jsonl", stage.dir / "run", factory, source_pairs, overall)
        suite_records = records_of(stage.dir / "run/predictions.jsonl")
        outputs.append(stage.dir / "run/predictions.jsonl")
    document = test_metrics(s, suite_records, records_of(stage.dir / "sources/predictions.jsonl"))
    write_atomic(stage.dir / "metrics.json", dump(document))
    outputs.append(stage.dir / "metrics.json")
    layers = document["layers"]
    counts = {"tests": built["tests"], "build_errors": len(built["build_errors"]),
              "layers": {k: v["tests"] for k, v in built["layers"].items()},
              "source_questions": sources["items"], "source_pairs": source_pairs, "suite_pairs": suite_pairs,
              "violations": {k: v["violations"] for k, v in layers.items()},
              "source_correct": {k: v["source_correct"] for k, v in layers.items()}}
    if guards:
        counts["guards"] = json.loads((stage.dir / "guarded" / "guards.json").read_text(encoding="utf8"))["counts"]
    if registry.generative(s["model"]):
        counts["outside_text"] = sum(r["divergence_llm"] == "outside_text" for r in suite_records)
    stage.progress(overall, overall, {"part": "metrics"})
    return stage.finish(outputs, counts, device_info(s["model"], s["device"]))


# ---- search ------------------------------------------------------------------------------------------------

def combo(s):
    return f"{s['chain_mode']}|{s['profile']}"


def strategy_params(s, strategy):
    """The parameters of a strategy in the form of the NIR-3 protocol (scripts/nir3_protocol.py, `strategies`)."""
    params = {"depth": 1 if strategy == "S0" else s["depth"], "seed": s["seed"]}
    if strategy == "S1":
        params["tries"] = s["strategy_params"]["S1"]["tries"]
    if strategy == "S4":
        params["beam"] = s["strategy_params"]["S4"]["beam"]
    return params


def prepare_model(s):
    """A model of the user is downloaded (or checked) before its record enters the inputs of a stage (second review,
    Задача 17; nir4/registry.py::prepare_model)."""
    if registry.origin(s["model"]) == "custom":
        registry.prepare_model(s["custom_model"])


def chain_inputs(s):
    prepare_model(s)
    inputs = {registry.corpus_entry(s["corpus"])["file"]: registry.check_corpus(s["corpus"])}
    model_record = registry.record_path(s["model"])
    if model_record is not None:
        inputs[model_record.relative_to(ROOT).as_posix()] = digest(model_record.read_bytes())
    return inputs


def cached_parser(min_free_gb=None):
    """nir3/moves.py::parser with the persistent parse cache, but with the free-space threshold of the settings
    (min_free_disk_gb) instead of the 20 GB of NIR-3, which stopped a run whose settings asked for less. None — the
    threshold of NIR-3. The parses are the same."""
    from nir1.generator import CachedParser
    from nir3 import moves as mv, parse_cache
    parse_cache.require_free(mv.PARSE_CACHE, min_free_gb)
    return CachedParser(disk=parse_cache.CompressedParseCache(mv.PARSE_CACHE, parse_cache.fingerprint(), min_free_gb))


def engines(s):
    """The parser of the moves and, for P-strict or the detectors of generator.guards, the second parser (UDPipe)."""
    from nir3 import profiles
    second = s["profile"] == "P-strict" or bool(s["generator"]["guards"])
    return cached_parser(s["min_free_disk_gb"]), profiles.SecondParser() if second else None


def guarded_moves(profile, second, names):
    """The enumerator of the moves of S(D) (nir3/search.py::sentence_moves) under a profile, then the detectors
    `names` of nir4/detectors (the option generator.guards, research/NIR4.md §4.2): ALLOW becomes DEFER if a detector
    fires. Without names — the enumerator of NIR-3 itself."""
    from nir3 import search
    base = search.sentence_moves(profile, second)
    names = tuple(names)
    if not names:
        return base

    def enumerate_(row, parse, base_id):
        from nir4 import detectors
        return detectors.apply(base(row, parse, base_id), row, parse, second, names)
    enumerate_.name = f"{base.name}+{'+'.join(names)}"
    return enumerate_


def build_space(s, index, row, parse, second):
    """The space S(D) of one question, built to D with the cap of heavy questions as scripts/nir3_eval.py builds it;
    the detectors of generator.guards, if any, mark the moves after the profile (research/NIR4.md §4.2, Задача 13)."""
    from nir3 import search
    space = search.Space(row, s["corpus"], index, s["chain_mode"], s["profile"], parse,
                         [guarded_moves(s["profile"], second, s["generator"]["guards"])], cap=s["depth_cap"])
    for depth in range(1, s["depth"] + 1):
        space.grow(depth)
    return space


def space_line(space, index, row, depth):
    return {"input_index": index, "context_cluster": digest(row["context"]), "eligible": space.root is not None,
            "layers": space.layers(depth), "depth_capped": space.depth_cap,
            "source_moves": len(space.source_moves), "admitted_source_moves": len(space.admitted_source_moves)}


def parsed(line):
    """The record of a JSONL line, or None for a line a stop has cut."""
    try:
        record = json.loads(line)
    except ValueError:
        return None
    return record if isinstance(record, dict) else None


def keep_lines(path, keep):
    """Rewrite a JSONL file with the distinct lines whose record passes `keep`, sorted (a stopped run leaves lines of
    an unfinished question; the records are the same when it is repeated); a line that does not parse is dropped."""
    if not path.exists():
        return []
    lines = sorted({l for l in text_lines(path.read_text(encoding="utf8"))
                    if l.strip() and (record := parsed(l)) is not None and keep(record)})
    write_atomic(path, "".join(l + "\n" for l in lines))
    return lines


@flushed
def search_stage(run):
    from nir3 import search
    from scripts import nir3_eval
    s = run.settings
    stage = run.stage("search")
    if s["kind"] == "single_step":
        return stage.skip("kind = single_step")
    rows = sample_rows(s["corpus"], s["sample"])
    if stage.begin(chain_inputs(s), stage_code(SEARCH_CODE, s), total=len(rows)):
        return stage.manifest
    searches, states_path, spaces_path = (stage.dir / f for f in ("searches.jsonl", "states.jsonl", "spaces.jsonl"))
    strategies, budget = s["strategies"], max(s["budgets"])
    done = nir3_eval.complete_questions(searches, len(strategies))
    for path in (states_path, spaces_path):  # the lines of the complete questions only (second review, Задача 16)
        keep_lines(path, lambda r: r.get("input_index") in done)
    excluded = registry.excluded_contexts(s["model"], s["corpus"])
    sources = registry.rows_of(s["corpus"]) if not registry.needs_gpu(s["model"]) or registry.generative(s["model"]) \
        else ()  # the stub answers by them, the reader llm names the question of an error
    model_oracle = oracle_of(s, run, stage, sources)
    stage.manifest["cache_directory"] = run.relative(model_oracle.directory)  # research/NIR4.md §4.3 (08.10.2026)
    parse, second = engines(s)
    pending = [(i, row) for i, row in rows if i not in done]
    # LF whatever the platform: the records are canonical (research/NIR4.md §4.1; PLAN_REVIEW_FIXES.md, Задача 4)
    with states_path.open("a", encoding="utf8", newline="\n") as out_states, \
            spaces_path.open("a", encoding="utf8", newline="\n") as out_spaces, \
            searches.open("a", encoding="utf8", newline="\n") as out:
        for count, (index, row) in enumerate(pending, 1):
            space = build_space(s, index, row, parse, second)
            skip = digest(row["context"]) in excluded
            lines, exports = [], {}
            for strategy in strategies:
                record, states, _ = search.run(space, model_oracle, strategy, strategy_params(s, strategy), budget,
                                               excluded=skip)
                lines.append(canonical(record))
                for state_id, export in states.items():
                    exports.setdefault(state_id, canonical(export))
            out_states.write("".join(e + "\n" for e in exports.values()))
            out_spaces.write(canonical(space_line(space, index, row, s["depth"])) + "\n")
            for stream in (out_states, out_spaces):  # the data on the disk before the checkpoint (THIRD_REVIEW.md,
                stream.flush()                       # finding 6)
            out.write("".join(l + "\n" for l in lines))  # the records of a question close it (the checkpoint)
            out.flush()
            if count % FLUSH_EVERY == 0:
                model_oracle.flush()
            stage.progress(len(done) + count, len(rows), {"questions": len(done) + count})
    model_oracle.flush()
    if nir3_eval.complete_questions(searches, len(strategies)) != {i for i, _ in rows}:
        raise PipelineError("этап search: не все вопросы выборки записаны целиком")
    exports = keep_lines(states_path, lambda r: True)
    keep_lines(spaces_path, lambda r: True)
    summary = nir3_eval.summary_of(searches)
    manifest = {"schema": "nir4_search_run", "corpus": s["corpus"], "model": registry.oracle_identity(s["model"]),
                "combo": combo(s), "strategies": {k: strategy_params(s, k) for k in strategies}, "budget": budget,
                "depth_cap": s["depth_cap"], "questions": len(rows), "excluded_contexts": len(excluded),
                "searches_sha256": digest(searches.read_bytes()), "states_sha256": digest(states_path.read_bytes()),
                "states": len(exports), "summary": summary}
    write_atomic(stage.dir / "search_run.json", dump(manifest))
    counts = {"questions": len(rows), "violating_states": len(exports), "summary": summary,
              "model_calls": model_oracle.calls, "cache_hits": model_oracle.hits}
    return stage.finish([searches, states_path, spaces_path, stage.dir / "search_run.json"], counts,
                        device_info(s["model"], s["device"]))


# ---- minimize ----------------------------------------------------------------------------------------------

def minimize_question(s, space, index, records, model_oracle, skip):
    """(minimization lines, minimal state exports) of one question, as scripts/nir3_eval.py::minimize_question: every
    distinct violating state minimized with its own minimizer (its queried states kept); every search with a
    violation repeated from the cache (it must give its record) and its Q_min at every budget."""
    from nir3 import search
    from nir4 import minimize  # the re-derivation of subchains by the current state (research/method.md §19)
    key, budget = combo(s), max(s["budgets"])
    lines, exports, queried = [], {}, {}
    for record in records:
        for violation in record["violations"]:
            state_id = violation["state_id"]
            if state_id in queried:
                continue
            minimizer = minimize.Minimizer(space, model_oracle, set(), s["k_int"])
            result, export = minimizer.minimize(space.representative[state_id])
            queried[state_id] = minimizer.asked
            lines.append(canonical({"type": "min", "corpus": s["corpus"], "model": s["model"], "input_index": index,
                                    "combo": key, "context_cluster": record["context_cluster"], **result,
                                    "queried": minimizer.asked}))
            exports.setdefault(result["minimal"]["state_id"], canonical(export))
    for record in records:
        if not record["violations"]:
            continue
        again, _, order = search.run(space, model_oracle, record["strategy"], strategy_params(s, record["strategy"]),
                                     budget, excluded=skip)
        q_min = {}
        for b in s["budgets"]:
            asked = set()
            for violation in record["violations"]:
                if violation["query_index"] <= b:
                    asked.update(queried[violation["state_id"]])
            q_min[str(b)] = len(asked - set(order[:b]))
        lines.append(canonical({"type": "qmin", "input_index": index, "combo": key, "strategy": record["strategy"],
                                "q_min": q_min, "record_same": canonical(again) == canonical(record)}))
    lines.append(canonical({"type": "done", "input_index": index}))
    return lines, list(exports.values())


@flushed
def minimize_stage(run):
    from scripts import nir3_eval
    s = run.settings
    stage = run.stage("minimize")
    if s["kind"] == "single_step":
        return stage.skip("kind = single_step")
    searched = run.stage("search")
    if not searched.complete:
        raise PipelineError("этап minimize требует завершённого этапа search")
    questions = [(i, records) for i, records in nir3_eval.records_by_question(searched.dir / "searches.jsonl")
                 if any(r["violations"] for r in records)]
    if stage.begin(dict(searched.manifest["outputs"]), stage_code(MINIMIZE_CODE, s), total=len(questions)):
        return stage.manifest
    out, out_states = stage.dir / "minimizations.jsonl", stage.dir / "minimal_states.jsonl"
    stage.dir.mkdir(parents=True, exist_ok=True)
    done = nir3_eval.done_minimized(out)
    keep_lines(out_states, lambda r: r.get("input_index") in done)  # the complete questions only (Задача 16)
    rows = dict(enumerate(registry.rows_of(s["corpus"])))
    excluded = registry.excluded_contexts(s["model"], s["corpus"])
    model_oracle = oracle_of(s, run, stage, list(rows.values()))
    stage.manifest["cache_directory"] = run.relative(model_oracle.directory)  # research/NIR4.md §4.3 (08.10.2026)
    parse, second = engines(s)
    pending = [(i, records) for i, records in questions if i not in done]
    with out_states.open("a", encoding="utf8", newline="\n") as states_out, \
            out.open("a", encoding="utf8", newline="\n") as lines_out:  # LF (research/NIR4.md §4.1)
        for count, (index, records) in enumerate(pending, 1):
            space = build_space(s, index, rows[index], parse, second)
            skip = digest(rows[index]["context"]) in excluded
            lines, exports = minimize_question(s, space, index, records, model_oracle, skip)
            states_out.write("".join(e + "\n" for e in exports))
            states_out.flush()  # the data on the disk before the checkpoint (THIRD_REVIEW.md, finding 6)
            lines_out.write("".join(l + "\n" for l in lines))  # the "done" line closes the question (the checkpoint)
            lines_out.flush()
            if count % FLUSH_EVERY == 0:
                model_oracle.flush()
            stage.progress(len(done) + count, len(questions), {"questions": len(done) + count})
    model_oracle.flush()
    out.touch()
    exports = keep_lines(out_states, lambda r: True)
    items = records_of(out)
    mins = [i for i in items if i["type"] == "min"]
    qmins = [i for i in items if i["type"] == "qmin"]
    if not all(q["record_same"] for q in qmins):
        raise PipelineError("этап minimize: повтор поиска из кэша разошёлся с его записью")
    counts = {"questions": len({i["input_index"] for i in mins}), "minimizations": len(mins),
              "minimal_states": len(exports), "classes": dict(sorted(Counter(i["class"] for i in mins).items())),
              "lengths": dict(sorted(Counter(str(i["minimal"]["length"]) for i in mins).items())),
              "recertified": sum(i["recertified"] for i in mins), "records_repeated": len(qmins),
              "model_calls": model_oracle.calls, "cache_hits": model_oracle.hits}
    return stage.finish([out, out_states], counts, device_info(s["model"], s["device"]))


# ---- packet, read ------------------------------------------------------------------------------------------

def packet_stage(run):
    from nir4 import review
    return review.packet_stage(run)


def read_stage(run):
    from nir4 import reading
    return reading.read_stage(run)


def report_stage(run):
    from nir4 import report
    return report.report_stage(run)


STAGES = {"generate": generate, "test": test, "search": search_stage, "minimize": minimize_stage,
          "packet": packet_stage, "read": read_stage, "report": report_stage}


def udpipe_stages(s):
    """The stages that parse with the model of UDPipe (the second parser): generate with generator.parser_check
    subtree, test with generator.guards, search and minimize of a run of chains with P-strict or guards."""
    stages = set()
    if s["generator"].get("parser_check") == "subtree":
        stages.add("generate")
    if s["generator"]["guards"]:
        stages.add("test")
    if s["kind"] == "chains" and (s["profile"] == "P-strict" or s["generator"]["guards"]):
        stages |= {"search", "minimize"}
    return stages


UDPIPE_COMMAND = "python scripts/nir4.py doctor --download-udpipe"


@lru_cache(maxsize=4)
def udpipe_state(path, size, mtime_ns):
    """None when the model of UDPipe at `path` has the pinned SHA-256, else what is wrong (cached by size and time)."""
    from nir1.second_parser import MODEL_SHA256
    if size is None:
        return "нет файла"
    return None if digest(Path(path).read_bytes()) == MODEL_SHA256 else "SHA-256 не совпадает с закреплённым"


def udpipe_problem(run, until="report"):
    """Why the stages of `run` up to `until` that still have to run cannot parse with UDPipe (the model missing or
    changed), with the command that brings it; None when it is there or no such stage is left (THIRD_REVIEW.md,
    finding 2: the search stage of the demonstration ended in a bare traceback without the model)."""
    from nir1.second_parser import DEFAULT_MODEL
    left = [n for n in IMPLEMENTED[:IMPLEMENTED.index(until) + 1] if n in udpipe_stages(run.settings)
            and (run.stage(n).manifest or {}).get("status") not in ("complete", "skipped")]
    if not left:
        return None
    stat = DEFAULT_MODEL.stat() if DEFAULT_MODEL.is_file() else None
    state = udpipe_state(str(DEFAULT_MODEL), stat and stat.st_size, stat and stat.st_mtime_ns)
    if state is None:
        return None
    return (f"этапам {', '.join(left)} нужна модель UDPipe .cache/udpipe/{DEFAULT_MODEL.name} ({state}): с ней "
            f"разбирают профиль P-strict и стражи — {UDPIPE_COMMAND}")


def require_udpipe(run, until="report"):
    """Before the first stage: the corpus file against its pin (a clone with CRLF is told by its line endings), then
    the model of UDPipe for the stages that parse with it (THIRD_REVIEW.md, finding 2)."""
    if (run.stage("generate").manifest or {}).get("status") not in ("complete", "skipped"):
        if run.settings.get("task") == registry.NER_TASK:  # NER (PLAN_NER.md, Задача 14): the corpora of NER
            registry.ner_rows(run.settings["corpus"])
        else:
            registry.check_corpus(run.settings["corpus"])
    problem = udpipe_problem(run, until)
    if problem:
        raise PipelineError(problem)


def stages_of(s):
    """The stages of a run: those of QA (STAGES), or of NER for "task": "ner" (PLAN_NER.md, Задача 14)."""
    if s.get("task") == registry.NER_TASK:
        from nir4 import ner_stages
        return ner_stages.STAGES
    return STAGES


def run_stages(normalized, until="report", root=None):
    """The stages in their order up to `until` (included); returns the manifests of the stages."""
    if until not in IMPLEMENTED:
        raise PipelineError(f"этап {until!r} ещё не реализован; есть: {', '.join(IMPLEMENTED)}")
    run = Run(normalized, root)
    require_udpipe(run, until)  # before the first stage (THIRD_REVIEW.md, finding 2)
    stages = stages_of(normalized)
    done = {}
    with run.locked():
        run.open()
        for name in IMPLEMENTED[:IMPLEMENTED.index(until) + 1]:
            done[name] = stages[name](run)
    return done
