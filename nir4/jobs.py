"""The job queue of the complex (PLAN_NIR4.md, Задача 15; contract research/NIR4.md §4.4).

A job is a run of the pipeline with settings checked by the schema (nir4/settings.py). The registry is the SQLite
file outputs/nir4/jobs.sqlite (table jobs, one row per job; not in git). A job runs as a separate process

  .venv/Scripts/python.exe scripts/nir4.py run <settings.json> --until STAGE --root ROOT --job ID

given as a list of arguments, without a shell; the interface never runs commands of its requests. Its output goes to
the log outputs/nir4/logs/<id>.log; its state, stage, progress and checkpoint are read from the manifests of the
stages (stage.json). At most one job with the GPU (device = cuda) runs at a time, the jobs without the GPU (the stub,
the checks) wait only for each other. Before a job with the GPU starts, nvidia-smi and the free disk space are
checked: with less than MIN_FREE_VRAM_MIB of video memory (the threshold of nir4/pipeline.py) or less than
min_free_disk_gb on the disk the job does not start and stays queued with the reason in `error` (the next tick tries
again). Stop ends the process (with its children); the checkpoints of the stages make the continuation possible:
resume puts the job back into the queue with the same id, and its run continues where it stopped.

States: queued → starting → running → complete / failed / stopped; starting — the job is taken by one scheduler
(a conditional UPDATE) while its process is launched; stopping between the request to stop and the end of the
process. Every transition is conditional on the state it leaves (PLAN_REVIEW_FIXES.md, Задача 8), and the steps
that read and then write take the write lock first (BEGIN IMMEDIATE). tick() is the whole scheduler: it refreshes the running jobs and starts what may start; the web server calls
it in a background thread, tests call it directly.

A job of the kind `checks` (Задача 19) runs the six checks of NIR-1–3 and the test of the snapshot (nir4/checks.py):

  .venv/Scripts/python.exe scripts/nir4.py checks --root ROOT --job ID --only NAME ...

Its settings are the list of the checks; it needs no GPU and is not held back by the disk (it writes a few kilobytes);
its progress is the result file outputs/nir4/logs/checks/<id>.json; one job of checks at a time.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

from nir4 import pipeline, settings as settings_module
from scripts.audit_sberquad import canonical, digest

ROOT = pipeline.ROOT
# the interpreter of the jobs is the one of the server (.venv/Scripts/python.exe when it is started as TESTING.md says;
# a fresh environment of scripts/nir4_install_check.py runs its jobs with its own interpreter — Задача 20)
PYTHON = Path(sys.executable)
CLI = ROOT / "scripts" / "nir4.py"
DB = Path("outputs/nir4/jobs.sqlite")
LOGS = Path("outputs/nir4/logs")
KINDS = ("pipeline", "checks")
# starting — the job is taken by one scheduler (a conditional UPDATE) and its process is being launched (REVIEW.md,
# finding 3; PLAN_REVIEW_FIXES.md, Задача 8)
STATES = ("queued", "starting", "running", "stopping", "complete", "failed", "stopped")
ACTIVE = ("queued", "starting", "running", "stopping")
WORKING = ("starting", "running", "stopping")  # a process is launched or may run: the slot of its device is busy
MIN_FREE_VRAM_MIB = pipeline.MIN_FREE_VRAM_MIB
ERROR_TAIL = 2000  # characters of the log kept as the error of a failed job
RATE_WINDOW = 50  # last checkpoints of the generator its rate is measured on (stage_progress)
LOG_TAIL = 20000  # bytes of the log the page of a job shows
COLUMNS = {"id": "TEXT PRIMARY KEY", "kind": "TEXT", "settings": "TEXT", "settings_sha256": "TEXT", "run": "TEXT",
           "output": "TEXT", "until": "TEXT", "state": "TEXT", "needs_gpu": "INTEGER", "pid": "INTEGER",
           "exit_code": "INTEGER", "stage": "TEXT", "progress": "TEXT", "checkpoint": "TEXT", "log": "TEXT",
           "device": "TEXT", "attempts": "INTEGER", "error": "TEXT", "created_utc": "TEXT", "started_utc": "TEXT",
           "finished_utc": "TEXT", "updated_utc": "TEXT",
           # the creation time of the process of the job: with the pid it tells the process from another one that got
           # the same pid after the end of the job (REVIEW.md, finding 2; PLAN_REVIEW_FIXES.md, Задача 7)
           "pid_created": "INTEGER"}
JSON_COLUMNS = ("settings", "progress", "device")
LOST = "процесс задачи не найден после перезапуска сервера; продолжите задачу"
INTERRUPTED = "запуск задачи прерван: сервер остановился до запуска процесса; продолжите задачу"
STARTING_TIMEOUT = 120  # seconds a job may stay `starting` without a process before it counts as interrupted


class JobError(ValueError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def seconds_since(moment):
    try:
        return (datetime.now(timezone.utc) - datetime.fromisoformat(moment)).total_seconds()
    except (TypeError, ValueError):
        return float("inf")


def free_gb(path):
    from nir3.parse_cache import free_gb as measure
    return measure(path)


def ps_started(pid, run=subprocess.run):
    """The start time of a running process by `ps -o stat= -o lstart= -p <pid>` (macOS, BSD: systems without /proc;
    second review, finding 12): the text of lstart, or None for no such process or a zombie."""
    try:
        done = run(["ps", "-o", "stat=", "-o", "lstart=", "-p", str(int(pid))], capture_output=True, text=True,
                   timeout=10)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    line = done.stdout.strip()
    if done.returncode or not line:
        return None
    state, _, started = line.partition(" ")
    if state.startswith("Z"):
        return None
    return " ".join(started.split()) or None


def process_created(pid):
    """The creation time of the running process with this pid — Windows: GetProcessTimes (100 ns since 1601), Linux: the
    start time of /proc/<pid>/stat (clock ticks since boot), a system without /proc (macOS, BSD): the start time of
    `ps` (ps_started) — or None when no such process runs."""
    if not pid:
        return None
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return None
        try:
            code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value != 259:  # STILL_ACTIVE
                return None
            times = [wintypes.FILETIME() for _ in range(4)]
            if not kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
                return None
            return (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
        finally:
            kernel.CloseHandle(handle)
    if not Path("/proc/self/stat").exists():
        return ps_started(pid)
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text()
        return int(stat.rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def alive(pid, created):
    """Whether the process of a job still runs: a process with this pid and this creation time. Without the time (a
    row of the former schema) or with another one the process is not the job's (REVIEW.md, finding 2)."""
    return bool(pid) and created is not None and process_created(pid) == created


def kill_tree(pid, created):
    """End the process of a job with the processes it started (the generator runs as a child of the pipeline) — only
    when it is the job's (alive): a process that got the pid of the job is not touched. Whether it was ended."""
    if not alive(pid, created):
        return False
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"], capture_output=True, check=False)
    else:
        import signal
        try:
            group = os.getpgid(int(pid))
            # the group only when the job leads it (launch: start_new_session); never the group of this process —
            # it would end the server or the test runner with its shell (second review, Задача 21: the first CI run)
            if group == int(pid) and group != os.getpgrp():
                os.killpg(group, signal.SIGTERM)
            else:
                os.kill(int(pid), signal.SIGTERM)
        except OSError:
            pass
    return True


def generator_checkpoints(directory):
    """Modification times of the checkpoint files of the generator (one per question), oldest first."""
    try:
        return sorted(entry.stat().st_mtime for entry in os.scandir(directory) if entry.name.endswith(".json"))
    except OSError:
        return []


@lru_cache(maxsize=16)
def questions_in(path, size, mtime_ns):
    """Non-empty lines of the sample file of a run (cached by its size and time)."""
    return sum(1 for line in Path(path).read_bytes().splitlines() if line.strip())


def stage_progress(stage):
    """{"done", "total", "seconds", "eta_seconds"} of a stage (research/NIR4.md §4.4, Задача 16). `seconds` is the
    working time recorded in stage.json (it adds up over stops); `eta_seconds` — the remaining time of a partial stage
    at its rate so far, (total − done) × seconds / done, or None while it cannot be estimated. The generator is one
    child process that records its progress in stage.json only at the end, so for a partial generate the questions
    done are its checkpoint files (run.checkpoints/, one per question), the rate is that of the last RATE_WINDOW of
    them, by their modification times, and the total is the sample written before it starts (input.jsonl)."""
    manifest = stage.manifest
    done, total = manifest["progress"].get("done"), manifest["progress"].get("total")
    seconds = manifest.get("seconds") or 0.0
    partial, per_unit = manifest["status"] == "partial", None
    if partial and stage.name == "generate":
        sample = stage.dir / "input.jsonl"
        if total is None and sample.exists():
            stat = sample.stat()
            total = questions_in(str(sample), stat.st_size, stat.st_mtime_ns)
        times = generator_checkpoints(stage.dir / "run.checkpoints")
        if times:
            done, recent = len(times), times[-RATE_WINDOW:]
            if len(recent) >= 2 and recent[-1] > recent[0]:
                per_unit = (recent[-1] - recent[0]) / (len(recent) - 1)
    elif partial and isinstance(done, int) and done > 0 and seconds > 0:
        per_unit = seconds / done
    eta = None
    if per_unit is not None and isinstance(total, int) and isinstance(done, int) and total >= done:
        eta = round((total - done) * per_unit)
    return {"done": done, "total": total, "seconds": round(seconds, 1), "eta_seconds": eta}


def launch(command, log, env):
    """Start a job process; its stdout and stderr go to the log (appended)."""
    flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    with open(log, "ab") as stream:
        return subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                cwd=ROOT, env=env, shell=False, **flags)


class Queue:
    """The registry and the scheduler. `root` is the project (tests give another one); the probes of the card and of
    the disk, the launcher and the killer of processes can be replaced by tests."""

    def __init__(self, root=None, gpu_probe=None, disk_probe=None, launcher=None, min_free_vram_mib=MIN_FREE_VRAM_MIB,
                 python=None, killer=None):
        self.root = Path(root) if root else ROOT
        self.db, self.logs = self.root / DB, self.root / LOGS
        self.gpu_probe = gpu_probe or pipeline.gpu_state
        self.disk_probe = disk_probe or free_gb
        self.launcher = launcher or launch
        self.killer = killer or kill_tree
        self.min_free_vram_mib = min_free_vram_mib
        self.python = Path(python) if python else PYTHON
        self.processes = {}  # id -> Popen of the jobs this queue started
        self.db.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute(f"CREATE TABLE IF NOT EXISTS jobs ({', '.join(f'{k} {v}' for k, v in COLUMNS.items())})")
            present = {row["name"] for row in db.execute("PRAGMA table_info(jobs)")}
            for column, kind in COLUMNS.items():  # a registry of a former schema gets the new columns (NULL)
                if column not in present:
                    db.execute(f"ALTER TABLE jobs ADD COLUMN {column} {kind}")

    # ---- the registry ------------------------------------------------------------------------------------------

    @contextmanager
    def connect(self, immediate=False):
        """A connection that commits and is closed at once (an open one keeps the file locked on Windows). With
        `immediate` the transaction takes the write lock at once (BEGIN IMMEDIATE): what it reads stays true until it
        writes — for the steps that read and then write (submit, stop, resume)."""
        connection = sqlite3.connect(self.db, timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            if immediate:
                connection.isolation_level = None
                connection.execute("BEGIN IMMEDIATE")
                try:
                    yield connection
                except BaseException:
                    connection.execute("ROLLBACK")
                    raise
                connection.execute("COMMIT")
            else:
                with connection:
                    yield connection
        finally:
            connection.close()

    @staticmethod
    def decode(row):
        job = dict(row)
        for key in JSON_COLUMNS:
            job[key] = json.loads(job[key]) if job[key] is not None else None
        return job

    def get(self, job_id, db=None):
        if db is None:
            with self.connect() as db:
                return self.get(job_id, db)
        row = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise JobError(f"задачи {job_id} нет")
        return self.decode(row)

    def jobs(self, db=None):
        if db is None:
            with self.connect() as db:
                return self.jobs(db)
        return [self.decode(r) for r in db.execute("SELECT * FROM jobs ORDER BY created_utc, id")]

    def update(self, job_id, expect=None, db=None, **fields):
        """Write fields of a job; with `expect` (a state or a tuple of states) only while the job is in one of them —
        a conditional transition (PLAN_REVIEW_FIXES.md, Задача 8). The number of rows written (0 or 1)."""
        fields["updated_utc"] = now()
        for key in JSON_COLUMNS:
            if key in fields and fields[key] is not None:
                fields[key] = json.dumps(fields[key], ensure_ascii=False, sort_keys=True)
        unknown = set(fields) - set(COLUMNS)
        if unknown:
            raise JobError(f"неизвестные поля задачи: {sorted(unknown)}")
        expected = (expect,) if isinstance(expect, str) else tuple(expect or ())
        where = "id = ?" + (f" AND state IN ({', '.join('?' for _ in expected)})" if expected else "")
        statement = f"UPDATE jobs SET {', '.join(f'{k} = ?' for k in fields)} WHERE {where}"
        if db is not None:
            return db.execute(statement, (*fields.values(), job_id, *expected)).rowcount
        with self.connect() as db:
            return db.execute(statement, (*fields.values(), job_id, *expected)).rowcount

    def submit(self, value, until=None, kind="pipeline"):
        """A new queued job for settings (a JSON object or a normalized one); SettingsError with every problem of the
        settings, JobError if the job cannot be queued. kind `checks`: value — {"checks": [names]} or None (all)."""
        if kind not in KINDS:
            raise JobError(f"вид задачи {kind!r} неизвестен; есть: {', '.join(KINDS)}")
        if kind == "checks":
            return self.submit_checks(value)
        normalized = settings_module.normalize({k: v for k, v in value.items()
                                                if k not in ("output", "prediction_cache")
                                                or value.get(k) is not None})
        if until is not None and until not in pipeline.IMPLEMENTED:
            raise JobError(f"этап {until!r} неизвестен; есть: {', '.join(pipeline.IMPLEMENTED)}")
        sha = settings_module.settings_sha256(normalized)
        created = now()
        job_id = "j" + created[:19].replace("-", "").replace(":", "") + "-" + sha[:8]
        with self.connect(immediate=True) as db:  # the check and the insert see one state of the registry
            busy = [j for j in self.jobs(db) if j["state"] in ACTIVE
                    and settings_module.fold(j["output"]) == settings_module.fold(normalized["output"])]
            if busy:
                raise JobError(f"каталог прогона {normalized['output']} занят задачей {busy[0]['id']} "
                               f"({busy[0]['state']})")
            return self.insert(job_id, {"kind": kind, "settings": normalized, "settings_sha256": sha,
                                        "run": normalized["name"], "output": normalized["output"], "until": until,
                                        "needs_gpu": int(normalized["device"] == "cuda")}, created, db)

    def submit_checks(self, value=None):
        """A queued job of the checks of the integrity (all, or {"checks": [names]})."""
        from nir4 import checks
        if value is not None and not (isinstance(value, dict) and set(value) <= {"checks"}):
            raise JobError('задача проверок принимает только {"checks": [имена]}')
        try:
            chosen = checks.names((value or {}).get("checks"))
        except checks.ChecksError as error:
            raise JobError(str(error)) from None
        normalized = {"schema": checks.SCHEMA, "checks": chosen}
        with self.connect(immediate=True) as db:
            busy = [j for j in self.jobs(db) if j["state"] in ACTIVE and j["kind"] == "checks"]
            if busy:
                raise JobError(f"проверки уже в очереди или идут: задача {busy[0]['id']} ({busy[0]['state']})")
            created = now()
            sha = digest(canonical(normalized))
            job_id = "j" + created[:19].replace("-", "").replace(":", "") + "-" + sha[:8]
            return self.insert(job_id, {"kind": "checks", "settings": normalized, "settings_sha256": sha,
                                        "run": "checks", "output": checks.RESULTS.as_posix(), "until": None,
                                        "needs_gpu": 0}, created, db)

    def insert(self, job_id, facts, created, db):
        """Insert a queued job within the transaction `db`; its id gets -2, -3, … if taken."""
        row = {"id": job_id, **facts, "settings": json.dumps(facts["settings"], ensure_ascii=False, sort_keys=True),
               "state": "queued", "pid": None, "exit_code": None, "stage": None, "progress": json.dumps({}),
               "checkpoint": None, "log": (LOGS / f"{job_id}.log").as_posix(), "device": None, "attempts": 0,
               "error": None, "created_utc": created, "started_utc": None, "finished_utc": None,
               "updated_utc": created, "pid_created": None}
        # the hash of the settings leaves out the name and the directory: the same settings under two names in one
        # second would give one id, so the later job gets the suffix -2, -3, ... (research/NIR4.md §4.4, Задача 15)
        for number in range(1, 100):
            row["id"] = job_id if number == 1 else f"{job_id}-{number}"
            row["log"] = (LOGS / f"{row['id']}.log").as_posix()
            try:
                db.execute(f"INSERT INTO jobs ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})",
                           tuple(row.values()))
                return self.get(row["id"], db)
            except sqlite3.IntegrityError:
                continue
        raise JobError(f"задача {job_id}: слишком много задач с теми же настройками в одну секунду")

    # ---- the state of a run --------------------------------------------------------------------------------------

    def checks_result(self, job):
        """The result file of a job of checks, or None while it is not written."""
        from nir4 import checks
        path = checks.result_path(self.root, job["id"])
        try:
            return json.loads(path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            return None

    def checks_progress(self, job):
        document = self.checks_result(job)
        total = len(job["settings"]["checks"])
        done = len(document["checks"]) if document else 0
        seconds = sum(c["seconds"] for c in document["checks"]) if document else 0.0
        eta = round((total - done) * seconds / done) if 0 < done < total and seconds > 0 else None
        finished = bool(document and document.get("finished_utc") and done == total)
        progress = {"checks": {"done": done, "total": total, "seconds": round(seconds, 1), "eta_seconds": eta}}
        return (None if finished else "checks"), progress, ("checks" if finished else None)

    def progress_of(self, job):
        """(stage, progress, checkpoint) of a job by the manifests of its stages (a job of checks — by its result)."""
        if job["kind"] == "checks":
            return self.checks_progress(job)
        run = pipeline.Run(job["settings"], self.root)
        progress, stage, checkpoint = {}, None, None
        until = job["until"] or pipeline.IMPLEMENTED[-1]
        for name in pipeline.IMPLEMENTED[:pipeline.IMPLEMENTED.index(until) + 1]:
            current = run.stage(name)
            manifest = current.manifest
            if not manifest:
                continue
            if manifest.get("progress"):
                progress[name] = stage_progress(current)
            if manifest["status"] in ("complete", "skipped"):
                checkpoint = name
            elif stage is None:
                stage = name
        return stage, progress, checkpoint

    def finished(self, job):
        """Whether every stage of the job up to `until` is complete or skipped (every check has run)."""
        if job["kind"] == "checks":
            return self.checks_progress(job)[2] == "checks"
        run = pipeline.Run(job["settings"], self.root)
        until = job["until"] or pipeline.IMPLEMENTED[-1]
        names = pipeline.IMPLEMENTED[:pipeline.IMPLEMENTED.index(until) + 1]
        return all((run.stage(n).manifest or {}).get("status") in ("complete", "skipped") for n in names)

    def log_tail(self, job):
        path = self.root / job["log"]
        if not path.exists():
            return ""
        return path.read_bytes()[-ERROR_TAIL:].decode("utf8", errors="replace")

    def log_of(self, job, limit=LOG_TAIL):
        """The end of the log of a job for its page: (text, truncated); a line cut by the limit is dropped."""
        path = self.root / job["log"]
        if not path.exists():
            return "", False
        size = path.stat().st_size
        with open(path, "rb") as stream:
            stream.seek(max(0, size - limit))
            data = stream.read()
        if size > limit:
            data = data.split(b"\n", 1)[-1]
        return data.decode("utf8", errors="replace"), size > limit

    # ---- the scheduler -----------------------------------------------------------------------------------------

    def refresh(self, job):
        """Update a running or stopping job: progress, and the end of its process."""
        stage, progress, checkpoint = self.progress_of(job)
        process = self.processes.get(job["id"])
        code = process.poll() if process is not None else None
        # without the process object (the server was started again) the process is the job's only if its pid and its
        # creation time match (REVIEW.md, finding 2; PLAN_REVIEW_FIXES.md, Задача 7)
        running = code is None if process is not None else alive(job["pid"], job.get("pid_created"))
        if running:
            self.update(job["id"], expect=job["state"], stage=stage, progress=progress, checkpoint=checkpoint)
            return
        self.processes.pop(job["id"], None)
        if job["state"] == "stopping":
            state, error = "stopped", None
        elif (code == 0 or code is None) and self.finished(job):
            state, error = "complete", None
        else:
            state = "failed"
            error = LOST if process is None else (self.log_tail(job) or f"процесс завершился с кодом {code}")
        written = self.update(job["id"], expect=job["state"], state=state, exit_code=code, stage=stage,
                              progress=progress, checkpoint=checkpoint, error=error, finished_utc=now(), pid=None,
                              pid_created=None)
        if not written and job["state"] == "running":  # a stop came meanwhile: the process has ended, it is stopped
            self.update(job["id"], expect="stopping", state="stopped", exit_code=code, stage=stage, progress=progress,
                        checkpoint=checkpoint, finished_utc=now(), pid=None, pid_created=None)

    def refusal(self, job):
        """The reason a queued job may not start now, or None; with the snapshot of the device. The checks write a few
        kilobytes and use no GPU: nothing holds them back."""
        s = job["settings"]
        disk = round(self.disk_probe(self.root), 1)
        if job["kind"] == "checks":
            return None, {"device": "cpu", "disk_free_gb": disk, "gpu": None}
        snapshot = {"device": s["device"], "disk_free_gb": disk, "gpu": None}
        holder = pipeline.lock_holder(pipeline.Run(s, self.root).dir)  # a process outside the queue (second review,
        if holder is not None:                                          # finding 10; Задача 16)
            return (f"каталог прогона {s['output']} занят другим процессом (pid {holder}); задача ждёт, пока он "
                    "освободится"), snapshot
        if disk < s["min_free_disk_gb"]:
            return f"мало места на диске: свободно {disk} ГБ, нужно не меньше {s['min_free_disk_gb']}", snapshot
        if job["needs_gpu"]:
            state = self.gpu_probe()
            snapshot["gpu"] = state
            if state is None:
                return "nvidia-smi недоступен: GPU не найден", snapshot
            need = self.min_free_vram(s["model"])
            if state["memory_free_mib"] < need:
                return (f"карта занята: свободно {state['memory_free_mib']} МиБ видеопамяти из "
                        f"{state['memory_total_mib']}, нужно не меньше {need} (загрузка "
                        f"{state['utilization_percent']} %)"), snapshot
        return None, snapshot

    def min_free_vram(self, model):
        """The free video memory a job needs before it starts: the threshold of the queue, or the memory of the record
        of a generative model when it is larger — as the stage itself checks it (nir4/pipeline.py::process_reader;
        THIRD_REVIEW.md, finding 3). A model of the user without its record keeps the threshold of the queue."""
        from nir4 import registry
        try:
            return max(self.min_free_vram_mib, registry.min_free_mib(model) or 0)
        except registry.RegistryError:
            return self.min_free_vram_mib

    def command(self, job):
        if job["kind"] == "checks":
            return [str(self.python), str(CLI), "checks", "--root", str(self.root), "--job", job["id"], "--only",
                    *job["settings"]["checks"]]
        settings_path = self.logs / f"{job['id']}.settings.json"
        return [str(self.python), str(CLI), "run", str(settings_path), "--until",
                job["until"] or pipeline.IMPLEMENTED[-1], "--root", str(self.root), "--job", job["id"]]

    def start(self, job):
        """Start a queued job: it is taken by a conditional UPDATE (queued → starting), so one scheduler launches it
        even when two run on one registry; then the process; then running — unless a stop came meanwhile (the
        process is ended at once). A launch that fails makes the job failed, with the error, without a retry
        (REVIEW.md, findings 3 and 12; PLAN_REVIEW_FIXES.md, Задача 8)."""
        reason, snapshot = self.refusal(job)
        if reason is not None:
            self.update(job["id"], expect="queued", error=reason, device=snapshot)
            return False
        attempt = job["attempts"] + 1
        if not self.update(job["id"], expect="queued", state="starting", attempts=attempt, error=None, device=snapshot,
                           started_utc=now(), finished_utc=None, exit_code=None):
            return False  # another scheduler took it, or it was stopped
        log = self.root / job["log"]
        try:
            self.logs.mkdir(parents=True, exist_ok=True)
            settings_path = self.logs / f"{job['id']}.settings.json"
            pipeline.write_atomic(settings_path, settings_module.dumps(job["settings"]))
            with open(log, "ab") as stream:
                stream.write(f"== задача {job['id']}, попытка {attempt}, {now()}\n".encode("utf8"))
            env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
            process = self.launcher(self.command(job), log, env)
        except Exception as error:  # noqa: BLE001 — the job fails with the reason instead of retrying every tick
            message = f"запуск процесса не удался: {type(error).__name__}: {error}"
            self.update(job["id"], expect=("starting", "stopping"), state="failed", error=message,
                        finished_utc=now())
            try:
                with open(log, "ab") as stream:
                    stream.write(f"== {message}\n".encode("utf8"))
            except OSError:
                pass
            return False
        self.processes[job["id"]] = process
        created = process_created(process.pid)
        if not self.update(job["id"], expect="starting", state="running", pid=process.pid, pid_created=created):
            # stopped between the capture and the launch: the job is stopping, its process is ended now
            self.update(job["id"], pid=process.pid, pid_created=created)
            self.killer(process.pid, created)
        return True

    def tick(self):
        """One pass of the scheduler: refresh the running jobs, then start the first queued job of each kind of
        device that is free (one job with the GPU, one without)."""
        jobs = self.jobs()
        for job in jobs:
            if job["state"] in ("running", "stopping"):
                self.refresh(job)
            elif job["state"] == "starting" and job["id"] not in self.processes and job["pid"] is None \
                    and seconds_since(job["updated_utc"]) > STARTING_TIMEOUT:
                # taken by a scheduler that stopped before launching the process (the server ended): nothing runs
                self.update(job["id"], expect="starting", state="failed", error=INTERRUPTED, finished_utc=now())
        jobs = self.jobs()
        busy = {j["needs_gpu"] for j in jobs if j["state"] in WORKING}
        for job in jobs:
            if job["state"] == "queued" and job["needs_gpu"] not in busy:
                if self.start(job):
                    busy.add(job["needs_gpu"])
        return self.jobs()

    # ---- the actions of a user ---------------------------------------------------------------------------------

    def stop(self, job_id):
        """Stop a job: a queued one at once, a running one by ending its process (then stopped at the next tick); a
        stopping one whose process is still alive — by ending it again."""
        for _ in range(10):  # each transition is conditional: if the state changed meanwhile, read it again
            job = self.get(job_id)
            if job["state"] == "queued":
                if self.update(job_id, expect="queued", state="stopped", finished_utc=now()):
                    break
            elif job["state"] == "starting":  # its process is being launched: start() ends it after the launch
                if self.update(job_id, expect="starting", state="stopping"):
                    break
            elif job["state"] == "running":
                if job_id not in self.processes and not alive(job["pid"], job["pid_created"]):
                    # the server was started again and the pid is not the process of the job: nothing is ended
                    if self.update(job_id, expect="running", state="failed", error=LOST, finished_utc=now(), pid=None,
                                   pid_created=None):
                        break
                    continue
                if self.update(job_id, expect="running", state="stopping"):
                    self.killer(job["pid"], job["pid_created"])
                    break
            elif job["state"] == "stopping":
                # «Остановить» again: a process that outlived the first ending is ended again (its own process, or
                # after a restart the process of the job by pid and creation time; PLAN_REVIEW_FIXES.md, Задача 24)
                process = self.processes.get(job_id)
                if job["pid"] is not None and ((process is not None and process.poll() is None)
                                               or (process is None and alive(job["pid"], job["pid_created"]))):
                    self.killer(job["pid"], job["pid_created"])
                break
            else:
                raise JobError(f"задача {job_id} не выполняется ({job['state']})")
        return self.get(job_id)

    def resume(self, job_id):
        """Put a stopped or failed job back into the queue with the same id; its run continues from its checkpoints."""
        process = self.processes.get(job_id)
        with self.connect(immediate=True) as db:
            job = self.get(job_id, db)
            if job["state"] not in ("stopped", "failed"):
                raise JobError(f"продолжить можно остановленную или упавшую задачу, а эта — {job['state']}")
            if (process is not None and process.poll() is None) or alive(job["pid"], job["pid_created"]):
                raise JobError(f"процесс задачи {job_id} ещё работает (pid {job['pid'] or process.pid}); дождитесь его "
                               "завершения")
            busy = [j for j in self.jobs(db) if j["state"] in ACTIVE and j["output"] == job["output"]
                    and j["id"] != job_id]
            if busy:
                raise JobError(f"каталог прогона {job['output']} занят задачей {busy[0]['id']}")
            self.update(job_id, db=db, state="queued", error=None, exit_code=None, finished_utc=None)
            return self.get(job_id, db)

    def device(self):
        """The state of the card and of the disk for the main page."""
        return {"gpu": self.gpu_probe(), "disk_free_gb": round(self.disk_probe(self.root), 1),
                "min_free_disk_gb": settings_module.DEFAULTS["min_free_disk_gb"],
                "min_free_vram_mib": self.min_free_vram_mib}
