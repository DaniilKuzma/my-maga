"""The application of the web interface (PLAN_NIR4.md, задачи 15–19): the main page with the state of the queue, of the
device and of the disk; the same state as JSON for the pages; the pages «Прогоны» (nir4/web/runs.py), «Результаты»
(nir4/web/results.py), «Разбор» (nir4/web/review.py) and «Целостность» (nir4/web/integrity.py).

The documentation pages of FastAPI (/docs, /redoc, /openapi.json) are switched off: they load scripts from external
addresses. Only the hosts 127.0.0.1 and localhost are answered (a page of another site whose name points at this
machine gets 400). A background thread calls Queue.tick() every `interval` seconds while the server runs (tests switch
it off and call tick themselves). While the scheduler runs the server holds the lock of its root
(outputs/nir4/jobs.lock, ServerLock): a second server on the same root refuses to start (PLAN_REVIEW_FIXES.md,
Задача 9).
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
import threading

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.trustedhost import TrustedHostMiddleware

from nir4 import jobs as jobs_module, report
from nir4.web import integrity, results, review, runs
from nir4.web.views import STATE_LABELS, duration, job_view

HOST = "127.0.0.1"  # never another address (rule 10 of PLAN_NIR4.md)
PORT = 8000
HERE = Path(__file__).resolve().parent
ALLOWED_HOSTS = ["127.0.0.1", "localhost"]

__all__ = ["HOST", "PORT", "STATE_LABELS", "ServerLock", "ServerLockError", "create_app", "job_view", "state_of"]


def state_of(queue):
    jobs = [job_view(j) for j in queue.jobs()]
    counts = {state: sum(1 for j in jobs if j["state"] == state) for state in jobs_module.STATES}
    return {"jobs": jobs, "counts": counts, "device": queue.device()}


def scheduler(queue, interval, stop):
    while not stop.wait(interval):
        try:
            queue.tick()
            queue.last_error = None  # a pass that succeeds clears the error of a former one (second review, Задача 16)
        except Exception as error:  # noqa: BLE001 — the scheduler must survive one failed pass; the error is shown
            queue.last_error = f"{type(error).__name__}: {error}"


LOCK = Path("outputs/nir4/jobs.lock")
LOCK_BYTE = 1 << 20  # the locked byte lies past the end of the file: the pid written at its start stays readable


class ServerLockError(RuntimeError):
    pass


class ServerLock:
    """One server with a scheduler per root (REVIEW.md, finding 3; PLAN_REVIEW_FIXES.md, Задача 9): an exclusive lock
    of <root>/outputs/nir4/jobs.lock for the life of the server (Windows: msvcrt.locking, else fcntl.flock); the file
    holds the pid of the server. The system drops the lock when the process ends, so a server that crashed leaves no
    stale lock."""

    def __init__(self, root):
        self.path = Path(root) / LOCK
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
            raise ServerLockError(f"на корне {self.path.parents[2]} уже работает сервер (pid {self.holder()}); "
                                  "остановите его или запустите сервер с другим --root") from None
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


def create_app(queue=None, run_scheduler=True, interval=2.0, lock=None):
    """The application; with the scheduler it holds the lock of the root of the queue while it runs (`lock` — one
    already taken by `python -m nir4.web`, else it is taken at the start; a second server refuses)."""
    queue = queue or jobs_module.Queue()
    queue.last_error = None
    stop = threading.Event()

    @asynccontextmanager
    async def lifespan(app):
        thread, own = None, None
        if run_scheduler:
            if lock is None:
                own = ServerLock(queue.root).acquire()
            thread = threading.Thread(target=scheduler, args=(queue, interval, stop), daemon=True)
            thread.start()
        try:
            yield
        finally:
            stop.set()
            if thread is not None:
                thread.join(timeout=interval + 5)
            if own is not None:
                own.release()

    app = FastAPI(title="Программный комплекс семестра 4", docs_url=None, redoc_url=None, openapi_url=None,
                  lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)
    app.state.queue = queue
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.filters["duration"] = duration
    templates.env.filters["share"] = report.share  # «0,2536 [0,1803; 0,3277]» — the format of report.md
    templates.env.filters["num"] = report.number

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return templates.TemplateResponse(request, "index.html", {"page": "index", "state": state_of(queue),
                                                                  "labels": STATE_LABELS,
                                                                  "scheduler_error": queue.last_error})

    @app.get("/api/state")
    def api_state():
        return JSONResponse(state_of(queue))

    app.include_router(runs.router(queue, templates))
    app.include_router(results.router(queue, templates))
    app.include_router(review.router(queue, templates))
    app.include_router(integrity.router(queue, templates))
    return app
