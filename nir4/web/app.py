"""The application of the web interface (PLAN_NIR4.md, Задача 15): the main page with the state of the queue, of the
device and of the disk; the same state as JSON for the pages of задачи 16–19.

The documentation pages of FastAPI (/docs, /redoc, /openapi.json) are switched off: they load scripts from external
addresses. A background thread calls Queue.tick() every `interval` seconds while the server runs (tests switch it
off and call tick themselves).
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import threading

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from nir4 import jobs as jobs_module, pipeline

HOST = "127.0.0.1"  # never another address (rule 10 of PLAN_NIR4.md)
PORT = 8000
HERE = Path(__file__).resolve().parent
STATE_LABELS = {"queued": "в очереди", "running": "выполняется", "stopping": "останавливается",
                "complete": "завершена", "failed": "ошибка", "stopped": "остановлена"}


def job_view(job):
    """What the pages show of a job: no texts of the corpora, only settings and counters."""
    s = job["settings"]
    progress = job["progress"] or {}
    return {"id": job["id"], "run": job["run"], "model": s["model"], "corpus": s["corpus"], "kind": s["kind"],
            "state": job["state"], "state_label": STATE_LABELS.get(job["state"], job["state"]),
            "needs_gpu": bool(job["needs_gpu"]), "stage": job["stage"], "checkpoint": job["checkpoint"],
            "progress": [{"stage": name, "done": p["done"], "total": p["total"]}
                         for name in pipeline.IMPLEMENTED if (p := progress.get(name))],
            "until": job["until"] or pipeline.IMPLEMENTED[-1], "attempts": job["attempts"], "error": job["error"],
            "created_utc": job["created_utc"], "started_utc": job["started_utc"], "finished_utc": job["finished_utc"]}


def state_of(queue):
    jobs = [job_view(j) for j in queue.jobs()]
    counts = {state: sum(1 for j in jobs if j["state"] == state) for state in jobs_module.STATES}
    return {"jobs": jobs, "counts": counts, "device": queue.device()}


def scheduler(queue, interval, stop):
    while not stop.wait(interval):
        try:
            queue.tick()
        except Exception as error:  # noqa: BLE001 — the scheduler must survive one failed pass; the error is shown
            queue.last_error = f"{type(error).__name__}: {error}"


def create_app(queue=None, run_scheduler=True, interval=2.0):
    queue = queue or jobs_module.Queue()
    queue.last_error = None
    stop = threading.Event()

    @asynccontextmanager
    async def lifespan(app):
        thread = None
        if run_scheduler:
            thread = threading.Thread(target=scheduler, args=(queue, interval, stop), daemon=True)
            thread.start()
        yield
        stop.set()
        if thread is not None:
            thread.join(timeout=interval + 5)

    app = FastAPI(title="Программный комплекс семестра 4", docs_url=None, redoc_url=None, openapi_url=None,
                  lifespan=lifespan)
    app.state.queue = queue
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return templates.TemplateResponse(request, "index.html", {"state": state_of(queue), "labels": STATE_LABELS,
                                                                  "scheduler_error": queue.last_error})

    @app.get("/api/state")
    def api_state():
        return JSONResponse(state_of(queue))

    return app
