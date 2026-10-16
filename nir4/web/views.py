"""What the pages show of a job (PLAN_NIR4.md, задачи 15–17): its settings in short, state, stages with progress, the
estimate of the remaining time, the link to the results of its run; never a text of a corpus. Shared by the main page,
/api/state and the page «Прогоны».
"""
from __future__ import annotations

from urllib.parse import urlencode

from nir4 import pipeline, settings as settings_module

STATE_LABELS = {"queued": "в очереди", "starting": "запускается", "running": "выполняется",
                "stopping": "останавливается",
                "complete": "завершена", "failed": "ошибка", "stopped": "остановлена"}
STAGE_STATUS = {"complete": "завершён", "partial": "не завершён", "skipped": "пропущен"}
# what the progress of a stage counts (nir4/pipeline.py): questions of the sample, distinct (text, question) pairs the
# model answers (sources and tests), questions searched, questions with violations minimized, items of the packet
UNITS = {"generate": "вопросов", "test": "пар «текст — вопрос»", "search": "вопросов",
         "minimize": "вопросов с нарушениями", "packet": "элементов пакета", "read": "", "report": "",
         "checks": "проверок"}
# NER (PLAN_NER.md, Задача 15): generate counts the windows of the sample, test — the texts the model reads (the
# windows and the tests), nir4/ner_stages.py
NER_UNITS = {**UNITS, "generate": "окон", "test": "текстов (окна и тесты)"}


def units_of(s):
    """The units of the progress of the stages of a run by its task."""
    return NER_UNITS if isinstance(s, dict) and s.get("task") == "ner" else UNITS


def duration(seconds):
    """A short Russian duration: «40 с», «3 мин», «1 ч 05 мин»; None stays None."""
    if seconds is None:
        return None
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} с"
    minutes = (seconds + 30) // 60
    if minutes < 60:
        return f"{minutes} мин"
    return f"{minutes // 60} ч {minutes % 60:02d} мин"


def stages_of(until):
    return pipeline.IMPLEMENTED[:pipeline.IMPLEMENTED.index(until or pipeline.IMPLEMENTED[-1]) + 1]


def overall(job, progress, names):
    """The share of the stages of the job that is done: finished stages plus the done part of the current one."""
    if job["state"] == "complete":
        return 1.0
    finished = names.index(job["checkpoint"]) + 1 if job["checkpoint"] in names else 0
    current = progress.get(job["stage"]) or {}
    part = current["done"] / current["total"] if current.get("total") and current.get("done") is not None else 0.0
    return min(1.0, (finished + min(part, 1.0)) / len(names))


def results_url(output):
    """The page «Результаты» of a run directory under outputs/nir4/."""
    prefix = settings_module.OUTPUT_ROOT + "/"
    return "/results/run?" + urlencode({"run": output[len(prefix):]}) if output.startswith(prefix) else None


def job_view(job):
    """What the pages show of a job: settings in short and counters, no texts of the corpora. A job of checks
    (Задача 19) has one «stage», checks, and neither model nor corpus."""
    s = job["settings"]
    checks = job.get("kind") == "checks"
    progress = job["progress"] or {}
    names = ("checks",) if checks else stages_of(job["until"])
    units = UNITS if checks else units_of(s)
    rows = [{"stage": name, "done": p.get("done"), "total": p.get("total"), "unit": units[name],
             "seconds": p.get("seconds"), "eta_seconds": p.get("eta_seconds")}
            for name in names if (p := progress.get(name))]
    current = progress.get(job["stage"]) or {}
    eta = current.get("eta_seconds") if job["state"] == "running" else None
    return {"id": job["id"], "run": job["run"], "job_kind": "checks" if checks else "pipeline",
            "model": None if checks else s["model"], "corpus": None if checks else s["corpus"],
            "task": None if checks else s.get("task", "qa"),
            "kind": "checks" if checks else s["kind"], "checks": s["checks"] if checks else None,
            "output": job["output"], "results_url": None if checks else results_url(job["output"]),
            "state": job["state"], "state_label": STATE_LABELS.get(job["state"], job["state"]),
            "needs_gpu": bool(job["needs_gpu"]), "stage": job["stage"], "checkpoint": job["checkpoint"],
            "progress": rows, "until": "checks" if checks else job["until"] or pipeline.IMPLEMENTED[-1],
            "stages": len(names),
            "overall": round(overall(job, progress, names), 4), "eta_seconds": eta, "eta": duration(eta),
            "questions": (progress.get("generate") or {}).get("total"),
            "can_stop": job["state"] in ("queued", "running"), "can_resume": job["state"] in ("stopped", "failed"),
            "attempts": job["attempts"], "error": job["error"], "created_utc": job["created_utc"],
            "started_utc": job["started_utc"], "finished_utc": job["finished_utc"]}
