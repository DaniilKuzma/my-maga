"""The page «Целостность» (PLAN_NIR4.md, Задача 19; research/NIR4.md §23).

The eight checks — the six of NIR-1–3, the test of the snapshot and the check of the protocol of semester 4 (Задача 23):
their newest results (nir4/checks.py, the result files of the
jobs under outputs/nir4/logs/checks/) and a button that queues a job of the kind `checks` — the page itself runs
nothing. The manifests of NIR-1–3 and of semester 4 (research/*_manifest.json; research/nir4_manifest.json appears
with the protocol of Задача 22), their journals — addenda by kind, the patches of the frozen core (post_freeze_patches
of the manifest of NIR-1) and the revisions of code (code_revision) of all of them —, the protocols
(research/*_protocol.md) and the snapshot research/verification.json: read only. A document is opened only by a name of
that list: no path of a request reaches the file system.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse

from nir4 import checks as checks_module, jobs as jobs_module, pipeline
from nir4.web.runs import from_the_pages
from nir4.web.views import job_view
from scripts.audit_sberquad import digest

RESEARCH = Path("research")
MANIFESTS = {  # file -> what it freezes (in the order of the work)
    "admissibility_manifest.json": "НИР-1: допустимость преобразований",
    "generator_evaluation_manifest.json": "НИР-1: оценка генератора",
    "main_experiment_manifest.json": "НИР-1: главный эксперимент и патчи замороженного ядра",
    "nir2_manifest.json": "НИР-2: главный эксперимент",
    "nir2_extension_manifest.json": "НИР-2: дополнение",
    "nir3_manifest.json": "НИР-3: главный эксперимент",
    "nir4_manifest.json": "Семестр 4: протокол проверки комплекса (Задача 22)",
}
SNAPSHOT = "verification.json"
TIME_FIELDS = ("written_at_utc", "recorded_at_utc", "frozen_at_utc", "prepared_at_utc", "checked_at_utc")
SUMMARY_FIELDS = ("path", "key", "section", "decision", "summary", "patch_id", "reason", "text")


def short(value, size=110):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
    return text if len(text) <= size else text[:size - 1] + "…"


def file_facts(path):
    data = path.read_bytes()
    return {"sha256": digest(data), "bytes": len(data)}


def moment(entry):
    return next((entry[f] for f in TIME_FIELDS if entry.get(f)), None)


def documents(project):
    """{name: (kind, path)} of the documents the page may open."""
    base = Path(project) / RESEARCH
    found = {name: ("manifest", base / name) for name in MANIFESTS if (base / name).exists()}
    found.update({p.name: ("protocol", p) for p in sorted(base.glob("*_protocol.md"))})
    if (base / SNAPSHOT).exists():
        found[SNAPSHOT] = ("snapshot", base / SNAPSHOT)
    return found


def manifest_rows(project):
    rows = []
    for name, title in MANIFESTS.items():
        path = Path(project) / RESEARCH / name
        if not path.exists():
            rows.append({"name": name, "title": title, "exists": False})
            continue
        value = json.loads(path.read_text(encoding="utf8"))
        addenda = value.get("addenda") or []
        rows.append({"name": name, "title": title, "exists": True, **file_facts(path),
                     "frozen_utc": moment(value), "frozen_sha256": value.get("frozen_sha256"),
                     "addenda": len(addenda), "kinds": dict(sorted(Counter(e.get("kind") for e in addenda).items()))})
    return rows


def addenda_rows(value, kind=None):
    rows = []
    for number, entry in enumerate(value.get("addenda") or [], 1):
        if kind and entry.get("kind") != kind:
            continue
        summary = next((short(entry[f]) for f in SUMMARY_FIELDS if entry.get(f)), "")
        rows.append({"number": number, "kind": entry.get("kind"), "task": entry.get("task"), "time": moment(entry),
                     "summary": summary, "entry": json.dumps(entry, ensure_ascii=False, indent=1, sort_keys=True)})
    return rows


def patch_rows(project):
    """The patches of the frozen core: the entries post_freeze_patches of the manifest of NIR-1."""
    path = Path(project) / RESEARCH / "main_experiment_manifest.json"
    value = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    rows = []
    for entry in value.get("addenda") or []:
        if entry.get("kind") != "post_freeze_patches":
            continue
        rows.append({"id": entry.get("patch_id"), "task": entry.get("task"), "time": moment(entry),
                     "tag": entry.get("tag"), "tag_commit": (entry.get("tag_commit") or "")[:12],
                     "files": [{"path": p.get("path"), "frozen": (p.get("frozen_sha256") or "")[:12],
                                "revised": (p.get("revised_sha256") or p.get("patched_sha256") or "")[:12]}
                               for p in entry.get("patches") or []],
                     "rule": entry.get("rule"), "regression": (entry.get("regression") or {}).get("path"),
                     "reason": entry.get("reason") or entry.get("effect")})
    return rows


def revision_rows(project):
    """The revisions of code recorded in the manifests (code_revision), newest first."""
    rows = []
    for name in MANIFESTS:
        path = Path(project) / RESEARCH / name
        if not path.exists():
            continue
        for entry in json.loads(path.read_text(encoding="utf8")).get("addenda") or []:
            if entry.get("kind") == "code_revision":
                rows.append({"manifest": name, "task": entry.get("task"), "time": moment(entry),
                             "path": entry.get("path"), "frozen": (entry.get("frozen_sha256") or "")[:12],
                             "revised": (entry.get("revised_sha256") or "")[:12], "reason": short(entry.get("reason")
                                                                                                  or "", 160)})
    return sorted(rows, key=lambda r: r["time"] or "", reverse=True)


def snapshot_facts(project):
    path = Path(project) / RESEARCH / SNAPSHOT
    if not path.exists():
        return None
    value = json.loads(path.read_text(encoding="utf8"))
    return {"checked_utc": value.get("checked_at_utc"), "phase": value.get("phase"), "checks": value.get("checks"),
            "tests": value.get("tests"), "commit": value.get("base_commit"), **file_facts(path)}


def check_rows(root):
    newest = checks_module.latest(root)
    return [{"name": name, "title": title, "command": "python " + " ".join(arguments), "expected": expected,
             "result": newest.get(name)} for name, (title, arguments, expected) in checks_module.CHECKS.items()]


def router(queue, templates):
    routes = APIRouter()
    project = pipeline.ROOT

    def checks_context():
        active = [job_view(j) for j in queue.jobs() if j["kind"] == "checks" and j["state"] in jobs_module.ACTIVE]
        return {"checks": check_rows(queue.root), "active": active[0] if active else None,
                "results_dir": checks_module.RESULTS.as_posix()}

    @routes.get("/integrity", response_class=HTMLResponse)
    def integrity_page(request: Request):
        return templates.TemplateResponse(request, "integrity.html", {
            "page": "integrity", **checks_context(), "manifests": manifest_rows(project),
            "patches": patch_rows(project), "revisions": revision_rows(project), "snapshot": snapshot_facts(project),
            "protocols": [{"name": name, **file_facts(path)} for name, (kind, path) in documents(project).items()
                          if kind == "protocol"]})

    @routes.get("/integrity/checks", response_class=HTMLResponse)
    def checks_fragment(request: Request):
        return templates.TemplateResponse(request, "_integrity_checks.html", checks_context())

    @routes.post("/integrity/run", response_class=HTMLResponse, dependencies=[Depends(from_the_pages)])
    def run_checks(request: Request):
        try:
            job = queue.submit(None, kind="checks")
        except jobs_module.JobError as error:
            return templates.TemplateResponse(request, "_notice.html", {"error": str(error)})
        message = f"задача {job['id']} поставлена: шесть проверок НИР-1–3, тест снимка и сверка протокола семестра 4"
        return templates.TemplateResponse(request, "_notice.html", {"message": message},
                                          headers={"HX-Trigger": "jobs-changed"})

    @routes.get("/integrity/document", response_class=HTMLResponse)
    def document_page(request: Request, name: str, kind: str = ""):
        found = documents(project)
        if name not in found:
            raise HTTPException(404, "нет такого документа")
        what, path = found[name]
        text = path.read_text(encoding="utf8")
        context = {"page": "integrity", "name": name, "what": what, "title": MANIFESTS.get(name, name),
                   **file_facts(path), "text": text, "rows": None, "kinds": None, "kind": None}
        if what == "manifest":
            value = json.loads(text)
            kinds = sorted(Counter(e.get("kind") for e in value.get("addenda") or []).items())
            chosen = kind if kind in dict(kinds) else None
            context.update(rows=addenda_rows(value, chosen), kinds=kinds, kind=chosen,
                           frozen_utc=moment(value), frozen_sha256=value.get("frozen_sha256"),
                           text=json.dumps(value, ensure_ascii=False, indent=1))
        return templates.TemplateResponse(request, "integrity_document.html", context)

    return routes
