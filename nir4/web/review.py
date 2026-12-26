"""The page «Разбор» (PLAN_NIR4.md, Задача 18; research/NIR4.md §22).

A packet is the review packet of a run (stage packet), found among the runs of outputs/nir4/ and named by 16
characters of the SHA-256 of the directory of the run and of the packet (two runs may build the same packet): the
pages of the labelling show neither the run nor its model. An item shows what the
rater needs and nothing else (nir4/review.py, packet.jsonl): the question, the answers before and after, the source
and the transformed text with the answers and the moved groups highlighted, every step as its changed sentences —
without the model, the strategy, the mode, the profile, the corpus and the decisions of the generator, which stay in
key.json. The rubric of NIR-3 (sound / defective move with its number / source defect / ambiguous), a note; keyboard
shortcuts are access keys of the browser (no script of our own). A label is written by nir4/review.py::write_label
into labels.jsonl in the format of NIR-3 with `reviewer` and `independent` (the assistant — `assistant`, false; a
person — the name they give, true); labels.jsonl belongs to the reviewer who wrote its first label, any other
reviewer writes labels.<name>.jsonl, and every pair of reviewers gets its agreement (share and Cohen's kappa, counted
mechanically). Every write is logged (labels.log.jsonl); the page tells which items had their texts opened on the
page «Результаты» before their label was written (nir4/reveals.py). The key is opened by a separate action once
every item has a label, and labels no longer change; the reading and the report are computed again by a job of the
queue.

A packet of two samples (the setting `validity`; PLAN_VALIDITY.md, Задача 8; research/validity.md §19) holds tests with and
without a violation. Its form has five answers with their explanations: «исправна» is split by the order of the words, which
the label keeps in the field word_order; its test has one step, so the number of a defective move is not asked. Neither the
form nor the pages of such a packet tell the outcome: until the key is opened they do not name the items whose texts were
opened on the page «Результаты», because only violations can be opened there.
"""
from __future__ import annotations

import json
import re
import time
from urllib.parse import quote, unquote, urlencode

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse

from nir4 import jobs as jobs_module, pipeline, review as review_module, settings as settings_module
from nir4.web import results
from nir4.web.runs import from_the_pages
from scripts.audit_sberquad import digest

PACKET = re.compile(r"[0-9a-f]{16}")
ITEM = re.compile(r"N\d{4,6}")
COOKIE = "nir4_reviewer"
RUBRIC = (("sound", "исправна", "1"), ("defective_move", "дефектный ход", "2"),
          ("source_defect", "дефект исходника", "3"), ("ambiguous", "неоднозначно", "4"))
# the packet of two samples (research/validity.md §19.2): the value of the form — the label and the order of the words
RUBRIC_TWO = (("sound:usual", "исправна", "1", "текст грамматичен, смысл и ответ сохранены"),
              ("sound:marked", "исправна, порядок слов непривычный", "2",
               "то же, но в обычном письменном тексте так почти не пишут"),
              ("defective_move", "дефектный ход", "3", "текст неграмматичен либо изменились смысл или ответ"),
              ("source_defect", "дефект исходника", "4", "неверна исходная пара «вопрос — ответ»"),
              ("ambiguous", "неоднозначно", "5", "решить нельзя"))
MOVE_KEYS = "5678"  # access keys of the number of a defective move (D <= 4)
LABEL_NAMES = {name: text for name, text, _ in RUBRIC}
LABEL_NAMES_TWO = {name: text for name, text, *_ in RUBRIC_TWO}


def answer_of(label):
    """The value of the form for a written label."""
    order = label.get(review_module.WORD_ORDER)
    return f"{label['label']}:{order}" if order else label["label"]


def label_name(label):
    """The answer of a written label as the pages name it."""
    value = answer_of(label)
    return LABEL_NAMES_TWO.get(value) or LABEL_NAMES.get(value, value)


def packet_id(run, packet_sha256):
    return digest(run.settings["output"] + "\n" + packet_sha256)[:16]


def packets(root, runs):
    """{packet id: (key, run)} of the runs with a complete packet stage."""
    found = {}
    for key, value in runs.items():
        run = pipeline.Run(value, root)
        manifest = run.stage("packet").manifest
        if not manifest or manifest["status"] != "complete":
            continue
        packet = json.loads((run.stage("packet").dir / "key.json").read_text(encoding="utf8"))
        found[packet_id(run, packet["packet_sha256"])] = (key, run)
    return found


def packet_items(run):
    return pipeline.records_of(run.stage("packet").dir / "packet.jsonl")


def reviewer_of(request):
    name = unquote(request.cookies.get(COOKIE, "")).strip()
    return name if review_module.valid_reviewer(name) else ""


def item_url(packet, item, **params):
    return "/review/item?" + urlencode({"packet": packet, "item": item, **{k: v for k, v in params.items() if v}})


def overview(run, reviewer):
    """The state of the labelling of a packet (no field of the key while it is closed)."""
    directory = run.stage("packet").dir
    items = packet_items(run)
    main, missing = review_module.read_labels(directory)
    files = review_module.label_files(directory)
    own_file = review_module.file_for(directory, reviewer) if reviewer else None
    own = review_module.read_labels(directory, own_file)[0] if own_file and own_file in files else {}
    opened = (directory / "key_opened.json").exists()
    return {"total": len(items), "labelled": len(main), "missing": len(missing), "opened": opened,
            "marker": json.loads((directory / "key_opened.json").read_text(encoding="utf8")) if opened else None,
            "files": {name: {"labels": len(review_module.read_labels(directory, name)[0]),
                             "reviewers": sorted({l["reviewer"] for l in
                                                  review_module.read_labels(directory, name)[0].values()})}
                      for name in files},
            "own_file": own_file, "own": own, "names": {i: label_name(l) for i, l in own.items()},
            "hide_opened": "validity" in run.settings and not opened, "agreement": review_module.agreement(directory),
            "reveals": review_module.reveal_check(run), "numbers": [i["item"] for i in items]}


def key_rows(run, labels):
    """The key next to the labels, once it is opened."""
    key = json.loads((run.stage("packet").dir / "key.json").read_text(encoding="utf8"))
    rows = []
    for entry in sorted((i for i in key["items"] if i["selected"]), key=lambda i: i["review_item"]):
        label = labels.get(entry["review_item"], {})
        rows.append({"item": entry["review_item"], "label": label_name(label) if label else None,
                     "violation": entry.get("sample") != "others", "move": label.get("move"),
                     "note": label.get("note"), "group": entry["group"], "length": entry["length"],
                     "class": entry["class"], "families": entry["families"], "found": entry["found"],
                     "state_id": entry["state_id"]})
    return rows, key


def highlight(text, answers, moved):
    return results.segments(text, [("moved", [(a, b, None) for a, b in moved]),
                                   ("answer", [(a, b, None) for a, b in answers])])


def router(queue, templates):
    routes = APIRouter()
    found = {"at": 0.0, "packets": {}}

    def all_packets():
        if time.monotonic() - found["at"] > results.DISCOVERY_SECONDS:
            found["packets"], found["at"] = packets(queue.root, results.discover(queue.root)), time.monotonic()
        return found["packets"]

    def packet_or_404(packet):
        if not isinstance(packet, str) or not PACKET.fullmatch(packet):
            raise HTTPException(404, "нет такого пакета")
        if packet not in all_packets():
            found["at"] = 0.0
        if packet not in all_packets():
            raise HTTPException(404, "нет такого пакета")
        return all_packets()[packet]

    @routes.get("/review", response_class=HTMLResponse)
    def review_list(request: Request):
        rows = []
        for packet, (key, run) in all_packets().items():
            state = overview(run, "")
            rows.append({"packet": packet, "key": key, "total": state["total"], "labelled": state["labelled"],
                         "opened": state["opened"], "reviewers": sorted({r for f in state["files"].values()
                                                                         for r in f["reviewers"]}),
                         "before": state["reveals"]["revealed_before_label"]})
        return templates.TemplateResponse(request, "review_list.html", {"page": "review", "rows": rows})

    @routes.get("/review/packet", response_class=HTMLResponse)
    def packet_page(request: Request, packet: str):
        key_, run = packet_or_404(packet)
        reviewer = reviewer_of(request)
        state = overview(run, reviewer)
        main, _ = review_module.read_labels(run.stage("packet").dir)
        rows, key = key_rows(run, main) if state["opened"] else ([], None)
        first_open = next((n for n in state["numbers"] if n not in (state["own"] or {})), None)
        return templates.TemplateResponse(request, "review_packet.html", {
            "page": "review", "packet": packet, "state": state, "reviewer": reviewer, "rows": rows, "key": key,
            "start": item_url(packet, first_open or state["numbers"][0]) if state["numbers"]
            else None, "item_url": lambda n: item_url(packet, n),
            "results_url": (lambda state_id: results.run_url(key_, "/results/chain", state=state_id))
            if state["opened"] else None})

    @routes.get("/review/item", response_class=HTMLResponse)
    def item_page(request: Request, packet: str, item: str):
        _, run = packet_or_404(packet)
        if not ITEM.fullmatch(item):
            raise HTTPException(404, "нет такого элемента")
        items = packet_items(run)
        numbers = [i["item"] for i in items]
        if item not in numbers:
            raise HTTPException(404, "нет такого элемента")
        place = numbers.index(item)
        current = items[place]
        directory = run.stage("packet").dir
        reviewer = reviewer_of(request)
        own_file = review_module.file_for(directory, reviewer) if reviewer else review_module.MAIN
        own = review_module.read_labels(directory, own_file)[0] if (directory / own_file).exists() else {}
        check = review_module.reveal_check(run)
        opened, two = (directory / "key_opened.json").exists(), "validity" in run.settings
        label = own.get(item)
        context = {
            "page": "review", "packet": packet, "item": current, "number": place + 1, "total": len(items),
            "reviewer": reviewer, "own_file": own_file, "label": label, "labelled": len(own), "two": two,
            "answer": answer_of(label) if label else None, "label_name": label_name(label) if label and two else None,
            "opened": opened, "rubric": RUBRIC_TWO if two else RUBRIC, "move_keys": MOVE_KEYS,
            "before": highlight(current["context_before"], current["answers_before"], current["moved_before"]),
            "after": highlight(current["context_after"], current["answers_after"], current["moved_after"]),
            "revealed": None if two and not opened else check["revealed"].get(item),
            "previous": item_url(packet, numbers[place - 1]) if place > 0 else None,
            "next": item_url(packet, numbers[place + 1]) if place + 1 < len(numbers) else None,
            "overview": "/review/packet?" + urlencode({"packet": packet})}
        return templates.TemplateResponse(request, "review_item.html", context)

    @routes.post("/review/label", response_class=HTMLResponse, dependencies=[Depends(from_the_pages)])
    async def save_label(request: Request):
        async with request.form() as form:
            values = {k: (form.get(k) or "") for k in ("packet", "item", "label", "move", "note", "reviewer")}
        _, run = packet_or_404(values["packet"])
        directory = run.stage("packet").dir
        reviewer = values["reviewer"].strip()
        # the number of the move: ASCII digits, at most 18; anything else goes to write_label as typed, and it
        # answers with its message (PLAN_REVIEW_FIXES.md, Задача 11)
        move_text = values["move"].strip()
        move = int(move_text) if re.fullmatch(r"[0-9]{1,18}", move_text) else (move_text or None)
        label, _, order = values["label"].partition(":") if "validity" in run.settings else (values["label"], "", "")
        if label == "defective_move" and "validity" in run.settings:
            move = 1  # a test of the packet of two samples has one step
        label = label or ("defective_move" if move is not None else "")
        try:
            written = review_module.write_label(directory, values["item"], label, move, values["note"], reviewer, order or None)
        except review_module.ReviewError as error:
            return templates.TemplateResponse(request, "_notice.html", {"error": str(error)})
        own = review_module.read_labels(directory, written["file"])[0]
        numbers = [i["item"] for i in packet_items(run)]
        place = numbers.index(values["item"])
        following = [n for n in numbers[place + 1:] + numbers[:place] if n not in own]
        target = item_url(values["packet"], following[0]) if following else \
            "/review/packet?" + urlencode({"packet": values["packet"]})
        response = templates.TemplateResponse(request, "_notice.html", {"message": "метка записана"},
                                              headers={"HX-Redirect": target})
        response.set_cookie(COOKIE, quote(reviewer), samesite="strict", httponly=True, max_age=180 * 24 * 3600)
        return response

    @routes.post("/review/open-key", response_class=HTMLResponse, dependencies=[Depends(from_the_pages)])
    async def open_key(request: Request):
        async with request.form() as form:
            packet = form.get("packet") or ""
        _, run = packet_or_404(packet)
        try:
            review_module.open_key(run.stage("packet").dir)
        except review_module.ReviewError as error:
            return templates.TemplateResponse(request, "_notice.html", {"error": str(error)})
        return templates.TemplateResponse(request, "_notice.html", {"message": "ключ открыт"},
                                          headers={"HX-Redirect": "/review/packet?" + urlencode({"packet": packet})})

    @routes.post("/review/reread", response_class=HTMLResponse, dependencies=[Depends(from_the_pages)])
    async def reread(request: Request):
        """The reading and the report of the run computed again, by a job of the queue (the stages done before are
        not repeated; read and report are derived from the labels and the key)."""
        async with request.form() as form:
            packet = form.get("packet") or ""
        _, run = packet_or_404(packet)
        try:
            job = queue.submit({k: v for k, v in run.settings.items()}, until="report")
        except (jobs_module.JobError, settings_module.SettingsError) as error:
            return templates.TemplateResponse(request, "_notice.html", {"error": str(error)})
        return templates.TemplateResponse(
            request, "_notice.html", {"message": f"задача {job['id']} поставлена: чтение и отчёт будут пересчитаны"},
            headers={"HX-Trigger": "jobs-changed"})

    return routes

