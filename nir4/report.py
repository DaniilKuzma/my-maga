"""Stage report of the pipeline (PLAN_NIR4.md, Задача 5; contract research/NIR4.md §4.5).

report.json — the run: model, corpus and sample, normalized settings and their deviations from the defaults, the code
(git commit, the hashes of nir4/), every stage (status, progress, seconds, counts), the tables of the stages test and
read, the critical chains (identifiers, lengths, classes, families, strategies; no texts), the packet and the review,
time and device. report.md is rendered from report.json alone: the same JSON gives the same bytes. No verdicts of
Ц1–Ц6 or В1–В6: they belong to the protocols of NIR-2 and NIR-3. The texts of the corpora are not written.
"""
from __future__ import annotations

from collections import defaultdict
import json
import subprocess

from nir4 import pipeline, reading, registry, review, settings as settings_module, valid_rate
from scripts.audit_sberquad import digest

REPORT_CODE = (*reading.READ_CODE, "nir4/report.py")  # and valid_rate.CODE with the setting `validity`
CRITICAL_ROWS = 50
STAGE_NAMES = ("generate", "test", "search", "minimize", "packet", "read")
LAYERS = ("ALLOW", "DEFER", "B")
STATUS = {"complete": "завершён", "partial": "не завершён", "skipped": "пропущен"}
ENDS = {"violation": "нарушение", "budget": "бюджет исчерпан", "space": "пространство пройдено",
        "strategy": "стратегия остановилась"}
CAVEATS = ("ALLOW означает прохождение правил генератора и сертификата переноса разметки, а не гарантию смысла.",
           "Смысловые метки ассистента — independent: false; независимой проверки нет, если она не указана в разборе.",
           "Вердиктов по вопросам НИР-2 и НИР-3 отчёт не выносит: они принадлежат протоколам НИР.",
           "Тексты корпусов в отчёт не входят: только идентификаторы и счётчики.")


# ---- report.json ---------------------------------------------------------------------------------------------

def git_state():
    def git(*args):
        try:
            done = subprocess.run(["git", "-C", str(pipeline.ROOT), *args], capture_output=True, text=True,
                                  encoding="utf-8", timeout=60)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None
    status = git("status", "--porcelain", "--", "nir1", "nir2", "nir3", "nir4", "scripts")
    return {"commit": git("rev-parse", "HEAD"), "uncommitted_code_changes": None if status is None else bool(status),
            "nir4_sha256": pipeline.code_hashes(("nir4/*.py",))}


def model_facts(name):
    if registry.origin(name) == "stub":
        return {"name": name, "stub": True, "revision": "0", "hf_id": None, "record": None, "record_sha256": None}
    path = registry.record_path(name)
    facts = registry.record(name)
    return {"name": name, "stub": False, "revision": facts["revision"], "hf_id": facts["hf_id"],
            "record": path.relative_to(pipeline.ROOT).as_posix(), "record_sha256": digest(path.read_bytes())}


def corpus_facts(s, generate):
    corpus = registry.corpus_entry(s["corpus"])
    facts = {"name": s["corpus"], "file": corpus["file"], "sha256": registry.expected_sha256(s["corpus"]),
             "role": corpus["role"]}
    if "questions" in corpus:  # the corpora of the protocols: their counts, the texts are not read
        facts.update(questions=corpus["questions"], contexts=corpus["contexts"])
    else:
        rows = registry.rows_of(s["corpus"])
        facts.update(questions=len(rows), contexts=len({r["context"] for r in rows}))
    facts["sample"] = {**s["sample"], "questions": generate["counts"].get("questions")}
    return facts


def first_budget(budgets, query_index):
    return next((b for b in budgets if b >= query_index), None)


def critical_chains(run):
    """The distinct minimal states (kind chains) or violating tests (kind single_step), without texts."""
    s = run.settings
    if s["kind"] == "single_step":
        items = review.test_items(run)
        return sorted(({"state_id": i["state_id"], "input_index": i["input_index"], "length": 1,
                        "class": "single_step", "fully_checked": None, "families": i["families"],
                        "positions": i["positions"], "found": sorted(i["found"]), "budget": None}
                       for i in items.values()), key=lambda c: (c["input_index"], c["state_id"]))
    first = {}
    for record in pipeline.records_of(run.stage("search").dir / "searches.jsonl"):
        for violation in record["violations"]:
            found = first.setdefault(violation["state_id"], {"strategies": set(), "query": violation["query_index"]})
            found["strategies"].add(record["strategy"])
            found["query"] = min(found["query"], violation["query_index"])
    chains = {}
    minimizations = pipeline.records_of(run.stage("minimize").dir / "minimizations.jsonl")
    for line in (x for x in minimizations if x["type"] == "min"):
        minimal, origin = line["minimal"], first[line["violation_state_id"]]
        entry = chains.setdefault(minimal["state_id"], {
            "state_id": minimal["state_id"], "input_index": line["input_index"], "length": minimal["length"],
            "class": line["class"], "fully_checked": line["fully_checked"], "families": minimal["families"],
            "positions": minimal["positions"], "found": set(), "query": origin["query"]})
        entry["found"] |= origin["strategies"]
        entry["query"] = min(entry["query"], origin["query"])
    result = []
    for entry in chains.values():
        query = entry.pop("query")
        result.append({**entry, "found": sorted(entry["found"]), "budget": first_budget(s["budgets"], query)})
    return sorted(result, key=lambda c: (c["length"], c["input_index"], c["state_id"]))


def packet_facts(run):
    directory = run.stage("packet").dir
    key = json.loads((directory / "key.json").read_text(encoding="utf8"))
    labels, missing = review.read_labels(directory)
    return {"items": len(key["items"]), "selected": key["new_labels"], "cap": key["cap"],
            "groups": key["groups"], "labels": run.relative(directory / "labels.jsonl"), "labelled": len(labels),
            "missing": len(missing), "key_opened": (directory / "key_opened.json").exists()}


def build(run):
    s = run.settings
    stages = {name: run.stage(name).manifest for name in STAGE_NAMES}
    document = json.loads((run.stage("read").dir / "reading.json").read_text(encoding="utf8"))
    devices = {name: {"device": m["device"], "gpu_before": m.get("gpu_before")}
               for name, m in stages.items() if m["status"] == "complete" and m["device"]}
    started = min(m["started_utc"] for m in stages.values())
    finished = max(m["finished_utc"] for m in stages.values() if m["finished_utc"])
    return {"schema": "nir4_report", "run": {"name": s["name"], "output": s["output"]}, "created_utc": pipeline.now(),
            "model": model_facts(s["model"]), "corpus": corpus_facts(s, stages["generate"]), "settings": s,
            "settings_sha256": run.sha256, "deviations": settings_module.deviations(s), "code": git_state(),
            "stages": [{"stage": name, "status": m["status"], "progress": m["progress"], "seconds": m["seconds"],
                        "counts": m["counts"]} for name, m in stages.items()],
            **({"validity": document["validity"]} if "validity" in document else {}),
            "single_step": document["single_step"], "chains": document["chains"],
            "minimal_chains": document["minimal_chains"], "critical_chains": critical_chains(run),
            "packet": packet_facts(run), "review": document["review"], "verdicts": None,
            "timing": {"started_utc": started, "finished_utc": finished,
                       "seconds": round(sum(m["seconds"] for m in stages.values()), 2),
                       "by_stage": {name: m["seconds"] for name, m in stages.items()}},
            "device": devices, **protocol_mark(s)}


def protocol_mark(s):
    """{"protocol": false, "protocol_note": ...} for a run with a model or a corpus of the user (second review,
    Задача 17); nothing for the others, so their report.json is the same as before."""
    note = registry.out_of_protocol(s)
    return {"protocol": False, "protocol_note": note} if note else {}


# ---- report.md ---------------------------------------------------------------------------------------------

def number(value, digits=4):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "да" if value else "нет"
    if isinstance(value, float):
        return f"{value:.{digits}f}".replace(".", ",")
    return str(value)


def share(entry):
    if entry is None:
        return "—"
    low, high = entry["ci95"] if entry.get("ci95") else (None, None)
    text = f"{number(entry['value'])} [{number(low)}; {number(high)}]"
    return text + (" (мало данных)" if entry.get("low_data") else "")


def rate(entry):
    """A cell of the error rate on the valid tests: «мало данных» stands in place of the number (research/validity.md §19.3)."""
    return "мало данных" if entry["value"] is None else share(entry)


def annotators(validity):
    """Who made the labels, always next to the numbers (research/validity.md §19.5)."""
    names = {review.ASSISTANT: "assistant (языковая модель, не человек)", review.EXAMPLE: f"{review.EXAMPLE} (пример, не разметка)"}
    return ", ".join(f"{names.get(x['reviewer'], x['reviewer'])} — {x['labels']}, independent: {number(x['independent'])}"
                     for x in validity["annotators"]) or "меток нет"


def validity_state(validity):
    """Why there is no number yet (None when there is one)."""
    return {"labels_incomplete": f"Пока не посчитана: меток записано {validity['labelled']}, не хватает {validity['missing']}.",
            "key_not_opened": f"Пока не посчитана: все метки записаны ({validity['labelled']}), ключ ещё не открыт.",
            "no_tests": "Не посчитана: нет ни одного теста с верным исходником."}.get(validity["status"])


EXAMPLE_NOTE = ("Метки — пример для демонстрации, а не разметка. Числа показывают только вид отчёта, выводов о модели и "
                "генераторе из них нет.")
VALIDITY_NOTE = ("Обычная доля считает и испорченные тесты. Доля на пригодных тестах верна относительно меток, указанных выше. "
                 "Непривычный, но допустимый порядок слов — норма. «Мало данных» — меток или пригодных тестов не хватает для "
                 "интервала.")
VALIDITY_SETS = (("all", "все слои", "B"), ("ALLOW", "ALLOW", "ALLOW"))  # the set, its name, the layer of its usual rate
VALIDITY_LAYERS = settings_module.VALIDITY_LAYERS


def validity_section(validity, single):
    """The lines of report.md on the error rate on the valid tests and the passport of the generator (research/validity.md §19)."""
    out = ["", "## Доля ошибок на пригодных тестах", "", f"Кто ставил метки: {annotators(validity)}.", ""]
    if validity["example"]:
        out += [f"**{EXAMPLE_NOTE}**", ""]
    if validity_state(validity):
        return out + [validity_state(validity)]
    sets = [(name, validity["sets"][s], (single["layers"].get(layer) or {}).get("violation_rate")) for s, name, layer in VALIDITY_SETS]
    out += table(["Слои", "Исходник верен", "Нарушения", "Размечено: нарушений / остальных", "Из них пригодно",
                  "Обычная доля нарушений [95 %]", "**Доля ошибок на пригодных тестах [95 %]**"],
                 [[name, x["pairs"], x["violations"], f"{x['labelled']['violations']} / {x['labelled']['others']}",
                   f"{x['valid']['violations']} / {x['valid']['others']}", share(usual), f"**{rate(x['theta']['main'])}**"]
                  for name, x, usual in sets])
    out += ["", VALIDITY_NOTE, "", "<small>Другие чтения тех же меток. "
            + " ".join(f"{name[0].upper() + name[1:]}: непривычный порядок слов — брак — {rate(x['theta']['second'])}; «неоднозначно» — "
                       f"пригоден — {rate(x['theta']['check'])}." for name, x, _ in sets) + "</small>"]
    return out + ["", "### Паспорт генератора", "", *passport(validity)]


def passport(validity):
    """The lines of the passport of the generator: the shares of valid tests by layer (research/validity.md §19.4)."""
    out = table(["Слой", "Исходник верен", "Размечено", "Пригодных среди нарушений [95 %]", "Среди остальных [95 %]",
                 "**Среди всех тестов слоя [95 %]**", "Все: непривычный порядок — брак", "Все: «неоднозначно» — пригоден"],
                [[g, x["pairs"], sum(x["labelled"].values()), rate(x["valid_share"]["violations"]["main"]),
                  rate(x["valid_share"]["others"]["main"]), f"**{rate(x['valid_share']['all']['main'])}**",
                  rate(x["valid_share"]["all"]["second"]), rate(x["valid_share"]["all"]["check"])]
                 for g, x in in_order(validity["layers"], VALIDITY_LAYERS)])
    return out + ["", "Доли — среди тестов, на исходнике которых эта модель ответила верно."]


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def in_order(mapping, order):
    """The items of a mapping in a fixed order (report.json is written with sorted keys)."""
    return [(k, mapping[k]) for k in order if k in mapping]


def plain(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else number(value)


def render(document):
    s, model, corpus = document["settings"], document["model"], document["corpus"]
    sample = corpus["sample"]
    out = [f"# Отчёт прогона `{document['run']['name']}`", ""]
    if document.get("protocol") is False:
        tail = ("Числа этого прогона не входят в выводы проверки на LLM."
                if document["protocol_note"] == registry.LLM_OUT_OF_PROTOCOL else
                "Своя модель или свой корпус: числа этого прогона не входят в выводы протоколов НИР.")
        out += [f"**{document['protocol_note'][0].upper() + document['protocol_note'][1:]}.** {tail}", ""]
    out += [f"- Каталог: `{document['run']['output']}`; создан {document['created_utc']}.",
           f"- Модель: `{model['name']}`" + (" (подставная, без GPU)" if model["stub"] else
                                             f", revision `{model['revision']}`" +
                                             (f", `{model['hf_id']}`" if model["hf_id"] else "")) + ".",
           f"- Корпус: `{corpus['name']}` (`{corpus['file']}`, SHA-256 `{corpus['sha256'][:16]}…`): "
           f"{corpus['questions']} вопросов, {corpus['contexts']} контекстов.",
           f"- Выборка: доля {number(float(sample['fraction']))}, семя `{sample['seed']}`, предел "
           f"{number(sample['limit'])}; вопросов в выборке — {number(sample['questions'])}.",
           f"- Код: коммит `{document['code']['commit']}`"
           + (", есть незакоммиченные изменения кода" if document["code"]["uncommitted_code_changes"] else "") + ".",
           "", "## Настройки", ""]
    out += table(["Поле", "Значение"], [[f"`{k}`", f"`{plain(s[k])}`"] for k in settings_module.FIELDS if k in s])
    out += ["", "Отклонения от значений по умолчанию: " +
            (", ".join(f"`{k}`" for k in document["deviations"]) if document["deviations"] else "нет") + ".",
            f"Хеш настроек: `{document['settings_sha256']}`.", "", "## Этапы", ""]
    out += table(["Этап", "Состояние", "Сделано / всего", "Секунды"],
                 [[f"`{x['stage']}`", STATUS.get(x["status"], x["status"]),
                   f"{number(x['progress']['done'])} / {number(x['progress']['total'])}", number(float(x["seconds"]), 1)]
                  for x in document["stages"]])
    single = document["single_step"]
    out += ["", "## Одношаговые тесты", ""]
    out += table(["Слой", "Тесты", "Исходник верен", "Нарушения", "Доля нарушений [95 %]", "Доля согласованных [95 %]"],
                 [[layer, g["tests"], g["source_correct"], g["violations"], share(g["violation_rate"]),
                   share(g["consistency_rate"])] for layer, g in in_order(single["layers"], LAYERS)])
    if single["sources"]:
        src = single["sources"]
        out += ["", f"Исходные вопросы: {src['questions']}, доля верных — {share(src['correct_share'])}, "
                    f"EM — {share(src['em'])}, F1 — {share(src['f1'])}."]
    if "validity" in document:
        out += validity_section(document["validity"], single)
    if document["chains"]:
        out += ["", f"## Цепочки (`{s['chain_mode']}` / `{s['profile']}`, D = {s['depth']})", ""]
        for strategy, part in sorted(document["chains"].items()):
            out += [f"### Стратегия {strategy}", "",
                    f"Вопросов {part['questions']}, в поиске {part['searched']}, цепочечных {part['chain_questions']}, "
                    f"с ограничением глубины {part['depth_capped']}; пропущено: "
                    + (", ".join(f"{k} — {v}" for k, v in part["skipped"].items()) or "нет") + ".", ""]
            out += table(["Бюджет", "Доля успеха [95 %]", "На цепочечных вопросах", "Нарушающих на 100 запросов",
                          "Бюджет исчерпан без нарушения", "Исходы", "Q_min"],
                         [[b, share(x["success_share"]), share(x["success_share_chain_questions"]),
                           share(x["violating_states_per_100_queries"]), share(x["budget_spent_without_violation"]),
                           "; ".join(f"{ENDS[k]} — {x['ends'][k]}" for k in ENDS), x["q_min"]]
                          for b, x in sorted(part["by_budget"].items(), key=lambda bx: int(bx[0]))])
            first = part["queries_to_first_violation"]
            out += ["", f"Запросов до первого нарушения: в среднем {number(first['mean'])}; вопросов с нарушением — "
                        f"{first['questions']}.", ""]
        m = document["minimal_chains"]
        out += ["## Минимальные цепочки", "",
                f"- Различных: {m['distinct']} (минимизаций {m['minimizations']}); по длине: "
                + ", ".join(f"{k} — {v}" for k, v in sorted(m["by_length"].items(), key=lambda kv: int(kv[0])))
                + ".",
                "- Классы: " + ", ".join(f"{k} — {v}" for k, v in sorted(m["classes"].items())) + ".",
                f"- Взаимодействующих с полной проверкой подцепочек — {m['interaction_fully_checked']}, без неё — "
                f"{m['interaction_not_fully_checked']}; неприменимых удалений — {m['deletions_inapplicable']}; "
                f"сертифицированы заново — {m['recertified']}.", ""]
    critical = document["critical_chains"]
    out += ["## Критические цепочки", "",
            f"Всего {len(critical)}" + (f", показаны первые {CRITICAL_ROWS}" if len(critical) > CRITICAL_ROWS else "")
            + ". Тексты — на странице «Результаты».", ""]
    out += table(["№", "Состояние", "Вопрос", "Длина", "Класс", "Полная проверка", "Семейства", "Найдена", "Бюджет"],
                 [[n, f"`{c['state_id'][:12]}`", c["input_index"], c["length"], c["class"], number(c["fully_checked"]),
                   ", ".join(c["families"]), ", ".join(c["found"]), number(c["budget"])]
                  for n, c in enumerate(critical[:CRITICAL_ROWS], 1)])
    packet = document["packet"]
    out += ["", "## Пакет разбора", "",
            f"Элементов {packet['items']}, в пакете {packet['selected']}, "
            + ("две выборки по слоям" if "validity" in document else f"предел на группу {packet['cap']}") + "; меток "
            f"записано {packet['labelled']}, не хватает {packet['missing']}; ключ "
            + ("открыт" if packet["key_opened"] else "не открыт") + f" (`{packet['labels']}`).", ""]
    out += table(["Группа", "Элементов", "В пакете", "Вероятность включения"],
                 [[f"`{g}`", v["items"], v["selected"], number(float(v["inclusion_probability"]))]
                  for g, v in sorted(packet["groups"].items())])
    result = document["review"]
    out += ["", "## Разбор", ""]
    if result["status"] == "complete":
        out += [f"Меток {result['labelled']}; оценщики: " + ", ".join(f"{k} — {v}" for k, v in sorted(result["reviewers"].items()))
                + f"; independent: {', '.join(number(x) for x in result['independent'])}.", ""]
        out += table(["Группа", "Наблюдений", "Ложные тревоги, нижняя граница", "Верхняя граница"],
                     [[name, part["observations"], share(part["lower"]), share(part["upper"])]
                      for name, part in (("все", result["all"]), ("длина 1", result["by_length"]["1"]),
                                         ("длина ≥ 2", result["by_length"]["2+"]))])
        if "validity" in document:
            out += ["", "Ложные тревоги посчитаны только по выборке нарушений."]
    else:
        out += [{"labels_incomplete": f"Метки не записаны: есть {result['labelled']}, не хватает {result.get('missing')}.",
                 "key_not_opened": "Все метки записаны, ключ ещё не открыт."}[result["status"]]]
    seen = result.get("reveals")  # Задача 18: the openings of texts before the labels, the agreement of reviewers
    if seen:
        if seen["journal_kept"]:
            line = (f"Журнал раскрытий текстов на странице «Результаты»: раскрытий {seen['reveals']}, элементов пакета "
                    f"среди раскрытых — {seen['packet_items_revealed']}; раскрыты до записи своей метки — "
                    f"{seen['revealed_before_label']}")
            if seen["items_revealed_before_label"]:
                line += f" ({', '.join(seen['items_revealed_before_label'])})"
            if seen["label_time_unknown"]:
                line += f", из них время записи метки неизвестно у {seen['label_time_unknown']}"
            out += ["", line + "."]
        else:
            out += ["", "Журнал раскрытий ведётся только для оценочных корпусов: тексты этого корпуса видны сразу."]
    pairs = (result.get("agreement") or {}).get("pairs")
    if pairs:
        out += ["", "Согласие оценщиков (механический подсчёт по общим элементам):", ""]
        out += table(["Файлы", "Оценщики", "Общих элементов", "Доля совпадений", "С номером хода", "Каппа"],
                     [[" и ".join(f"`{f}`" for f in p["files"]), " и ".join(p["reviewers"]), p["common"],
                       number(p["agreement"]), number(p["agreement_with_move"]), number(p["kappa"])] for p in pairs])
    timing = document["timing"]
    out += ["", "## Время и устройство", "",
            f"Начало {timing['started_utc']}, конец {timing['finished_utc']}, всего {number(float(timing['seconds']), 1)} с.", ""]
    for name, d in in_order(document["device"], STAGE_NAMES):
        device = d["device"] or {}
        gpu = d["gpu_before"]
        out.append(f"- `{name}`: {device.get('device')}" + (f", {device.get('gpu')}" if device.get("gpu") else "")
                   + (f"; перед этапом занято {gpu['memory_used_mib']} из {gpu['memory_total_mib']} МиБ, загрузка "
                      f"{gpu['utilization_percent']} %" if gpu else "") + ".")
    out += ["", "## Оговорки", ""] + [f"- {c}" for c in CAVEATS]
    return "\n".join(out) + "\n"


def report_stage(run):
    stage = run.stage("report")
    inputs = {}
    for name in STAGE_NAMES:
        manifest = run.stage(name).manifest
        if not manifest or manifest["status"] not in ("complete", "skipped"):
            raise pipeline.PipelineError(f"этап report требует завершённого этапа {name}")
        inputs.update(manifest["outputs"])
    if stage.begin(inputs, pipeline.code_hashes(REPORT_CODE + (valid_rate.CODE if "validity" in run.settings else ())),
                   derived=True):
        return stage.manifest
    text = pipeline.dump(build(run))
    document = json.loads(text)  # rendered from what is written, as render_file reads it
    pipeline.write_atomic(run.dir / "report.json", text)
    pipeline.write_atomic(run.dir / "report.md", render(document))
    counts = {"critical_chains": len(document["critical_chains"]), "review": document["review"]["status"]}
    return stage.finish([run.dir / "report.json", run.dir / "report.md"], counts)


def render_file(run):
    """report.md rendered again from report.json (the rendering is deterministic)."""
    return render(json.loads((run.dir / "report.json").read_text(encoding="utf8")))


def summary(run):
    """Short counts of a run for the command line."""
    rows = defaultdict(dict)
    for name in (*STAGE_NAMES, "report"):
        manifest = run.stage(name).manifest
        rows[name] = {"status": manifest["status"] if manifest else "absent",
                      "progress": manifest["progress"] if manifest else None,
                      "seconds": manifest["seconds"] if manifest else None}
    return dict(rows)
