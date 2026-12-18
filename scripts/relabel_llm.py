"""Локальные разметчики A2 и A3 переразметки (research/method.md §24.5): Qwen2.5-7B-Instruct и YandexGPT-5-Lite-8B-instruct
в llama.cpp (llama-server на 127.0.0.1, жадное декодирование, ответ — JSON по схеме).

  python scripts/relabel_llm.py run --model qwen --task rucola       -> outputs/relabel/external/qwen_rucola.jsonl
  python scripts/relabel_llm.py run --model qwen --task rublimp      -> outputs/relabel/external/qwen_rublimp.jsonl
  python scripts/relabel_llm.py run --model qwen --task units        -> outputs/relabel/qwen/units.jsonl

Запуск продолжает файл вывода (готовые id пропускаются). Модели и llama.cpp лежат в .cache/ (вне git).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LLAMA = ROOT / ".cache/tools/llama.cpp-b13417/llama-server.exe"
MODELS = {"qwen": ROOT / ".cache/gguf/qwen/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
          "yandex": ROOT / ".cache/gguf/yandex/YandexGPT-5-Lite-8B-instruct-Q4_K_M.gguf"}
PORT = 8091
JUDGE = ROOT / ".cache/external/judge"
OUTPUT = ROOT / "outputs/relabel"
LOGS = ROOT / ".cache/relabel_logs"  # the logs of llama-server (not in git)

SYSTEM = "Ты — внимательный редактор-носитель русского языка. Отвечай только JSON по заданной схеме."

# the instruction of RuCoLA given to A1 (§24.6: the same for every judge)
RUCOLA = ("Приемлемо ли это предложение для носителя русского языка? Неприемлемо, если есть грамматическая ошибка "
          "(морфология, согласование, управление, синтаксис, порядок слов, который носитель не принял бы), смысловая "
          "аномалия (противоречие, бессмыслица, несочетаемость) или «галлюцинация» машинного текста (бессвязное, повторы, "
          "оборванное). Приемлемо, если носитель счёл бы предложение нормальным, даже если оно стилистически не идеально."
          "\n\nПредложение: {sentence}\n\nОтвет: {{\"acceptable\": 1}} если приемлемо, {{\"acceptable\": 0}} если нет.")
RUBLIMP = ("Ровно одно из двух предложений грамматически правильное. Какое?\n\nA: {A}\nB: {B}\n\n"
           "Ответ: {{\"choice\": \"A\"}} или {{\"choice\": \"B\"}}.")

RUBRIC = """Оцени перестановку слов в предложении («было» → «стало») как текст нейтральной письменной речи (энциклопедия, новости).
grammar — грамматичность и естественность «стало»:
- OK: так естественно написать; грамотный автор не стал бы менять порядок слов (вынос обстоятельства времени, места, причины в начало — норма);
- MARKED: грамматически возможно, но заметно неестественно без особого контекста: глагол оказался в конце клаузы после переноса дополнения или подлежащего влево; прямое дополнение вынесено в начало (OVS); группа вклинилась внутрь «были … приняты» или между глаголом и его зависимым; группа стоит перед союзом «когда/который»; сказуемое «повисло» в конце;
- BROKEN: неграмматично: разорвана группа или имя, слово внутри чужой группы, «ли» или относительное слово не на месте, ошибка запятой на стыке, нарицательное слово с прописной внутри предложения или имя со строчной;
- UNSURE: только если нельзя выбрать. «Немного непривычно» — это MARKED.
meaning — смысл:
- SAME: те же факты и связи (смена выделения не в счёт);
- CHANGED: самое естественное прочтение «стало» другое: обстоятельство относится к другому глаголу, поменялись роли, сместилось отрицание, изменилась последовательность событий;
- UNSURE: есть другое прочтение, такое же естественное, как исходное."""
ANSWER = """answer — ответ на вопрос (фрагмент в ⟦ ⟧):
- CORRECT: отмеченный фрагмент в «стало» отвечает на вопрос так же, как в «было»;
- UNSURE: содержит ответ, но вопрос стал допускать другой фрагмент;
- WRONG: больше не отвечает на вопрос."""
COHERENCE = """coherence — связность после перестановки предложений: OK — местоимения и «также», «позже», «этот» находят антецеденты, порядок событий не нарушен; BROKEN — нарушены; UNSURE — не решить."""
SOURCE = """Оцени исходную пару «вопрос — ответ»: отвечает ли отмеченный ⟦ ⟧ фрагмент предложения на вопрос.
- OK: отвечает; разумный читатель выделил бы примерно этот фрагмент (лишний или недостающий предлог, единица измерения, знак препинания — OK; опечатка в вопросе, не мешающая понять, — OK);
- QUESTIONABLE: отвечает лишь частично (часть перечисления, длинный лишний хвост) или вопрос понимается двояко и другой фрагмент отвечает не хуже;
- DEFECT: не отвечает на вопрос, или ответить по тексту нельзя."""

VALUES = {"meaning": ["SAME", "UNSURE", "CHANGED"], "grammar": ["OK", "UNSURE", "MARKED", "BROKEN"],
          "answer": ["CORRECT", "UNSURE", "WRONG"], "coherence": ["OK", "UNSURE", "BROKEN"],
          "source": ["OK", "QUESTIONABLE", "DEFECT"]}


def schema(fields):
    return {"type": "object", "properties": {f: {"type": "string", "enum": VALUES[f]} for f in fields},
            "required": list(fields), "additionalProperties": False}


def unit_request(unit):
    """(prompt, fields) of a unit of the relabelling (scripts/relabel.py)."""
    if unit["type"] == "source":
        return (f"{SOURCE}\n\nВопрос: {unit['question']}\nТекст: {unit['sentence']}\n\nОтвет — JSON с полем source.",
                ["source"])
    fields = ["grammar", "meaning"]
    parts = [RUBRIC]
    if "question" in unit:
        parts.append(ANSWER)
        fields.append("answer")
    if unit["type"] == "swap":
        parts.append(COHERENCE)
        fields.append("coherence")
    text = "\n".join(parts) + "\n\n"
    if unit.get("mentions"):
        text += f"Упоминания сущностей (разорванное упоминание — BROKEN): {', '.join(unit['mentions'])}\n"
    if "question" in unit:
        text += f"Вопрос: {unit['question']}\n"
    text += f"Было: {unit['before']}\nСтало: {unit['after']}\n\nОтвет — JSON с полями {', '.join(fields)}."
    return text, fields


def post(payload, timeout=600):
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                     data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def ask(prompt, json_schema, max_tokens=60):
    answer = post({"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                   "temperature": 0, "top_k": 1, "max_tokens": max_tokens, "seed": 20261217,
                   "response_format": {"type": "json_schema", "json_schema": {"name": "label", "schema": json_schema}}})
    return json.loads(answer["choices"][0]["message"]["content"])


def start_server(model, gpu_layers, log=None):
    log = open(log, "ab") if log else subprocess.DEVNULL
    process = subprocess.Popen([str(LLAMA), "-m", str(MODELS[model]), "--host", "127.0.0.1", "--port", str(PORT),
                                "-c", "4096", "-ngl", str(gpu_layers), "--parallel", "1", "-t", "12"],
                               stdout=log, stderr=log)
    for _ in range(600):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return process
        except Exception:
            pass
        if process.poll() is not None:
            raise SystemExit(f"llama-server завершился с кодом {process.returncode}")
        time.sleep(2)
    process.kill()
    raise SystemExit("llama-server не поднялся за 20 минут")


def read_jsonl(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def jobs(task):
    """[(id, prompt, schema)] of the task."""
    if task == "rucola":
        rows = [r for n in range(1, 5) for r in read_jsonl(JUDGE / f"rucola_in_dev_{n}.jsonl")]
        return [(r["id"], RUCOLA.format(sentence=r["sentence"]),
                 {"type": "object", "properties": {"acceptable": {"type": "integer", "enum": [0, 1]}},
                  "required": ["acceptable"], "additionalProperties": False}) for r in rows]
    if task == "rublimp":
        rows = read_jsonl(JUDGE / "rublimp_pairs.jsonl")
        return [(r["id"], RUBLIMP.format(A=r["A"], B=r["B"]),
                 {"type": "object", "properties": {"choice": {"type": "string", "enum": ["A", "B"]}},
                  "required": ["choice"], "additionalProperties": False}) for r in rows]
    if task == "units":
        out = []
        for unit in read_jsonl(OUTPUT / "units.jsonl"):
            prompt, fields = unit_request(unit)
            out.append((unit["id"], prompt, schema(fields)))
        return out
    raise ValueError(task)


def output_of(model, task):
    return OUTPUT / ("external" if task in ("rucola", "rublimp") else model) / (
        f"{model}_{task}.jsonl" if task in ("rucola", "rublimp") else "units.jsonl")


def run(model, task, gpu_layers=99, limit=None, only=None, output=None):
    path = Path(output) if output else output_of(model, task)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(path)
    kept = [r for r in rows if "error" not in r]
    if len(kept) < len(rows):  # a broken answer is asked again on the next run, not kept as done
        with open(path, "w", encoding="utf-8", newline="\n") as stream:
            stream.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
    done = {r["id"] for r in kept}
    todo = [j for j in jobs(task) if j[0] not in done and (only is None or j[0] in only)]
    if limit:
        todo = todo[:limit]
    LOGS.mkdir(parents=True, exist_ok=True)
    process = start_server(model, gpu_layers, log=LOGS / f"{model}_server.log")
    started, count = time.time(), 0
    try:
        with open(path, "a", encoding="utf-8", newline="\n") as stream:
            for uid, prompt, json_schema in todo:
                try:
                    answer = ask(prompt, json_schema)
                except Exception as error:  # a broken answer is recorded, not retried silently
                    answer = {"error": str(error)[:200]}
                stream.write(json.dumps({"id": uid, **answer}, ensure_ascii=False) + "\n")
                stream.flush()
                count += 1
                if count % 50 == 0:
                    rate = (time.time() - started) / count
                    print(f"{count}/{len(todo)}: {rate:.2f} с на единицу", flush=True)
    finally:
        process.kill()
    return {"done": count, "seconds": round(time.time() - started, 1)}


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="command", required=True)
    command = sub.add_parser("run")
    command.add_argument("--model", choices=sorted(MODELS), required=True)
    command.add_argument("--task", choices=("rucola", "rublimp", "units"), required=True)
    command.add_argument("--gpu-layers", type=int, default=99, help="слоёв на встроенной графике (0 — только CPU)")
    command.add_argument("--limit", type=int, default=None)
    command.add_argument("--only", default=None, help="файл JSONL с полем id: размечать только эти единицы")
    command.add_argument("--output", default=None, help="другой файл вывода (пробный прогон)")
    args = cli.parse_args()
    only = {r["id"] for r in read_jsonl(args.only)} if args.only else None
    print(json.dumps(run(args.model, args.task, args.gpu_layers, args.limit, only, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
