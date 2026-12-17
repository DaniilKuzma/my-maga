"""The blind review form as an Excel workbook for one person, and its agreement with the assistant (PLAN.md, З24–З25).

  python scripts/blind_review_xlsx.py form      -> outputs/blind_review_form/form.xlsx
  python scripts/blind_review_xlsx.py collect   [form.xlsx]  -> outputs/blind_review_form/agreement.json, agreement.md

The frozen packet outputs/blind_review/packet.md (its hash is in the addenda of the manifest) is not changed: `form` reads
its 50 items and writes them into a workbook with the instruction on the first sheet and, on the second, one row per
item with drop-down lists for the four answers. Nothing of key.json reaches the workbook. `collect` reads the filled
workbook (also after it was saved by Excel, LibreOffice or Google Sheets: inline or shared strings), turns the answers
into the same form as packet.md and computes the agreement with scripts/ingest_blind_review.py (the same words, the
same statuses, the same Cohen's kappa). Standard library only: the frozen environment gets no new package.

The form of 17.12.2026 was filled by ChatGPT (OpenAI; the model version is not known), its answers copied into the
workbook by the author: a second language-model annotator of another family, not a person and not independent
(research/method.md §23.6, research/NIR4.md §35). `collect` writes the annotator with --reviewer; the agreement keys
named human_* (scripts/ingest_blind_review.py, frozen) hold the answers of the form, whoever filled it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree
from xml.sax.saxutils import escape
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import ingest_blind_review as ingest
from scripts import prepare_blind_review as blind

PACKET = blind.OUTPUT / "packet.md"
KEY = blind.OUTPUT / "key.json"
OUTPUT = ROOT / "outputs/blind_review_form"
# who filled the form of 17.12.2026 (research/method.md §23.6): a language model, so the record is not independent
REVIEWER = "ChatGPT (OpenAI; model version not known), answers copied into the workbook by the author"
REVIEWER_SHORT = "ChatGPT"
FIELDS = tuple(blind.FORM)
TEXTS = ("Вопрос", "Ответ", "Было", "Стало", "Предложение с ответом (не менялось)")
# the column of the answer text is not called «Ответ»: that is the label of the answer field
TEXT_HEADERS = {"Ответ": "Фрагмент-ответ"}
HEADER = (("№",) + tuple(TEXT_HEADERS.get(t, t) for t in TEXTS) + tuple(blind.FORM[f][0] for f in FIELDS)
          + ("Комментарий",))
assert len(set(HEADER)) == len(HEADER), "the headers of the sheet must be unique"
WIDTHS = (6, 34, 18, 60, 60, 40, 14, 13, 13, 13, 30)
MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
RELS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

INSTRUCTION = """Слепая проверка тестов для вопросно-ответных моделей

Проверка займёт около 70 минут, её можно делать частями: сохраните файл и продолжите позже.

Что это. Программа переставляет части предложения, например обстоятельство времени или дополнение, чтобы получить тот же текст другими словами. Вопрос остаётся прежним, ответ переносится вместе с текстом. Нужно оценить, остался ли тест правильным. Какое правило породило пример, намеренно не указано. Среди примеров есть и заведомо разные по качеству.

Как заполнять. На листе «Примеры» в каждой строке даны вопрос, ответ (столбец «Фрагмент-ответ»), предложение до перестановки («Было») и после («Стало»). Если ответ стоит в другом предложении, оно приведено в отдельном столбце. В четырёх жёлтых столбцах выберите ответ из выпадающего списка:
• Источник — правильна ли сама исходная пара «вопрос — ответ» в тексте «Было»: ок; сомнительно (вопрос неясен, граница ответа странная); ошибка (ответ не отвечает на вопрос).
• Смысл — сохранилось ли содержание («кто, что, когда, где» и связи между ними): тот же; не уверен; изменён.
• Ответ — отвечает ли тот же фрагмент на тот же вопрос в тексте «Стало»: верен; не уверен; неверен.
• Грамматика — грамотен ли текст «Стало»: норма; не уверен; ошибка. Непривычный, но допустимый в русском порядок слов — это норма; если хотите, отметьте это в комментарии.

Комментарий необязателен. Если сомневаетесь, выбирайте «не уверен» — это полезный ответ, а не ошибка.

Не открывайте outputs/blind_review/key.json и записи оценок ассистента, пока не закончите: там ответы программы и прежние оценки, заглядывание в них сделает проверку бессмысленной. Не меняйте номера и тексты примеров.

Когда закончите, сохраните файл и выполните:
.venv\\Scripts\\python.exe scripts/blind_review_xlsx.py collect"""


def read_packet(path=PACKET):
    """[(item, {label: text})] from the frozen packet.md, in its order."""
    text = path.read_text(encoding="utf-8-sig")
    blocks = re.split(r"^### (B\d{2})\s*$", text, flags=re.M)
    items = []
    for bid, block in zip(blocks[1::2], blocks[2::2]):
        fields = {m.group(1): m.group(2).strip() for m in re.finditer(r"^\*\*([^*]+):\*\*[ \t]*(.*)$", block, flags=re.M)}
        unknown = set(fields) - set(TEXTS)
        if unknown or not {"Вопрос", "Ответ", "Было", "Стало"} <= set(fields):
            raise ValueError(f"{bid}: unexpected fields of packet.md: {sorted(set(fields) ^ set(TEXTS))}")
        items.append((bid, fields))
    if not items:
        raise ValueError(f"No items in {path}")
    return items


def column(index):
    """0 -> A, 25 -> Z, 26 -> AA."""
    name = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        name = chr(65 + rest) + name
    return name


def cell(ref, value, style):
    if value is None or value == "":
        return f'<c r="{ref}" s="{style}"/>'
    return f'<c r="{ref}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{escape(str(value))}</t></is></c>'


def instruction_sheet():
    rows = [f'<row r="{i}">{cell(f"A{i}", line, 3 if i == 1 else 1)}</row>'
            for i, line in enumerate(INSTRUCTION.split("\n"), 1)]
    return (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<worksheet xmlns="{MAIN}">'
            '<cols><col min="1" max="1" width="120" customWidth="1"/></cols>'
            f'<sheetData>{"".join(rows)}</sheetData></worksheet>')


def items_sheet(items):
    first_input = 1 + len(TEXTS)
    rows = ['<row r="1">' + "".join(cell(f"{column(j)}1", h, 2) for j, h in enumerate(HEADER)) + "</row>"]
    for i, (bid, fields) in enumerate(items, 2):
        values = [bid] + [fields.get(t, "") for t in TEXTS] + [""] * (len(FIELDS) + 1)
        styles = [1] * first_input + [4] * len(FIELDS) + [1]
        rows.append(f'<row r="{i}">' + "".join(cell(f"{column(j)}{i}", v, s)
                                               for j, (v, s) in enumerate(zip(values, styles))) + "</row>")
    last = len(items) + 1
    validations = []
    for k, field in enumerate(FIELDS):
        col = column(first_input + k)
        words = ",".join(blind.FORM[field][1])
        validations.append(f'<dataValidation type="list" allowBlank="1" showErrorMessage="1" '
                           f'errorTitle="Ответ из списка" error="Выберите ответ из выпадающего списка" '
                           f'sqref="{col}2:{col}{last}"><formula1>"{escape(words)}"</formula1></dataValidation>')
    cols = "".join(f'<col min="{j + 1}" max="{j + 1}" width="{w}" customWidth="1"/>' for j, w in enumerate(WIDTHS))
    return (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<worksheet xmlns="{MAIN}">'
            '<sheetViews><sheetView workbookViewId="0"><pane xSplit="1" ySplit="1" topLeftCell="B2" activePane="bottomRight" '
            'state="frozen"/></sheetView></sheetViews>'
            f'<cols>{cols}</cols><sheetData>{"".join(rows)}</sheetData>'
            f'<dataValidations count="{len(validations)}">{"".join(validations)}</dataValidations></worksheet>')


STYLES = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="{MAIN}"><fonts count="3"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="14"/><name val="Calibri"/></font></fonts><fills count="4"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FFFFF2CC"/><bgColor indexed="64"/></patternFill></fill><fill><patternFill patternType="solid"><fgColor rgb="FFD9E1F2"/><bgColor indexed="64"/></patternFill></fill></fills><borders count="2"><border><left/><right/><top/><bottom/><diagonal/></border><border><left style="thin"><color rgb="FFBFBFBF"/></left><right style="thin"><color rgb="FFBFBFBF"/></right><top style="thin"><color rgb="FFBFBFBF"/></top><bottom style="thin"><color rgb="FFBFBFBF"/></bottom><diagonal/></border></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="5"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/><xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf><xf numFmtId="0" fontId="1" fillId="3" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf><xf numFmtId="0" fontId="2" fillId="0" borderId="0" xfId="0" applyFont="1"/><xf numFmtId="0" fontId="0" fillId="2" borderId="1" xfId="0" applyFill="1" applyBorder="1" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf></cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>"""


def write_workbook(path, items):
    parts = {
        "[Content_Types].xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        '</Types>',
        "_rels/.rels": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>',
        "xl/workbook.xml": f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<workbook xmlns="{MAIN}" xmlns:r="{RELS}">'
        '<bookViews><workbookView activeTab="1"/></bookViews><sheets>'
        '<sheet name="Инструкция" sheetId="1" r:id="rId1"/><sheet name="Примеры" sheetId="2" r:id="rId2"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>'
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        '</Relationships>',
        "xl/styles.xml": STYLES,
        "xl/worksheets/sheet1.xml": instruction_sheet(),
        "xl/worksheets/sheet2.xml": items_sheet(items),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, text in parts.items():
            archive.writestr(zipfile.ZipInfo(name, date_time=(2026, 12, 17, 0, 0, 0)), text.encode("utf8"),
                             compress_type=zipfile.ZIP_DEFLATED)


def read_rows(path, sheet_name="Примеры"):
    """The rows of a sheet as lists of strings (inline, shared or plain strings, numbers as written)."""
    q = lambda tag: f"{{{MAIN}}}{tag}"
    with zipfile.ZipFile(path) as archive:
        workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        rels = ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        rel_id = next((s.get(f"{{{RELS}}}id") for s in workbook.iter(q("sheet")) if s.get("name") == sheet_name), None)
        if rel_id is None:
            raise ValueError(f"{path}: no sheet {sheet_name!r}")
        target = next(r.get("Target") for r in rels if r.get("Id") == rel_id)
        target = target.lstrip("/") if target.startswith("/") else "xl/" + target
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            for si in ElementTree.fromstring(archive.read("xl/sharedStrings.xml")).iter(q("si")):
                shared.append("".join(t.text or "" for t in si.iter(q("t"))))
        sheet = ElementTree.fromstring(archive.read(target))
    rows = []
    for row in sheet.iter(q("row")):
        values = {}
        for c in row.iter(q("c")):
            letters = re.match(r"[A-Z]+", c.get("r")).group()
            index = 0
            for ch in letters:
                index = index * 26 + ord(ch) - 64
            kind, v = c.get("t"), c.find(q("v"))
            if kind == "inlineStr":
                text = "".join(t.text or "" for t in c.iter(q("t")))
            elif kind == "s" and v is not None:
                text = shared[int(v.text)]
            else:
                text = v.text if v is not None and v.text else ""
            values[index - 1] = text
        rows.append([values.get(j, "") for j in range(max(values, default=-1) + 1)])
    return rows


def to_packet_text(rows):
    """The answers of the workbook written as packet.md, for ingest_blind_review.parse_form."""
    header = [h.strip() for h in rows[0]]
    labels = [blind.FORM[f][0] for f in FIELDS]
    missing = [h for h in ("№", *labels, "Комментарий") if h not in header]
    if missing:
        raise ValueError(f"Columns not found in the sheet «Примеры»: {', '.join(missing)}")
    at = {h: header.index(h) for h in ("№", *labels, "Комментарий")}
    get = lambda row, h: row[at[h]].strip() if at[h] < len(row) else ""
    lines = []
    for row in rows[1:]:
        bid = get(row, "№")
        if not bid:
            continue
        lines += [f"### {bid}", ""]
        for field, label in zip(FIELDS, labels):
            words = " / ".join(blind.FORM[field][1])
            lines += [f"{label} ({words}): {get(row, label)}", ""]
        lines += [f"Комментарий: {get(row, 'Комментарий')}", ""]
    return "\n".join(lines)


def summary_md(result, short=REVIEWER_SHORT):
    names = {"source": "Источник", "meaning": "Смысл", "answer": "Ответ", "grammar": "Грамматика",
             "overall_status": "Общий статус", "transformation_status": "Статус перестановки",
             "plausible_vs_not": "Пригоден / нет"}
    lines = [f"# Слепая проверка: согласие оценок {short} с оценками ассистента (Claude)", "",
             f"Форму заполнил: {result.get('reviewer', short)}. Независимой или человеческой проверки здесь нет: "
             "это согласие двух языковых моделей, а не точность (`research/method.md` §23.6).", "",
             f"Заполнено полностью: {result['items_complete']} из {result['items_in_form']} примеров.", ""]
    if "agreement" not in result:
        return "\n".join(lines + [result.get("note", ""), ""])
    lines += ["| Поле | n | Совпадение, % | Каппа Коэна |", "|---|---|---|---|"]
    for key, a in result["agreement"].items():
        kappa = "—" if a["cohen_kappa"] is None else str(a["cohen_kappa"]).replace(".", ",")
        lines.append(f"| {names.get(key, key)} | {a['n']} | {str(a['percent_agreement']).replace('.', ',')} | {kappa} |")
    lines += ["", f"| Слой | n | Пригодных ({short}) | Пригодных (ассистент) | Совпадение статуса, % |", "|---|---|---|---|---|"]
    for stratum, s in result["by_stratum"].items():
        lines.append(f"| {stratum} | {s['n']} | {str(s['human_plausible_share']).replace('.', ',')} | "
                     f"{str(s['assistant_plausible_share']).replace('.', ',')} | {str(s['overall_status_agreement_percent']).replace('.', ',')} |")
    lines += ["", f"Расхождений общего статуса: {len(result['disagreements'])}.", ""]
    for d in result["disagreements"]:
        comment = f" — {d['comment']}" if d["comment"] else ""
        lines.append(f"- {d['item']}: {short} {d['human']}, ассистент {d['assistant']}{comment}")
    return "\n".join(lines) + "\n"


def collect(form_path, key_path=KEY, output=OUTPUT, reviewer=REVIEWER, short=REVIEWER_SHORT, kind="language_model"):
    form = ingest.parse_form(to_packet_text(read_rows(form_path)))
    key = json.loads(key_path.read_text(encoding="utf8"))["items"]
    if set(form) != set(key):
        raise ValueError("The items of the workbook differ from key.json: do not change the numbers of the items")
    result = ingest.compare(form, key)
    result["reviewer"] = reviewer
    result["reviewer_kind"] = kind
    if kind != "person":
        result["independent"] = False  # a language model filled the form (§23.6); ingest.compare writes True
    result["human_fields_note"] = "the keys human_* and the confusion 'human by assistant' hold the answers of the form"
    result["form"] = form_path.name
    output.mkdir(parents=True, exist_ok=True)
    (output / "agreement.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    (output / "agreement.md").write_text(summary_md(result, short), encoding="utf-8", newline="\n")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="command", required=True)
    make = sub.add_parser("form", help="write the workbook to fill")
    make.add_argument("--output", type=Path, default=OUTPUT / "form.xlsx")
    make.add_argument("--force", action="store_true", help="overwrite an existing workbook (its answers are lost)")
    take = sub.add_parser("collect", help="agreement of the filled workbook with the assistant")
    take.add_argument("form", type=Path, nargs="?", default=OUTPUT / "form.xlsx")
    take.add_argument("--reviewer", default=REVIEWER, help="who filled the form (written into agreement.json)")
    take.add_argument("--short", default=REVIEWER_SHORT, help="the short name of the annotator in agreement.md")
    take.add_argument("--kind", default="language_model", choices=("language_model", "person"),
                      help="a person who filled the form makes the record independent; a language model does not")
    args = cli.parse_args()
    if args.command == "form":
        if args.output.exists() and not args.force:
            cli.error(f"{args.output} exists and may hold answers; --force overwrites it")
        items = read_packet()
        write_workbook(args.output, items)
        print(f"{args.output}: {len(items)} примеров")
        return
    try:
        result = collect(args.form, reviewer=args.reviewer, short=args.short, kind=args.kind)
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as error:
        cli.error(str(error))
    if result["items_complete"] == 0:
        print("Ни один пример не заполнен полностью: согласие не посчитано")
        raise SystemExit(1)
    print(f"заполнено полностью: {result['items_complete']} из {result['items_in_form']}; "
          f"«пригоден / нет»: совпадение {result['agreement']['plausible_vs_not']['percent_agreement']} %, "
          f"каппа {result['agreement']['plausible_vs_not']['cohen_kappa']}")
    print(f"итог: {OUTPUT / 'agreement.md'}")


if __name__ == "__main__":
    main()
