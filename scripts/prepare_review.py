"""Prepare a small review packet without showing algorithm/assistant judgments."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_sberquad import canonical, digest, write_atomic


def select_candidates(records, rejected_count=4):
    cases = [(r, c) for r in records for c in r["candidates"]]
    included = [(r, c) for r, c in cases if c["decision"]["status"] in {"ALLOW", "DEFER"}]
    rejected = sorted([(r, c) for r, c in cases if c["decision"]["status"] == "REJECT"],
                      key=lambda pair: digest("review-rejected\n" + pair[1]["context_sha256"]))
    selected = included + rejected[:rejected_count]
    return sorted(selected, key=lambda pair: digest("review-order\n" + pair[1]["context_sha256"]))


def build_packet(records):
    packet, assignment = [], []
    for number, (r, c) in enumerate(select_candidates(records), 1):
        key = f"example-{number:02d}"
        packet.append({"review_id": key, "source_sha256": r["source_sha256"], "candidate_sha256": c["context_sha256"],
                       "question": r["source"]["question"], "original_context": r["source"]["context"],
                       "original_answers": r["source"]["answers"], "transformed_context": c["context"],
                       "transformed_answer": c["answer"], "reviewer": None, "source_qa_correct": None,
                       "meaning_preserved": None, "grammar_acceptable": None, "answer_correct": None, "note": None})
        assignment.append({"review_id": key, "qa_id": r["source"]["id"], "candidate_sha256": c["context_sha256"],
                           "automatic_status": c["decision"]["status"], "family": c["family"]})
    return packet, assignment


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    outputs = [args.output, args.output.with_suffix(".md"), args.output.with_suffix(".assignment.json")]
    if any(p.exists() for p in outputs):
        cli.error("Review packet already exists; preserve user work")
    rows = [json.loads(x) for x in args.input.read_text(encoding="utf8").splitlines() if x.strip()]
    packet, assignment = build_packet(rows)
    lines = ["# Проверка примеров пользователем", "", "Заполните четыре оценки для каждого примера: ДА / НЕТ / НЕ УВЕРЕН. Оценивайте исходную QA-пару, сохранение смысла, приемлемость грамматики/естественности и правильность ответа после изменения отдельно. Не исправляйте тексты. Можно заполнить этот Markdown или одноимённый JSONL (`yes`, `no`, `uncertain`). Укажите своё имя или условный идентификатор проверяющего.", "", "Решения программы и ассистента скрыты из анкеты. Это диагностическая выборка: все ALLOW/DEFER и четыре REJECT по фиксированному хешу, затем перемешивание. Её суммарная доля удачных примеров не оценивает качество всего корпуса. При уже прочитанных ответах ассистента проверку нельзя назвать слепой.", ""]
    for item in packet:
        lines += [f"## {item['review_id']}", "", f"**Вопрос:** {item['question']}", "",
                  "**Исходный контекст:**", item["original_context"], "", f"**Исходный ответ:** {canonical(item['original_answers'])}", "",
                  "**Преобразованный контекст:**", item["transformed_context"], "", f"**Ответ после:** {canonical(item['transformed_answer'])}", "",
                  "Проверяющий: ___", "", "Исходный ответ соответствует вопросу и контексту: ___", "Смысл сохранён: ___",
                  "Грамматика и естественность приемлемы: ___", "Ответ после преобразования корректен: ___", "Комментарий: ___", ""]
    write_atomic(args.output, "".join(canonical(p) + "\n" for p in packet))
    write_atomic(outputs[1], "\n".join(lines))
    write_atomic(outputs[2], json.dumps({"input_sha256": digest(args.input.read_bytes()), "selection": "all ALLOW/DEFER plus first 4 REJECT by SHA256(review-rejected + newline + candidate hash)", "assignment": assignment}, ensure_ascii=False, indent=2) + "\n")
    print(f"Prepared {len(packet)} cases; no existing reviews were overwritten.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
