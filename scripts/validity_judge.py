"""Проверка эталонного разметчика на корпусах с человеческими метками (research/validity.md §14.9).

  python scripts/validity_judge.py show rucola 1      -> предложения порции: номер и текст, без id и без меток корпуса
  python scripts/validity_judge.py show rublimp 1     -> пары порции: номер, A, B, без названия парадигмы
  python scripts/validity_judge.py save rucola 1 --transcript <журнал сессии>  < ответы
                                                      -> outputs/validity/models/external/opus56_rucola.jsonl (id и ответ)
  python scripts/validity_judge.py score              -> outputs/validity/models/external/scores.json; один раз, после всех ответов

Ответы на вводе: строки «номер ответы», ответы подряд с этого номера: 1 / 0 для RuCoLA, A / B для RuBLiMP.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import relabel_external as external
from scripts import validity_packet as packet

OUTPUT = ROOT / "outputs/validity/models/external"
NAME = "opus56"
SIZE = {"rucola": 100, "rublimp": 75}
FIELD = {"rucola": "acceptable", "rublimp": "choice"}
VALUES = {"rucola": {"1": 1, "0": 0}, "rublimp": {"A": "A", "B": "B"}}
OLD = ("a1", "yandex")  # Opus 5.5 and YandexGPT-5-Lite, the answers of §24.6
DRAWS = 10_000


def rows(task):
    names = [f"rucola_in_dev_{n}.jsonl" for n in range(1, 5)] if task == "rucola" else ["rublimp_pairs.jsonl"]
    return [r for name in names for r in external.read_jsonl(external.JUDGE / name)]


def portion(task, number):
    start = (number - 1) * SIZE[task]
    found = rows(task)[start:start + SIZE[task]]
    if not found:
        raise SystemExit(f"{task}: no portion {number}")
    return found


def show(args):
    for n, r in enumerate(portion(args.task, args.number), 1):
        print(f"{n}. {r['sentence']}" if args.task == "rucola" else f"{n}. A: {r['A']}\n   B: {r['B']}")


def parse(task, text, size):
    """{number: answer} of the lines «number answers»; every number of the portion exactly once."""
    out = {}
    for line in filter(None, map(str.strip, text.splitlines())):
        first, marks = line.split(maxsplit=1)
        for n, mark in enumerate(marks.replace(" ", ""), int(first)):
            if n in out:
                raise SystemExit(f"number {n} twice")
            if mark not in VALUES[task]:
                raise SystemExit(f"number {n}: {mark!r}")
            out[n] = VALUES[task][mark]
    if sorted(out) != list(range(1, size + 1)):
        raise SystemExit(f"numbers: missing {sorted(set(range(1, size + 1)) - set(out))}, extra {sorted(set(out) - set(range(1, size + 1)))}")
    return out


def save(args):
    model = packet.session_model(args.transcript)
    shown = portion(args.task, args.number)
    answers = parse(args.task, sys.stdin.read(), len(shown))
    path = OUTPUT / f"{NAME}_{args.task}.jsonl"
    old = external.read_jsonl(path) if path.exists() else []
    if {r["id"] for r in old} & {r["id"] for r in shown}:
        raise SystemExit(f"{args.task} {args.number}: already answered")
    new = [{"id": r["id"], FIELD[args.task]: answers[n], "model": model} for n, r in enumerate(shown, 1)]
    external.write_jsonl(path, old + new)
    print(f"{args.task} {args.number}: saved, {len(old) + len(new)} of {len(rows(args.task))}")


def interval(values):
    return [round(float(np.nanpercentile(values, q)), 3) for q in (2.5, 97.5)]


def rucola_scores(truth, answers):
    """MCC and accuracy with percentile intervals over the sentences, the share of right answers by error type."""
    ids = list(truth)
    t = np.array([truth[i]["acceptable"] for i in ids], dtype=bool)
    p = np.array([answers[i] for i in ids], dtype=bool)
    pick = np.random.default_rng(20261225).integers(0, len(ids), (DRAWS, len(ids)))
    a, b = t[pick], p[pick]
    tp, tn, fp, fn = (a & b).sum(1), (~a & ~b).sum(1), (~a & b).sum(1), (a & ~b).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        phi = (tp * tn - fp * fn) / np.sqrt(((tp + fp) * (tp + fn)).astype(float) * ((tn + fp) * (tn + fn)))
    kinds = {}
    for i in ids:
        kinds.setdefault(truth[i]["error_type"] if not truth[i]["acceptable"] else "acceptable", []).append(
            answers[i] == truth[i]["acceptable"])
    return {"n": len(ids), "mcc": external.mcc([(int(x), int(y)) for x, y in zip(t, p)]), "mcc_interval": interval(phi),
            "accuracy": round(float((t == p).mean()), 4), "accuracy_interval": interval((a == b).mean(1)),
            "by_type": {k: {"n": len(v), "right": sum(v)} for k, v in sorted(kinds.items())}}


def rublimp_scores(keys, answers):
    kinds = {}
    for i, key in keys.items():
        kinds.setdefault(i.split(":")[0], []).append(answers[i] == key)
    right = sum(map(sum, kinds.values()))
    return {"n": len(keys), "right": right, "accuracy": round(right / len(keys), 4),
            "wrong_by_paradigm": {k: len(v) - sum(v) for k, v in sorted(kinds.items()) if not all(v)}}


def answers_of(path, field):
    return {r["id"]: r[field] for r in external.read_jsonl(path)}


def score(_):
    truth = {r["id"]: r for r in external.rucola()}
    keys = dict((shown["id"], key) for shown, key in map(external.judge_pair, external.rublimp(external.RUBLIMP_JUDGE)))
    files = {NAME: OUTPUT} | {name: external.OUTPUT for name in OLD}
    mine = {task: answers_of(OUTPUT / f"{NAME}_{task}.jsonl", FIELD[task]) for task in FIELD}
    if set(mine["rucola"]) != set(truth) or set(mine["rublimp"]) != set(keys):
        raise SystemExit("not every sentence is answered: the old answers and the labels stay closed")
    result = {name: {"rucola": rucola_scores(truth, answers_of(folder / f"{name}_rucola.jsonl", "acceptable")),
                     "rublimp": rublimp_scores(keys, answers_of(folder / f"{name}_rublimp.jsonl", "choice"))}
              for name, folder in files.items()}
    (OUTPUT / "scores.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, ensure_ascii=False, indent=1))


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="command", required=True)
    for name in ("show", "save"):
        command = sub.add_parser(name)
        command.add_argument("task", choices=sorted(FIELD))
        command.add_argument("number", type=int)
        if name == "save":
            command.add_argument("--transcript", required=True)
    sub.add_parser("score")
    args = cli.parse_args()
    {"show": show, "save": save, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
