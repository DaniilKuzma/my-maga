"""Задача 6, the signals of the tests before any model (research/validity.md §16). No label is read.

  python scripts/validity_signals.py part K N    a part of the work -> .cache/validity_signals/K.jsonl; the parts are independent
  python scripts/validity_signals.py join N      -> outputs/validity/selection/{signals.jsonl, codes.json}
  python scripts/validity_signals.py lm          ΔLP of ruGPT-3 -> outputs/validity/selection/delta_lp.jsonl; a long run (§16.6), continues after a stop

A row of a test: the codes and the decision of the generator, the second parse after the move, torn dates; for the labelled
tests also the second parser and the guards of S3, both on the parse of the source.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from validity import dates

OUT, CACHE = ROOT / "outputs/validity/selection", ROOT / ".cache/validity_signals"
GEN = {"sberquad_val_eval": "outputs/nir2/eval/gen/sberquad_val_eval/S2/run.jsonl", "xquad_ru": "outputs/nir2/eval/gen/xquad_ru/S2/run.jsonl",
       "E": "outputs/nir2/extension/gen/sberquad_train_free/S2/run.jsonl", "TyDi QA": "outputs/validity/tydi/gen/run.jsonl"}
SUITE = {"sberquad_val_eval": "outputs/nir2/eval/suites/sberquad_val_eval/S2/suite.jsonl", "xquad_ru": "outputs/nir2/eval/suites/xquad_ru/S2/suite.jsonl",
         "E": "outputs/nir2/extension/suites/sberquad_train_free/S2/suite.jsonl", "TyDi QA": "outputs/validity/tydi/suite/suite.jsonl"}
KEYS = {"models": ROOT / "outputs/validity/models/review/key.json", "tydi": ROOT / "outputs/validity/tydi/review/key.json"}


def lines(path):
    with open(ROOT / path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def labelled():
    """{corpus: {test: id of the unit of its step}}."""
    models, tydi = (json.loads(KEYS[k].read_text(encoding="utf-8")) for k in ("models", "tydi"))
    out = {c: {t: u["step"] for g in groups.values() for t, u in g["tests"].items()} for c, groups in models["corpora"].items()}
    return out | {"TyDi QA": {t: u["step"] for t, u in tydi["tests"].items()}}


class Sources:
    """The two parses of a source text."""

    def __init__(self):
        from nir1.udpipe_adapter import UDPipeParser
        from nir3 import moves
        self.first, self.second = moves.parser(), UDPipeParser()

    def compare(self, text, index, candidate):
        from nir1.ext.attachment import candidate_attachment
        from nir1.second_parser import compare_group
        a, b = self.first.parse(text), self.second.parse(text)
        if [(t["id"], t["start"], t["stop"]) for t in a["tokens"]] != [(t["id"], t["start"], t["stop"]) for t in b["tokens"]]:
            raise SystemExit("the segmentation differs")
        ids = set(a["sentences"][index]["token_ids"])
        got = compare_group(candidate, *([t for t in x["tokens"] if t["id"] in ids] for x in (a, b)))
        guards = candidate_attachment(a, index, candidate)
        return {"udpipe": got["subtree_agrees"], "udpipe_link": got["attachment_agrees"], "guards": guards["hard_reasons"] if guards else []}


def row_of(corpus, test, status, codes, candidate, source, target, sentence):
    return {"corpus": corpus, "test": test, "layer": status, "codes": codes, "reparse": bool(candidate["reparse"]["group_attachment_agrees"]),
            "family": candidate["family"], "position": candidate["position"], "torn": dates.torn_dates(source, target, candidate["character_map"], sentence),
            "sentence": f"{hash_of(source)}:{sentence[0]}"}


def hash_of(text):
    from scripts.audit_sberquad import digest
    return digest(text)[:16]


def qa(corpus, chosen, sources, k, n):
    tests = {}
    for r in lines(SUITE[corpus]):
        if int(r["input_index"]) % n == k:
            tests.setdefault(int(r["input_index"]), []).append(r)
    for record in lines(GEN[corpus]):
        found = tests.get(record["input_index"])
        if not found:
            continue
        text, index = record["source"]["context"], record["input_check"]["sentence_index"]
        candidates = {f"{record['input_index']}:{c['family']}:{c['context_sha256']}": c for c in record["candidates"]}
        for t in found:
            c = candidates[t["primary"]["candidate_id"]]
            if (c["decision"]["status"], sorted(c["decision"]["reason_codes"])) != (t["status"], sorted(t["derivations"][0]["reason_codes"])) or c["context"] != t["new_context"]:
                raise SystemExit(f"{corpus} {t['test_id']}: the test is not its candidate")
            s = c["source_sentence"]
            row = row_of(corpus, t["test_id"], t["status"], c["decision"]["reason_codes"], c, text, c["context"], (s["start"], s["stop"]))
            yield row | (sources.compare(text, index, c) if t["test_id"] in chosen else {})


def ner(chosen, sources, k, n):
    from nir3 import moves
    from nir_ner import suites
    from scripts import ner_eval
    tests = defaultdict(list)
    for t in lines("outputs/ner/eval/suites/suite.jsonl"):
        tests[t["window"]].append(t)
    for number, w in enumerate(ner_eval.part_rows("eval")):
        if number % n != k or w["id"] not in tests:
            continue
        found = {m["move_id"]: m for m in moves.enumerate_moves(suites.generator_row(w), sources.first)["moves"]}
        for t in tests[w["id"]]:
            m, index = found[t["primary"]["move_id"]], t["primary"]["sentence_index"]
            if m["context"] != t["context"] or m["decision"]["status"] != t["status"]:
                raise SystemExit(f"NER {t['test_id']}: the test is not its move")
            sentence = sources.first.parse(w["context"])["sentences"][index]
            row = row_of("NER", t["test_id"], t["status"], m["decision"]["reason_codes"], m, w["context"], m["context"], (sentence["start"], sentence["stop"]))
            yield row | (sources.compare(w["context"], index, m) if t["test_id"] in chosen else {})


def part(k, n):
    CACHE.mkdir(parents=True, exist_ok=True)
    chosen, sources = labelled(), Sources()
    with open(CACHE / f"{k}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for corpus in (*SUITE, "NER"):
            count = 0
            for row in ner(chosen["NER"], sources, k, n) if corpus == "NER" else qa(corpus, chosen[corpus], sources, k, n):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
            print(k, corpus, count, flush=True)


def sole(row):
    """The only reason why the test is not ALLOW: without this rule it would be (§16.4); None — several reasons or ALLOW."""
    if len(row["codes"]) != 1:
        return None
    return row["codes"][0] if row["reparse"] or row["codes"] == ["parser_disagreement"] else None


def join(n):
    rows = [r for k in range(n) for r in lines(CACHE / f"{k}.jsonl")]
    chosen, seen = labelled(), Counter(r["corpus"] for r in rows)
    expected = {c: sum(1 for _ in lines(p)) for c, p in (SUITE | {"NER": "outputs/ner/eval/suites/suite.jsonl"}).items()}
    if seen != Counter(expected) or len({(r["corpus"], r["test"]) for r in rows}) != len(rows):
        raise SystemExit(f"tests: {dict(seen)}, expected {expected}")
    mine = sorted((r for r in rows if r["test"] in chosen[r["corpus"]]), key=lambda r: (r["corpus"], r["test"]))
    if any(sum(r["corpus"] == c for r in mine) != len(x) for c, x in chosen.items()):
        raise SystemExit("a labelled test has no signals")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "signals.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in mine)
    out = {}
    for c in expected:
        own = [r for r in rows if r["corpus"] == c]
        codes = {code: {"tests": sum(code in r["codes"] for r in own), "sole": sum(sole(r) == code for r in own), "layers": dict(Counter(r["layer"] for r in own if code in r["codes"]))}
                 for code in sorted({x for r in own for x in r["codes"]})}
        out[c] = {"tests": len(own), "layers": dict(Counter(r["layer"] for r in own)), "reparse_agrees": dict(Counter(r["layer"] for r in own if r["reparse"])), "codes": codes,
                  "torn_dates": {g: {"tests": sum(bool(r["torn"]) and r["layer"] == g for r in own), "sentences": len({r["sentence"] for r in own if r["torn"] and r["layer"] == g})}
                                 for g in ("ALLOW", "DEFER", "REJECT")}}
    (OUT / "codes.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print({c: x["tests"] for c, x in out.items()}, "labelled:", len(mine))


def lm(portion=512):
    """ΔLP of every labelled step (method.md §24.5 S1), sorted by length; the file grows by portions."""
    from scripts.relabel_external import LM
    path, wanted = OUT / "delta_lp.jsonl", {u for x in labelled().values() for u in x.values()}
    clean, units = lambda t: t.replace("⟦", "").replace("⟧", ""), {}
    for folder in ("models", "tydi"):
        units.update({u["id"]: (clean(u["before"]), clean(u["after"])) for u in lines(f"outputs/validity/{folder}/review/units.jsonl") if u["id"] in wanted})
    done = {r["id"] for r in lines(path)} if path.exists() else set()
    left = sorted((i for i in units if i not in done), key=lambda i: (len(units[i][0]), i))
    model = LM()
    for n in range(0, len(left), portion):
        ids = left[n:n + portion]
        texts = list(dict.fromkeys(t for i in ids for t in units[i]))
        score = dict(zip(texts, model.score(texts)))
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps({"id": i, "delta_lp": round((score[units[i][1]][0] - score[units[i][0]][0]) / max(score[units[i][0]][1], 1), 4)}) + "\n" for i in ids)
        print(len(done) + n + len(ids), "of", len(units), flush=True)


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    {"part": part, "join": join, "lm": lm}[command](*map(int, rest))
