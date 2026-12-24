"""Задача 4 of PLAN_VALIDITY.md: the deciding corpus TyDi QA ru (research/validity.md §11).

  python scripts/validity_tydi.py corpus           -> data/tydiqa_ru.jsonl, outputs/validity/tydi/corpus.json
  python scripts/validity_tydi.py suite            -> outputs/validity/tydi/gen/, suite/ (the generator and the set S2)
  python scripts/validity_tydi.py cards            -> cards.json     what the cards of the five models say about their data
  python scripts/validity_tydi.py timing <model>   -> timing/<model>.json   seconds per window on the processor, 1–2 minutes
  python scripts/validity_tydi.py run <model>      -> runs/<model>/  THE LONG RUN: only after «запускай» of the user; a stopped
                                                      run goes on from its cache when started again
Counts are printed, texts are not.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import chdir
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import validity
from scripts.audit_sberquad import digest
from validity import tydi

CORPUS = "tydiqa_ru"
DATA = ROOT / "data/tydiqa_ru.jsonl"
OUTPUT = ROOT / "outputs/validity/tydi"
CACHE = ROOT / "outputs/validity/cache"
MODELS = ("mbert_squad1", "mdeberta_squad2", "xlmr_large_squad2", "xlmr_base_squad2", "mdeberta_ctrl")
SHARDS = 6
SECONDS = 75  # of measured work in `timing`


def write(name, document):
    path = OUTPUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def project_contexts():
    out = {}
    for name in tydi.PROJECT:
        for line in (ROOT / f"data/{name}.jsonl").read_bytes().splitlines():
            row = json.loads(line)
            out.setdefault((row if "context" in row else row["source"])["context"], set()).add(name)
    return out


def corpus(_):
    rows = list(tydi.source_rows())
    probe, counts, shifts, kept, inside = tydi.probe_ids(rows), Counter(), Counter(), [], 0
    for part, row in rows:
        fixed, moved = tydi.restore(row)
        kind = "dropped" if fixed is None else "restored" if any(moved) else "exact"
        counts[f"{part}/{kind}"] += 1
        shifts.update(abs(x) for x in moved if x)
        if row["id"] in probe:
            counts["probe"] += 1
        elif fixed is not None:
            kept.append(fixed)
            for t, s in zip(fixed["answers"]["text"], fixed["answers"]["answer_start"]):
                around = row["context"][s - 1:s] + "|" + row["context"][s + len(t):s + len(t) + 1]
                inside += any(moved) and (around[0].isalnum() and t[0].isalnum() or around[-1].isalnum() and t[-1].isalnum())
    others = project_contexts()
    near = tydi.shared(sorted({r["context"] for r in kept}), list(others))
    repeated = {c: (share, o) for c, (share, o) in near.items() if share >= tydi.SHARED}
    left = [r for r in kept if r["context"] not in repeated]
    unit, joined = tydi.units(left)
    DATA.write_bytes(tydi.dump(left))
    for r in left:
        assert all(r["context"][s:s + len(t)] == t for t, s in zip(r["answers"]["text"], r["answers"]["answer_start"]))
    write("units.json", {digest(c): u for c, u in sorted(unit.items(), key=lambda x: digest(x[0]))})
    document = {
        "source": {**tydi.SOURCE, "files": {p: digest(tydi.parquet(p).read_bytes()) for p in tydi.PARTS}},
        "rows": len(rows), "answers": dict(sorted(counts.items())),
        "shifts_of_the_restored_answers": dict(sorted(shifts.items())), "restored_answers_inside_a_word": inside,
        "before_the_overlaps": {"questions": len(kept), "contexts": len({r["context"] for r in kept})},
        "overlaps": {"rule": f"shingles of {tydi.SHINGLE} words, share of the shorter text >= {tydi.SHARED}",
                     "contexts_removed": len(repeated), "questions_removed": len(kept) - len(left),
                     "removed_by_corpus": dict(Counter(n for _, o in repeated.values() for n in sorted(others[o]))),
                     "shares_removed": sorted(round(s, 3) for s, _ in repeated.values()),
                     "shares_below_the_rule": sorted(round(s, 3) for s, _ in near.values() if s < tydi.SHARED)},
        "corpus": {"file": DATA.relative_to(ROOT).as_posix(), "sha256": digest(DATA.read_bytes()), "questions": len(left),
                   "contexts": len(unit), "articles": len({r["title"] for r in left}), "units": len(set(unit.values())),
                   "articles_joined": joined, "questions_with_several_answers": sum(len(r["answers"]["text"]) > 1 for r in left)}}
    write("corpus.json", document)
    print(json.dumps(document, ensure_ascii=False, indent=1))


def generator(source, output):
    from nir2.suite import configuration  # noqa: F401 — the configuration is checked by suite.build below
    from nir4 import pipeline
    options = json.loads((ROOT / "outputs/nir2/extension/suites/sberquad_train_free/S2/suite.json").read_text(encoding="utf-8"))["configuration"]
    options = {"attachment_guards": "none", **options}
    order = json.loads((ROOT / "outputs/nir2/extension/gen/sberquad_train_free/S2/run.manifest.json").read_text(encoding="utf-8"))["families"]
    resume = output.with_suffix(".manifest.json").exists()
    command = pipeline.generator_command({**options, "families": order}, str(source), str(output), resume)
    done = subprocess.run([sys.executable, "-X", "utf8", *command], cwd=output.parent, capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        raise SystemExit(f"{output.name}: {done.stderr[-2000:]}")


def suite(args):
    from nir2 import suite as nir2
    start, lines = time.time(), DATA.read_bytes().splitlines(keepends=True)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)

    def shard(i):  # the parses go to the cache of the project; the outputs of the shards are not used
        source = work / f"{i}.jsonl"
        source.write_bytes(b"".join(lines[i::SHARDS]))
        generator(source, work / f"{i}.run.jsonl")

    with ThreadPoolExecutor(SHARDS) as pool:
        list(pool.map(shard, range(SHARDS)))
    print(f"parses {time.time() - start:.0f} s", flush=True)
    folder = OUTPUT / "gen"
    folder.mkdir(parents=True, exist_ok=True)
    generator(DATA, folder / "run.jsonl")
    with chdir(ROOT):
        tests, summary = nir2.build("outputs/validity/tydi/gen/run.jsonl", CORPUS)
    summary = nir2.write(tests, summary, OUTPUT / "suite")
    unit = json.loads((OUTPUT / "units.json").read_text(encoding="utf-8"))
    counts = {"tests": Counter(t["status"] for t in tests), "questions_with_tests": len({t["input_index"] for t in tests}),
              "contexts": len({t["context_cluster"] for t in tests}), "units": len({unit[t["context_cluster"]] for t in tests}),
              "distinct_texts": len({(t["question"], c) for t in tests for c in (t["source"]["context"], t["new_context"])}),
              "build_errors": len(summary["build_errors"]), "suite_sha256": summary["suite_sha256"], "seconds": round(time.time() - start)}
    write("counts.json", counts)
    print(json.dumps(counts, ensure_ascii=False))


def cards(_):
    from nir2 import models
    from nir4 import registry
    out = {}
    for name in MODELS:
        facts = registry.record(name)
        folder = registry.new_dir(name) if registry.origin(name) == "nir4" else models.model_dir(name)
        card = folder / "README.md"
        text = card.read_text(encoding="utf-8") if card.exists() else ""
        out[name] = {"hf_id": facts["hf_id"], "revision": facts["revision"], "card": bool(text),
                     "card_matches_the_record": bool(text) and digest(card.read_bytes()) == facts["files"]["README.md"]["sha256"],
                     "card_names_tydi": "tydi" in text.lower().replace(" ", "").replace("-", ""),
                     "finetuning_data": facts["finetuning_data"], "may_have_seen": facts["may_have_seen"]}
        print(name, {k: out[name][k] for k in ("card", "card_matches_the_record", "card_names_tydi")})
    write("cards.json", out)


def pairs():
    """The distinct (context, question) pairs of the suite in the order of the runner."""
    from nir2 import runner
    return list(dict.fromkeys(p for _, ps in runner.read_input(OUTPUT / "suite/suite.jsonl", "suite") for p in ps))


def on_mains():
    """True, False or None (unknown): whether the notebook runs from the mains (Windows)."""
    if os.name != "nt":
        return None
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("percent", ctypes.c_ubyte), ("saver", ctypes.c_ubyte),
                    ("left", ctypes.c_ulong), ("full", ctypes.c_ulong)]
    s = Status()
    return {0: False, 1: True}.get(s.ac) if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)) else None


def timing(args):
    from nir3 import adapter
    from nir4 import registry
    import torch
    reader = registry.make_reader(args.model, "nir3", "cpu")
    everything = pairs()
    windows = sum(len(adapter.encode(reader.tokenizer, everything[i:i + 256])) for i in range(0, len(everything), 256))
    chosen = sorted(everything, key=lambda p: digest("validity-timing\n" + p[1] + "\n" + p[0]))
    reader.predict(chosen[:4])  # warm-up
    start, done, answered = time.perf_counter(), 0, 0
    while time.perf_counter() - start < SECONDS:
        part = chosen[4 + answered:20 + answered]
        reader.predict(part)
        done += len(adapter.encode(reader.tokenizer, part))
        answered += len(part)
    seconds = time.perf_counter() - start
    document = {"model": args.model, "device": "cpu", "threads": torch.get_num_threads(), "on_mains": on_mains(),
                "pairs": len(everything), "windows": windows, "measured_windows": done, "seconds": round(seconds, 1),
                "seconds_per_window": round(seconds / done, 4), "hours": round(windows * seconds / done / 3600, 2)}
    write(f"timing/{args.model}.json", document)
    print(json.dumps(document))


class Progress:
    """The runner asks it before every chunk; it never stops the run."""

    def __init__(self):
        self.start = time.time()

    def exceeded(self):
        print(time.strftime("%H:%M:%S"), f"{time.time() - self.start:.0f} s", flush=True)


def run(args):
    from nir2 import runner
    from nir4 import registry
    output = OUTPUT / "runs" / args.model
    with chdir(ROOT):
        manifest = runner.run("outputs/validity/tydi/suite/suite.jsonl", "suite", output.relative_to(ROOT).as_posix(),
                              registry.runner_identity(args.model), lambda: registry.make_reader(args.model, "nir3", "cpu"), CORPUS,
                              resume=(output / "run.json").exists(), budget=Progress(), cache_dir=CACHE, chunk=128,
                              device_info={"device": "cpu"}, adapter_sha256=registry.adapter_sha256(args.model))
    print(args.model, manifest["status"], manifest["pairs"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    for f in (corpus, suite, cards, timing, run):
        c = commands.add_parser(f.__name__)
        c.set_defaults(run=f)
        if f in (timing, run):
            c.add_argument("model", choices=MODELS)
        if f is suite:
            c.add_argument("--work", default=str(ROOT / ".cache/validity_tydi"), help="folder for the shards")
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
