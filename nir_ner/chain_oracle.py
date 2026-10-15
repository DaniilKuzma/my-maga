"""The oracle of the chains by entities (PLAN_NER.md, Задача 9; research/NER.md §10).

The search of NIR-3 (nir3/search.py: Session of nir3/oracle.py, Search, run) and its minimization (nir3/minimize.py)
are used without a change of their code. They ask an oracle for entries of QA rows through `identity` and
`ask(rows)` and read the fields of an entry; this oracle gives them for one window and one model:
- `correct` — on a state (context, question, mapped mentions): no mention of type PER / ORG / LOC is violated, i.e.
  found on the window and not found on the state (soft match, research/NER.md §4.3); on the window itself: at least
  one mention is found, so a window where the model finds nothing is skipped by the search as "source_incorrect"
  (no violation is possible there). A violation of the search (Session.violation: the source correct and the state not)
  is therefore exactly a violated test of §4;
- `key`, `ner` — the key of the prediction cache and the events of the mentions (found, violated, transitions are
  recomputed from the cache in the records of nir_ner/chains.py);
- `answer`, `em`, `f1`, `signal` — the fields of QA that the records of NIR-3 copy (prediction, divergence, the margin
  of S3 / S4): placeholders here (an empty answer, None); nir_ner/chains.py drops them from its records. S3 and S4,
  which need the signal, are not run for NER (PLAN_NER.md §0).
The predictions come from the cache of the single-step runs (nir_ner/runner.py::Cache, the same key: a state of one
R1 move has the text of the single-step test), so the windows and the states of depth 1 cost no model call.
"""
from __future__ import annotations

from nir_ner import definitions as d
from nir_ner.runner import Cache

PLACEHOLDER = {"text": "", "start": -1, "end": -1, "score": None, "empty": True}


def mentions(window, row):
    """Gold triples of a QA row of a state of the window: the mapped mentions with the types of the window."""
    entities = [{"type": e["type"], "start": s, "text": t}
                for e, t, s in zip(window["entities"], row["answers"]["text"], row["answers"]["answer_start"])]
    return d.gold(entities)


class ChainOracle:
    def __init__(self, name, identity, window, model_of, cache=None):
        self.name, self.window, self.model_of = name, window, model_of
        self.cache = cache or Cache(name, identity)
        # the identity the records of NIR-3 read: model, revision, settings
        self.identity = {"model": name, "revision": identity["version"], "settings_sha256": identity["settings_sha256"]}
        source = self.cache.predict([window["context"]], model_of)[window["context"]]
        self.source_found = d.found(mentions(window, window), source)

    def entry(self, row, predicted):
        gold = mentions(self.window, row)
        found = d.found(gold, predicted)
        violated = [i for i, (a, b) in enumerate(zip(self.source_found, found)) if a and not b]
        is_source = row["context"] == self.window["context"] and \
            row["answers"]["answer_start"] == self.window["answers"]["answer_start"]
        correct = any(self.source_found) if is_source else not violated
        return {"key": self.cache.key(row["context"]), "answer": dict(PLACEHOLDER), "em": None, "f1": None,
                "correct": correct, "signal": {"margin": None},
                "ner": {"found": found, "violated": violated, "source": is_source}}

    def ask(self, rows):
        predicted = self.cache.predict([r["context"] for r in rows], self.model_of)
        return [self.entry(r, predicted[r["context"]]) for r in rows]

    def flush(self):
        self.cache.flush()
