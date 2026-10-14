"""The reader of a generative model in the complex (PLAN_NIR4_FINISH.md, Задача 2; research/NIR4.md §33.2).

The answers are those of nir4/llm.py: the request, greedy decoding, one request per pass of the model, the
postprocessing and the place of an answer in its context of research/llm_protocol.md §3, and the cache of raw answers
with the same key (nir4/llm.py::Cache: model, revision, settings_sha256 = SHA-256 of nir4.llm.settings(), context,
question). New raw answers go to the cache of the run (<prediction_cache>/llm_raw/); the raw answers of the check of the
second review (outputs/nir4/review2/llm/cache/) are read, never written. The generator — the model on the GPU — is made
on the first pair missing in both, after `before_load` (the check of the card): answers from the cache never load it.

predict(pairs) — the answers in the form of nir2/runner.py (text, start, end, score None, empty); predict_with_signal
(pairs, golds) — the same with an empty signal for nir3/oracle.py: a generative model has no logits of the reference
span, so the strategies S3 and S4 (research/method.md §16.8) are refused by the settings (nir4/settings.py).
"""
from __future__ import annotations

from pathlib import Path

from nir4 import llm

EMPTY_SIGNAL = {"gold": None, "competitor": None, "abstain": None, "margin": None}
RAW = "llm_raw"  # the directory of the raw answers under the prediction cache of a run


class Reader:
    """Raw answers of one generative model: the cache of the run (written) and the shared caches (read only)."""

    def __init__(self, facts, device="cuda", cache_dir=None, shared=None, before_load=None, generator=None):
        self.facts, self.device, self.before_load = facts, device, before_load
        self.cache = llm.Cache(facts, Path(cache_dir) if cache_dir is not None else llm.CACHE)
        shared = (llm.CACHE,) if shared is None else shared  # the raw answers of the second review, read only
        self.shared = [llm.Cache(facts, d) for d in shared
                       if Path(d).resolve() != Path(self.cache.directory).parent.resolve()]
        self.make = generator or (lambda: llm.Generator(facts, device))
        self.generator = None
        self.model_calls = 0
        self.question_ids = {}  # question -> id of its row: an error of the model names the question (§3)

    def entry(self, context, question):
        """The cached raw answer of a pair: the cache of the run first, then the shared ones; None if missing."""
        found = self.cache.get(context, question)
        for cache in self.shared:
            if found is not None:
                break
            found = cache.get(context, question)
        return found

    def load(self):
        """The generator, made once, after before_load; its errors name the question (Named)."""
        if self.generator is None:
            if self.before_load is not None:
                self.before_load()
            self.generator = self.make()
        return Named(self.generator, self.question_ids)

    def predict(self, pairs):
        missing, seen = [], set()
        for pair in pairs:
            if pair not in seen and self.entry(*pair) is None:
                seen.add(pair)
                missing.append(pair)
        if missing:
            stats = llm.run(missing, self.cache, self.load)
            self.model_calls += stats["model_calls"]
            if not stats["complete"]:
                raise llm.LLMError("не все ответы получены")
        answers = []
        for context, question in pairs:
            view = llm.prediction(context, self.entry(context, question))
            answers.append({"text": view["text"], "start": view["start"], "end": view["end"], "score": None,
                            "empty": view["empty"]})
        return answers

    def predict_with_signal(self, pairs, golds=None):
        return [(answer, dict(EMPTY_SIGNAL)) for answer in self.predict(pairs)]

    def close(self):
        if self.generator is not None and hasattr(self.generator, "close"):
            self.generator.close()
        self.generator = None


class Named:
    """A generator whose error names the id of the question (research/llm_protocol.md §3: a request longer than 8192
    tokens stops the run with the id of its question; THIRD_REVIEW.md, finding 5)."""

    def __init__(self, generator, question_ids):
        self.generator, self.question_ids = generator, question_ids

    def generate(self, context, question):
        try:
            return self.generator.generate(context, question)
        except llm.LLMError as error:
            raise llm.LLMError(f"вопрос {self.question_ids.get(question, 'без id')}: {error}") from None

    def device_info(self):
        return self.generator.device_info()


def outside_text(record):
    """A record of nir2/runner.py::record_for (a test) of a generative model with the type of research/llm_protocol.md
    §4: nir2/oracle.py::divergence gives `empty` to a non-empty answer that is not in the context of the test (no span);
    the protocol calls it outside_text and counts it as wrong_span where the counters are those of the encoders.
    `divergence` — the counted type, `divergence_llm` — the type of §4."""
    kind = record["divergence"]
    if kind == "empty" and not record["test_prediction"]["empty"]:
        kind = "outside_text"
    return {**record, "divergence": "wrong_span" if kind == "outside_text" else kind, "divergence_llm": kind}
