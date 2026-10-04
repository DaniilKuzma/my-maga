"""Reading rules of the main experiment of NIR-3 (research/nir3_protocol.md §8; Задача 19).

Intervals — bootstrap over the source contexts of a corpus with the NIR-1 function (nir2.metrics.resamples: 10 000
resamples, seed 20260924), percentiles 2.5–97.5 %; a ratio is the sum of the numerators over the sum of the
denominators on each resample, differences are taken on one resample (paired: the same questions on both sides).

Verdict of a difference b − a (one model):
  insufficient_data — fewer than LOW_DATA observations in a denominator («мало данных»);
  few_events / the small-events rule of the extension of NIR-2 (for shares of events): a side with fewer than SMALL
    events is read through its Wilson 95 % interval; b − a is shown above 0 only if the bootstrap lower bound of b is
    above the Wilson upper bound of a (a small, b not), below 0 only if the bootstrap lower bound of a is above the
    Wilson upper bound of b (b small, a not); otherwise and when both are small — few_events;
  above_0 / below_0 / contains_0 — the 95 % interval of the difference lies above 0, below 0, contains 0.
Corpus verdict by the majority rule (at least MAJORITY of the admitted models): confirmed if shown (above_0) for at
least MAJORITY, refuted if below_0 for at least MAJORITY, insufficient if fewer than MAJORITY models are readable
(insufficient_data does not count; few_events counts as not shown), otherwise not confirmed.
"""
from __future__ import annotations

import math

from nir2 import metrics
from nir2.extension_reading import wilson

LOW_DATA = metrics.LOW_DATA  # 20
SMALL = 5
MAJORITY = 3
DIGITS = metrics.DIGITS
WORDS = {"above_0": "показано", "below_0": "опровергнуто", "contains_0": "не показано", "few_events": "мало событий",
         "insufficient_data": "мало данных"}
CORPUS_WORDS = {"confirmed": "подтверждено", "refuted": "опровергнуто", "not_confirmed": "не подтверждено",
                "insufficient": "данных недостаточно"}


def interval(draws):
    import numpy as np
    finite = draws[np.isfinite(draws)]
    if not len(finite):
        return None
    low, high = np.percentile(finite, [2.5, 97.5])
    return [round(float(low), DIGITS), round(float(high), DIGITS)]


def value(num, den):
    return round(float(num) / float(den), DIGITS) if den else None


class Bootstrap:
    """Resampling of the contexts of one corpus; vectors are per-context sums of observations."""

    def __init__(self, contexts, seed=metrics.SEED, count=metrics.RESAMPLES):
        self.contexts = sorted(set(contexts))
        self.index = {c: i for i, c in enumerate(self.contexts)}
        self.weights = metrics.resamples(self.contexts, seed=seed, count=count).astype(float)

    def vector(self, pairs):
        import numpy as np
        v = np.zeros(len(self.contexts))
        for context, x in pairs:
            v[self.index[context]] += x
        return v

    def draws(self, num, den):
        import numpy as np
        with np.errstate(divide="ignore", invalid="ignore"):
            return (self.weights @ num) / (self.weights @ den)

    def ratio(self, num, den):
        return {"value": value(num.sum(), den.sum()), "n": int(den.sum()), "events": float(num.sum()),
                "ci95": interval(self.draws(num, den))}

    def paired(self, num_a, num_b, den):
        """b − a of two shares over the same observations (one denominator)."""
        import numpy as np
        with np.errstate(divide="ignore", invalid="ignore"):
            draws = (self.weights @ (num_b - num_a)) / (self.weights @ den)
        return {"value": value(num_b.sum() - num_a.sum(), den.sum()), "ci95": interval(draws)}


def sign(ci):
    if ci is None:
        return "insufficient_data"
    if ci[0] > 0:
        return "above_0"
    if ci[1] < 0:
        return "below_0"
    return "contains_0"


def share_verdict(a, b, difference, n):
    """Verdict of b − a for shares of events (a, b — Bootstrap.ratio entries over n observations each)."""
    if n < LOW_DATA:
        return "insufficient_data"
    ea, eb = a["events"], b["events"]
    if ea >= SMALL and eb >= SMALL:
        return sign(difference["ci95"])
    if ea < SMALL and eb < SMALL:
        return "few_events"
    if ea < SMALL:
        upper = wilson(int(ea), int(a["n"]))[1]
        return "above_0" if b["ci95"] and b["ci95"][0] > upper else "few_events"
    upper = wilson(int(eb), int(b["n"]))[1]
    return "below_0" if a["ci95"] and a["ci95"][0] > upper else "few_events"


def mean_verdict(difference, n):
    """Verdict of a difference of means (no events): only the low-data rule and the interval."""
    return "insufficient_data" if n < LOW_DATA else sign(difference["ci95"])


def majority(verdicts, majority_=MAJORITY):
    """Corpus verdict from the verdicts of the admitted models."""
    values = list(verdicts)
    readable = [v for v in values if v != "insufficient_data"]
    if sum(v == "above_0" for v in values) >= majority_:
        return "confirmed"
    if sum(v == "below_0" for v in values) >= majority_:
        return "refuted"
    if len(readable) < majority_:
        return "insufficient"
    return "not_confirmed"


def wilson_interval(k, n):
    return wilson(int(k), int(n)) if n else None


def safe_ratio(a, b):
    return a / b if b else math.nan
