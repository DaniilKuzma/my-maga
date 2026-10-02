"""Signal of directed search (PLAN_NIR3.md, Задача 11; research/method.md §16.8).

From the logits of one forward pass, per window:
- gold — start + end logit of the smallest token span that covers a reference annotation (the token holding its
  first character to the token holding its last character), if that span lies in the context part of the window
  and is at most max_answer_tokens long; the maximum over annotations;
- competitor — the best start + end logit among the n-best spans (the candidates of the pilot's best_span: top
  n_best starts and ends, end >= start, at most max_answer_tokens) whose text is NOT a correct answer by the rule
  of NIR-2 (EM = 1 or F1 >= 0.8 against the reference texts, nir2.oracle);
- null — the abstention score (start + end logit of the CLS token).
Over windows: gold and competitor are maxima; the abstention score is the minimum (as in the adapter); for a
model that abstains, an empty answer is incorrect, so the abstention score is a competitor too. The margin
competitor - gold is positive when the model prefers some incorrect answer to the reference span. It is None
when the gold span is in no window or there is no incorrect competitor.
"""
from __future__ import annotations

from nir2 import models, oracle

N_BEST, MAX_TOKENS = models.SETTINGS["n_best"], models.SETTINGS["max_answer_tokens"]
DIGITS = 4


def window_signal(starts, ends, sequence_ids, offsets, context, golds, null_score):
    """golds: [(text, start)] of the reference annotations in character offsets of `context`."""
    tokens = [i for i, s in enumerate(sequence_ids) if s == 1]
    result = {"gold": None, "competitor": None, "null": null_score}
    if not tokens:
        return result
    for text, start in golds:
        end = start + len(text)
        first = next((i for i in tokens if offsets[i][0] <= start < offsets[i][1]), None)
        last = next((i for i in tokens if offsets[i][0] < end <= offsets[i][1]), None)
        if first is not None and last is not None and first <= last and last - first + 1 <= MAX_TOKENS:
            value = starts[first] + ends[last]
            result["gold"] = value if result["gold"] is None else max(result["gold"], value)
    references = [text for text, _ in golds]
    top_starts = sorted(tokens, key=lambda i: -starts[i])[:N_BEST]
    top_ends = sorted(tokens, key=lambda i: -ends[i])[:N_BEST]
    pairs = sorted(((starts[s] + ends[e], s, e) for s in top_starts for e in top_ends
                    if s <= e and e - s + 1 <= MAX_TOKENS), reverse=True)
    for value, s, e in pairs:
        if not oracle.correct(*oracle.score(context[offsets[s][0]:offsets[e][1]], references)):
            result["competitor"] = value
            break
    return result


def combine(parts, abstains):
    """The signal of a pair from the signals of its windows."""
    golds = [p["gold"] for p in parts if p["gold"] is not None]
    competitors = [p["competitor"] for p in parts if p["competitor"] is not None]
    nulls = [p["null"] for p in parts if p["null"] is not None]
    gold = max(golds) if golds else None
    competitor = max(competitors) if competitors else None
    abstain = min(nulls) if (abstains and nulls) else None
    if abstain is not None:
        competitor = abstain if competitor is None else max(competitor, abstain)
    margin = None if gold is None or competitor is None else competitor - gold
    rounded = {k: None if v is None else round(v, DIGITS)
               for k, v in (("gold", gold), ("competitor", competitor), ("abstain", abstain), ("margin", margin))}
    return rounded
