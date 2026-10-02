"""Adapter of NIR-3 with its own windows (PLAN_NIR3.md, Задача 2; research/NIR3.md §10).

The adapter of NIR-2 (nir2/models.py::Reader) asks the tokenizer for overflow windows. The installed tokenizers
0.23.2 first cuts the context at the end of the word that holds its max_length-th token and only then splits the
pair, so it returns the windows [0, B) and [B - stride, about max_length) of context tokens: a long context is seen
only up to its 384th–388th token (research/NIR2.md §29.2; measured again in Задача 2, research/NIR3.md §10).

Here the pair is encoded once without truncation and the context tokens are cut into windows by hand, with the
semantics of the sliding window of Hugging Face tokenizers: every window holds the special tokens, the whole
question and at most B = max_length - (question and special tokens) context tokens; consecutive windows overlap by
`stride` tokens (the start step is B - stride); the last window ends at the last context token. Every window is
padded to max_length, so its input does not depend on the batch. Span decoding (the pilot's `best_span`), the
abstention rule of SQuAD 2.0 models (`nir2.models.choose`, no-answer score = minimum over windows), dtype and TF32
are those of NIR-2: `Reader` is the NIR-2 reader with another `predict`, and `nir2.models.Reader.predict(reader, ...)`
gives the NIR-2 answer of the same loaded model. The settings get a `windows` key, so the prediction cache keys
of the two adapters differ.
"""
from __future__ import annotations

from nir2 import models
from scripts.audit_sberquad import canonical, digest
from scripts.qa_pilot import best_span

SETTINGS = {**models.SETTINGS, "windows": "manual_token_slices"}
NAMES = tuple(models.MODELS) + tuple(models.TRAINED)  # the five models of NIR-2 and the control model


class WindowError(ValueError):
    pass


def settings_sha256():
    return digest(canonical(SETTINGS))


def window_spans(count, budget, stride=SETTINGS["stride"]):
    """[(begin, end)] of context tokens covered by the windows, end exclusive. A context without tokens still gets
    one window (special tokens and question only), as in the tokenizer."""
    if budget <= stride:
        raise WindowError(f"no room for windows: {budget} context tokens per window, stride {stride}")
    if count == 0:
        return [(0, 0)]
    spans = []
    for begin in range(0, count, budget - stride):
        end = min(begin + budget, count)
        spans.append((begin, end))
        if end == count:
            break
    return spans


def layout(sequence_ids):
    """Positions of the full pair encoding: (prefix, question, middle, context, suffix); the question and the
    context must be contiguous."""
    question = [i for i, s in enumerate(sequence_ids) if s == 0]
    context = [i for i, s in enumerate(sequence_ids) if s == 1]
    if not question or question != list(range(question[0], question[-1] + 1)) or (
            context and context != list(range(context[0], context[-1] + 1))):
        raise WindowError("question or context tokens are not contiguous")
    if not context:
        return list(range(question[0])), question, list(range(question[-1] + 1, len(sequence_ids))), [], []
    return (list(range(question[0])), question, list(range(question[-1] + 1, context[0])), context,
            list(range(context[-1] + 1, len(sequence_ids))))


def encode(tokenizer, pairs, settings=SETTINGS):
    """Windows of (context, question) pairs: [(owner, window)], window = {input_ids, attention_mask,
    token_type_ids (if the tokenizer has them), sequence_ids, offset_mapping, tokens: (begin, end) of context
    tokens}; owners in order. Every window is padded to max_length."""
    if tokenizer.padding_side != "right":
        raise WindowError("right padding is expected")
    length, stride = settings["max_length"], settings["stride"]
    full = tokenizer([q for _, q in pairs], [c for c, _ in pairs], truncation=False, return_offsets_mapping=True,
                     verbose=False)
    typed = "token_type_ids" in full
    pad_id, pad_type = tokenizer.pad_token_id, tokenizer.pad_token_type_id
    windows = []
    for owner in range(len(pairs)):
        sequence = full.sequence_ids(owner)
        ids, offsets = full["input_ids"][owner], full["offset_mapping"][owner]
        types = full["token_type_ids"][owner] if typed else None
        prefix, question, middle, context, suffix = layout(sequence)
        budget = length - (len(prefix) + len(question) + len(middle) + len(suffix))
        for begin, end in window_spans(len(context), budget, stride):
            keep = prefix + question + middle + context[begin:end] + suffix
            pad = length - len(keep)
            window = {"input_ids": [ids[k] for k in keep] + [pad_id] * pad,
                      "attention_mask": [1] * len(keep) + [0] * pad,
                      "sequence_ids": [sequence[k] for k in keep] + [None] * pad,
                      "offset_mapping": [tuple(offsets[k]) for k in keep] + [(0, 0)] * pad,
                      "tokens": (begin, end), "context_tokens": len(context)}
            if typed:
                window["token_type_ids"] = [types[k] for k in keep] + [pad_type] * pad
            windows.append((owner, window))
    return windows


class Reader(models.Reader):
    """One model on one device with the windows of this module; loading, file check and device rule of NIR-2."""

    settings = SETTINGS

    def windows(self, pairs):
        return encode(self.tokenizer, pairs)

    def logits(self, windows):
        """(owner, window, start logits, end logits) of every window, in order, batched as in NIR-2."""
        names = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in windows[0][1]] if windows else []
        for begin in range(0, len(windows), self.batch):
            chunk = windows[begin:begin + self.batch]
            batch = {k: self.torch.tensor([w[k] for _, w in chunk], device=self.device) for k in names}
            with self.torch.inference_mode():
                output = self.model(**batch)
            starts, ends = output.start_logits.float().cpu().tolist(), output.end_logits.float().cpu().tolist()
            for row, (owner, window) in enumerate(chunk):
                yield owner, window, starts[row], ends[row]

    def predict(self, pairs):
        return [answer for answer, _ in self.predict_with_signal(pairs)]

    def predict_with_signal(self, pairs, golds=None):
        """Answers of predict() and, if golds (per pair: [(text, start)] of the reference annotations) are given,
        the signal of research/method.md §16.8 from the same forward pass: gold score, best competing score of an
        incorrect answer, abstention score, margin = competing - gold (nir3.signal)."""
        from nir3 import signal as margins
        windows = self.windows(pairs)
        best, null = [None] * len(pairs), [None] * len(pairs)
        parts = [[] for _ in pairs]
        cls = self.tokenizer.cls_token_id
        for owner, window, starts, ends in self.logits(windows):
            span = best_span(starts, ends, window["sequence_ids"], window["offset_mapping"])
            if span and (best[owner] is None or span[2] > best[owner][2]):
                best[owner] = span
            ids = window["input_ids"]
            null_score = None
            if cls in ids:
                i = ids.index(cls)
                null_score = starts[i] + ends[i]
                null[owner] = null_score if null[owner] is None else min(null[owner], null_score)
            if golds is not None:
                parts[owner].append(margins.window_signal(starts, ends, window["sequence_ids"], window["offset_mapping"],
                                                          pairs[owner][0], golds[owner], null_score))
        result = []
        for index, ((context, _), span, null_score) in enumerate(zip(pairs, best, null)):
            answer = models.choose(span, null_score, self.spec["abstains"])
            answer["text"] = "" if answer["empty"] else context[answer["start"]:answer["end"]]
            result.append((answer, None if golds is None else margins.combine(parts[index], self.spec["abstains"])))
        return result
