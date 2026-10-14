"""Guard D — boundaries: boundaries (second review, PLAN_SECOND_REVIEW.md, Задача 11; research/method.md §21.3).

The move puts or takes a group at a local start inside the sentence (after a dash, a quotation mark, a colon, an
ellipsis, after a full stop before a capital in a sentence the splitter did not split), inside quotation marks, or its
punctuation edit spoils the text: a comma with a double function, a source family recognized by its words, a
correlative left at the end of the main part, a double space (SECOND_REVIEW.md §7, §9).

Marks of a boundary O and of an end E; a token of dots only, longer than one, is the ellipsis «…»; a token of end
marks only («?!») is an end mark (method.md §21.4). L(t), R(t) — as in nir4/detectors/focus.py.

local_start     — L(t) ∈ O; or L(t) ∈ E and R(t) starts with a capital; or t at the start of sigma whose first token
                  is in O; or prev(first(G)) ∈ O; or prev(first(G)) ∈ E and first(G) starts with a capital. The plain
                  start of a sentence is not a local start (decision of the user 12.10.2026);
inside_quotes   — t or a token of G inside a pair of quotation marks of sigma whose marks are both outside G;
double_comma    — source_group_move, layout comma_both_sides, and A (the words of sigma before first(G)) is not one
                  nominal group: the words of the subtree of one NOUN, PROPN or PRON token with the relation nsubj,
                  nsubj:pass, obj or iobj, without a participle or a converb;
source_comma    — source_group_move, layout final_without_comma, the group not starting with «по словам», «по мнению»;
correlative_end — adverbial_clause_swap, the last words of M are a correlative of CORRELATIVES;
double_space    — the move deletes a comma that has whitespace before it in the text before the move;
sentence_glue   — (third review, finding 13; method.md §21.5, 14.10.2026) the segment the move crosses — the characters
                  of sigma between the group and the place of insertion — holds a glue of sentences: end marks right
                  before a word with a capital, no whitespace between, the word before the marks longer than one letter
                  (not an initial). Found on the characters of sigma: the tokenizer may keep «РБК.Рейтинг» one token.
"""
from __future__ import annotations

from nir4.detectors import CLAUSE_SWAP
from nir4.detectors.focus import left_of_insertion, right_of_insertion, word

NAME = "boundaries"
CODES = ("local_start", "inside_quotes", "double_comma", "source_comma", "correlative_end", "double_space",
         "sentence_glue")
GLUE_MARKS = ".!?…"  # the end marks E by characters (a run of dots is the ellipsis, method.md §21.4)
BOUNDARY = {"«", "„", '"', "(", ":", "—", "–", "-", "…"}
END = {".", "!", "?", "…"}
SOURCE = "source_group_move"
NOMINAL = {"NOUN", "PROPN", "PRON"}
ARGUMENTS = {"nsubj", "nsubj:pass", "obj", "iobj"}
PARTICIPLE_CONVERB = {"Part", "Conv"}
SPOKEN = (("по", "словам"), ("по", "мнению"))
CORRELATIVES = (("затем",), ("с", "тем"), ("для", "того"), ("до", "тех", "пор"), ("в", "том", "случае"), ("тогда",),
                ("так",))


def mark(token):
    """The text of a punctuation token with the ellipsis of dots as «…» (method.md §21.4)."""
    text = token["text"]
    return "…" if len(text) > 1 and set(text) == {"."} else text


def boundary(token):
    return token is not None and mark(token) in BOUNDARY


def end(token):
    return token is not None and bool(token["text"]) and set(mark(token)) <= END


def capital(token):
    return token is not None and token["text"][:1].isupper()


def local_start(ctx):
    left, right = left_of_insertion(ctx), right_of_insertion(ctx)
    if boundary(left) or (end(left) and capital(right)):
        return True
    if ctx.destination <= ctx.sigma[0]["start"] and boundary(ctx.sigma[0]):
        return True
    before = ctx.previous(ctx.first)
    return boundary(before) or (end(before) and capital(ctx.first))


def quote_pairs(sigma):
    """[(opening, closing)] of the quotation marks of sigma: «…», „…“, “…”, "…" in order; closing None if unpaired."""
    pairs, open_ = [], {}
    for token in sigma:
        text = token["text"]
        if text == "«":
            open_.setdefault("guillemets", []).append(token)
        elif text == "»" and open_.get("guillemets"):
            pairs.append((open_["guillemets"].pop(), token))
        elif text == "„":
            open_.setdefault("low", []).append(token)
        elif text == "“":
            if open_.get("low"):
                pairs.append((open_["low"].pop(), token))
            else:
                open_.setdefault("high", []).append(token)
        elif text == "”" and open_.get("high"):
            pairs.append((open_["high"].pop(), token))
        elif text == '"':
            if open_.get("straight"):
                pairs.append((open_["straight"].pop(), token))
            else:
                open_.setdefault("straight", []).append(token)
    pairs += [(token, None) for tokens in open_.values() for token in tokens]
    return pairs


def inside_quotes(ctx):
    limit = ctx.sigma[-1]["stop"]
    for opening, closing in quote_pairs(ctx.sigma):
        if opening["id"] in ctx.ids or (closing is not None and closing["id"] in ctx.ids):
            continue
        begin, finish = opening["stop"], closing["start"] if closing is not None else limit
        if begin <= ctx.destination <= finish:
            return True
        if any(begin <= x["start"] and x["stop"] <= finish for x in ctx.group):
            return True
    return False


def one_nominal_group(ctx, words):
    if any(x["feats"].get("VerbForm") in PARTICIPLE_CONVERB for x in words):
        return False
    ids = {x["id"] for x in words}
    for token in words:
        if token["pos"] in NOMINAL and token["rel"] in ARGUMENTS:
            if {x["id"] for x in ctx.subtree(token) if x["pos"] != "PUNCT"} == ids:
                return True
    return False


def layout(ctx):
    return (ctx.move.get("family_check") or {}).get("layout")


def double_comma(ctx):
    if ctx.family != SOURCE or layout(ctx) != "comma_both_sides":
        return False
    words = [x for x in ctx.sigma if x["pos"] != "PUNCT" and x["start"] < ctx.first["start"]]
    return not one_nominal_group(ctx, words)


def source_comma(ctx):
    if ctx.family != SOURCE or layout(ctx) != "final_without_comma":
        return False
    words = [word(x) for x in ctx.group[:2]]
    return tuple(words) not in SPOKEN


def correlative_end(ctx):
    if ctx.family != CLAUSE_SWAP:
        return False
    words = [word(x) for x in ctx.main() if x["pos"] != "PUNCT"]
    return any(len(words) >= len(c) and tuple(words[-len(c):]) == c for c in CORRELATIVES)


def double_space(ctx):
    """A deleted comma with whitespace before it in the text before the move: the character before the comma has no
    image under the map of the move (only spaces and commas are unpaired) or its image is whitespace (§21.4)."""
    move = ctx.move
    deleted = [e["source_index"] for e in move.get("punctuation_changes") or [] if e["change"] == "deleted"]
    if not deleted:
        return False
    image = {}
    for run in move["character_map"]["runs"]:
        for i in range(run["source_start"], run["source_end"]):
            image[i] = run["target_start"] + i - run["source_start"]
    text = move["context"]
    return any(i > 0 and (i - 1 not in image or text[image[i - 1]].isspace()) for i in deleted)


def glues(sentence):
    """The positions (in the context) of the first end mark of every glue of sentences of sigma (method.md §21.5)."""
    text, base = sentence["text"], sentence["start"]
    found, i = [], 0
    while i < len(text):
        if text[i] not in GLUE_MARKS:
            i += 1
            continue
        j = i
        while j < len(text) and text[j] in GLUE_MARKS:
            j += 1
        k = i
        while k > 0 and text[k - 1].isalnum():
            k -= 1
        if j < len(text) and text[j].isupper() and i - k > 1:
            found.append(base + i)
        i = j
    return found


def sentence_glue(ctx):
    """The segment the move crosses holds a glue: [t, start(first(G))) or [stop(last(G)), t) (method.md §21.5)."""
    t = ctx.destination
    begin, end = (t, ctx.first["start"]) if t <= ctx.first["start"] else (ctx.last["stop"], t)
    return any(begin <= position < end for position in glues(ctx.sentence))


def check(ctx):
    """The codes of guard D that hold for the move of the context (method.md §21.3), in the order of CODES."""
    if not ctx.group or ctx.parent is None:
        return []
    found = set()
    if local_start(ctx):
        found.add("local_start")
    if inside_quotes(ctx):
        found.add("inside_quotes")
    if double_comma(ctx):
        found.add("double_comma")
    if source_comma(ctx):
        found.add("source_comma")
    if correlative_end(ctx):
        found.add("correlative_end")
    if double_space(ctx):
        found.add("double_space")
    if sentence_glue(ctx):
        found.add("sentence_glue")
    return [c for c in CODES if c in found]
