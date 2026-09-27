"""Experimental UDPipe cross-check on fixed tokens; no semantic guarantee."""
from pathlib import Path
from scripts import audit_sberquad as audit

MODEL_NAME = "russian-syntagrus-ud-2.5-191206.udpipe"
MODEL_SHA256 = "16894d425ee328ace668a9d2f7ea5ff945468247d146333e8688f9200fa114e2"
MODEL_URL = ("https://raw.githubusercontent.com/jwijffels/udpipe.models.ud.2.5/"
             "17d6bbfb7f138f9ba2cf04692f15d892becf0246/inst/udpipe-ud-2.5-191206/" + MODEL_NAME)
DEFAULT_MODEL = audit.ROOT / ".cache/udpipe" / MODEL_NAME


def tree_valid(tokens):
    lookup = {t["id"]: t for t in tokens}
    if len(lookup) != len(tokens):
        return False
    roots = [t for t in tokens if t["rel"] == "root" and t["head_id"] not in lookup]
    if len(roots) != 1:
        return False
    root = roots[0]["id"]
    for token in tokens:
        seen, node = set(), token["id"]
        while node != root:
            if node in seen or node not in lookup:
                return False
            seen.add(node)
            node = lookup[node]["head_id"]
    return True


def decode_conllu(conllu, tokens):
    """Align by verified token index/form, never by first substring occurrence."""
    rows = [line.split("\t") for line in conllu.splitlines() if line and not line.startswith("#")]
    if len(rows) != len(tokens):
        raise ValueError("Second parser changed token count")
    result = []
    for index, (row, token) in enumerate(zip(rows, tokens), 1):
        if len(row) != 10 or row[0] != str(index) or row[1] != token["text"]:
            raise ValueError("Second parser changed token identity")
        head = int(row[6])
        if not 0 <= head <= len(tokens):
            raise ValueError("Second parser returned invalid head")
        result.append(dict(token, pos=row[3], feats=dict(f.split("=", 1) for f in row[5].split("|") if f != "_"),
                           head_id=tokens[head - 1]["id"] if head else "UDPIPE_ROOT", rel=row[7]))
    if not tree_valid(result):
        raise ValueError("Second parser returned an invalid tree")
    return result


class SecondParser:
    def __init__(self, path=DEFAULT_MODEL):
        from ufal.udpipe import Model, Pipeline
        path = Path(path)
        if audit.digest(path.read_bytes()) != MODEL_SHA256:
            raise ValueError("UDPipe model checksum mismatch")
        self.model = Model.load(str(path))
        if self.model is None:
            raise ValueError("Cannot load UDPipe model")
        # SWIG Pipeline borrows the model pointer; retain its Python owner.
        self.pipeline = Pipeline(self.model, "conllu", Pipeline.DEFAULT, Pipeline.DEFAULT, "conllu")

    def parse_tokens(self, text, tokens):
        from ufal.udpipe import ProcessingError
        rows = []
        previous_end = -1
        for index, token in enumerate(tokens, 1):
            if (not 0 <= token["start"] < token["stop"] <= len(text)
                    or token["start"] < previous_end or text[token["start"]:token["stop"]] != token["text"]
                    or any(c.isspace() for c in token["text"])):
                raise ValueError("Invalid original token offsets or form")
            previous_end = token["stop"]
            rows.append("\t".join([str(index), token["text"]] + ["_"] * 8))
        error = ProcessingError()
        conllu = self.pipeline.process("\n".join(rows) + "\n\n", error)
        if error.occurred():
            raise ValueError(error.message)
        return decode_conllu(conllu, tokens)


def compare_group(candidate, primary, secondary):
    """Compare lexical subtree membership and external attachment separately."""
    group = candidate["group"]
    lookup = {t["id"]: t for t in secondary}
    head = lookup[group["head_id"]]
    second = audit.subtree(secondary, head["id"])
    # Punctuation attachments differ systematically between UD parsers.
    first_ids = {i for i in group["token_ids"] if lookup[i]["pos"] != "PUNCT"}
    second_ids = {t["id"] for t in second if t["pos"] != "PUNCT"}
    extra = [t for t in secondary if t["id"] in second_ids - first_ids]
    missing = [t for t in secondary if t["id"] in first_ids - second_ids]
    return {"primary_tree_valid": tree_valid(primary), "secondary_tree_valid": tree_valid(secondary),
            "subtree_agrees": first_ids == second_ids,
            "attachment_agrees": head["head_id"] == group["parent_id"] and head["rel"] == group["relation"],
            "extra_tokens": extra, "missing_tokens": missing, "secondary_head": head,
            "semantic_guarantee": False}
