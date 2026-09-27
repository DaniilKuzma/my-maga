"""Invariants I1-I5 of research/method.md and the composition lemma, checked by the stdlib consumer."""
import hashlib
import json
import random
import unittest

from nir1.generator import compact_mapping
from scripts import audit_sberquad as audit
from scripts.check_qa_export import validate

WORDS = ["река", "город", "Москва", "учёный", "открыл", "закон", "году", "в", "1887", "свет",
         "Герц", "эффект", "новый", "метод", "описал", "НАСА", "ёж", "Ёлка", "звезда", "опыт"]


def canonical_hash(source):
    return hashlib.sha256(json.dumps(source, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf8")).hexdigest()


def export(source, target, mapping, answers):
    """Build a qa_handoff record from an original->target codepoint map; case changes are derived."""
    original = source["context"]
    changes = [{"source_index": i, "from": original[i], "to": target[j]}
               for i, j in sorted(mapping.items()) if target[j] != original[i]]
    mapped = [{"source_answer_index": k, "status": "MAPPED", "source_text": text, "source_start": old,
               "text": target[new:new + len(text)], "start": new, "end": new + len(text)}
              for k, (text, old, new) in enumerate(answers)]
    return {"schema": "qa_handoff", "status": "AUTOMATIC_ALLOW_NOT_SEMANTICALLY_VERIFIED", "id": "t",
            "input_index": 0, "source": source, "source_sha256": canonical_hash(source),
            "context": target, "question": source["question"],
            "answers": {"text": [m["text"] for m in mapped], "answer_start": [m["start"] for m in mapped]},
            "character_map": compact_mapping(mapping), "capitalization_changes": changes,
            "mapped_answers": mapped}


def sentence_tokens(text, sent_start, pos_first):
    tokens, offset = [], sent_start
    for word in text[sent_start:].split(" "):
        if word:
            tokens.append({"start": offset, "text": word.rstrip("."), "pos": "NOUN"})
        offset += len(word) + 1
    tokens[0]["pos"] = pos_first
    return tokens


class GluedAnswerTest(unittest.TestCase):
    def setUp(self):
        self.source = {"id": "g", "context": "Он родился в 1887 году.", "question": "Когда он родился?",
                       "answers": {"text": ["1887"], "answer_start": [13]}}

    def test_identity_certificate_is_accepted(self):
        mapping = {i: i for i in range(len(self.source["context"]))}
        self.assertEqual(validate(export(self.source, self.source["context"], mapping, [("1887", 13, 13)])), 1)

    def test_deleted_join_space_cannot_glue_answer_to_word(self):
        glued = "Он родился в1887 году."
        mapping = {i: i for i in range(12)} | {i: i - 1 for i in range(13, 23)}
        with self.assertRaisesRegex(ValueError, "glued"):
            validate(export(self.source, glued, mapping, [("1887", 13, 12)]))


class CompositionLemmaTest(unittest.TestCase):
    """If every step keeps I1-I5, the composed map mu2∘mu1 is a valid certificate for the chain."""

    def test_random_chains_of_moves_compose_into_valid_certificates(self):
        rng = random.Random(20260924)
        certified, rejected_steps = 0, 0
        for _ in range(400):
            words = [rng.choice(WORDS) for _ in range(rng.randint(4, 9))]
            prefix = "Вступление. " if rng.random() < 0.5 else ""
            original = prefix + " ".join(words) + "."
            sent_start = len(prefix)
            starts = [sent_start + sum(len(w) + 1 for w in words[:i]) for i in range(len(words))]
            a = rng.randrange(len(words))
            b = min(len(words), a + rng.randint(1, 2))
            answer_start = starts[a]
            answer = original[answer_start:starts[b - 1] + len(words[b - 1])]
            source = {"id": "c", "context": original, "question": "Что?",
                      "answers": {"text": [answer], "answer_start": [answer_start]}}
            text, mu, where, ok = original, {i: i for i in range(len(original))}, answer_start, True
            for _step in range(rng.randint(2, 3)):
                tokens = sentence_tokens(text, sent_start, rng.choice(["NOUN", "PROPN"]))
                i = rng.randrange(len(tokens))
                j = min(len(tokens), i + rng.randint(1, 2))
                begin, end = tokens[i]["start"], tokens[j - 1]["start"] + len(tokens[j - 1]["text"])
                destination = rng.choice([t["start"] for t in tokens])
                moved = audit.move_with_map(text, begin, end, destination, sent_start, tokens)
                if moved is None:
                    continue
                new_text, positions, _ = moved
                step = audit.transfer_answer(new_text, positions, where, text[where:where + len(answer)])
                if step["status"] != "MAPPED":
                    ok = False
                    rejected_steps += 1
                    break
                # Composition: mu := mu_step ∘ mu, defined where both are defined.
                mu = {o: positions[m] for o, m in mu.items() if m in positions}
                text, where = new_text, step["start"]
            if not ok or text == original:
                continue
            record = export(source, text, mu, [(answer, answer_start, where)])
            self.assertEqual(validate(record), 1, (original, text))
            certified += 1
        self.assertGreater(certified, 100)
        self.assertGreater(rejected_steps, 0)


class ReasonCodeCoverageTest(unittest.TestCase):
    """Rare reason codes of research/method.md §10.3 and completeness of that table."""

    def test_invalid_schema_code_without_parser(self):
        from nir1.generator import Generator
        g = Generator()
        result = g.generate({"context": "Текст", "question": "?", "answers": {"text": ["Текст"], "answer_start": [True]}})
        self.assertEqual(result["decision"]["reason_codes"], ["invalid_schema"])
        self.assertIsNone(g._parser)

    def test_non_breaking_space_at_group_boundary_is_deferred(self):
        from nir1.generator import Generator
        context = "Карл Линней родился\u00a0в 1707 году в Швеции."
        source = {"context": context, "question": "Где родился Линней?",
                  "answers": {"text": ["в Швеции"], "answer_start": [context.index("в Швеции")]}}
        candidate = Generator().generate(source)["candidates"][0]
        self.assertEqual(candidate["family"], "time_group_move")
        self.assertEqual(candidate["decision"]["status"], "DEFER")
        self.assertIn("unusual_spacing", candidate["decision"]["reason_codes"])

    def test_every_reason_code_is_documented(self):
        from nir1.generator import MESSAGES
        text = (audit.ROOT / "research/method.md").read_text(encoding="utf8")
        codes = set(MESSAGES) | {"missing_root", "duplicate_candidate"}
        self.assertEqual(sorted(c for c in codes if f"`{c}`" not in text), [])


if __name__ == "__main__":
    unittest.main()
