"""UDPipe as the only morphosyntactic parser; shared Natasha segmentation."""
from functools import lru_cache
from nir1.second_parser import SecondParser


class UDPipeParser:
    def __init__(self):
        from natasha import Segmenter
        self.segmenter = Segmenter()
        self.model = SecondParser()
        self.parse = lru_cache(maxsize=64)(self._parse)

    def _parse(self, text):
        from natasha import Doc
        doc = Doc(text)
        doc.segment(self.segmenter)
        result = {"tokens": [], "sentences": []}
        for number, sentence in enumerate(doc.sents, 1):
            tokens = [{"id": f"{number}_{i}", "text": t.text, "start": t.start, "stop": t.stop}
                      for i, t in enumerate(sentence.tokens, 1)]
            parsed = self.model.parse_tokens(text, tokens)
            result["tokens"].extend(parsed)
            result["sentences"].append({"start": sentence.start, "stop": sentence.stop,
                                        "text": sentence.text, "token_ids": [t["id"] for t in tokens]})
        return result
