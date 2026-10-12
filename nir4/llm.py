"""The reader of the check on an LLM (the second review, finding 16; PLAN_SECOND_REVIEW.md, Задачи 13–15; the protocol
research/llm_protocol.md).

One open instruct LLM answers extractive questions as free text. The rules of the protocol live here as constants:
- the model by the rule of §2 (CANDIDATES): Qwen/Qwen2.5-7B-Instruct in 4 bits NF4 when bitsandbytes and accelerate
  install without changing the pinned packages (requirements-llm.txt), else Qwen/Qwen2.5-3B-Instruct in bf16; the
  revision and the SHA-256 of every file are written once to outputs/nir4/review2/llm/model.json by `download`, and every
  load checks them;
- the request of §3: SYSTEM and USER, the chat template of the pinned revision, greedy decoding with explicit parameters
  (the model's generation_config.json, with repetition_penalty 1.05 and sampling parameters, is replaced, not merged),
  max_new_tokens 48, a stop at the end token or at the first line break of the continuation; one request per pass of the
  model (decision of the user 12.10.2026: padded batches make the answer of a 4-bit model depend on its neighbours);
- the postprocessing of §3 (postprocess) and the place of an answer in its context (locate).
The cache keeps the raw answer, so the postprocessing is applied when the answers are read and is not a part of its key:
  key = SHA-256(canonical {model, revision, settings_sha256, context_sha256, question_sha256}),
settings = everything that changes the raw answer (settings()). Chunks of CHUNK answers are written atomically: they are
the checkpoints of a run, not batches of the generation; a stopped run goes on from the first missing pair.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

from scripts.audit_sberquad import canonical, digest, write_atomic

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/nir4/review2/llm"
RECORD = OUTPUT / "model.json"
INSTALL = OUTPUT / "install.json"
CACHE = OUTPUT / "cache"
WEIGHTS = ROOT / ".cache/nir4_llm"
CHUNK = 32

CANDIDATES = {
    "qwen2.5-7b-instruct-nf4": {"hf_id": "Qwen/Qwen2.5-7B-Instruct", "quantization": "nf4", "license": "Apache-2.0",
                                "min_free_mib": 7680},
    "qwen2.5-3b-instruct-bf16": {"hf_id": "Qwen/Qwen2.5-3B-Instruct", "quantization": None,
                                 "license": "Qwen Research License: research and non-commercial use only; the weights "
                                            "are not distributed and not built into a product",
                                 "min_free_mib": 8192},
}
LOAD = {
    "nf4": {"quantization_config": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
                                    "bnb_4bit_compute_dtype": "bfloat16", "bnb_4bit_use_double_quant": False},
            "dtype": "bfloat16", "device_map": {"": 0}, "attn_implementation": "sdpa", "trust_remote_code": False},
    None: {"dtype": "bfloat16", "device": "cuda", "attn_implementation": "sdpa", "trust_remote_code": False},
}

# The second wording of §3 (12.10.2026, before the registration): with the first one («Ты — система ответов на вопросы
# по тексту…», outputs/nir4/review2/llm/dev_v1.json) the model answered with whole sentences on dev.
SYSTEM = ("Ты — система извлечения ответов из текста. Ответ — самый короткий точный фрагмент данного текста, "
          "который отвечает на вопрос: обычно одно или несколько слов, а не предложение. Не повторяй вопрос и не "
          "добавляй пояснений.")
USER = ("Текст:\n{context}\n\nВопрос: {question}\n\n"
        "Выпиши из текста дословно самый короткий фрагмент, который отвечает на вопрос. Только фрагмент — не "
        "предложение целиком и без пояснений.")
GENERATION = {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.0, "no_repeat_ngram_size": 0,
              "max_new_tokens": 48, "stop": "eos or the first line break of the continuation",
              "requests_per_pass": 1}
MAX_PROMPT_TOKENS = 8192  # a longer request stops the run with the id of its question (§3)

POSTPROCESS_VERSION = 1
QUOTES = "\"'«»„“”‘’"
REFUSALS = frozenset({"нет ответа", "ответа нет", "нет информации", "нет данных", "неизвестно", "не указано"})
REFUSAL_PREFIXES = ("в тексте нет", "в тексте не ", "ответа в тексте нет", "текст не содержит")


class LLMError(Exception):
    pass


# ---- the request and the answer (§3) ----------------------------------------------------------------------------

def messages(context, question):
    """The two messages of §3; the fields are put in as they are."""
    head, rest = USER.split("{context}")
    middle, tail = rest.split("{question}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": head + context + middle + question + tail}]


def unquote(text):
    """(text, changed): spaces and quotes stripped at both edges while there are any (§3, step 4)."""
    before = text
    while text and (text[0].isspace() or text[0] in QUOTES):
        text = text[1:]
    while text and (text[-1].isspace() or text[-1] in QUOTES):
        text = text[:-1]
    return text, text != before


def postprocess(raw):
    """(answer, flags) of §3, steps 2–6: cut at the first line break, strip spaces, strip spaces and quotes, drop one
    final dot (not of an ellipsis) and then step 4 once more, an answer of the refusal list -> ""."""
    from nir2.oracle import norm
    flags = {"newline": False, "quotes": False, "dot": False, "refusal": False}
    text = raw
    cuts = [i for i in (text.find("\n"), text.find("\r")) if i >= 0]
    if cuts:
        text, flags["newline"] = text[:min(cuts)], True
    text = text.strip()
    text, flags["quotes"] = unquote(text)
    if text.endswith(".") and not text.endswith("..."):
        text, flags["dot"] = text[:-1], True
        text, again = unquote(text)
        flags["quotes"] = flags["quotes"] or again
    simple = norm(text)
    if text and (simple in REFUSALS or simple.startswith(REFUSAL_PREFIXES)):
        text, flags["refusal"] = "", True
    return text, flags


def locate(context, answer):
    """The first occurrence of the answer in its context, ignoring case when str.lower() keeps both lengths, else the
    exact one: {"start", "end", "verbatim"}; start = end = -1 when it is not there (or the answer is empty)."""
    if not answer:
        return {"start": -1, "end": -1, "verbatim": False}
    lowered = len(context.lower()) == len(context) and len(answer.lower()) == len(answer)
    start = context.lower().find(answer.lower()) if lowered else context.find(answer)
    found = start >= 0
    return {"start": start if found else -1, "end": start + len(answer) if found else -1,
            "verbatim": context.find(answer) >= 0}


def prediction(context, entry):
    """The view of a cached answer as a prediction of NIR-2 (text, start, end, empty) with the facts of the LLM."""
    text, flags = postprocess(entry["raw"])
    place = locate(context, text)
    return {"text": text, "start": place["start"], "end": place["end"], "empty": not text,
            "located": place["start"] >= 0, "verbatim": place["verbatim"], "flags": flags,
            "stopped": entry["stopped"], "new_tokens": entry["new_tokens"], "prompt_tokens": entry["prompt_tokens"]}


# ---- the model and its settings (§2, §11) -----------------------------------------------------------------------

def record(path=RECORD):
    if not Path(path).exists():
        raise LLMError(f"{Path(path).relative_to(ROOT).as_posix()} не найден: сначала scripts/llm_eval.py download")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def model_dir(facts):
    return WEIGHTS / f"{facts['hf_id'].replace('/', '__')}@{facts['revision'][:12]}"


def settings(facts):
    """Everything that changes the raw answer: the model, its revision and loading, the chat template, the messages,
    the decoding, TF32."""
    return {"model": facts["name"], "hf_id": facts["hf_id"], "revision": facts["revision"],
            "quantization": facts["quantization"], "load": LOAD[facts["quantization"]],
            "chat_template_sha256": facts["chat_template_sha256"], "system": SYSTEM, "user": USER,
            "generation": GENERATION, "eos_token_id": facts["eos_token_id"], "tf32": False}


def settings_sha256(facts):
    return digest(canonical(settings(facts)))


def verify_files(facts):
    """The files whose SHA-256 differs from the record (missing ones too)."""
    directory = model_dir(facts)
    return [f for f, v in facts["files"].items()
            if not (directory / f).is_file() or digest((directory / f).read_bytes()) != v["sha256"]]


# ---- the cache (§11) ---------------------------------------------------------------------------------------------

class Cache:
    """The raw answers of one model and settings: atomic chunk files <cache>/<settings_sha256[:16]>/chunk-NNNNNN.jsonl."""

    def __init__(self, facts, directory=CACHE):
        self.facts, self.settings_sha256 = facts, settings_sha256(facts)
        self.directory = Path(directory) / self.settings_sha256[:16]
        self.entries, self.hashes = {}, {}
        for chunk in sorted(self.directory.glob("chunk-*.jsonl")) if self.directory.is_dir() else []:
            data = chunk.read_bytes()
            self.hashes[chunk.name] = digest(data)
            for line in data.decode("utf-8").splitlines():
                entry = json.loads(line)
                self.entries[entry["key"]] = entry

    def key(self, context, question):
        return digest(canonical({"model": self.facts["name"], "revision": self.facts["revision"],
                                 "settings_sha256": self.settings_sha256, "context_sha256": digest(context),
                                 "question_sha256": digest(question)}))

    def get(self, context, question):
        return self.entries.get(self.key(context, question))

    def add(self, entries):
        if not entries:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        number = len(list(self.directory.glob("chunk-*.jsonl")))
        path = self.directory / f"chunk-{number:06d}.jsonl"
        while path.exists():
            number += 1
            path = self.directory / f"chunk-{number:06d}.jsonl"
        write_atomic(path, "".join(canonical(e) + "\n" for e in entries))
        self.hashes[path.name] = digest(path.read_bytes())
        for entry in entries:
            self.entries[entry["key"]] = entry

    def composition_sha256(self):
        return digest(canonical(self.hashes))


def run(pairs, cache, make_generator, chunk=CHUNK, budget_seconds=None):
    """Ask the model for every (context, question) of `pairs` missing in the cache, one request per pass; chunks of
    `chunk` answers are written as they fill and on any stop. `make_generator()` is called only if a pair is missing."""
    order, seen = [], set()
    for context, question in pairs:
        key = cache.key(context, question)
        if key not in seen:
            seen.add(key)
            order.append((key, context, question))
    pending = [p for p in order if p[0] not in cache.entries]
    stats = {"pairs": len(order), "cached_before": len(order) - len(pending), "model_calls": 0, "stopped_by": None}
    started, generator, buffer = time.perf_counter(), None, []
    try:
        for key, context, question in pending:
            if budget_seconds is not None and time.perf_counter() - started > budget_seconds:
                stats["stopped_by"] = "time_budget"
                break
            generator = generator or make_generator()
            answer = generator.generate(context, question)
            buffer.append({"key": key, **answer})
            stats["model_calls"] += 1
            if len(buffer) >= chunk:
                cache.add(buffer)
                buffer = []
    finally:
        cache.add(buffer)
        stats["seconds"] = round(time.perf_counter() - started, 2)
        stats["complete"] = all(k in cache.entries for k, _, _ in order)
        if generator is not None:
            stats["device"] = generator.device_info()
    return stats


class Generator:
    """The pinned model on the GPU; generate() answers one (context, question)."""

    def __init__(self, facts, device="cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        if device != "cuda":
            raise LLMError("только GPU (research/llm_protocol.md §2)")
        if not torch.cuda.is_available():
            raise LLMError("CUDA недоступна: GPU обязателен")
        problems = verify_files(facts)
        if problems:
            raise LLMError(f"файлы модели отличаются от записи model.json: {problems}")
        self.torch, self.facts = torch, facts
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        directory = model_dir(facts)
        self.tokenizer = AutoTokenizer.from_pretrained(directory)
        if digest(self.tokenizer.chat_template) != facts["chat_template_sha256"]:
            raise LLMError("шаблон чата отличается от записи model.json")
        options = dict(LOAD[facts["quantization"]])
        dtype = getattr(torch, options.pop("dtype"))
        if facts["quantization"] == "nf4":
            from transformers import BitsAndBytesConfig
            quant = dict(options.pop("quantization_config"))
            quant["bnb_4bit_compute_dtype"] = getattr(torch, quant["bnb_4bit_compute_dtype"])
            options["quantization_config"] = BitsAndBytesConfig(**quant)
            self.model = AutoModelForCausalLM.from_pretrained(directory, dtype=dtype, **options).eval()
        else:
            target = options.pop("device")
            self.model = AutoModelForCausalLM.from_pretrained(directory, dtype=dtype, **options).eval().to(target)
        # The model's generation_config.json is replaced, not merged: unset fields must not take its sampling values.
        self.model.generation_config = GenerationConfig(
            do_sample=False, num_beams=1, repetition_penalty=1.0, no_repeat_ngram_size=0,
            max_new_tokens=GENERATION["max_new_tokens"], eos_token_id=facts["eos_token_id"],
            pad_token_id=facts["eos_token_id"][-1], temperature=None, top_p=None, top_k=None)
        self.device = next(self.model.parameters()).device
        torch.cuda.reset_peak_memory_stats()

    def prompt_ids(self, context, question):
        text = self.tokenizer.apply_chat_template(messages(context, question), add_generation_prompt=True,
                                                  tokenize=False)
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def generate(self, context, question):
        """{"raw", "new_tokens", "prompt_tokens", "stopped"}: the decoded continuation (special tokens skipped) and why
        it stopped (eos, newline or length)."""
        from transformers import StoppingCriteria, StoppingCriteriaList
        torch, tokenizer = self.torch, self.tokenizer
        ids = self.prompt_ids(context, question)
        if len(ids) > MAX_PROMPT_TOKENS:
            raise LLMError(f"запрос длиннее {MAX_PROMPT_TOKENS} токенов ({len(ids)})")
        start = len(ids)

        class LineBreak(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                text = tokenizer.decode(input_ids[0, start:], skip_special_tokens=True)
                return torch.tensor([("\n" in text) or ("\r" in text)], dtype=torch.bool, device=input_ids.device)

        inputs = torch.tensor([ids], device=self.device)
        with torch.inference_mode():
            output = self.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                         stopping_criteria=StoppingCriteriaList([LineBreak()]))
        new = output[0, start:].tolist()
        raw = tokenizer.decode(new, skip_special_tokens=True)
        if new and new[-1] in self.facts["eos_token_id"]:
            stopped = "eos"
        elif "\n" in raw or "\r" in raw:
            stopped = "newline"
        else:
            stopped = "length"
        return {"raw": raw, "new_tokens": len(new), "prompt_tokens": start, "stopped": stopped}

    def device_info(self):
        torch = self.torch
        return {"device": "cuda", "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                "torch_cuda": torch.version.cuda, "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20)}

    def close(self):
        import gc
        del self.model
        gc.collect()
        self.torch.cuda.empty_cache()
