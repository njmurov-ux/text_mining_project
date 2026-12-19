"""Short-form reader and answer-token confidence.

Log-probabilities are taken from the generated tokens that align to the parsed
answer. Prompt tokens and surrounding formatting tokens are not included in the
mean or minimum. Greedy decoding is the default. BF16 is not requested:
Tesla T4 and the local Turing GPU do not provide an efficient BF16 path.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from src.prompts import ABSTAIN_STRING, PROMPT_VERSION, RENDER_VERSION, build_messages
from src.evaluation import answer_state, is_abstention, normalize_answer


@dataclass
class GenerationResult:
    raw_output: str
    parsed_answer: str
    parse_ok: bool
    abstained: bool
    truncated: bool
    answer_token_ids: list[int]
    answer_token_logprobs: list[float]
    mean_answer_logprob: float | None
    min_answer_logprob: float | None
    confidence_aligned: bool
    prompt_tokens: int
    generated_tokens: int
    seconds: float
    prompt_text: str
    model_id: str
    model_revision: str | None
    tokenizer_revision: str | None = None
    answer_state: str = "valid"
    prompt_version: str = PROMPT_VERSION
    render_version: str = RENDER_VERSION
    passages_truncated: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_reader_output(raw: str) -> tuple[str, bool, bool]:
    """Return the parsed answer, whether the format was acceptable, and abstention.

    A usable format is a single non-empty line. Multiline output is retained
    via its first non-empty line but marked as a parse failure so the rate can
    be reported. Exact match still uses the parsed line.
    """
    text = (raw or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1].strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    parsed = lines[0] if lines else ""
    parse_ok = len(lines) == 1 and bool(parsed)
    abstained = is_abstention(parsed)
    return parsed, parse_ok, abstained


def stopped_by_token_budget(generated_ids: Sequence[int], eos_ids: Sequence[int], max_new_tokens: int) -> bool:
    """True only when the decoder filled the budget without emitting EOS.

    An EOS token at the final budget position is a normal stop, not truncation.
    """
    if len(generated_ids) < max_new_tokens:
        return False
    if generated_ids and generated_ids[-1] in set(eos_ids):
        return False
    return True


def align_answer_logprobs(
    pieces: Sequence[str],
    token_ids: Sequence[int],
    logprobs: Sequence[float],
    parsed_answer: str,
) -> dict[str, Any]:
    """Select the log-probabilities of tokens overlapping the parsed answer.

    ``pieces`` are the incremental decoded texts of the generated tokens, in
    order, excluding the end-of-sequence token. Alignment is a character-span
    match against the concatenated generation, not a second tokenization of the
    answer string.
    """
    if not (len(pieces) == len(token_ids) == len(logprobs)):
        raise ValueError("Token pieces, ids, and log-probabilities must be aligned.")
    decoded = "".join(pieces)
    target = (parsed_answer or "").strip()
    start = decoded.find(target) if target else -1
    spans = []
    cursor = 0
    for piece, token_id, logprob in zip(pieces, token_ids, logprobs):
        spans.append((cursor, cursor + len(piece), int(token_id), float(logprob), piece))
        cursor += len(piece)
    selected = []
    if start >= 0:
        end = start + len(target)
        for span in spans:
            overlaps = span[1] > start and span[0] < end
            if overlaps and span[4].strip():
                selected.append(span)
        aligned = bool(selected) and normalize_answer(target) == normalize_answer(decoded[start:end])
    else:
        aligned = False
    values = [span[3] for span in selected]
    return {
        "answer_token_ids": [span[2] for span in selected],
        "answer_token_logprobs": values,
        "mean_answer_logprob": (sum(values) / len(values)) if values else None,
        "min_answer_logprob": min(values) if values else None,
        "confidence_aligned": aligned,
    }


class Reader:
    """Thin wrapper around a causal instruction model."""

    def __init__(
        self,
        model_id: str,
        revision: str | None = None,
        quantization: str = "4bit",
        max_new_tokens: int = 32,
        max_context_tokens: int = 2048,
        device_map: str = "auto",
        prompt_version: str = PROMPT_VERSION,
    ) -> None:
        self.model_id = model_id
        self.requested_revision = revision
        self.quantization = quantization
        self.max_new_tokens = max_new_tokens
        self.max_context_tokens = max_context_tokens
        self.device_map = device_map
        self.prompt_version = prompt_version
        self.tokenizer = None
        self.model = None
        self.model_revision: str | None = None
        self.tokenizer_revision: str | None = None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.requested_revision)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kwargs: dict[str, Any] = {"revision": self.requested_revision, "trust_remote_code": False}
        if self.quantization == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            kwargs["device_map"] = self.device_map
        elif self.quantization == "fp16":
            kwargs["dtype"] = torch.float16
            kwargs["device_map"] = self.device_map
        elif self.quantization == "fp32":
            kwargs["dtype"] = torch.float32
            kwargs["device_map"] = self.device_map
        else:
            raise ValueError(f"Unsupported quantization: {self.quantization}")
        try:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
        except TypeError:
            if "dtype" in kwargs:
                kwargs["torch_dtype"] = kwargs.pop("dtype")
                self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
            else:
                raise
        self.model.eval()
        loaded_revision = getattr(self.model.config, "_commit_hash", None)
        tokenizer_revision = getattr(self.tokenizer, "_commit_hash", None)
        if self.requested_revision:
            if loaded_revision and loaded_revision != self.requested_revision:
                raise RuntimeError(
                    f"Loaded model revision {loaded_revision} does not match requested {self.requested_revision}."
                )
            if tokenizer_revision and tokenizer_revision != self.requested_revision:
                raise RuntimeError(
                    f"Loaded tokenizer revision {tokenizer_revision} does not match requested {self.requested_revision}."
                )
            self.model_revision = loaded_revision or self.requested_revision
            self.tokenizer_revision = tokenizer_revision or self.requested_revision
        else:
            self.model_revision = loaded_revision
            self.tokenizer_revision = tokenizer_revision or loaded_revision
        if self.requested_revision and not self.model_revision:
            raise RuntimeError(f"Requested revision {self.requested_revision} did not resolve after loading.")

    def answer(self, question: str, passages: Sequence[dict[str, str]]) -> GenerationResult:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Call Reader.load() before generating.")
        import torch
        import torch.nn.functional as F

        passages, truncated_passages = self._fit_passages(question, passages)
        messages = build_messages(question, passages, self.prompt_version)
        prompt_text = self._apply_template(messages)
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        prompt_tokens = int(inputs["input_ids"].shape[1])
        started = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                num_beams=1,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.pad_token_id,
                use_cache=True,
            )
        seconds = time.perf_counter() - started
        generated_ids = outputs.sequences[0, prompt_tokens:].tolist()
        eos_ids = set(self._eos_ids())
        token_ids: list[int] = []
        logprobs: list[float] = []
        for token_id, step_logits in zip(generated_ids, outputs.scores):
            if token_id in eos_ids:
                break
            log_probabilities = F.log_softmax(step_logits[0].float(), dim=-1)
            token_ids.append(int(token_id))
            logprobs.append(float(log_probabilities[token_id].item()))
        pieces = []
        previous = ""
        for end in range(1, len(token_ids) + 1):
            current = self.tokenizer.decode(token_ids[:end], skip_special_tokens=True)
            pieces.append(current[len(previous) :])
            previous = current
        raw = previous.strip()
        parsed, parse_ok, abstained = parse_reader_output(raw)
        state = answer_state(parsed, parse_ok, abstained)
        aligned = align_answer_logprobs(pieces, token_ids, logprobs, parsed)
        peak = None
        if torch.cuda.is_available():
            peak = int(torch.cuda.max_memory_allocated())
        return GenerationResult(
            raw_output=raw,
            parsed_answer=parsed,
            parse_ok=parse_ok,
            abstained=abstained,
            truncated=stopped_by_token_budget(generated_ids, list(eos_ids), self.max_new_tokens),
            answer_state=state,
            tokenizer_revision=self.tokenizer_revision,
            answer_token_ids=aligned["answer_token_ids"],
            answer_token_logprobs=aligned["answer_token_logprobs"],
            mean_answer_logprob=aligned["mean_answer_logprob"],
            min_answer_logprob=aligned["min_answer_logprob"],
            confidence_aligned=aligned["confidence_aligned"],
            prompt_tokens=prompt_tokens,
            generated_tokens=len(token_ids),
            seconds=seconds,
            prompt_text=prompt_text,
            model_id=self.model_id,
            model_revision=self.model_revision,
            prompt_version=self.prompt_version,
            passages_truncated=truncated_passages,
            extra={
                "peak_gpu_bytes": peak,
                "quantization": self.quantization,
                "generated_token_ids": token_ids,
                "prompt_version": self.prompt_version,
            },
        )

    def _apply_template(self, messages: list[dict[str, str]]) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _eos_ids(self) -> list[int]:
        eos = self.tokenizer.eos_token_id
        if eos is None:
            return []
        if isinstance(eos, int):
            return [eos]
        return list(eos)

    def _fit_passages(
        self, question: str, passages: Sequence[dict[str, str]]
    ) -> tuple[list[dict[str, str]], bool]:
        fitted = [dict(passage) for passage in passages]
        truncated = False
        while True:
            prompt = self._apply_template(build_messages(question, fitted, self.prompt_version))
            length = len(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])
            if length + self.max_new_tokens <= self.max_context_tokens:
                return fitted, truncated
            longest = max(range(len(fitted)), key=lambda index: len(fitted[index].get("text", "")))
            text = fitted[longest].get("text", "")
            if len(text) < 80:
                return fitted, True
            fitted[longest]["text"] = text[: int(len(text) * 0.8)]
            truncated = True


def quant_smoke(model_id: str, revision: str | None, quantization: str) -> dict[str, Any]:
    """Load the configured reader and generate a short answer for one toy question."""
    import torch

    reader = Reader(model_id=model_id, revision=revision, quantization=quantization, max_new_tokens=8)
    started = time.perf_counter()
    reader.load()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    result = reader.answer(
        "Who wrote the passage?",
        [{"title": "Note", "text": "The passage was written by Ada Lovelace."}],
    )
    payload = {
        "status": "ok" if result.parsed_answer else "empty",
        "model_id": model_id,
        "model_revision": reader.model_revision,
        "quantization": quantization,
        "parsed_answer": result.parsed_answer,
        "confidence_aligned": result.confidence_aligned,
        "mean_answer_logprob": result.mean_answer_logprob,
        "seconds": time.perf_counter() - started,
        "peak_gpu_bytes": result.extra.get("peak_gpu_bytes"),
        "cuda": torch.cuda.is_available(),
        "dtype_policy": "float16 compute for 4-bit; bf16 is not requested",
    }
    del reader.model
    del reader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload
