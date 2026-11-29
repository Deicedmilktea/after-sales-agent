"""Thin LocalQwenChatAdapter with single-GPU PEFT adapter hot-switching (ADR-02/03/07)."""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from aftersales_agent.agent.config import EvalConfig

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass
class GenerationResult:
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    raw_text: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    parse_errors: list[str] = field(default_factory=list)


class ChatModelAdapter(Protocol):
    """Unified interface for both LocalQwenChatAdapter and deterministic test mocks."""

    @property
    def active_variant(self) -> str: ...

    def set_variant(self, variant: str) -> None: ...

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> GenerationResult: ...


def parse_qwen_tool_calls(raw_text: str) -> tuple[str, list[dict[str, Any]], list[str]]:
    """Parse Qwen3 Hermes-format <tool_call>{...}</tool_call> blocks cleanly."""
    cleaned = THINK_RE.sub("", raw_text).strip()
    tool_calls: list[dict[str, Any]] = []
    parse_errors: list[str] = []

    matches = list(TOOL_CALL_RE.finditer(cleaned))
    for idx, match in enumerate(matches):
        payload_str = match.group(1).strip()
        try:
            obj = json.loads(payload_str)
            name = obj.get("name")
            arguments = obj.get("arguments", {})
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(name, str) or not isinstance(arguments, dict):
                parse_errors.append(f"Invalid tool_call schema at #{idx}: {payload_str[:120]}")
                continue
            tool_calls.append(
                {
                    "id": f"call_{idx + 1}",
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            )
        except Exception as exc:  # noqa: BLE001
            parse_errors.append(f"JSON parse error at #{idx}: {exc} ({payload_str[:120]})")

    visible_content = TOOL_CALL_RE.sub("", cleaned).strip()
    return visible_content, tool_calls, parse_errors


class LocalQwenChatAdapter:
    """Single-GPU 4-bit Qwen3-4B-Instruct-2507 inference engine with PEFT adapter hot-switching.

    Loads base weights ONCE into ~3.0-4.0 GiB VRAM and switches between:
      - 'base': disable_adapter_layers()
      - 'sft' / 'aligned': load_adapter() + set_adapter(variant)
    Guarantees strict ADR-07 fairness (same weights, same prompt, same decoding params).
    """

    def __init__(self, config: EvalConfig) -> None:
        self.config = config
        self._active_variant: str = "base"
        self._tokenizer: Any = None
        self._model: Any = None
        self._loaded_adapters: set[str] = set()
        self._is_peft_wrapped: bool = False
        self._cached_ids: list[int] | None = None
        self._cached_kv: Any = None

    def clear_kv_cache(self) -> None:
        self._cached_ids = None
        self._cached_kv = None

    @property
    def active_variant(self) -> str:
        return self._active_variant

    def load_base(self) -> None:
        """Lazily load tokenizer and 4-bit quantized base model on GPU."""
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        model_dir = Path(self.config.base_model_dir)
        if not model_dir.exists():
            raise FileNotFoundError(
                f"Base model directory not found: {model_dir}. "
                "Run `uv run python scripts/download_model.py` first."
            )

        compute_dtype = getattr(torch, self.config.bnb_4bit_compute_dtype, torch.bfloat16)
        quant_config = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=self.config.bnb_4bit_quant_type,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=self.config.bnb_4bit_use_double_quant,
            )
            if self.config.load_in_4bit
            else None
        )

        self._tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
        self._model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            quantization_config=quant_config,
            device_map="auto",
            dtype=compute_dtype,
        )
        self._model.eval()

    def set_variant(self, variant: str) -> None:
        """Hot-switch model variant ('base', 'sft', 'aligned') on the same loaded base weights."""
        self.load_base()
        if variant != self._active_variant:
            self.clear_kv_cache()
        if variant == "base":
            if self._is_peft_wrapped:
                self._model.disable_adapter_layers()
            self._active_variant = "base"
            return

        adapter_path_str = self.config.adapters.get(variant)
        if not adapter_path_str:
            raise ValueError(f"Unknown model variant: {variant!r}. Configured: {list(self.config.adapters)}")
        adapter_path = Path(adapter_path_str)
        if not adapter_path.exists():
            raise FileNotFoundError(f"Adapter directory not found for variant={variant!r}: {adapter_path}")

        from peft import PeftModel

        if not self._is_peft_wrapped:
            self._model = PeftModel.from_pretrained(
                self._model, str(adapter_path), adapter_name=variant, is_trainable=False
            )
            self._is_peft_wrapped = True
            self._loaded_adapters.add(variant)
        elif variant not in self._loaded_adapters:
            self._model.load_adapter(str(adapter_path), adapter_name=variant)
            self._loaded_adapters.add(variant)

        self._model.enable_adapter_layers()
        self._model.set_adapter(variant)
        self._model.eval()
        self._active_variant = variant

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_token: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        import torch
        from transformers import TextIteratorStreamer
        from transformers.cache_utils import DynamicCache

        self.load_base()
        prompt_text = self._tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer(prompt_text, return_tensors="pt").to(self._model.device)
        prompt_ids_list: list[int] = inputs["input_ids"][0].tolist()
        prompt_tokens = len(prompt_ids_list)

        # Exact longest-common-prefix KV cache reuse (zero-copy crop, bit-identical greedy output)
        lcp = 0
        if self._cached_ids is not None and self._cached_kv is not None:
            limit = min(len(self._cached_ids), prompt_tokens - 1)
            while lcp < limit and self._cached_ids[lcp] == prompt_ids_list[lcp]:
                lcp += 1
        if lcp > 0 and self._cached_kv is not None:
            cur_len = self._cached_kv.get_seq_length()
            tokens_to_remove = cur_len - lcp
            if tokens_to_remove > 0:
                self._cached_kv.crop(-tokens_to_remove)
            cache = self._cached_kv
        else:
            cache = DynamicCache()

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.config.max_new_tokens,
            "do_sample": self.config.do_sample,
            "pad_token_id": self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
            "past_key_values": cache,
            "return_dict_in_generate": True,
        }
        if self.config.do_sample:
            gen_kwargs["temperature"] = self.config.temperature
            gen_kwargs["top_p"] = self.config.top_p

        t0 = time.perf_counter()
        if on_token is not None:
            streamer = TextIteratorStreamer(
                self._tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            gen_kwargs["streamer"] = streamer
            result_box: dict[str, Any] = {}
            err_box: dict[str, BaseException] = {}

            def _run_gen() -> None:
                try:
                    with torch.inference_mode():
                        result_box["out"] = self._model.generate(**inputs, **gen_kwargs)
                except BaseException as exc:  # noqa: BLE001
                    err_box["err"] = exc

            worker = threading.Thread(target=_run_gen, daemon=True)
            worker.start()

            # Stream readable reply tokens live while suppressing raw <tool_call> / <think> blocks
            pending_buf = ""
            suppress_block = False
            for chunk in streamer:
                if not chunk:
                    continue
                if suppress_block:
                    continue
                pending_buf += chunk
                cut_idx = -1
                for marker in ("<tool_call", "<think"):
                    pos = pending_buf.find(marker)
                    if pos != -1 and (cut_idx == -1 or pos < cut_idx):
                        cut_idx = pos
                if cut_idx != -1:
                    if cut_idx > 0:
                        on_token(pending_buf[:cut_idx])
                    pending_buf = ""
                    suppress_block = True
                    continue
                last_lt = pending_buf.rfind("<")
                if last_lt != -1 and len(pending_buf) - last_lt < 12:
                    if last_lt > 0:
                        on_token(pending_buf[:last_lt])
                    pending_buf = pending_buf[last_lt:]
                    continue
                on_token(pending_buf)
                pending_buf = ""
            if (
                pending_buf
                and not suppress_block
                and not pending_buf.lstrip().startswith(("<tool_call", "<think"))
            ):
                on_token(pending_buf)

            worker.join()
            if "err" in err_box:
                raise err_box["err"]
            gen_out = result_box["out"]
        else:
            with torch.inference_mode():
                gen_out = self._model.generate(**inputs, **gen_kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        full_seq = gen_out.sequences[0]
        generated_ids = full_seq[prompt_tokens:]
        completion_tokens = int(generated_ids.shape[0])

        # Persist KV cache for subsequent turns & cross-case system+tools prefix reuse
        new_cache = getattr(gen_out, "past_key_values", None)
        if new_cache is not None and hasattr(new_cache, "crop"):
            self._cached_ids = full_seq.tolist()
            self._cached_kv = new_cache
            # Align cache length to seq_len - 1 (last generated token wasn't fed forward yet)
            if self._cached_kv.get_seq_length() < len(self._cached_ids):
                self._cached_ids = self._cached_ids[: self._cached_kv.get_seq_length()]
        else:
            self.clear_kv_cache()

        raw_text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
        content, tool_calls, parse_errors = parse_qwen_tool_calls(raw_text)

        return GenerationResult(
            content=content,
            tool_calls=tool_calls,
            raw_text=raw_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round(latency_ms, 2),
            parse_errors=parse_errors,
        )

    @staticmethod
    def get_peak_vram_mb() -> float:
        try:
            import torch

            if torch.cuda.is_available():
                return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        except (ImportError, RuntimeError):
            return 0.0
        return 0.0
