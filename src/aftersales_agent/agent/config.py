"""Loader for the locked shared eval_config.yaml (ADR-07 fairness guardrail)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/eval_config.yaml")


@dataclass(frozen=True)
class EvalConfig:
    base_model_dir: str
    load_in_4bit: bool
    bnb_4bit_quant_type: str
    bnb_4bit_compute_dtype: str
    bnb_4bit_use_double_quant: bool
    adapters: dict[str, str]
    temperature: float
    do_sample: bool
    max_new_tokens: int
    top_p: float
    max_steps: int
    max_repeat_same_call: int
    system_prompt: str
    raw: dict[str, Any]


def load_eval_config(path: str | Path = DEFAULT_CONFIG_PATH) -> EvalConfig:
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    model_cfg = raw["model"]
    dec_cfg = raw["decoding"]
    bud_cfg = raw["budgets"]
    return EvalConfig(
        base_model_dir=str(model_cfg["base_model_dir"]),
        load_in_4bit=bool(model_cfg.get("load_in_4bit", True)),
        bnb_4bit_quant_type=str(model_cfg.get("bnb_4bit_quant_type", "nf4")),
        bnb_4bit_compute_dtype=str(model_cfg.get("bnb_4bit_compute_dtype", "bfloat16")),
        bnb_4bit_use_double_quant=bool(model_cfg.get("bnb_4bit_use_double_quant", True)),
        adapters=dict(model_cfg.get("adapters", {})),
        temperature=float(dec_cfg.get("temperature", 0.0)),
        do_sample=bool(dec_cfg.get("do_sample", False)),
        max_new_tokens=int(dec_cfg.get("max_new_tokens", 768)),
        top_p=float(dec_cfg.get("top_p", 1.0)),
        max_steps=int(bud_cfg.get("max_steps", 12)),
        max_repeat_same_call=int(bud_cfg.get("max_repeat_same_call", 2)),
        system_prompt=str(raw["system_prompt"]).strip(),
        raw=raw,
    )
