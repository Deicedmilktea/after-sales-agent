"""QLoRA SFT training script for Qwen3-4B-Instruct-2507 with strict assistant-only loss masking.

Designed for single-GPU RTX 3060 12GB (~6.5-8.0 GiB peak VRAM):
  - 4-bit NF4 double-quantized base model + paged_adamw_8bit + gradient checkpointing
  - Computes cross-entropy loss ONLY on assistant turns (tool calls + final replies),
    masking system prompt, 11 tool JSON schemas, user messages, and tool receipts with -100.
  - Supports merging Oracle training data with Exp-03 corrected base-failure trajectories.
  - Evaluates val_loss every epoch and exports the best LoRA adapter to ./adapters/qwen3-4b-sft.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

from aftersales_agent.agent.config import load_eval_config
from aftersales_agent.tools.schemas import TOOL_DEFINITIONS


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_assistant_masked_example(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    max_seq_length: int,
) -> dict[str, list[int]]:
    """Tokenize full conversation with tools and mask all non-assistant tokens with -100.

    Uses exact prefix-diff spans via apply_chat_template so masking is 100% faithful
    to Qwen3's chat template without brittle regex heuristics.
    """
    full_text = tokenizer.apply_chat_template(
        messages,
        tools=TOOL_DEFINITIONS,
        tokenize=False,
        add_generation_prompt=False,
    )
    full_ids: list[int] = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(full_ids)

    # Identify exact token spans belonging to each assistant turn via incremental prefix length
    for idx, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        prefix_before = tokenizer.apply_chat_template(
            messages[:idx],
            tools=TOOL_DEFINITIONS,
            tokenize=False,
            add_generation_prompt=True,
        )
        prefix_after = tokenizer.apply_chat_template(
            messages[: idx + 1],
            tools=TOOL_DEFINITIONS,
            tokenize=False,
            add_generation_prompt=False,
        )
        start_pos = len(tokenizer(prefix_before, add_special_tokens=False)["input_ids"])
        end_pos = len(tokenizer(prefix_after, add_special_tokens=False)["input_ids"])
        for pos in range(start_pos, min(end_pos, len(full_ids))):
            labels[pos] = full_ids[pos]

    if len(full_ids) > max_seq_length:
        full_ids = full_ids[:max_seq_length]
        labels = labels[:max_seq_length]

    attention_mask = [1] * len(full_ids)
    return {
        "input_ids": full_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class AssistantSFTDataset(Dataset):
    def __init__(self, examples: list[dict[str, list[int]]]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.examples[idx]


class PadDataCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attn_masks, labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            attn_masks.append(f["attention_mask"] + [0] * pad_len)
            labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class SparseAssistantTrainer(Trainer):
    """Mathematically equivalent Cross-Entropy that projects lm_head ONLY on non-masked tokens.

    Qwen3's 151,936-token vocab materializes ~2.4 GiB of fp32 logits on a 4,000-token sequence
    even when 90% of labels are -100. Projecting lm_head solely on the ~400 supervised assistant
    positions cuts logit VRAM by ~10x and speeds up QLoRA on RTX 3060 12GB.
    """

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        labels = inputs["labels"]
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        unwrapped = model.get_base_model() if hasattr(model, "get_base_model") else model
        backbone_out = unwrapped.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden_states = backbone_out.last_hidden_state[:, :-1, :]
        shift_labels = labels[:, 1:]
        active_mask = shift_labels != -100

        active_hidden = hidden_states[active_mask]
        active_labels = shift_labels[active_mask]
        active_logits = unwrapped.lm_head(active_hidden).float()
        if num_items_in_batch is not None:
            denom = (
                num_items_in_batch.to(active_logits.device)
                if isinstance(num_items_in_batch, torch.Tensor)
                else float(num_items_in_batch)
            )
            loss = F.cross_entropy(active_logits, active_labels, reduction="sum") / denom
        else:
            loss = F.cross_entropy(active_logits, active_labels, reduction="mean")
        return (loss, {"loss": loss.detach()}) if return_outputs else loss

    def prediction_step(
        self,
        model: Any,
        inputs: dict[str, torch.Tensor],
        prediction_loss_only: bool,
        ignore_keys: list[str] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad(), self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs, return_outputs=False)
        return (loss.detach(), None, None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Qwen3-4B QLoRA SFT with assistant-only loss.")
    parser.add_argument("--config", default="configs/eval_config.yaml")
    parser.add_argument("--train-file", default="data/train_oracle_sft.jsonl")
    parser.add_argument("--extra-train-file", default="", help="Optional Exp-03 corrected failure samples JSONL")
    parser.add_argument("--val-file", default="data/val_oracle_sft.jsonl")
    parser.add_argument("--output-dir", default="outputs/sft_train")
    parser.add_argument("--adapter-dir", default="adapters/qwen3-4b-sft")
    parser.add_argument("--epochs", type=float, default=1.5)
    parser.add_argument("--eval-steps", type=int, default=25)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq-length", type=int, default=5120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_eval_config(args.config)
    out_dir = Path(args.output_dir)
    adapter_dir = Path(args.adapter_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    train_records = _load_jsonl(Path(args.train_file))
    if args.extra_train_file and Path(args.extra_train_file).exists():
        extra = _load_jsonl(Path(args.extra_train_file))
        print(f"[train_sft] Adding {len(extra)} extra failure-corrected samples from {args.extra_train_file}")
        train_records.extend(extra)
    val_records = _load_jsonl(Path(args.val_file))
    print(f"[train_sft] Loaded train={len(train_records)}, val={len(val_records)}")

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_dir, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_examples = [
        build_assistant_masked_example(tokenizer, rec["messages"], args.max_seq_length)
        for rec in train_records
    ]
    val_examples = [
        build_assistant_masked_example(tokenizer, rec["messages"], args.max_seq_length)
        for rec in val_records
    ]

    lengths = [len(e["input_ids"]) for e in train_examples]
    sup_counts = [sum(1 for x in e["labels"] if x != -100) for e in train_examples]
    assert min(sup_counts) > 0, "Found training example with zero supervised assistant tokens!"
    print(
        f"[train_sft] Token stats: min={min(lengths)}, avg={sum(lengths)/len(lengths):.1f}, "
        f"max={max(lengths)} | supervised assistant tokens avg={sum(sup_counts)/len(sup_counts):.1f}"
    )

    # Sanity-check decoded supervised tokens on sample 0
    sample0_sup = [tok for tok in train_examples[0]["labels"] if tok != -100]
    print(f"[train_sft] Sample-0 supervised preview:\n{tokenizer.decode(sample0_sup)[:300]}\n---", flush=True)

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model_dir,
        quantization_config=quant_config,
        device_map="auto",
        dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    steps_per_epoch = math.ceil(len(train_examples) / args.grad_accum)
    total_steps = max(1, int(steps_per_epoch * args.epochs))
    warmup_steps = max(1, int(total_steps * 0.08))
    print(
        f"[train_sft] Effective batch={args.grad_accum}, ~{steps_per_epoch} steps/epoch, "
        f"epochs={args.epochs}, warmup_steps={warmup_steps}"
    )

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        bf16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
    )

    collator = PadDataCollator(tokenizer.pad_token_id)
    trainer = SparseAssistantTrainer(
        model=model,
        args=training_args,
        train_dataset=AssistantSFTDataset(train_examples),
        eval_dataset=AssistantSFTDataset(val_examples),
        data_collator=collator,
    )

    # Preflight 1-sample eval check before training starts (catches eval/prediction_step bugs in 2s!)
    pre_loss, _, _ = trainer.prediction_step(
        model, collator([val_examples[0]]), prediction_loss_only=True
    )
    print(f"[train_sft] Preflight val prediction_step OK! sample0_val_loss={float(pre_loss):.4f}", flush=True)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    train_result = trainer.train()
    elapsed_s = round(time.perf_counter() - t0, 2)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    # Save best LoRA adapter directly into ./adapters/qwen3-4b-sft
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    summary = {
        "base_model": cfg.base_model_dir,
        "train_samples": len(train_examples),
        "val_samples": len(val_examples),
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lr": args.lr,
        "epochs": args.epochs,
        "grad_accum": args.grad_accum,
        "max_seq_length": args.max_seq_length,
        "train_token_max": max(lengths),
        "train_token_avg": round(sum(lengths) / len(lengths), 1),
        "elapsed_sec": elapsed_s,
        "peak_vram_mb": peak_vram_mb,
        "train_loss": round(float(train_result.training_loss), 4),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric_eval_loss": round(float(trainer.state.best_metric), 4)
        if trainer.state.best_metric is not None
        else None,
        "log_history": trainer.state.log_history,
        "adapter_dir": str(adapter_dir),
    }
    summary_path = out_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[train_sft] DONE in {elapsed_s}s | peak_vram={peak_vram_mb} MiB | best_eval_loss={summary['best_metric_eval_loss']}")
    print(f"[train_sft] Saved best LoRA adapter -> {adapter_dir}")
    print(f"[train_sft] Saved training summary -> {summary_path}")


if __name__ == "__main__":
    main()
