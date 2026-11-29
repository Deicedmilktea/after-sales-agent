"""Memory-exact Step-DPO + RPO (NLL Anchor) QLoRA trainer for single-GPU RTX 3060 12GB.

Key engineering designs:
  1. Initializes directly from the trained SFT LoRA adapter (./adapters/qwen3-4b-sft) without
     ever overwriting it; exports aligned weights to ./adapters/qwen3-4b-dpo.
  2. Precomputes exact frozen reference log-probs once under torch.inference_mode() so only ONE
     4-bit model copy sits in VRAM during training (zero dual-model VRAM overhead).
  3. Uses Sparse Assistant-Only LM Head projection (only on the ~40-200 completion tokens of the
     divergence turn, cutting 151,936-vocab logit memory by >20x).
  4. Uses mathematically exact split-backward DPO + RPO loss:
        L = -log sigmoid(beta * [(log pi(yw) - log ref(yw)) - (log pi(yl) - log ref(yl))])
            + rpo_alpha * NLL_mean(yw)
     keeping strictly ONE sequence's activations in VRAM at any instant (~7.0 GiB peak on 3060).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

from aftersales_agent.agent.config import load_eval_config
from aftersales_agent.tools.schemas import TOOL_DEFINITIONS


def build_step_dpo_tokenized_pair(
    tokenizer: Any,
    prefix_messages: list[dict[str, Any]],
    chosen_msg: dict[str, Any],
    rejected_msg: dict[str, Any],
    max_seq_length: int,
) -> dict[str, list[int]] | None:
    """Tokenize (prefix + chosen) and (prefix + rejected), masking all prefix tokens with -100."""
    prefix_text = tokenizer.apply_chat_template(
        prefix_messages,
        tools=TOOL_DEFINITIONS,
        tokenize=False,
        add_generation_prompt=True,
    )
    chosen_text = tokenizer.apply_chat_template(
        [*prefix_messages, chosen_msg],
        tools=TOOL_DEFINITIONS,
        tokenize=False,
        add_generation_prompt=False,
    )
    rejected_text = tokenizer.apply_chat_template(
        [*prefix_messages, rejected_msg],
        tools=TOOL_DEFINITIONS,
        tokenize=False,
        add_generation_prompt=False,
    )
    prefix_ids: list[int] = tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
    chosen_ids: list[int] = tokenizer(chosen_text, add_special_tokens=False)["input_ids"]
    rejected_ids: list[int] = tokenizer(rejected_text, add_special_tokens=False)["input_ids"]

    p_len = len(prefix_ids)
    if len(chosen_ids) > max_seq_length or len(rejected_ids) > max_seq_length:
        return None
    if len(chosen_ids) <= p_len + 1 or len(rejected_ids) <= p_len + 1:
        return None

    chosen_labels = [-100] * p_len + chosen_ids[p_len:]
    rejected_labels = [-100] * p_len + rejected_ids[p_len:]
    return {
        "chosen_input_ids": chosen_ids,
        "chosen_labels": chosen_labels,
        "rejected_input_ids": rejected_ids,
        "rejected_labels": rejected_labels,
    }


def sparse_completion_logp(
    model: Any,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact sum log-prob and mean NLL strictly on unmasked assistant completion tokens."""
    unwrapped = model.get_base_model() if hasattr(model, "get_base_model") else model
    attention_mask = torch.ones_like(input_ids)
    backbone_out = unwrapped.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )
    hidden = backbone_out.last_hidden_state[:, :-1, :]
    shift_labels = labels[:, 1:]
    active_mask = shift_labels != -100
    active_hidden = hidden[active_mask]
    active_labels = shift_labels[active_mask]
    active_logits = unwrapped.lm_head(active_hidden).float()
    per_token_nll = F.cross_entropy(active_logits, active_labels, reduction="none")
    sum_logp = -per_token_nll.sum()
    mean_nll = per_token_nll.mean()
    return sum_logp, mean_nll


def compute_dpo_split_weight(
    pi_logp_w_det: torch.Tensor,
    pi_logp_l_det: torch.Tensor,
    ref_logp_w: float,
    ref_logp_l: float,
    beta: float,
) -> tuple[torch.Tensor, float, float, float]:
    """Compute exact detached gradient scalar w = beta * sigmoid(-m) and telemetry metrics."""
    reward_w = beta * (pi_logp_w_det - ref_logp_w)
    reward_l = beta * (pi_logp_l_det - ref_logp_l)
    margin = reward_w - reward_l
    dpo_loss_val = float(-F.logsigmoid(margin).item())
    grad_weight = beta * torch.sigmoid(-margin)
    return grad_weight, dpo_loss_val, float(reward_w.item()), float(reward_l.item())


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Step-DPO + RPO QLoRA adapter on RTX 3060.")
    parser.add_argument("--config", default="configs/eval_config.yaml")
    parser.add_argument("--pairs-file", default="data/step_dpo_pairs.jsonl")
    parser.add_argument("--init-adapter", default="adapters/qwen3-4b-sft")
    parser.add_argument("--output-dir", default="outputs/dpo_train")
    parser.add_argument("--adapter-dir", default="adapters/qwen3-4b-dpo")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--rpo-alpha", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq-length", type=int, default=5120)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = load_eval_config(args.config)
    out_dir = Path(args.output_dir)
    adapter_dir = Path(args.adapter_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    raw_pairs = [
        json.loads(line)
        for line in Path(args.pairs_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not raw_pairs:
        raise RuntimeError(f"No Step-DPO pairs found in {args.pairs_file}!")

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_dir, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenized_pairs: list[dict[str, Any]] = []
    skipped = 0
    for p in raw_pairs:
        tok = build_step_dpo_tokenized_pair(
            tokenizer,
            p["prefix_messages"],
            p["chosen"],
            p["rejected"],
            args.max_seq_length,
        )
        if tok is None:
            skipped += 1
            continue
        tok["case_id"] = p["case_id"]
        tok["pair_type"] = p["pair_type"]
        tokenized_pairs.append(tok)

    print(
        f"[train_dpo] Tokenized {len(tokenized_pairs)} Step-DPO pairs (skipped={skipped}). "
        f"Avg chosen_len={sum(len(x['chosen_input_ids']) for x in tokenized_pairs)/len(tokenized_pairs):.1f}",
        flush=True,
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model_dir,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
        trust_remote_code=False,
    )
    base_model.config.use_cache = False
    model = PeftModel.from_pretrained(base_model, str(args.init_adapter), is_trainable=True)
    device = next(model.parameters()).device

    # ------------------------------------------------------------------
    # Stage 1: Precompute frozen reference log-probs once (zero VRAM overhead during training)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    model.eval()
    ref_logps: list[tuple[float, float]] = []
    with torch.inference_mode():
        for tok in tokenized_pairs:
            cw_ids = torch.tensor([tok["chosen_input_ids"]], dtype=torch.long, device=device)
            cw_lbl = torch.tensor([tok["chosen_labels"]], dtype=torch.long, device=device)
            rj_ids = torch.tensor([tok["rejected_input_ids"]], dtype=torch.long, device=device)
            rj_lbl = torch.tensor([tok["rejected_labels"]], dtype=torch.long, device=device)
            ref_w, _ = sparse_completion_logp(model, cw_ids, cw_lbl)
            ref_l, _ = sparse_completion_logp(model, rj_ids, rj_lbl)
            ref_logps.append((float(ref_w.item()), float(ref_l.item())))
    print(
        f"[train_dpo] Precomputed {len(ref_logps)} frozen SFT reference log-probs in "
        f"{time.perf_counter() - t0:.1f}s (VRAM={torch.cuda.max_memory_allocated()/1024**2:.1f} MiB)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 2: Step-DPO + RPO Training with 1-sequence split-backward
    # ------------------------------------------------------------------
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    import bitsandbytes as bnb

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=args.lr, weight_decay=0.01)

    total_micro_steps = len(tokenized_pairs) * args.epochs
    total_opt_steps = max(1, math.ceil(total_micro_steps / args.grad_accum))
    warmup_steps = max(1, int(total_opt_steps * 0.1))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    print(
        f"[train_dpo] Starting Step-DPO: pairs={len(tokenized_pairs)}, epochs={args.epochs}, "
        f"grad_accum={args.grad_accum}, opt_steps={total_opt_steps}, lr={args.lr}, "
        f"beta={args.beta}, rpo_alpha={args.rpo_alpha}",
        flush=True,
    )

    indices = list(range(len(tokenized_pairs)))
    step_logs: list[dict[str, Any]] = []
    opt_step = 0
    accum_counter = 0
    acc_dpo, acc_nll, acc_rw, acc_rl, acc_hits = 0.0, 0.0, 0.0, 0.0, 0

    t_train = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, args.epochs + 1):
        random.Random(args.seed + epoch).shuffle(indices)
        for pair_idx in indices:
            tok = tokenized_pairs[pair_idx]
            ref_w, ref_l = ref_logps[pair_idx]
            cw_ids = torch.tensor([tok["chosen_input_ids"]], dtype=torch.long, device=device)
            cw_lbl = torch.tensor([tok["chosen_labels"]], dtype=torch.long, device=device)
            rj_ids = torch.tensor([tok["rejected_input_ids"]], dtype=torch.long, device=device)
            rj_lbl = torch.tensor([tok["rejected_labels"]], dtype=torch.long, device=device)

            # 1) Fast no_grad forward on rejected to obtain exact detached margin
            with torch.no_grad():
                pi_l_det, _ = sparse_completion_logp(model, rj_ids, rj_lbl)

            # 2) Forward + backward on chosen ONLY (frees activations before rejected!)
            pi_w, nll_w = sparse_completion_logp(model, cw_ids, cw_lbl)
            grad_w, dpo_loss_val, rw_val, rl_val = compute_dpo_split_weight(
                pi_w.detach(), pi_l_det, ref_w, ref_l, args.beta
            )
            chosen_obj = (-grad_w * pi_w + args.rpo_alpha * nll_w) / args.grad_accum
            chosen_obj.backward()
            nll_val = float(nll_w.detach().item())
            del pi_w, nll_w, chosen_obj

            # 3) Forward + backward on rejected ONLY
            pi_l, _ = sparse_completion_logp(model, rj_ids, rj_lbl)
            rejected_obj = (grad_w * pi_l) / args.grad_accum
            rejected_obj.backward()
            del pi_l, rejected_obj

            accum_counter += 1
            acc_dpo += dpo_loss_val
            acc_nll += nll_val
            acc_rw += rw_val
            acc_rl += rl_val
            if rw_val > rl_val:
                acc_hits += 1

            is_last = epoch == args.epochs and pair_idx == indices[-1]
            if accum_counter >= args.grad_accum or is_last:
                # Rescale if final partial accumulation batch
                if accum_counter < args.grad_accum:
                    scale = args.grad_accum / accum_counter
                    for p in trainable_params:
                        if p.grad is not None:
                            p.grad.mul_(scale)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                log_entry = {
                    "step": opt_step,
                    "epoch": epoch,
                    "dpo_loss": round(acc_dpo / accum_counter, 4),
                    "nll_loss": round(acc_nll / accum_counter, 4),
                    "reward_chosen": round(acc_rw / accum_counter, 4),
                    "reward_rejected": round(acc_rl / accum_counter, 4),
                    "reward_margin": round((acc_rw - acc_rl) / accum_counter, 4),
                    "reward_acc": round(acc_hits / accum_counter, 4),
                    "grad_norm": round(grad_norm, 4),
                    "lr": round(scheduler.get_last_lr()[0], 8),
                }
                step_logs.append(log_entry)
                print(
                    f"  [Step {opt_step}/{total_opt_steps} ep={epoch}] "
                    f"dpo={log_entry['dpo_loss']:.4f} nll={log_entry['nll_loss']:.4f} "
                    f"margin={log_entry['reward_margin']:+.4f} acc={log_entry['reward_acc']:.2f} "
                    f"gnorm={log_entry['grad_norm']:.3f}",
                    flush=True,
                )
                accum_counter = 0
                acc_dpo = acc_nll = acc_rw = acc_rl = 0.0
                acc_hits = 0

    train_wall = time.perf_counter() - t_train
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0

    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    summary = {
        "init_adapter": str(args.init_adapter),
        "exported_adapter": str(adapter_dir),
        "num_pairs": len(tokenized_pairs),
        "skipped_pairs": skipped,
        "epochs": args.epochs,
        "opt_steps": opt_step,
        "beta": args.beta,
        "rpo_alpha": args.rpo_alpha,
        "lr": args.lr,
        "train_wall_sec": round(train_wall, 1),
        "peak_vram_mb": peak_vram_mb,
        "final_step": step_logs[-1] if step_logs else None,
        "step_logs": step_logs,
    }
    (out_dir / "dpo_train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n=== Step-DPO Training Complete ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "step_logs"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
