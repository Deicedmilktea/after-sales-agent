"""Download base model from ModelScope into ./models/ with integrity verification."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from modelscope import snapshot_download


def download_model(model_id: str, local_dir: Path) -> Path:
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download_model] Downloading {model_id} from ModelScope -> {local_dir} ...")
    resolved = snapshot_download(
        model_id=model_id,
        local_dir=str(local_dir),
    )
    resolved_path = Path(resolved)

    required = ["config.json", "tokenizer_config.json"]
    missing = [name for name in required if not (resolved_path / name).exists()]
    safetensors = sorted(resolved_path.glob("*.safetensors"))
    if missing or not safetensors:
        raise RuntimeError(
            f"Model integrity check failed in {resolved_path}: "
            f"missing={missing}, safetensors_count={len(safetensors)}"
        )

    total_bytes = sum(f.stat().st_size for f in resolved_path.rglob("*") if f.is_file())
    print(
        f"[download_model] OK: {len(safetensors)} safetensors shards, "
        f"total size = {total_bytes / (1024**3):.2f} GiB at {resolved_path}"
    )
    return resolved_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download local base LLM from ModelScope.")
    parser.add_argument(
        "--model-id",
        default=os.getenv("MODEL_ID", "Qwen/Qwen3-4B-Instruct-2507"),
        help="ModelScope model ID (default: Qwen/Qwen3-4B-Instruct-2507)",
    )
    parser.add_argument(
        "--local-dir",
        default=os.getenv("LOCAL_MODEL_DIR", "./models/Qwen3-4B-Instruct-2507"),
        help="Target local directory relative to repo root",
    )
    args = parser.parse_args()
    download_model(args.model_id, Path(args.local_dir))


if __name__ == "__main__":
    main()
