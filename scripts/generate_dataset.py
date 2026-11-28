"""Generate the 700-case anti-leakage dataset (train=250 / val=50 / test=400) & verify Oracle 100%."""

from __future__ import annotations

import argparse
import json

from aftersales_agent.data import generate_all_splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate anti-leakage 700-case dataset & Oracle SFT.")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--config", default="configs/eval_config.yaml")
    args = parser.parse_args()

    manifest = generate_all_splits(out_dir=args.out_dir, config_path=args.config)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
