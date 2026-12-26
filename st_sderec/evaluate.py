"""Evaluation entry point: ranking metrics (HR/NDCG/Recall@K) and watch-time fidelity.

Example::

    python -m st_sderec.evaluate --config configs/kuairec.yaml \
        --checkpoint outputs/kuairec/best.pt --split test
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from .config import load_config
from .engine import build_data, build_model, evaluate_loader, make_loader
from .utils.seed import resolve_device, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate ST-SDERec")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--set", dest="overrides", nargs="*", action="extend", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    set_seed(int(cfg["experiment"]["seed"]))
    device = resolve_device(cfg["experiment"].get("device", "auto"))

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    # Allow evaluation overrides of model/data while restoring trained weights.
    data = build_data(cfg)
    model = build_model(cfg, data, device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    loader = make_loader(data, args.split, cfg)
    compute_watch = bool(data.has_watch_time and model.use_watch_time_head)
    lam = float(cfg["model"].get("lambda_explore", 0.1))
    metrics = evaluate_loader(
        model, loader, device,
        lambda_explore=lam,
        compute_watch_time=compute_watch,
        prefix=f"{args.split}/",
    )
    print(json.dumps(metrics, indent=2))
    out_dir = os.path.dirname(args.checkpoint) or "."
    out_path = os.path.join(out_dir, f"{args.split}_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[evaluate] saved {out_path}")


if __name__ == "__main__":
    main()
