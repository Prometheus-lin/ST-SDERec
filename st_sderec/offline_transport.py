"""Offline coarse-scale base transport (Eq. 14, Section 2.5.1).

Pre-computes deterministic RK4 drift trajectories over a coarse time grid for every
user and caches them in a key-value file used by online inference.

Example::

    python -m st_sderec.offline_transport --config configs/kuairec.yaml \
        --checkpoint outputs/kuairec/best.pt --out outputs/kuairec/base_states.pt
"""

from __future__ import annotations

import argparse
import os

import torch

from .config import load_config
from .engine import build_data, build_model
from .models.inference import build_base_states
from .utils.seed import resolve_device, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Build offline base-state cache")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--grid_hours", type=float, nargs="+",
                        default=[0.0, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 48.0])
    parser.add_argument("--rk4_steps", type=int, default=8)
    parser.add_argument("--set", dest="overrides", nargs="*", action="extend", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    set_seed(int(cfg["experiment"]["seed"]))
    device = resolve_device(cfg["experiment"].get("device", "auto"))

    data = build_data(cfg)
    model = build_model(cfg, data, device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()

    cache = build_base_states(
        model, data, device,
        max_seq_len=int(cfg["data"]["max_seq_len"]),
        grid_hours=args.grid_hours,
        rk4_steps=args.rk4_steps,
    )
    out_path = args.out or os.path.join(cfg["experiment"]["output_dir"], cfg["data"]["dataset"], "base_states.pt")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(cache, out_path)
    print(f"[offline_transport] cached base states for {len(cache['user_ids'])} users at {out_path}")


if __name__ == "__main__":
    main()
