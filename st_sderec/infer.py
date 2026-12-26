"""Demo of the coarse-to-fine online inference pipeline (Section 2.5).

Loads a trained checkpoint and an offline base-state cache, applies the online
fine-scale correction to a few test requests, and performs distribution-aware
two-stage retrieval (Eq. 16-17).

Example::

    python -m st_sderec.infer --config configs/kuairec.yaml \
        --checkpoint outputs/kuairec/best.pt \
        --base_cache outputs/kuairec/base_states.pt --num_users 5
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .config import load_config
from .engine import build_data, build_model, make_loader, move_batch
from .models.inference import online_correct
from .models.retrieval import DistributionAwareRetriever
from .utils.seed import resolve_device, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Coarse-to-fine inference demo")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--base_cache", type=str, required=True)
    parser.add_argument("--num_users", type=int, default=5)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--stochastic", action="store_true", help="Sample diffusion noise online")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "hnsw", "faiss", "exact"])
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
    base_cache = torch.load(args.base_cache, map_location="cpu", weights_only=False)

    loader = make_loader(data, "test", cfg)
    batch = next(iter(loader))
    batch = {k: v[: args.num_users] for k, v in batch.items()}
    batch = move_batch(batch, device)

    corrected = online_correct(model, batch, base_cache, device, deterministic=not args.stochastic)
    mu, sigma_diag = corrected["mu"], corrected["sigma_diag"]

    item_embeddings = model.encoder.item_embedding.weight.detach().cpu().numpy()
    retriever = DistributionAwareRetriever(
        item_embeddings,
        top_k_candidates=int(cfg["model"]["retrieval"]["top_k_candidates"]),
        lambda_explore=float(cfg["model"].get("lambda_explore", 0.1)),
        backend=args.backend if cfg["model"]["retrieval"].get("use_ann", True) else "exact",
    )
    top_idx, top_scores = retriever.retrieve(mu, sigma_diag, top_k=args.top_k)

    results = []
    for b in range(mu.shape[0]):
        results.append(
            {
                "user_id": int(batch["user_id"][b].item()),
                "request_time": float(batch["target_time"][b].item()),
                "top_k_items": [int(i) for i in top_idx[b].tolist()],
                "top_k_scores": [float(s) for s in top_scores[b].tolist()],
                "retriever_backend": retriever.index.backend,
            }
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
