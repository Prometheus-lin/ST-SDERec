"""Shared builders and evaluation loops used by train/evaluate/infer scripts."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data.dataset import SequentialDataset, UnifiedData, collate_fn
from .models.st_sderec import STSDERec
from .utils.metrics import compute_mae, compute_ranking_metrics, compute_xauc


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def build_data(cfg: Dict) -> UnifiedData:
    return UnifiedData(cfg["data"]["processed_dir"], cfg["data"]["dataset"])


def build_model(cfg: Dict, data: UnifiedData, device: torch.device) -> STSDERec:
    meta = {
        "num_users": data.num_users,
        "num_items": data.num_items,
        "num_modalities": data.num_modalities,
        "num_categories": data.num_categories,
        "has_social": data.has_social,
        "has_watch_time": data.has_watch_time,
    }
    model = STSDERec(cfg, meta).to(device)
    model.set_item_categories(torch.from_numpy(data.item_categories))
    model.set_social_adj(data.build_social_adjacency() if data.has_social else None)
    return model


def make_loader(data: UnifiedData, split: str, cfg: Dict) -> DataLoader:
    ds = SequentialDataset(data, split=split, max_seq_len=int(cfg["data"]["max_seq_len"]))
    return DataLoader(
        ds,
        batch_size=int(cfg["optim"]["batch_size"]),
        shuffle=(split == "train"),
        collate_fn=collate_fn,
        num_workers=int(cfg["optim"].get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


@torch.no_grad()
def evaluate_loader(
    model: STSDERec,
    loader: DataLoader,
    device: torch.device,
    lambda_explore: Optional[float] = None,
    compute_watch_time: bool = False,
    prefix: str = "",
) -> Dict[str, float]:
    """Evaluate ranking metrics (and optionally watch-time fidelity) on a dataloader."""
    model.eval()
    total = 0
    weighted: Dict[str, float] = {}
    watch_preds, watch_targets = [], []

    for batch in loader:
        batch = move_batch(batch, device)
        B = batch["user_id"].shape[0]
        pred = model.predict_state(batch, stochastic=False)
        scores = model.score_all_items(pred["mu"], pred["sigma_diag"], lambda_explore=lambda_explore)
        batch_metrics = compute_ranking_metrics(scores, batch["target_item"], ks=(10, 20), prefix=prefix)
        for k, v in batch_metrics.items():
            weighted[k] = weighted.get(k, 0.0) + v * B
        total += B

        if compute_watch_time and model.use_watch_time_head:
            target_watch = batch["target_watch_time"].float()
            valid = target_watch >= 0
            if valid.any():
                wt_pred = model.predict_watch_time(pred["mu"], batch["target_item"])
                watch_preds.append(wt_pred[valid].cpu().numpy())
                watch_targets.append(target_watch[valid].cpu().numpy())

    metrics = {k: v / max(total, 1) for k, v in weighted.items()}
    if watch_preds:
        preds = np.concatenate(watch_preds)
        targets = np.concatenate(watch_targets)
        metrics[f"{prefix}MAE"] = compute_mae(torch.from_numpy(preds), torch.from_numpy(targets))
        metrics[f"{prefix}XAUC"] = compute_xauc(preds, targets)
    return metrics
