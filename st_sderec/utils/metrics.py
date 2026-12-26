"""Evaluation metrics used in the paper (Section 3.1.3).

Ranking: HR@K, NDCG@K, Recall@K with K in {10, 20}.
Trajectory fidelity (watch-time): MAE and XAUC.
"""

from __future__ import annotations

from typing import Dict, Iterable, Sequence

import numpy as np
import torch


def compute_ranking_metrics(
    scores: torch.Tensor,
    targets: torch.Tensor,
    ks: Sequence[int] = (10, 20),
    prefix: str = "",
) -> Dict[str, float]:
    """Compute HR@K / NDCG@K / Recall@K for single-target next-item prediction.

    Args:
        scores: [B, I] score matrix over all candidate items.
        targets: [B] ground-truth item ids.
        ks: cut-off positions.
        prefix: optional key prefix (e.g. ``"val/"``).

    Returns:
        Dictionary with keys such as ``HR@10``, ``NDCG@10``, ``Recall@20``.
    """
    scores = scores.detach().float()
    targets = targets.detach().long()
    if scores.dim() != 2:
        raise ValueError("scores must be a 2-D tensor [batch, num_items]")

    num_items = scores.size(1)
    # Rank of the target item (0-based), counting strictly greater scores first.
    target_scores = scores.gather(1, targets.view(-1, 1))  # [B, 1]
    ranks = (scores > target_scores).sum(dim=1)  # [B]

    metrics: Dict[str, float] = {}
    for k in ks:
        hit = (ranks < k).float()
        ndcg = torch.where(ranks < k, 1.0 / torch.log2(ranks.float() + 2.0), torch.zeros_like(hit))
        metrics[f"{prefix}HR@{k}"] = float(hit.mean().item())
        metrics[f"{prefix}NDCG@{k}"] = float(ndcg.mean().item())
        # Single relevant item per user: Recall@K == HR@K.
        metrics[f"{prefix}Recall@{k}"] = float(hit.mean().item())
    return metrics


def compute_mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = pred.detach().float().view(-1)
    target = target.detach().float().view(-1)
    return float(torch.abs(pred - target).mean().item())


def compute_xauc(
    pred: np.ndarray | torch.Tensor,
    target: np.ndarray | torch.Tensor,
    num_pairs: int = 200_000,
    seed: int = 0,
) -> float:
    """Cross-AUC (XAUC): pairwise concordance between predicted intensity and ground truth.

    For random pairs (i, j) with distinct ground-truth watch time, XAUC is the fraction
    of pairs for which the predicted interest intensity orders them consistently.
    Ties in prediction count as 0.5.
    """
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    n = pred.shape[0]
    if n < 2:
        return 0.0

    rng = np.random.RandomState(seed)
    idx_i = rng.randint(0, n, size=num_pairs)
    idx_j = rng.randint(0, n, size=num_pairs)
    valid = target[idx_i] != target[idx_j]
    if valid.sum() == 0:
        return 0.0
    idx_i, idx_j = idx_i[valid], idx_j[valid]

    diff_t = target[idx_i] - target[idx_j]
    diff_p = pred[idx_i] - pred[idx_j]
    concordant = (diff_p * diff_t) > 0
    ties = diff_p == 0
    return float((concordant.astype(np.float64) + 0.5 * ties.astype(np.float64)).mean())


def merge_metrics(metric_dicts: Iterable[Dict[str, float]]) -> Dict[str, float]:
    """Average a list of metric dictionaries key-wise."""
    acc: Dict[str, float] = {}
    count = 0
    for d in metric_dicts:
        count += 1
        for k, v in d.items():
            acc[k] = acc.get(k, 0.0) + float(v)
    if count == 0:
        return {}
    return {k: v / count for k, v in acc.items()}
