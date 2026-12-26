"""Generative-discriminative co-optimization objectives (Section 2.4.1, Eq. 9-13)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def score_matching_loss(
    eps: torch.Tensor,
    eps_pred: torch.Tensor,
    sigma_t: torch.Tensor,
) -> torch.Tensor:
    """Continuous-time denoising score matching (Eq. 9).

    ``L_gen = E[ lambda(t) * || eps - eps_theta(X_u(t), t, C_u(t)) ||^2 ]``
    with weighting ``lambda(t) = 1 / sigma(t)^2``.
    """
    lambda_t = 1.0 / sigma_t.clamp_min(1e-6).pow(2)
    per_sample = (eps - eps_pred).pow(2).mean(dim=-1)
    return (lambda_t * per_sample).mean()


def info_nce_loss(
    pred_state: torch.Tensor,
    item_embeddings: torch.Tensor,
    temperature: float = 0.2,
) -> torch.Tensor:
    """Time-aware ranking InfoNCE (Eq. 10) with in-batch negatives.

    ``pred_state``: [B, d] predicted user state ``X_hat_u(t_next)``.
    ``item_embeddings``: [B, d] ground-truth positive item embeddings ``E_i^+``;
    all other rows in the batch act as negatives ``E_j^-``.
    """
    pred_n = F.normalize(pred_state, dim=-1)
    item_n = F.normalize(item_embeddings, dim=-1)
    logits = pred_n @ item_n.t() / max(temperature, 1e-6)
    labels = torch.arange(pred_state.shape[0], device=pred_state.device)
    return F.cross_entropy(logits, labels)


def consistency_loss(
    x_sampled: torch.Tensor,
    e_pos: torch.Tensor,
    margin: float = 0.5,
) -> torch.Tensor:
    """Consistency regularization (Eq. 11): ``max(0, gamma - sim(X_sampled(T), E_i^+))``."""
    sim = F.cosine_similarity(x_sampled, e_pos, dim=-1)
    return F.relu(margin - sim).mean()


class UncertaintyWeighting(nn.Module):
    """Homoscedastic uncertainty-based loss weighting (Eq. 13).

    ``L = 1/(2 sigma_gen^2) L_gen + 1/(2 sigma_disc^2) L_disc + log(sigma_gen sigma_disc)``
    with learnable ``log sigma`` parameters.
    """

    def __init__(self, init_log_sigma_gen: float = 0.0, init_log_sigma_disc: float = 0.0) -> None:
        super().__init__()
        self.log_sigma_gen = nn.Parameter(torch.tensor(float(init_log_sigma_gen)))
        self.log_sigma_disc = nn.Parameter(torch.tensor(float(init_log_sigma_disc)))

    def forward(self, loss_gen: torch.Tensor, loss_disc: torch.Tensor):
        w_gen = torch.exp(-2.0 * self.log_sigma_gen)
        w_disc = torch.exp(-2.0 * self.log_sigma_disc)
        weighted_gen = 0.5 * w_gen * loss_gen
        weighted_disc = 0.5 * w_disc * loss_disc
        regularization = self.log_sigma_gen + self.log_sigma_disc
        return weighted_gen, weighted_disc, regularization, w_gen.detach(), w_disc.detach()
