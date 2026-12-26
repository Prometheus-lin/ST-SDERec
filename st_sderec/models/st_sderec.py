"""ST-SDERec: full model with generative-discriminative co-optimization (Section 2.4)."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..losses import consistency_loss, info_nce_loss, score_matching_loss
from .hypergraph import MultiGranularityHypergraphEncoder
from .sde import (
    IntentAwareDrift,
    UncertaintyAwareDiffusion,
    drift_rollout,
    stochastic_rollout,
)


class STSDERec(nn.Module):
    """Spatio-Temporal Stochastic Differential Equation Recommender."""

    def __init__(self, cfg: Dict, meta: Dict) -> None:
        super().__init__()
        mcfg = dict(cfg["model"])
        # Temporal window hyperparameters live in the data section of the config.
        for key in ("micro_window_min", "meso_window_hours", "macro_window_days",
                    "meso_top_k_items", "num_meso_clusters"):
            if key in cfg["data"]:
                mcfg[key] = cfg["data"][key]
        self.cfg = cfg
        self.mcfg = mcfg
        d = int(mcfg["embed_dim"])
        hidden = int(mcfg["hidden_dim"])
        self.d = d
        self.dt_min = float(mcfg["dt_min_hours"])
        self.dt_max = float(mcfg["dt_max_hours"])
        self.temperature = float(mcfg["temperature"])
        self.margin = float(mcfg["consistency_margin"])
        self.disc_steps = int(mcfg["disc_steps"])
        self.gen_steps = int(mcfg.get("gen_steps", 2))
        self.cons_steps = int(mcfg["train_steps"])
        self.lambda_explore = float(mcfg.get("lambda_explore", 0.1))

        self.encoder = MultiGranularityHypergraphEncoder(
            mcfg,
            num_users=int(meta["num_users"]),
            num_items=int(meta["num_items"]),
            num_modalities=int(meta.get("num_modalities", 4)),
        )
        self.drift = IntentAwareDrift(
            d, hidden,
            time_dim=int(mcfg.get("time_dim", 32)),
            t_max=self.dt_max,
            dropout=float(mcfg.get("dropout", 0.1)),
        )
        self.diffusion = UncertaintyAwareDiffusion(
            d,
            sigma_base=float(mcfg["noise_scale"]),
            t_max=self.dt_max,
            learnable_time_modulation=bool(mcfg.get("sigma_learnable", False)),
        )
        self.use_watch_time_head = bool(cfg["loss"].get("use_watch_time_head", False))
        if self.use_watch_time_head:
            self.duration_head = nn.Sequential(
                nn.Linear(2 * d, hidden), nn.GELU(), nn.Linear(hidden, 1)
            )

        self.register_buffer("item_categories", torch.zeros(0, dtype=torch.long))
        self.social_adj: Optional[Dict] = None

    # ------------------------------------------------------------------ #
    # Setup helpers
    # ------------------------------------------------------------------ #
    def set_item_categories(self, item_categories: torch.Tensor) -> None:
        self.item_categories = item_categories.long()

    def set_social_adj(self, social_adj: Optional[Dict]) -> None:
        self.social_adj = social_adj

    # ------------------------------------------------------------------ #
    # Encoder & SDE closures
    # ------------------------------------------------------------------ #
    def encode(self, batch: Dict[str, torch.Tensor], ref_time: Optional[torch.Tensor] = None) -> Dict:
        return self.encoder(batch, self.item_categories, self.social_adj, ref_time=ref_time)

    def _drift_fn(self, enc: Dict):
        context = enc["context"]
        c_micro = enc["z_micro"]
        c_macro = enc["z_macro"]

        def fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return self.drift(x, t, context, c_micro, c_macro)["drift"]

        return fn

    def _diffusion_fn(self, enc: Dict):
        def fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            uncert = self.encoder.uncertainty_features(x, enc)
            return self.diffusion(uncert, t)["g_diag"]

        return fn

    def _clipped_horizon(self, delta_hours: torch.Tensor) -> torch.Tensor:
        return delta_hours.float().clamp(self.dt_min, self.dt_max)

    # ------------------------------------------------------------------ #
    # Training objectives (Eq. 9-11)
    # ------------------------------------------------------------------ #
    def compute_losses(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Optional[torch.Tensor]]:
        enc = self.encode(batch)
        x0 = enc["init_state"]
        context = enc["context"]
        c_micro = enc["z_micro"]
        c_macro = enc["z_macro"]
        drift_fn = self._drift_fn(enc)
        diff_fn = self._diffusion_fn(enc)

        B = x0.shape[0]
        device = x0.device
        target_item = batch["target_item"]
        e_pos = self.encoder.item_embedding(target_item)          # [B, d]
        dt_pred = self._clipped_horizon(batch["delta_hours"])      # [B]

        # ---- Discriminative branch: deterministic drift prediction (Eq. 10) ----
        x_hat = drift_rollout(x0, dt_pred, self.disc_steps, drift_fn)
        loss_disc = info_nce_loss(x_hat, e_pos, self.temperature)

        # ---- Generative branch: continuous-time score matching (Eq. 9) ----
        t_sample = torch.rand(B, device=device) * self.dt_max + 1e-3  # hours in (0, T]
        mu_t = drift_rollout(x0, t_sample, self.gen_steps, drift_fn)
        diff_out = self.diffusion(self.encoder.uncertainty_features(mu_t, enc), t_sample)
        g_diag, sigma_t = diff_out["g_diag"], diff_out["sigma_t"]
        s_t = g_diag * torch.sqrt(t_sample).unsqueeze(-1)         # accumulated diffusion std
        eps = torch.randn_like(mu_t)
        x_noisy = mu_t + s_t * eps
        eps_pred = self.drift.predict_noise(x_noisy, t_sample, context, c_micro)
        loss_gen = score_matching_loss(eps, eps_pred, sigma_t)

        # ---- Consistency regularization (Eq. 11) ----
        x_sampled = stochastic_rollout(x0, dt_pred, self.cons_steps, drift_fn, diff_fn)
        loss_cons = consistency_loss(x_sampled, e_pos, self.margin)

        # ---- Optional watch-time head for trajectory fidelity (Table 3) ----
        loss_watch = None
        if self.use_watch_time_head and hasattr(self, "duration_head"):
            target_watch = batch["target_watch_time"].float()
            valid = target_watch >= 0
            if valid.any():
                pred_watch = F.softplus(self.duration_head(torch.cat([x_hat, e_pos], dim=-1))).squeeze(-1)
                loss_watch = F.l1_loss(pred_watch[valid], target_watch[valid])

        return {
            "loss_gen": loss_gen,
            "loss_disc": loss_disc,
            "loss_cons": loss_cons,
            "loss_watch": loss_watch,
            "sim_pos": F.cosine_similarity(x_hat, e_pos, dim=-1).mean().detach(),
        }

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def predict_state(
        self,
        batch: Dict[str, torch.Tensor],
        stochastic: bool = False,
        horizon_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Predict drifted interest mean ``mu_u`` and diagonal covariance ``Sigma_u``."""
        enc = self.encode(batch)
        x0 = enc["init_state"]
        dt = self._clipped_horizon(batch["delta_hours"])
        if horizon_override is not None:
            dt = horizon_override.float()
        drift_fn = self._drift_fn(enc)
        diff_fn = self._diffusion_fn(enc)
        if stochastic:
            mu = stochastic_rollout(x0, dt, self.disc_steps, drift_fn, diff_fn)
        else:
            mu = drift_rollout(x0, dt, self.disc_steps, drift_fn)
        g_diag = self.diffusion(self.encoder.uncertainty_features(mu, enc), dt)["g_diag"]
        sigma_diag = g_diag.pow(2) * dt.unsqueeze(-1)             # accumulated diffusion variance
        return {"mu": mu, "sigma_diag": sigma_diag, "x0": x0, "dt": dt, "enc": enc}

    @torch.no_grad()
    def score_all_items(
        self,
        mu: torch.Tensor,
        sigma_diag: torch.Tensor,
        lambda_explore: Optional[float] = None,
    ) -> torch.Tensor:
        """Distribution-aware scoring over the whole item catalogue (Eq. 17).

        ``S(u, i) = mu_u^T E_i + lambda * Tr(Sigma_u diag(E_i))``
        """
        lam = self.lambda_explore if lambda_explore is None else float(lambda_explore)
        item_matrix = self.encoder.item_embedding.weight.float()  # [I, d]
        mean_score = mu.float() @ item_matrix.t()
        explore_score = sigma_diag.float() @ item_matrix.t()
        return mean_score + lam * explore_score

    @torch.no_grad()
    def predict_watch_time(self, x_state: torch.Tensor, target_item: torch.Tensor) -> torch.Tensor:
        if not (self.use_watch_time_head and hasattr(self, "duration_head")):
            raise RuntimeError("Watch-time head is disabled (loss.use_watch_time_head=false)")
        e_pos = self.encoder.item_embedding(target_item)
        return F.softplus(self.duration_head(torch.cat([x_state, e_pos], dim=-1))).squeeze(-1)
