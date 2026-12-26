"""Coarse-to-Fine inference (Section 2.5).

Offline: integrate the deterministic drift ODE with RK4 over a coarse time grid using
the macro-scale context and cache the base states (Eq. 14).
Online: retrieve the nearest cached base state and apply a single Euler-Maruyama
correction step for real-time context (Eq. 15), then perform distribution-aware
retrieval (Eq. 16-17).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..data.dataset import UnifiedData, collate_fn
from .sde import rk4_integrate


@torch.no_grad()
def build_base_states(
    model: torch.nn.Module,
    data: UnifiedData,
    device: torch.device,
    max_seq_len: int = 50,
    grid_hours: Sequence[float] = (0.0, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 48.0),
    rk4_steps: int = 8,
) -> Dict[str, torch.Tensor]:
    """Pre-compute offline coarse-scale base trajectories for every user.

    For each user we encode the latest history at the last interaction time to obtain
    ``X_u(t_last)`` and the macro context ``C_macro``, then integrate the long-term
    drift ODE ``dX/dt = f_long(C_macro)`` with RK4 on the coarse grid.
    """
    model.eval()
    grid = torch.tensor(list(grid_hours), dtype=torch.float32, device=device)
    user_ids, t_last, x0_list, cmacro_list = [], [], [], []
    states_list: List[torch.Tensor] = []

    samples = []
    for u in range(data.num_users):
        items, times, mods, watch = data.user_sequence(u)
        if len(items) == 0:
            continue
        s = max(0, len(items) - max_seq_len)
        samples.append(
            {
                "user_id": u,
                "hist_items": items[s:],
                "hist_times": times[s:],
                "hist_mods": mods[s:],
                "target_item": int(items[-1]),
                "target_time": float(times[-1]),
                "last_time": float(times[-1]),
                "delta_hours": 1e-4,
                "target_watch_time": -1.0,
            }
        )

    batch_size = 256
    for start in range(0, len(samples), batch_size):
        batch = collate_fn(samples[start:start + batch_size])
        batch = {k: v.to(device) for k, v in batch.items()}
        enc = model.encode(batch, ref_time=batch["target_time"])
        x0 = enc["init_state"]
        c_macro = enc["z_macro"]
        f_long = model.drift.f_long_net(c_macro)

        def drift_fn(x: torch.Tensor, t: torch.Tensor, _f=f_long) -> torch.Tensor:
            return _f

        states = []
        for g in grid_hours:
            states.append(rk4_integrate(x0, 0.0, float(g), rk4_steps, drift_fn))
        states_list.append(torch.stack(states, dim=1))            # [B, G, d]
        user_ids.append(batch["user_id"].cpu())
        t_last.append(batch["target_time"].cpu().double())
        x0_list.append(x0.cpu())
        cmacro_list.append(c_macro.cpu())

    return {
        "user_ids": torch.cat(user_ids),
        "t_last": torch.cat(t_last),
        "x0": torch.cat(x0_list),
        "c_macro": torch.cat(cmacro_list),
        "states": torch.cat(states_list, dim=0),
        "grid_hours": grid.cpu(),
    }


@torch.no_grad()
def online_correct(
    model: torch.nn.Module,
    batch: Dict[str, torch.Tensor],
    base_cache: Dict[str, torch.Tensor],
    device: torch.device,
    deterministic: bool = False,
) -> Dict[str, torch.Tensor]:
    """Online fine-scale stochastic correction from the nearest cached base state."""
    model.eval()
    batch = {k: v.to(device) for k, v in batch.items()}
    enc = model.encode(batch)

    uid = batch["user_id"].cpu()
    t_now = batch["target_time"].cpu().double()
    t_last = base_cache["t_last"][uid]
    elapsed_hours = ((t_now - t_last) / 3600.0).clamp_min(0.0).float()     # [B]

    grid = base_cache["grid_hours"].float()                                # [G]
    grid_idx = torch.searchsorted(grid, elapsed_hours, right=True) - 1
    grid_idx = grid_idx.clamp(0, len(grid) - 1)                            # [B]
    states = base_cache["states"][uid]                                     # [B, G, d]
    x_base = states[torch.arange(len(uid)), grid_idx].to(device).float()

    t_grid = grid[grid_idx]
    dt = (elapsed_hours - t_grid).clamp(0.0, model.dt_max).to(device)      # [B]

    drift_fn = model._drift_fn(enc)
    diff_fn = model._diffusion_fn(enc)
    t_cur = elapsed_hours.to(device)
    drift = drift_fn(x_base, t_cur)
    g_diag = diff_fn(x_base, t_cur)
    if deterministic:
        x_final = x_base + drift * dt.unsqueeze(-1)
    else:
        eps = torch.randn_like(x_base)
        x_final = x_base + drift * dt.unsqueeze(-1) + g_diag * torch.sqrt(dt.clamp_min(1e-12)).unsqueeze(-1) * eps
    sigma_diag = g_diag.pow(2) * dt.unsqueeze(-1)
    return {"mu": x_final, "sigma_diag": sigma_diag, "x_base": x_base, "dt": dt, "enc": enc}
