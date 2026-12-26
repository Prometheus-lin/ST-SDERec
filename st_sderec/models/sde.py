"""Spatio-Temporal Coupled SDE Core (Section 2.3).

Implements the intent-aware drift (Eq. 5-6), the uncertainty-aware diffusion
coefficient (Eq. 7) and the numerical solvers used during training and inference:
Euler-Maruyama with randomized step sizes (Eq. 8) and RK4 for the offline ODE
base transport (Eq. 14-15).
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_time_embedding(t: torch.Tensor, dim: int, t_max: float = 1.0) -> torch.Tensor:
    """Sinusoidal embedding of continuous time ``t`` (in hours), normalised by ``t_max``."""
    t_norm = (t.float() / max(t_max, 1e-6)).unsqueeze(-1)             # [B, 1]
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=t.device, dtype=torch.float32) * (-torch.log(torch.tensor(10000.0)) / max(half - 1, 1))
    )
    args = t_norm * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if emb.shape[-1] < dim:
        emb = F.pad(emb, (0, dim - emb.shape[-1]))
    return emb


def _mlp(in_dim: int, hidden: int, out_dim: int, dropout: float = 0.0) -> nn.Sequential:
    layers = [nn.Linear(in_dim, hidden), nn.GELU()]
    if dropout > 0:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(hidden, out_dim))
    return nn.Sequential(*layers)


class IntentAwareDrift(nn.Module):
    """Intent-aware drift ``f_theta(X, t, C)`` (Eq. 5-6).

    ``f = w_long(t) * f_long(C_macro) + w_short(t) * f_short(X, C_micro, t)`` where
    ``f_short = -grad_X U_phi(X, Target(t)) + MLP_inertia(X)`` and the noise
    prediction head ``eps_theta`` shares the backbone (``short_trunk``) with ``f_short``.
    """

    def __init__(self, dim: int, hidden_dim: int, time_dim: int = 32,
                 t_max: float = 2.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.dim = dim
        self.time_dim = time_dim
        self.t_max = t_max

        # Target state Target(t) inferred from the time-aware context C_u(t).
        self.target_net = _mlp(dim, hidden_dim, dim, dropout)
        # Learnable energy landscape U_phi(X, Target, t) -> scalar.
        self.energy_net = nn.Sequential(
            nn.Linear(2 * dim + time_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        # Momentum of user interest (smooth transitions).
        self.inertia_net = _mlp(dim + time_dim, hidden_dim, dim, dropout)
        # Long-term drift component driven by the macro context.
        self.f_long_net = _mlp(dim, hidden_dim, dim, dropout)
        # Shared backbone of the short-term drift and the noise-prediction head.
        self.short_trunk = nn.Sequential(
            nn.Linear(2 * dim + time_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
        )
        self.f_short_head = nn.Linear(hidden_dim, dim)
        self.noise_head = nn.Linear(hidden_dim, dim)
        # Time-dependent interpolation between long-term and short-term dynamics.
        self.time_gate = nn.Sequential(nn.Linear(time_dim, 32), nn.GELU(), nn.Linear(32, 2))

    def _energy_gradient(self, x: torch.Tensor, target: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """Compute ``grad_X U_phi(X, Target, t)`` with autograd."""
        grad_enabled = torch.is_grad_enabled()
        if grad_enabled and x.requires_grad:
            energy = self.energy_net(torch.cat([x, target, t_emb], dim=-1))
            grad = torch.autograd.grad(energy.sum(), x, create_graph=True, retain_graph=True)[0]
            return grad
        with torch.enable_grad():
            x_req = x.detach().requires_grad_(True)
            energy = self.energy_net(torch.cat([x_req, target, t_emb], dim=-1))
            grad = torch.autograd.grad(energy.sum(), x_req, create_graph=grad_enabled)[0]
        return grad if grad_enabled else grad.detach()

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor,
        c_micro: torch.Tensor,
        c_macro: torch.Tensor,
        need_noise: bool = False,
    ) -> Dict[str, torch.Tensor]:
        t_emb = sinusoidal_time_embedding(t, self.time_dim, self.t_max)
        target = self.target_net(context)

        # Eq. 5: gradient flow on the energy landscape + inertia.
        energy_grad = self._energy_gradient(x, target, t_emb)
        short_input = torch.cat([x, c_micro, t_emb], dim=-1)
        short_hidden = self.short_trunk(short_input)
        inertia = self.inertia_net(torch.cat([x, t_emb], dim=-1))
        f_short = -energy_grad + inertia + self.f_short_head(short_hidden)

        # Eq. 6: hierarchical decomposition.
        f_long = self.f_long_net(c_macro)
        weights = torch.softmax(self.time_gate(t_emb), dim=-1)
        w_long, w_short = weights[:, 0:1], weights[:, 1:2]
        drift = w_long * f_long + w_short * f_short

        out = {"drift": drift, "w_long": w_long.squeeze(-1), "w_short": w_short.squeeze(-1),
               "target": target}
        if need_noise:
            out["eps"] = self.noise_head(short_hidden)
        return out

    def predict_noise(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor,
        c_micro: torch.Tensor,
    ) -> torch.Tensor:
        """Noise-prediction head ``eps_theta(X, t, C)`` sharing the drift backbone."""
        t_emb = sinusoidal_time_embedding(t, self.time_dim, self.t_max)
        hidden = self.short_trunk(torch.cat([x, c_micro, t_emb], dim=-1))
        return self.noise_head(hidden)


class UncertaintyAwareDiffusion(nn.Module):
    """Uncertainty-aware diffusion coefficient (Eq. 7).

    ``G_theta(X, t, C) = sigma(t) * Diag(Softplus(HGCN_uncert(X, G_t)))``.
    The diagonal entries are returned; ``sigma(t)`` is the base noise schedule.
    """

    def __init__(self, dim: int, sigma_base: float = 0.1, t_max: float = 2.0,
                 learnable_time_modulation: bool = False) -> None:
        super().__init__()
        self.dim = dim
        self.t_max = t_max
        self.register_buffer("sigma_base", torch.tensor(float(sigma_base)))
        if learnable_time_modulation:
            self.time_mod = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_buffer("time_mod", torch.tensor(0.0))

    def sigma_of_t(self, t: torch.Tensor) -> torch.Tensor:
        return self.sigma_base * torch.exp(self.time_mod * t.float() / self.t_max)

    def forward(self, uncert_features: torch.Tensor, t: torch.Tensor) -> Dict[str, torch.Tensor]:
        sigma_t = self.sigma_of_t(t)                                  # [B]
        diag = F.softplus(uncert_features)                            # [B, d]
        g_diag = sigma_t.unsqueeze(-1) * diag
        return {"g_diag": g_diag, "sigma_t": sigma_t}


# --------------------------------------------------------------------------- #
# Numerical solvers
# --------------------------------------------------------------------------- #
def euler_maruyama_step(
    x: torch.Tensor,
    t: torch.Tensor,
    dt: torch.Tensor,
    drift_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    diffusion_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    noise: Optional[torch.Tensor] = None,
    stochastic: bool = True,
) -> torch.Tensor:
    """Single Euler-Maruyama update (Eq. 8): ``x + f*dt + G*sqrt(dt)*eps``."""
    dt_col = dt.unsqueeze(-1) if dt.dim() == 1 else dt
    drift = drift_fn(x, t)
    out = x + drift * dt_col
    if stochastic:
        g_diag = diffusion_fn(x, t)
        if noise is None:
            noise = torch.randn_like(x)
        out = out + g_diag * torch.sqrt(dt_col.clamp_min(1e-12)) * noise
    return out


def drift_rollout(
    x0: torch.Tensor,
    horizon: torch.Tensor,
    num_steps: int,
    drift_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Deterministic drift rollout with ``num_steps`` Euler steps over ``horizon`` (hours)."""
    x = x0
    h = horizon / float(max(num_steps, 1))
    t0 = torch.zeros_like(horizon)
    for s in range(num_steps):
        t_cur = t0 + h * float(s)
        x = x + drift_fn(x, t_cur) * h.unsqueeze(-1)
    return x


def stochastic_rollout(
    x0: torch.Tensor,
    horizon: torch.Tensor,
    num_steps: int,
    drift_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    diffusion_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    noise: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Euler-Maruyama rollout over ``horizon`` with ``num_steps`` steps (noise injected)."""
    x = x0
    h = horizon / float(max(num_steps, 1))
    for s in range(num_steps):
        t_cur = h * float(s)
        if noise is None:
            eps = torch.randn_like(x)
        else:
            eps = noise[:, s] if noise.dim() == 3 else noise
        x = euler_maruyama_step(x, t_cur, h, drift_fn, diffusion_fn, noise=eps, stochastic=True)
    return x


def rk4_integrate(
    x0: torch.Tensor,
    t0: float,
    t1: float,
    num_steps: int,
    drift_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Classical fourth-order Runge-Kutta integration of the drift ODE (Eq. 14)."""
    if abs(t1 - t0) < 1e-12:
        return x0
    h = (t1 - t0) / float(num_steps)
    x = x0
    t = t0
    for _ in range(num_steps):
        t_tensor = torch.full((x.shape[0],), t, device=x.device, dtype=torch.float32)
        k1 = drift_fn(x, t_tensor)
        k2 = drift_fn(x + 0.5 * h * k1, t_tensor + 0.5 * h)
        k3 = drift_fn(x + 0.5 * h * k2, t_tensor + 0.5 * h)
        k4 = drift_fn(x + h * k3, t_tensor + h)
        x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t += h
    return x
