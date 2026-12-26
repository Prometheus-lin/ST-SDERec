"""Project Conflicting Gradients (PCGrad) for two objectives (Eq. 12)."""

from __future__ import annotations

from typing import Iterable, List, Optional

import torch


def pcgrad_backward(
    loss_gen: torch.Tensor,
    loss_disc: torch.Tensor,
    params: Iterable[torch.nn.Parameter],
) -> dict:
    """Backpropagate two losses with gradient surgery.

    ``g_gen = grad L_gen``, ``g_disc = grad L_disc``. If ``g_gen . g_disc < 0`` the
    generative gradient is projected onto the normal plane of the discriminative one:
    ``g_gen <- g_gen - (g_gen . g_disc / ||g_disc||^2) g_disc``.
    The resulting gradient ``g_gen + g_disc`` is written to ``param.grad``.
    """
    params: List[torch.nn.Parameter] = [p for p in params if p.requires_grad]
    grads_gen = torch.autograd.grad(loss_gen, params, retain_graph=True, allow_unused=True)
    grads_disc = torch.autograd.grad(loss_disc, params, retain_graph=True, allow_unused=True)

    # Flatten all gradients into contiguous vectors (None -> zeros).
    def _flatten(grads: List[Optional[torch.Tensor]]) -> torch.Tensor:
        pieces = []
        for p, g in zip(params, grads):
            if g is None:
                pieces.append(torch.zeros(p.numel(), device=p.device, dtype=p.dtype))
            else:
                pieces.append(g.reshape(-1))
        return torch.cat(pieces) if pieces else torch.zeros(0)

    flat_gen = _flatten(grads_gen)
    flat_disc = _flatten(grads_disc)
    if flat_gen.numel() == 0:
        return {"conflict": False, "dot": 0.0, "cosine": 0.0}

    dot = torch.dot(flat_gen, flat_disc)
    norm_gen = flat_gen.norm().clamp_min(1e-12)
    norm_disc = flat_disc.norm().clamp_min(1e-12)
    cosine = dot / (norm_gen * norm_disc)
    conflict = bool(dot.item() < 0.0)
    if conflict:
        flat_gen = flat_gen - (dot / flat_disc.pow(2).sum().clamp_min(1e-12)) * flat_disc
    total = flat_gen + flat_disc

    offset = 0
    for p in params:
        numel = p.numel()
        grad = total[offset:offset + numel].view_as(p).clone()
        offset += numel
        if p.grad is None:
            p.grad = grad
        else:
            p.grad.add_(grad)

    return {
        "conflict": conflict,
        "dot": float(dot.item()),
        "cosine": float(cosine.item()),
    }
