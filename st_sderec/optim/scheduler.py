"""Linear warm-up learning-rate schedule (Section 3.1.4)."""

from __future__ import annotations

from typing import List

import torch


class WarmupScheduler:
    """Linear warm-up followed by optional cosine decay, updated per optimisation step."""

    def __init__(self, optimizer: torch.optim.Optimizer, base_lr: float,
                 warmup_steps: int, total_steps: int = 0, decay: str = "cosine") -> None:
        self.optimizer = optimizer
        self.base_lr = float(base_lr)
        self.warmup_steps = max(int(warmup_steps), 1)
        self.total_steps = max(int(total_steps), self.warmup_steps + 1)
        self.decay = decay
        self.step_count = 0

    def _lr_at(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.base_lr * float(step + 1) / float(self.warmup_steps)
        if self.decay == "cosine":
            progress = min((step - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1), 1.0)
            return self.base_lr * 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.141592653589793)).item())
        return self.base_lr

    def step(self) -> float:
        lr = self._lr_at(self.step_count)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.step_count += 1
        return lr

    @property
    def current_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]
