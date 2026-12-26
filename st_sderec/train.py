"""Training entry point for ST-SDERec (Section 2.4).

Example::

    python -m st_sderec.train --config configs/kuairec.yaml
    python -m st_sderec.train --config configs/yelp.yaml --set optim.epochs=30
"""

from __future__ import annotations

import argparse
import copy
import os
import time

import torch

from .config import load_config
from .engine import build_data, build_model, evaluate_loader, make_loader, move_batch
from .losses import UncertaintyWeighting
from .optim import WarmupScheduler, pcgrad_backward
from .utils.logging import ExperimentLogger
from .utils.seed import resolve_device, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train ST-SDERec")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--set", dest="overrides", nargs="*", action="extend", default=[], help="Dot overrides key=value")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    set_seed(int(cfg["experiment"]["seed"]))
    device = resolve_device(cfg["experiment"].get("device", "auto"))

    data = build_data(cfg)
    model = build_model(cfg, data, device)
    train_loader = make_loader(data, "train", cfg)
    val_loader = make_loader(data, "val", cfg)

    loss_cfg = cfg["loss"]
    uncertainty = UncertaintyWeighting().to(device) if loss_cfg.get("use_uncertainty_weighting", True) else None
    trainable = list(model.parameters())
    if uncertainty is not None:
        trainable += list(uncertainty.parameters())

    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(cfg["optim"]["lr"]),
        weight_decay=float(cfg["optim"]["weight_decay"]),
    )
    epochs = int(cfg["optim"]["epochs"])
    steps_per_epoch = max(len(train_loader), 1)
    total_steps = epochs * steps_per_epoch
    scheduler = WarmupScheduler(
        optimizer,
        base_lr=float(cfg["optim"]["lr"]),
        warmup_steps=max(int(total_steps * float(cfg["optim"]["warmup_ratio"])), 1),
        total_steps=total_steps,
    )

    output_dir = os.path.join(cfg["experiment"]["output_dir"], cfg["data"]["dataset"])
    os.makedirs(output_dir, exist_ok=True)
    logger = ExperimentLogger(output_dir, name="train")
    logger.log({"event": "config", "config": cfg, "num_train": len(train_loader.dataset),
                "num_val": len(val_loader.dataset), "device": str(device)})

    use_pcgrad = bool(loss_cfg.get("use_pcgrad", True))
    w_watch = float(loss_cfg.get("watch_time_weight", 0.1))
    fixed_w_gen = float(loss_cfg.get("fixed_weight_gen", 1.0))
    fixed_w_disc = float(loss_cfg.get("fixed_weight_disc", 1.0))
    grad_clip = float(cfg["optim"].get("grad_clip", 1.0))
    eval_every = int(cfg["optim"].get("eval_every", 1))
    patience = int(cfg["optim"].get("patience", 10))
    lam = float(cfg["model"].get("lambda_explore", 0.1))
    compute_watch = bool(data.has_watch_time and model.use_watch_time_head)
    # Model selection metric: NDCG@10 for the HR@10 datasets (Table 2), NDCG@20 otherwise (Table 1).
    select_key = "val/NDCG@10" if cfg["data"]["dataset"] in ("kuairec", "taobao", "ijcai", "wechat") else "val/NDCG@20"

    best_score = -1.0
    best_epoch = -1
    bad_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = time.time()
        sums = {"loss": 0.0, "loss_gen": 0.0, "loss_disc": 0.0, "loss_cons": 0.0,
                "loss_watch": 0.0, "sim_pos": 0.0, "conflict_rate": 0.0, "cosine": 0.0}
        n_batches = 0

        for batch in train_loader:
            batch = move_batch(batch, device)
            out = model.compute_losses(batch)
            l_gen, l_disc, l_cons = out["loss_gen"], out["loss_disc"], out["loss_cons"]
            l_watch = out["loss_watch"]
            disc_total = l_disc + l_cons
            if l_watch is not None:
                disc_total = disc_total + w_watch * l_watch

            if uncertainty is not None:
                gen_term, disc_term, reg, w_gen, w_disc = uncertainty(l_gen, disc_total)
            else:
                gen_term = fixed_w_gen * l_gen
                disc_term = fixed_w_disc * disc_total
                reg = torch.zeros((), device=device)

            optimizer.zero_grad(set_to_none=True)
            conflict = 0.0
            cosine = 0.0
            if use_pcgrad:
                stats = pcgrad_backward(gen_term, disc_term + reg, trainable)
                conflict = float(stats["conflict"])
                cosine = stats["cosine"]
                total_loss_val = float((gen_term + disc_term + reg).detach().item())
            else:
                total_loss = gen_term + disc_term + reg
                total_loss.backward()
                total_loss_val = float(total_loss.detach().item())

            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            optimizer.step()
            scheduler.step()

            sums["loss"] += total_loss_val
            sums["loss_gen"] += float(l_gen.detach().item())
            sums["loss_disc"] += float(l_disc.detach().item())
            sums["loss_cons"] += float(l_cons.detach().item())
            sums["loss_watch"] += float(l_watch.detach().item()) if l_watch is not None else 0.0
            sums["sim_pos"] += float(out["sim_pos"].item())
            sums["conflict_rate"] += conflict
            sums["cosine"] += cosine
            n_batches += 1

        train_metrics = {k: v / max(n_batches, 1) for k, v in sums.items()}
        record = {"event": "train_epoch", "epoch": epoch, "lr": scheduler.current_lr,
                  "time_sec": round(time.time() - epoch_start, 2), **train_metrics}

        if epoch % eval_every == 0 or epoch == epochs:
            val_metrics = evaluate_loader(model, val_loader, device, lambda_explore=lam,
                                          compute_watch_time=compute_watch, prefix="val/")
            record.update(val_metrics)
            score = val_metrics.get(select_key, -1.0)
            if score > best_score:
                best_score, best_epoch, bad_epochs = score, epoch, 0
                ckpt = {
                    "model": model.state_dict(),
                    "uncertainty": uncertainty.state_dict() if uncertainty is not None else None,
                    "config": cfg,
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                }
                torch.save(ckpt, os.path.join(output_dir, "best.pt"))
                record["event"] = "val_best"
            else:
                bad_epochs += 1
        logger.log(record)

        if bad_epochs >= patience:
            logger.log({"event": "early_stop", "epoch": epoch, "best_epoch": best_epoch,
                        "best_score": best_score})
            break

    logger.log({"event": "done", "best_epoch": best_epoch, "best_val_score": best_score,
                "checkpoint": os.path.join(output_dir, "best.pt")})


if __name__ == "__main__":
    main()
