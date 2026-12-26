"""Synthetic dataset generator for smoke-testing the full pipeline on CPU.

Example::

    python -m st_sderec.data.synthetic --out_dir data/processed --name synthetic \
        --num_users 64 --num_items 120 --seq_len 12
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .preprocess import MODALITY_NAMES
from .registry import canonical_name


def make_synthetic(
    out_dir: str = "data/processed",
    name: str = "synthetic",
    num_users: int = 64,
    num_items: int = 120,
    seq_len: int = 12,
    num_categories: int = 8,
    with_social: bool = True,
    with_watch_time: bool = True,
    seed: int = 0,
) -> str:
    rng = np.random.RandomState(seed)
    os.makedirs(out_dir, exist_ok=True)
    base_time = 1_700_000_000.0

    users, items, times, mods, weights, watch = [], [], [], [], [], []
    # Each user has a latent preference over categories; interactions drift slowly over time.
    item_cat = np.arange(num_items) % num_categories
    for u in range(num_users):
        pref = rng.dirichlet(np.ones(num_categories))
        t = base_time + rng.uniform(0, 3600)
        n = seq_len + rng.randint(0, 4)
        for _ in range(n):
            # Interest drift: gradually shift preference mass
            pref = 0.92 * pref + 0.08 * rng.dirichlet(np.ones(num_categories))
            cat = rng.choice(num_categories, p=pref / pref.sum())
            candidates = np.where(item_cat == cat)[0]
            item = int(rng.choice(candidates))
            users.append(u)
            items.append(item)
            times.append(t)
            mods.append(int(rng.choice([0, 1, 2], p=[0.7, 0.2, 0.1])))
            weights.append(float(rng.choice([1.0, 2.0, 3.0])))
            watch.append(float(rng.gamma(2.0, 2.0)) if with_watch_time else -1.0)
            t += float(rng.exponential(0.5) * 3600)  # 0.5h mean gap

    user_ids = np.array(users, dtype=np.int64)
    item_ids = np.array(items, dtype=np.int64)
    timestamps = np.array(times, dtype=np.float64)
    modalities = np.array(mods, dtype=np.int8)
    weights_arr = np.array(weights, dtype=np.float32)
    watch_arr = np.array(watch, dtype=np.float32)

    order = np.lexsort((timestamps, user_ids))
    user_ids, item_ids = user_ids[order], item_ids[order]
    timestamps, modalities = timestamps[order], modalities[order]
    weights_arr, watch_arr = weights_arr[order], watch_arr[order]

    arrays = dict(
        user_ids=user_ids,
        item_ids=item_ids,
        timestamps=timestamps,
        modalities=modalities,
        weights=weights_arr,
        watch_time=watch_arr,
        item_categories=item_cat.astype(np.int64),
    )
    num_social_edges = 0
    if with_social:
        src, dst = [], []
        for u in range(num_users):
            k = min(5, num_users - 1)
            nbrs = rng.choice([v for v in range(num_users) if v != u], size=k, replace=False)
            src.extend([u] * k)
            dst.extend(nbrs.tolist())
        arrays["social_edges"] = np.stack([np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64)])
        num_social_edges = len(src)

    npz_path = os.path.join(out_dir, f"{name}.npz")
    np.savez_compressed(npz_path, **arrays)
    meta = {
        "dataset": canonical_name(name),
        "source_url": "synthetic",
        "domain": "synthetic",
        "num_users": num_users,
        "num_items": num_items,
        "num_interactions": int(len(user_ids)),
        "num_modalities": len(MODALITY_NAMES),
        "modality_names": MODALITY_NAMES,
        "has_watch_time": with_watch_time,
        "has_social": with_social,
        "num_social_edges": num_social_edges,
        "num_categories": num_categories,
        "time_min": float(timestamps.min()),
        "time_max": float(timestamps.max()),
    }
    with open(os.path.join(out_dir, f"{name}.meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[synthetic] saved {npz_path}: {len(user_ids)} interactions, {num_users} users, {num_items} items")
    return npz_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="data/processed")
    parser.add_argument("--name", default="synthetic")
    parser.add_argument("--num_users", default=64, type=int)
    parser.add_argument("--num_items", default=120, type=int)
    parser.add_argument("--seq_len", default=12, type=int)
    parser.add_argument("--num_categories", default=8, type=int)
    parser.add_argument("--no_social", action="store_true")
    parser.add_argument("--no_watch_time", action="store_true")
    parser.add_argument("--seed", default=0, type=int)
    args = parser.parse_args()
    make_synthetic(
        out_dir=args.out_dir,
        name=args.name,
        num_users=args.num_users,
        num_items=args.num_items,
        seq_len=args.seq_len,
        num_categories=args.num_categories,
        with_social=not args.no_social,
        with_watch_time=not args.no_watch_time,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
