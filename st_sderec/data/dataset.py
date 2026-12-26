"""Unified interaction storage, temporal splitting and batch collation."""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .registry import canonical_name


class UnifiedData:
    """In-memory representation of a preprocessed dataset (see ``preprocess.py``)."""

    def __init__(self, processed_dir: str, dataset: str) -> None:
        dataset = canonical_name(dataset)
        npz_path = os.path.join(processed_dir, f"{dataset}.npz")
        meta_path = os.path.join(processed_dir, f"{dataset}.meta.json")
        if not os.path.exists(npz_path):
            raise FileNotFoundError(
                f"Processed dataset not found: {npz_path}. Run st_sderec.data.preprocess first "
                f"(see data/README.md)."
            )
        arrays = np.load(npz_path, allow_pickle=False)
        self.dataset = dataset
        self.user_ids = arrays["user_ids"].astype(np.int64)
        self.item_ids = arrays["item_ids"].astype(np.int64)
        self.timestamps = arrays["timestamps"].astype(np.float64)
        self.modalities = arrays["modalities"].astype(np.int64)
        self.weights = arrays["weights"].astype(np.float32)
        self.watch_time = arrays["watch_time"].astype(np.float32)
        self.item_categories = (
            arrays["item_categories"].astype(np.int64)
            if "item_categories" in arrays.files
            else np.full((int(self.item_ids.max()) + 1,), -1, dtype=np.int64)
        )
        self.social_edges = (
            arrays["social_edges"].astype(np.int64)
            if "social_edges" in arrays.files
            else np.zeros((2, 0), dtype=np.int64)
        )
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                self.meta = json.load(f)
        else:
            self.meta = {}

        self.num_users = int(max(self.user_ids.max() + 1, self.meta.get("num_users", 0)))
        self.num_items = int(max(self.item_ids.max() + 1, self.meta.get("num_items", 0)))
        self.num_modalities = int(max(self.modalities.max() + 1, 4))
        self.num_categories = int(self.item_categories.max() + 1) if len(self.item_categories) else 0
        self.has_watch_time = bool((self.watch_time >= 0).any())
        self.has_social = self.social_edges.shape[1] > 0

        # Per-user interaction index ranges (arrays are sorted by user, then time).
        counts = np.bincount(self.user_ids, minlength=self.num_users)
        self.user_offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)

    def user_sequence(self, user: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        start, end = self.user_offsets[user], self.user_offsets[user + 1]
        return (
            self.item_ids[start:end],
            self.timestamps[start:end],
            self.modalities[start:end],
            self.watch_time[start:end],
        )

    def build_social_adjacency(self) -> Dict[int, np.ndarray]:
        """Adjacency list ``user -> friends`` for macro social hyperedges."""
        if not self.has_social:
            return {}
        src, dst = self.social_edges[0], self.social_edges[1]
        order = np.argsort(src, kind="stable")
        src, dst = src[order], dst[order]
        boundaries = np.searchsorted(src, np.arange(self.num_users + 1))
        return {int(u): dst[boundaries[u]:boundaries[u + 1]] for u in np.unique(src)}


class SequentialDataset(Dataset):
    """Next-item prediction samples built with a leave-last-out temporal split.

    For each user with ``L >= 3`` interactions ``[i_0, ..., i_{L-1}]``:

    * training: every position ``t in [1, L-2)`` predicts ``i_t`` from ``i_{<t}``;
    * validation: predicts ``i_{L-2}`` from ``i_{<L-2}``;
    * test: predicts ``i_{L-1}`` from ``i_{<L-1}``.

    This strictly respects the temporal ordering (no future leakage).
    """

    def __init__(self, data: UnifiedData, split: str = "train", max_seq_len: int = 50) -> None:
        assert split in ("train", "val", "test")
        self.data = data
        self.split = split
        self.max_seq_len = int(max_seq_len)
        self.samples: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float, float]] = []
        self._build()

    def _build(self) -> None:
        d = self.data
        for u in range(d.num_users):
            items, times, mods, watch = d.user_sequence(u)
            L = len(items)
            if L < 3:
                continue
            if self.split == "train":
                # Positions 1 .. L-3 (leave out the last two for val/test).
                for t in range(1, L - 2):
                    s = max(0, t - self.max_seq_len)
                    self.samples.append(
                        (u, items[s:t], times[s:t], mods[s:t], items[t], times[t], float(watch[t]), times[t - 1])
                    )
            elif self.split == "val":
                t = L - 2
                s = max(0, t - self.max_seq_len)
                self.samples.append(
                    (u, items[s:t], times[s:t], mods[s:t], items[t], times[t], float(watch[t]), times[t - 1])
                )
            else:
                t = L - 1
                s = max(0, t - self.max_seq_len)
                self.samples.append(
                    (u, items[s:t], times[s:t], mods[s:t], items[t], times[t], float(watch[t]), times[t - 1])
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        u, hist_items, hist_times, hist_mods, target, target_time, target_watch, last_time = self.samples[idx]
        delta_hours = max((target_time - last_time) / 3600.0, 1e-4)
        return {
            "user_id": u,
            "hist_items": np.asarray(hist_items, dtype=np.int64),
            "hist_times": np.asarray(hist_times, dtype=np.float64),
            "hist_mods": np.asarray(hist_mods, dtype=np.int64),
            "target_item": int(target),
            "target_time": float(target_time),
            "target_watch_time": float(target_watch),
            "last_time": float(last_time),
            "delta_hours": float(delta_hours),
        }


def collate_fn(batch: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
    """Right-pad histories to the longest sequence in the batch."""
    B = len(batch)
    max_len = max(len(b["hist_items"]) for b in batch)
    hist_items = torch.zeros((B, max_len), dtype=torch.long)
    hist_times = torch.zeros((B, max_len), dtype=torch.float64)
    hist_mods = torch.zeros((B, max_len), dtype=torch.long)
    hist_len = torch.zeros((B,), dtype=torch.long)

    for b, sample in enumerate(batch):
        L = len(sample["hist_items"])
        hist_len[b] = L
        hist_items[b, :L] = torch.from_numpy(sample["hist_items"])
        hist_times[b, :L] = torch.from_numpy(sample["hist_times"])
        hist_mods[b, :L] = torch.from_numpy(sample["hist_mods"])

    return {
        "user_id": torch.tensor([b["user_id"] for b in batch], dtype=torch.long),
        "hist_items": hist_items,
        "hist_times": hist_times,
        "hist_mods": hist_mods,
        "hist_len": hist_len,
        "target_item": torch.tensor([b["target_item"] for b in batch], dtype=torch.long),
        "target_time": torch.tensor([b["target_time"] for b in batch], dtype=torch.float64),
        "last_time": torch.tensor([b["last_time"] for b in batch], dtype=torch.float64),
        "delta_hours": torch.tensor([b["delta_hours"] for b in batch], dtype=torch.float64),
        "target_watch_time": torch.tensor([b["target_watch_time"] for b in batch], dtype=torch.float32),
    }
