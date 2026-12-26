"""Raw-dataset converters producing the unified ST-SDERec interaction format.

Usage examples::

    python -m st_sderec.data.preprocess --dataset kuairec --raw_dir data/raw/kuairec \
        --out_dir data/processed
    python -m st_sderec.data.preprocess --dataset ml20m --raw_dir data/raw/ml20m \
        --out_dir data/processed --build_implicit_social --num_item_clusters 32

Every converter outputs two files in ``out_dir``:

* ``<dataset>.npz`` with arrays:
  ``user_ids`` (int64, remapped to 0..U-1), ``item_ids`` (int64, 0..I-1),
  ``timestamps`` (float64, seconds), ``modalities`` (int8),
  ``weights`` (float32), ``watch_time`` (float32, -1 if unavailable),
  ``item_categories`` (int64, 0..C-1 or -1), ``social_edges`` (int64 [2, E], optional).
* ``<dataset>.meta.json`` with dataset statistics and the source URL.

All datasets are sorted by (user, timestamp) so that the temporal split in
``dataset.py`` can be applied without leakage.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .registry import canonical_name, get_dataset_info

MODALITY_NAMES = ["view", "favorite", "purchase", "share"]


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #
def _find_file(raw_dir: str, candidates: Sequence[str]) -> Optional[str]:
    if not os.path.isdir(raw_dir):
        return None
    files = {f.lower(): os.path.join(raw_dir, f) for f in os.listdir(raw_dir)}
    for cand in candidates:
        if cand.lower() in files:
            return files[cand.lower()]
    return None


def _iter_rows(path: str) -> Iterable[Dict[str, str]]:
    """Stream rows from a CSV/TSV file with a header (uses csv module)."""
    opener = open
    with opener(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        delimiter = "\t" if sample.count("\t") > sample.count(",") else ","
        reader = csv.DictReader(f, delimiter=delimiter)
        for row in reader:
            yield row


def _pick(row: Dict[str, str], keys: Sequence[str]) -> Optional[str]:
    lowered = {k.lower().strip(): v for k, v in row.items() if k is not None}
    for key in keys:
        if key in lowered and lowered[key] not in (None, ""):
            return lowered[key]
    return None


def _to_timestamp(value: str) -> float:
    """Parse unix seconds / milliseconds or an ISO date string into seconds."""
    value = str(value).strip()
    try:
        ts = float(value)
    except ValueError:
        from datetime import datetime

        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y/%m/%d"):
            try:
                return datetime.strptime(value[:19], fmt).timestamp()
            except ValueError:
                continue
        raise ValueError(f"Cannot parse timestamp: {value!r}")
    if ts > 1e14:  # microseconds
        ts /= 1e6
    elif ts > 1e11:  # milliseconds
        ts /= 1e3
    return ts


def _iter_json_lines(path: str) -> Iterable[Dict]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


# --------------------------------------------------------------------------- #
# Finalisation: remap ids, sort, filter, implicit graphs, clusters
# --------------------------------------------------------------------------- #
def _remap_ids(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    uniques, inverse = np.unique(values, return_inverse=True)
    return inverse.astype(np.int64), uniques


def build_implicit_social(
    user_idx: np.ndarray,
    item_idx: np.ndarray,
    num_users: int,
    top_k: int = 10,
    max_users: int = 50_000,
    seed: int = 0,
) -> np.ndarray:
    """Construct an implicit user relation graph from interaction similarity.

    The paper constructs implicit relation graphs for datasets without explicit
    social networks (MovieLens, IJCAI). We build a binary user-item matrix, compute
    cosine similarity between users and keep the top-k neighbours of every user.
    """
    try:
        from scipy.sparse import csr_matrix
    except ImportError as exc:  # pragma: no cover
        raise ImportError("scipy is required to build implicit social graphs") from exc

    if num_users > max_users:
        raise ValueError(
            f"Refusing to build implicit social graph for {num_users} users (> max_users={max_users})."
        )
    rows = user_idx
    cols = item_idx
    num_items = int(cols.max()) + 1
    mat = csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(num_users, num_items)
    )
    mat.data[:] = 1.0  # binary interaction matrix
    # cosine similarity = (R R^T) / (||r_u|| ||r_v||)
    sim = (mat @ mat.T).toarray().astype(np.float32)
    norms = np.sqrt(np.maximum((mat.multiply(mat)).sum(axis=1).A1, 1e-12))
    sim /= norms[:, None]
    sim /= norms[None, :]
    np.fill_diagonal(sim, -np.inf)

    k = min(top_k, max(num_users - 1, 0))
    if k == 0:
        return np.zeros((2, 0), dtype=np.int64)
    nbrs = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
    src = np.repeat(np.arange(num_users, dtype=np.int64), k)
    dst = nbrs.reshape(-1).astype(np.int64)
    valid = np.isfinite(sim[src, dst])
    return np.stack([src[valid], dst[valid]], axis=0)


def assign_item_clusters(
    user_idx: np.ndarray,
    item_idx: np.ndarray,
    num_items: int,
    num_clusters: int = 32,
    seed: int = 0,
    max_items_for_svd: int = 50_000,
) -> np.ndarray:
    """Group items into macro clusters when explicit categories are unavailable.

    We factorise the sparse item-user co-occurrence matrix with a truncated SVD and
    run k-means on the resulting item factors. Returns an int64 array [num_items].
    """
    num_clusters = int(min(num_clusters, max(num_items, 1)))
    rng = np.random.RandomState(seed)
    if num_items == 0:
        return np.zeros((0,), dtype=np.int64)

    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import svds

        mat = csr_matrix(
            (np.ones(len(item_idx), dtype=np.float32), (item_idx, user_idx)),
            shape=(num_items, int(user_idx.max()) + 1),
        )
        dim = int(min(32, min(mat.shape) - 1))
        if dim >= 1 and num_items > 1:
            _, _, vt = svds(mat, k=dim)
            feats = vt.T.astype(np.float32)
        else:
            feats = rng.randn(num_items, 8).astype(np.float32)
    except Exception:
        feats = rng.randn(num_items, 8).astype(np.float32)

    # Normalise features then run k-means++ style initialisation + Lloyd iterations.
    feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
    if num_clusters == 1:
        return np.zeros((num_items,), dtype=np.int64)
    centers = feats[rng.choice(num_items, size=num_clusters, replace=False)]
    labels = np.zeros((num_items,), dtype=np.int64)
    for _ in range(20):
        dists = (
            (feats ** 2).sum(axis=1, keepdims=True)
            - 2.0 * feats @ centers.T
            + (centers ** 2).sum(axis=1)[None, :]
        )
        new_labels = dists.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(num_clusters):
            mask = labels == c
            if mask.any():
                centers[c] = feats[mask].mean(axis=0)
    return labels.astype(np.int64)


def save_unified(
    users: Sequence,
    items: Sequence,
    timestamps: Sequence[float],
    modalities: Optional[Sequence[int]] = None,
    weights: Optional[Sequence[float]] = None,
    watch_time: Optional[Sequence[float]] = None,
    item_categories: Optional[np.ndarray] = None,
    social_edges: Optional[np.ndarray] = None,
    dataset: str = "dataset",
    out_dir: str = "data/processed",
    min_user_interactions: int = 3,
    min_item_interactions: int = 1,
    build_social: bool = False,
    social_top_k: int = 10,
    num_item_clusters: int = 32,
    seed: int = 0,
) -> str:
    """Remap ids, filter sparse entities, sort temporally and write ``.npz`` + meta."""
    os.makedirs(out_dir, exist_ok=True)
    users = np.asarray(users, dtype=np.int64)
    items = np.asarray(items, dtype=np.int64)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    n = len(users)
    if modalities is None:
        modalities = np.zeros(n, dtype=np.int64)
    modalities = np.asarray(modalities, dtype=np.int64)
    if weights is None:
        weights = np.ones(n, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    if watch_time is None:
        watch_time = np.full(n, -1.0, dtype=np.float32)
    watch_time = np.asarray(watch_time, dtype=np.float32)

    # Remap to contiguous ids.
    user_idx, unique_users = _remap_ids(users)
    item_idx, unique_items = _remap_ids(items)
    num_users, num_items = len(unique_users), len(unique_items)

    # Per-interaction category lookup aligned with the original sorted raw item ids.
    row_cat = None
    if item_categories is not None:
        raw_cats = np.asarray(item_categories, dtype=np.int64).reshape(-1)
        if len(raw_cats) == len(unique_items):
            row_cat = raw_cats[item_idx]

    # Iterative filtering of users / items with too few interactions.
    for _ in range(5):
        keep = np.ones(len(user_idx), dtype=bool)
        if min_user_interactions > 1:
            counts = np.bincount(user_idx, minlength=num_users)
            keep &= counts[user_idx] >= min_user_interactions
        if min_item_interactions > 1:
            counts = np.bincount(item_idx, minlength=num_items)
            keep &= counts[item_idx] >= min_item_interactions
        if keep.all():
            break
        user_idx, unique_users = _remap_ids(user_idx[keep])
        item_idx, unique_items = _remap_ids(item_idx[keep])
        timestamps = timestamps[keep]
        modalities = modalities[keep]
        weights = weights[keep]
        watch_time = watch_time[keep]
        if row_cat is not None:
            row_cat = row_cat[keep]
        num_users, num_items = len(unique_users), len(unique_items)

    # Sort by (user, time) for sequential modelling and temporal splitting.
    order = np.lexsort((timestamps, user_idx))
    user_idx, item_idx = user_idx[order], item_idx[order]
    timestamps, modalities = timestamps[order], modalities[order]
    weights, watch_time = weights[order], watch_time[order]
    if row_cat is not None:
        row_cat = row_cat[order]

    # Item categories / macro clusters.
    categories = np.full((num_items,), -1, dtype=np.int64)
    if row_cat is not None:
        categories[item_idx] = row_cat
        valid = categories >= 0
        if valid.any():
            _, inv = np.unique(categories[valid], return_inverse=True)
            categories[valid] = inv
    if (categories < 0).all():
        categories = assign_item_clusters(
            user_idx, item_idx, num_items, num_clusters=num_item_clusters, seed=seed
        )

    # Social edges (explicit, or implicit similarity graph when requested).
    # Raw user ids share the id space of the ``users`` input array.
    edges = np.zeros((2, 0), dtype=np.int64)
    has_social = False
    if social_edges is not None and np.asarray(social_edges).size > 0:
        raw = np.asarray(social_edges, dtype=np.int64)
        src, dst = raw[0], raw[1]
        src_m = np.searchsorted(unique_users, src)
        dst_m = np.searchsorted(unique_users, dst)
        valid = (src_m < num_users) & (dst_m < num_users)
        valid &= unique_users[np.clip(src_m, 0, num_users - 1)] == src
        valid &= unique_users[np.clip(dst_m, 0, num_users - 1)] == dst
        edges = np.stack([src_m[valid], dst_m[valid]], axis=0)
        has_social = edges.shape[1] > 0
    if not has_social and build_social:
        edges = build_implicit_social(user_idx, item_idx, num_users, top_k=social_top_k, seed=seed)
        has_social = edges.shape[1] > 0

    npz_path = os.path.join(out_dir, f"{dataset}.npz")
    arrays = dict(
        user_ids=user_idx,
        item_ids=item_idx,
        timestamps=timestamps,
        modalities=modalities.astype(np.int8),
        weights=weights.astype(np.float32),
        watch_time=watch_time.astype(np.float32),
        item_categories=categories.astype(np.int64),
    )
    if has_social:
        arrays["social_edges"] = edges.astype(np.int64)
    np.savez_compressed(npz_path, **arrays)

    info = get_dataset_info(dataset)
    meta = {
        "dataset": dataset,
        "source_url": info.get("url"),
        "domain": info.get("domain"),
        "num_users": int(num_users),
        "num_items": int(num_items),
        "num_interactions": int(len(user_idx)),
        "num_modalities": int(len(MODALITY_NAMES)),
        "modality_names": MODALITY_NAMES,
        "has_watch_time": bool((watch_time >= 0).any()),
        "has_social": bool(has_social),
        "num_social_edges": int(edges.shape[1]),
        "num_categories": int(categories.max() + 1) if len(categories) else 0,
        "time_min": float(timestamps.min()) if len(timestamps) else 0.0,
        "time_max": float(timestamps.max()) if len(timestamps) else 0.0,
    }
    meta_path = os.path.join(out_dir, f"{dataset}.meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[preprocess] saved {npz_path} ({len(user_idx)} interactions, "
          f"{num_users} users, {num_items} items)")
    return npz_path


# --------------------------------------------------------------------------- #
# Dataset specific converters
# --------------------------------------------------------------------------- #
def convert_kuairec(raw_dir: str, **kwargs) -> str:
    path = _find_file(raw_dir, ["big_matrix.csv", "small_matrix.csv", "kuairec.csv"])
    if path is None:
        raise FileNotFoundError(
            f"No KuaiRec matrix found in {raw_dir}. Download from https://kuairec.com/ and "
            "place big_matrix.csv (or small_matrix.csv) there."
        )
    users, items, times, mods, weights, watch = [], [], [], [], [], []
    for row in _iter_rows(path):
        uid = _pick(row, ["user_id", "user"])
        iid = _pick(row, ["item_id", "item", "video_id"])
        ts = _pick(row, ["timestamp", "time", "date"])
        if uid is None or iid is None or ts is None:
            continue
        users.append(int(float(uid)))
        items.append(int(float(iid)))
        times.append(_to_timestamp(ts))
        mods.append(0)
        wr = _pick(row, ["watch_ratio", "play_time", "watch_time"])
        w = float(wr) if wr is not None else 1.0
        weights.append(1.0)
        watch.append(w)
    return save_unified(users, items, times, mods, weights, watch, dataset="kuairec", **kwargs)


def convert_taobao(raw_dir: str, **kwargs) -> str:
    path = _find_file(raw_dir, ["userbehavior.csv", "taobao.csv", "user_behavior.csv"])
    if path is None:
        raise FileNotFoundError(
            f"No UserBehavior.csv found in {raw_dir}. Download from "
            "https://tianchi.aliyun.com/dataset/649"
        )
    behavior_map = {"pv": 0, "view": 0, "click": 0, "fav": 1, "favorite": 1, "cart": 1, "buy": 2, "purchase": 2}
    users, items, times, mods, weights, watch = [], [], [], [], [], []
    cat_per_item: Dict[int, int] = {}
    for row in _iter_rows(path):
        uid = _pick(row, ["user_id", "user"])
        iid = _pick(row, ["item_id", "item"])
        ts = _pick(row, ["timestamp", "time"])
        if uid is None or iid is None or ts is None:
            continue
        behavior = (_pick(row, ["behavior_type", "behavior", "type"]) or "pv").lower()
        users.append(int(float(uid)))
        items.append(int(float(iid)))
        times.append(_to_timestamp(ts))
        mods.append(behavior_map.get(behavior, 0))
        weights.append(1.0)
        watch.append(-1.0)
        cat = _pick(row, ["category_id", "category"])
        if cat is not None:
            cat_per_item[int(float(iid))] = int(float(cat))
    categories = None
    if cat_per_item:
        raw_items = np.array(items, dtype=np.int64)
        unique_items = np.unique(raw_items)
        cat_lookup = {it: cat_per_item.get(int(it), -1) for it in unique_items}
        categories = np.array([cat_lookup[int(it)] for it in unique_items], dtype=np.int64)
    return save_unified(users, items, times, mods, weights, watch, item_categories=categories,
                        dataset="taobao", **kwargs)


def convert_ml20m(raw_dir: str, **kwargs) -> str:
    path = _find_file(raw_dir, ["ratings.csv", "rating.csv"])
    if path is None:
        raise FileNotFoundError(
            f"No ratings.csv found in {raw_dir}. Download MovieLens-20M from "
            "https://grouplens.org/datasets/movielens/20m/"
        )
    users, items, times, mods, weights, watch = [], [], [], [], [], []
    for row in _iter_rows(path):
        uid = _pick(row, ["userid", "user_id"])
        iid = _pick(row, ["movieid", "item_id", "itemid"])
        ts = _pick(row, ["timestamp", "time"])
        if uid is None or iid is None or ts is None:
            continue
        users.append(int(float(uid)))
        items.append(int(float(iid)))
        times.append(_to_timestamp(ts))
        mods.append(0)
        rating = _pick(row, ["rating"])
        weights.append(float(rating) if rating is not None else 1.0)
        watch.append(-1.0)

    # Optional genre categories from movies.csv
    categories = None
    movies_path = _find_file(raw_dir, ["movies.csv"])
    if movies_path is not None:
        genre_map: Dict[int, int] = {}
        for row in _iter_rows(movies_path):
            mid = _pick(row, ["movieid", "movie_id", "item_id"])
            genres = _pick(row, ["genres", "genre"])
            if mid is None:
                continue
            first_genre = (genres or "").split("|")[0]
            genre_map[int(float(mid))] = abs(hash(first_genre)) % 64
        unique_items = np.unique(np.array(items, dtype=np.int64))
        categories = np.array([genre_map.get(int(i), -1) for i in unique_items], dtype=np.int64)
    return save_unified(users, items, times, mods, weights, watch, item_categories=categories,
                        dataset="ml20m", **kwargs)


def convert_yelp(raw_dir: str, **kwargs) -> str:
    review_path = _find_file(raw_dir, ["review.json", "yelp_review.csv", "reviews.csv"])
    if review_path is None:
        raise FileNotFoundError(
            f"No review.json found in {raw_dir}. Download the Yelp Open Dataset from "
            "https://business.yelp.com/data/resources/open-dataset/"
        )
    users, items, times, mods, weights, watch = [], [], [], [], [], []
    if review_path.endswith(".json"):
        iterator = _iter_json_lines(review_path)
    else:
        iterator = _iter_rows(review_path)
    for row in iterator:
        uid = row.get("user_id") or row.get("user")
        iid = row.get("business_id") or row.get("item_id") or row.get("business")
        ts = row.get("date") or row.get("timestamp") or row.get("time")
        if uid is None or iid is None or ts is None:
            continue
        users.append(uid)
        items.append(iid)
        times.append(_to_timestamp(ts))
        mods.append(0)
        stars = row.get("stars") or row.get("rating")
        weights.append(float(stars) if stars is not None else 1.0)
        watch.append(-1.0)

    # Remap string ids locally before building social edges.
    _, user_codes = np.unique(np.array([str(u) for u in users]), return_inverse=True)
    _, item_codes = np.unique(np.array([str(i) for i in items]), return_inverse=True)
    unique_users = np.unique(np.array([str(u) for u in users]))
    user_to_code = {str(u): idx for idx, u in enumerate(unique_users)}

    social_edges = None
    user_path = _find_file(raw_dir, ["user.json", "yelp_user.csv", "users.csv"])
    if user_path is not None:
        src, dst = [], []
        iterator = _iter_json_lines(user_path) if user_path.endswith(".json") else _iter_rows(user_path)
        for row in iterator:
            uid = row.get("user_id") or row.get("user")
            friends = row.get("friends")
            if uid is None or not friends:
                continue
            if isinstance(friends, str):
                friends = [f.strip() for f in friends.split(",") if f.strip()]
            if str(uid) not in user_to_code:
                continue
            s = user_to_code[str(uid)]
            for fid in friends:
                if str(fid) in user_to_code:
                    src.append(s)
                    dst.append(user_to_code[str(fid)])
        if src:
            social_edges = np.stack([np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64)], axis=0)

    return save_unified(
        user_codes.astype(np.int64), item_codes.astype(np.int64), times, mods, weights, watch,
        social_edges=social_edges, dataset="yelp", **kwargs,
    )


def _convert_rating_trust(dataset: str, raw_dir: str, **kwargs) -> str:
    rating_path = _find_file(raw_dir, ["ratings.csv", "rating.csv", "ratings.txt", "ratings.tsv"])
    if rating_path is None:
        raise FileNotFoundError(f"No ratings file found in {raw_dir} for {dataset}")
    users, items, times, mods, weights, watch = [], [], [], [], [], []
    for row in _iter_rows(rating_path):
        uid = _pick(row, ["user_id", "user", "userid", "u_id"])
        iid = _pick(row, ["item_id", "item", "itemid", "movie_id", "product_id"])
        if uid is None or iid is None:
            continue
        users.append(uid)
        items.append(iid)
        ts = _pick(row, ["timestamp", "time", "date"])
        times.append(_to_timestamp(ts) if ts is not None else 0.0)
        mods.append(0)
        rating = _pick(row, ["rating", "score", "stars", "value"])
        weights.append(float(rating) if rating is not None else 1.0)
        watch.append(-1.0)

    unique_users = np.unique(np.array([str(u) for u in users]))
    user_to_code = {str(u): idx for idx, u in enumerate(unique_users)}
    _, item_codes = np.unique(np.array([str(i) for i in items]), return_inverse=True)
    user_codes = np.array([user_to_code[str(u)] for u in users], dtype=np.int64)

    social_edges = None
    trust_path = _find_file(raw_dir, ["trust.csv", "trust.txt", "trust.tsv", "trust_network.csv"])
    if trust_path is not None:
        src, dst = [], []
        for row in _iter_rows(trust_path):
            s = _pick(row, ["trustor_id", "source", "src", "user_id", "u", "from"])
            d = _pick(row, ["trustee_id", "target", "dst", "trusted_id", "v", "to"])
            if s is None or d is None:
                continue
            if str(s) in user_to_code and str(d) in user_to_code:
                src.append(user_to_code[str(s)])
                dst.append(user_to_code[str(d)])
        if src:
            social_edges = np.stack([np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64)], axis=0)

    return save_unified(
        user_codes, item_codes.astype(np.int64), times, mods, weights, watch,
        social_edges=social_edges, dataset=dataset, **kwargs,
    )


def convert_generic(dataset: str, raw_dir: str, **kwargs) -> str:
    path = _find_file(raw_dir, ["interactions.csv", "interactions.tsv", f"{dataset}.csv", "data.csv"])
    if path is None:
        raise FileNotFoundError(f"No interactions csv found in {raw_dir} for {dataset}")
    users, items, times, mods, weights, watch = [], [], [], [], [], []
    for row in _iter_rows(path):
        uid = _pick(row, ["user_id", "user", "uid"])
        iid = _pick(row, ["item_id", "item", "iid", "video_id"])
        ts = _pick(row, ["timestamp", "time", "date"])
        if uid is None or iid is None or ts is None:
            continue
        users.append(uid)
        items.append(iid)
        times.append(_to_timestamp(ts))
        mod = _pick(row, ["modality", "behavior_type", "behavior", "type"])
        mods.append(int(float(mod)) if mod is not None and str(mod).replace(".", "", 1).isdigit() else 0)
        rating = _pick(row, ["rating", "weight", "score"])
        weights.append(float(rating) if rating is not None else 1.0)
        wt = _pick(row, ["watch_time", "duration", "play_time"])
        watch.append(float(wt) if wt is not None else -1.0)
    unique_users = np.unique(np.array([str(u) for u in users]))
    unique_items = np.unique(np.array([str(i) for i in items]))
    u_map = {str(u): i for i, u in enumerate(unique_users)}
    i_map = {str(i): j for j, i in enumerate(unique_items)}
    user_codes = np.array([u_map[str(u)] for u in users], dtype=np.int64)
    item_codes = np.array([i_map[str(i)] for i in items], dtype=np.int64)
    return save_unified(
        user_codes, item_codes, times, mods, weights, watch, dataset=dataset, **kwargs
    )


CONVERTERS = {
    "kuairec": convert_kuairec,
    "taobao": convert_taobao,
    "ml20m": convert_ml20m,
    "yelp": convert_yelp,
    "ciao": lambda raw_dir, **kw: _convert_rating_trust("ciao", raw_dir, **kw),
    "epinions": lambda raw_dir, **kw: _convert_rating_trust("epinions", raw_dir, **kw),
    "wechat": lambda raw_dir, **kw: convert_generic("wechat", raw_dir, **kw),
    "ijcai": lambda raw_dir, **kw: convert_generic("ijcai", raw_dir, **kw),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess raw datasets into unified ST-SDERec format")
    parser.add_argument("--dataset", required=True, type=str)
    parser.add_argument("--raw_dir", required=True, type=str)
    parser.add_argument("--out_dir", default="data/processed", type=str)
    parser.add_argument("--min_user_interactions", default=3, type=int)
    parser.add_argument("--min_item_interactions", default=1, type=int)
    parser.add_argument("--build_implicit_social", action="store_true",
                        help="Build implicit user relation graph from interaction similarity")
    parser.add_argument("--social_top_k", default=10, type=int)
    parser.add_argument("--num_item_clusters", default=32, type=int)
    parser.add_argument("--seed", default=0, type=int)
    args = parser.parse_args()

    dataset = canonical_name(args.dataset)
    if dataset not in CONVERTERS:
        raise SystemExit(f"Unknown dataset {dataset}. Options: {sorted(CONVERTERS)}")
    CONVERTERS[dataset](
        args.raw_dir,
        out_dir=args.out_dir,
        min_user_interactions=args.min_user_interactions,
        min_item_interactions=args.min_item_interactions,
        build_social=args.build_implicit_social,
        social_top_k=args.social_top_k,
        num_item_clusters=args.num_item_clusters,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
