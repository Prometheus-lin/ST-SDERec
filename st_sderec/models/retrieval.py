"""Distribution-aware two-stage retrieval (Section 2.5.2, Eq. 16-17).

Stage 1: mean-based candidate generation with Maximum Inner Product Search (HNSW when
``hnswlib`` is installed, FAISS when ``faiss`` is installed, exact search otherwise).
Stage 2: uncertainty-aware re-ranking with the exploration bonus ``Tr(Sigma_u diag(E_i))``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch


class MIPSIndex:
    """Maximum inner product search index with automatic backend selection."""

    def __init__(self, embeddings: np.ndarray, backend: str = "auto") -> None:
        self.embeddings = np.ascontiguousarray(embeddings.astype(np.float32))
        self.num_items, self.dim = self.embeddings.shape
        self.backend = self._select_backend(backend)
        self._index = None
        if self.backend == "hnsw":
            self._build_hnsw()
        elif self.backend == "faiss":
            self._build_faiss()

    def _select_backend(self, backend: str) -> str:
        if backend in ("exact", "hnsw", "faiss"):
            return backend
        try:
            import hnswlib  # noqa: F401

            return "hnsw"
        except ImportError:
            pass
        try:
            import faiss  # noqa: F401

            return "faiss"
        except ImportError:
            return "exact"

    def _build_hnsw(self) -> None:
        import hnswlib

        index = hnswlib.Index(space="ip", dim=self.dim)
        index.init_index(max_elements=self.num_items, ef_construction=200, M=16)
        index.add_items(self.embeddings, np.arange(self.num_items))
        index.set_ef(max(64, min(200, self.num_items)))
        self._index = index

    def _build_faiss(self) -> None:
        import faiss

        index = faiss.IndexFlatIP(self.dim)
        index.add(self.embeddings)
        self._index = index

    def search(self, queries: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(indices, scores)`` of the top-k candidates per query."""
        queries = np.ascontiguousarray(queries.astype(np.float32))
        k = int(min(k, self.num_items))
        if self.backend == "hnsw":
            labels, distances = self._index.knn_query(queries, k=k)
            scores = 1.0 - distances  # hnswlib returns inner-product distance = 1 - ip
            return labels, scores
        if self.backend == "faiss":
            scores, labels = self._index.search(queries, k)
            return labels, scores
        # Exact fallback
        sims = queries @ self.embeddings.T
        idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        rows = np.arange(queries.shape[0])[:, None]
        order = np.argsort(-sims[rows, idx], axis=1)
        idx = idx[rows, order]
        return idx, sims[rows, idx]


class DistributionAwareRetriever:
    """Two-stage retrieval combining MIPS candidates with uncertainty re-ranking."""

    def __init__(
        self,
        item_embeddings: np.ndarray,
        top_k_candidates: int = 1000,
        lambda_explore: float = 0.1,
        backend: str = "auto",
    ) -> None:
        self.item_embeddings = np.asarray(item_embeddings, dtype=np.float32)
        self.top_k_candidates = int(top_k_candidates)
        self.lambda_explore = float(lambda_explore)
        self.index = MIPSIndex(self.item_embeddings, backend=backend)

    def retrieve(
        self,
        mu: torch.Tensor,
        sigma_diag: torch.Tensor,
        top_k: int = 10,
        lambda_explore: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Stage 1 MIPS on ``mu`` followed by Stage 2 Eq. 17 re-ranking.

        Returns top-k item indices and scores, shape ``[B, top_k]`` each.
        """
        lam = self.lambda_explore if lambda_explore is None else float(lambda_explore)
        mu_np = mu.detach().float().cpu().numpy()
        sigma_np = sigma_diag.detach().float().cpu().numpy()
        k_cand = min(max(self.top_k_candidates, top_k), self.index.num_items)

        candidates, _ = self.index.search(mu_np, k_cand)           # [B, k_cand]
        cand_emb = self.item_embeddings[candidates]                # [B, k_cand, d]
        mean_score = np.einsum("bd,bkd->bk", mu_np, cand_emb)
        explore_score = np.einsum("bd,bkd->bk", sigma_np, cand_emb)
        scores = mean_score + lam * explore_score
        order = np.argsort(-scores, axis=1)[:, :top_k]
        top_idx = np.take_along_axis(candidates, order, axis=1)
        top_scores = np.take_along_axis(scores, order, axis=1)
        return top_idx, top_scores
