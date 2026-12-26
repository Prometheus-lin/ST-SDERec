"""Multi-Granularity Dynamic Hypergraph Encoder (Section 2.2).

Implements:

* Dynamic hyperedge construction at three granularities (Micro / Meso / Macro);
* Time-aware hypergraph convolution (Eq. 3);
* Hierarchical context aggregation with a recency-conditioned gating network (Eq. 4);
* Hypergraph uncertainty features used by the diffusion coefficient (Eq. 7).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SparseIncidence:
    """Weighted hypergraph incidence matrix stored in COO form."""

    rows: torch.Tensor          # [nnz] node indices
    cols: torch.Tensor          # [nnz] hyperedge indices
    vals: torch.Tensor          # [nnz] incidence weights w((v, e), t)
    edge_weights: torch.Tensor  # [num_edges] diagonal of W_e
    num_nodes: int
    num_edges: int

    def sparse(self) -> torch.Tensor:
        index = torch.stack([self.rows, self.cols], dim=0)
        return torch.sparse_coo_tensor(index, self.vals, (self.num_nodes, self.num_edges)).coalesce()


def propagate_hypergraph(z: torch.Tensor, inc: SparseIncidence) -> torch.Tensor:
    """One propagation step ``D_v^{-1/2} H W_e D_e^{-1} H^T D_v^{-1/2} Z``."""
    device = z.device
    H = inc.sparse()
    HT = H.transpose(0, 1).coalesce()

    # Weighted node degree D_v = diag(sum_e H_{v,e} W_e) and edge degree D_e = diag(sum_v H_{v,e}).
    dv = torch.zeros(inc.num_nodes, device=device, dtype=z.dtype)
    dv.index_add_(0, inc.rows, inc.vals * inc.edge_weights[inc.cols])
    de = torch.zeros(inc.num_edges, device=device, dtype=z.dtype)
    de.index_add_(0, inc.cols, inc.vals)

    dv_inv_sqrt = dv.clamp_min(1e-12).pow(-0.5)
    de_inv = de.clamp_min(1e-12).pow(-1.0)

    a = z * dv_inv_sqrt.unsqueeze(-1)
    b = torch.sparse.mm(HT, a)                                # [E, d]
    b = b * (inc.edge_weights * de_inv).unsqueeze(-1)
    c = torch.sparse.mm(H, b)                                 # [N, d]
    return c * dv_inv_sqrt.unsqueeze(-1)


class HypergraphConv(nn.Module):
    """Time-aware hypergraph convolution layer (Eq. 3)."""

    def __init__(self, dim: int, dropout: float = 0.1, activation: str = "elu") -> None:
        super().__init__()
        self.linear = nn.Linear(dim, dim)  # projection matrix Theta^(l)
        self.dropout = nn.Dropout(dropout)
        self.activation = activation

    def forward(self, z: torch.Tensor, inc: SparseIncidence) -> torch.Tensor:
        out = propagate_hypergraph(z, inc)
        out = self.linear(out)
        if self.activation == "elu":
            out = F.elu(out)
        elif self.activation == "relu":
            out = F.relu(out)
        elif self.activation == "gelu":
            out = F.gelu(out)
        else:
            raise ValueError(f"Unknown activation {self.activation}")
        return self.dropout(out)


def _concat_incidence(inc_a: SparseIncidence, inc_b: SparseIncidence) -> SparseIncidence:
    """Concatenate two incidence matrices sharing the same node set."""
    assert inc_a.num_nodes == inc_b.num_nodes
    offset = inc_a.num_edges
    return SparseIncidence(
        rows=torch.cat([inc_a.rows, inc_b.rows]),
        cols=torch.cat([inc_a.cols, inc_b.cols + offset]),
        vals=torch.cat([inc_a.vals, inc_b.vals]),
        edge_weights=torch.cat([inc_a.edge_weights, inc_b.edge_weights]),
        num_nodes=inc_a.num_nodes,
        num_edges=inc_a.num_edges + inc_b.num_edges,
    )


class MultiGranularityHypergraphEncoder(nn.Module):
    """Dynamic multi-granularity hypergraph encoder providing ``X_u(0)`` and ``C_u(t)``."""

    def __init__(self, cfg: Dict, num_users: int, num_items: int, num_modalities: int = 4) -> None:
        super().__init__()
        d = int(cfg["embed_dim"])
        hidden = int(cfg["hidden_dim"])
        self.d = d
        self.num_layers = int(cfg["num_layers"])
        self.dropout_rate = float(cfg["dropout"])
        self.micro_window_sec = float(cfg["micro_window_min"]) * 60.0
        self.meso_window_sec = float(cfg["meso_window_hours"]) * 3600.0
        self.macro_window_sec = float(cfg["macro_window_days"]) * 86400.0
        self.meso_top_k = int(cfg["meso_top_k_items"])
        self.num_meso_clusters = int(cfg["num_meso_clusters"])
        self.meso_temperature = float(cfg.get("meso_temperature", 0.1))
        self.use_multi_scale = bool(cfg.get("use_multi_scale", True))

        # Node embeddings
        self.user_embedding = nn.Embedding(num_users, d)
        self.item_embedding = nn.Embedding(num_items, d)
        nn.init.normal_(self.user_embedding.weight, std=0.02)
        nn.init.normal_(self.item_embedding.weight, std=0.02)

        # Learnable temporal-decay coefficients beta (kept positive via softplus) and
        # per-modality interaction weights (view / favorite / purchase / share).
        self.beta_micro = nn.Parameter(torch.tensor(float(cfg.get("beta_micro_init", 0.5))))
        self.beta_meso = nn.Parameter(torch.tensor(float(cfg.get("beta_meso_init", 0.5))))
        self.beta_macro = nn.Parameter(torch.tensor(float(cfg.get("beta_macro_init", 0.1))))
        self.modality_weight_logits = nn.Parameter(torch.zeros(num_modalities))

        # Learnable hyperedge weights W_e (one scale per hyperedge type).
        self.edge_scale_micro = nn.Parameter(torch.tensor(1.0))
        self.edge_scale_meso = nn.Parameter(torch.tensor(1.0))
        self.edge_scale_macro_item = nn.Parameter(torch.tensor(1.0))
        self.edge_scale_macro_social = nn.Parameter(torch.tensor(1.0))

        # Meso latent interest clusters (centroids over user embeddings).
        self.meso_centroids = nn.Parameter(torch.randn(self.num_meso_clusters, d) * 0.02)

        # Time-aware hypergraph convolution stacks, one branch per granularity.
        self.micro_convs = nn.ModuleList(
            [HypergraphConv(d, self.dropout_rate) for _ in range(self.num_layers)]
        )
        self.meso_convs = nn.ModuleList(
            [HypergraphConv(d, self.dropout_rate) for _ in range(self.num_layers)]
        )
        self.macro_convs = nn.ModuleList(
            [HypergraphConv(d, self.dropout_rate) for _ in range(self.num_layers)]
        )

        # Recency-conditioned gating network for hierarchical context aggregation (Eq. 4).
        self.temporal_gate = nn.Sequential(
            nn.Linear(2, 32), nn.GELU(), nn.Linear(32, 3)
        )

        # Initial state X_u(0) from the three granularity-specific user representations.
        self.state_init = nn.Sequential(
            nn.Linear(3 * d, hidden), nn.GELU(), nn.Linear(hidden, d)
        )

        # Uncertainty estimation head: HGCN_uncert(X_u(t), G_t) (Eq. 7).
        self.uncert_conv = HypergraphConv(d, self.dropout_rate)
        self.uncert_proj = nn.Sequential(
            nn.Linear(4 * d, hidden), nn.GELU(), nn.Linear(hidden, d)
        )

    # ------------------------------------------------------------------ #
    # Hyperedge construction
    # ------------------------------------------------------------------ #
    def _build_micro(
        self,
        user_ids: torch.Tensor,
        hist_items: torch.Tensor,
        hist_times: torch.Tensor,
        hist_mods: torch.Tensor,
        valid: torch.Tensor,
        inv_full: torch.Tensor,
        dt_sec: torch.Tensor,
        mod_w: torch.Tensor,
        num_nodes: int,
        B: int,
    ) -> SparseIncidence:
        device = user_ids.device
        beta = F.softplus(self.beta_micro)
        in_window = valid & (dt_sec <= self.micro_window_sec)
        weights = (mod_w * valid.float() * torch.exp(-beta * dt_sec / 3600.0)).float()

        # Each user defines one micro hyperedge: {user u} U {items in sliding window}.
        b_idx = torch.arange(B, device=device).unsqueeze(1).expand_as(hist_items)
        rows = torch.cat([
            torch.arange(B, device=device),
            (B + inv_full[in_window]),
        ])
        cols = torch.cat([
            torch.arange(B, device=device),
            b_idx[in_window],
        ])
        vals = torch.cat([
            torch.ones(B, device=device),
            weights[in_window],
        ]).float()
        edge_weights = F.softplus(self.edge_scale_micro) * torch.ones(B, device=device)
        return SparseIncidence(rows.long(), cols.long(), vals, edge_weights, num_nodes, B)

    def _build_meso(
        self,
        user_emb: torch.Tensor,
        hist_items: torch.Tensor,
        valid: torch.Tensor,
        inv_full: torch.Tensor,
        dt_sec: torch.Tensor,
        mod_w: torch.Tensor,
        num_nodes: int,
        num_items_active: int,
    ) -> SparseIncidence:
        device = user_emb.device
        B = user_emb.shape[0]
        Kc = self.num_meso_clusters
        M = num_items_active

        # Soft cluster assignment driven by user embeddings.
        centroids = F.normalize(self.meso_centroids, dim=-1)
        assign = torch.softmax(
            F.normalize(user_emb, dim=-1) @ centroids.t() / self.meso_temperature, dim=-1
        )  # [B, Kc]

        beta = F.softplus(self.beta_meso)
        in_window = valid & (dt_sec <= self.meso_window_sec)
        weights = (mod_w * valid.float() * torch.exp(-beta * dt_sec / 3600.0)).float()

        # Cluster-item mass from medium-term interactions.
        idx = inv_full[in_window]                       # active item indices [n]
        w = weights[in_window]                          # [n]
        a = assign.unsqueeze(1).expand(-1, valid.shape[1], -1)[in_window]   # [n, Kc]
        mass = torch.zeros(Kc, M, device=device, dtype=user_emb.dtype)
        if idx.numel() > 0:
            mass.index_add_(1, idx, (a * w.unsqueeze(-1)).t())

        k = min(self.meso_top_k, M)
        topv, topi = mass.topk(k, dim=1)               # [Kc, k]
        keep = topv > 1e-8

        cluster_idx = torch.arange(Kc, device=device).unsqueeze(1).expand(Kc, k)
        rows_items = (B + topi)[keep]
        cols_items = cluster_idx[keep]
        vals_items = topv[keep]

        # Users attached to their latent clusters (soft incidence weight).
        keep_u = assign > 1e-4
        rows_users = torch.arange(B, device=device).unsqueeze(1).expand(B, Kc)[keep_u]
        cols_users = torch.arange(Kc, device=device).unsqueeze(0).expand(B, Kc)[keep_u]
        vals_users = assign[keep_u]

        rows = torch.cat([rows_items, rows_users]).long()
        cols = torch.cat([cols_items, cols_users]).long()
        vals = torch.cat([vals_items, vals_users]).float()
        edge_weights = F.softplus(self.edge_scale_meso) * torch.ones(Kc, device=device)
        return SparseIncidence(rows, cols, vals, edge_weights, num_nodes, Kc)

    def _build_macro(
        self,
        user_ids: torch.Tensor,
        hist_items: torch.Tensor,
        valid: torch.Tensor,
        inv_full: torch.Tensor,
        dt_sec: torch.Tensor,
        mod_w: torch.Tensor,
        active_items: torch.Tensor,
        item_categories: torch.Tensor,
        social_adj: Optional[Dict[int, np.ndarray]],
        num_nodes: int,
    ) -> SparseIncidence:
        device = user_ids.device
        B = user_ids.shape[0]
        M = active_items.shape[0]

        # ---- (a) Item-category / macro-cluster hyperedges (snapshot relation) ----
        cats = item_categories[active_items] if item_categories.numel() > 0 else torch.zeros_like(active_items)
        present, cinv = torch.unique(cats, return_inverse=True)
        Cp = present.numel()

        rows_item = B + torch.arange(M, device=device)
        cols_item = cinv.long()
        vals_item = torch.ones(M, device=device, dtype=torch.float32)

        beta = F.softplus(self.beta_macro)
        in_window = valid & (dt_sec <= self.macro_window_sec)
        w_long = (mod_w * valid.float() * torch.exp(-beta * dt_sec / 86400.0)).float()
        ucm = torch.zeros(B, Cp, device=device, dtype=torch.float32)
        if in_window.any():
            item_idx = cinv[inv_full[in_window]].long()
            b_pos = torch.arange(B, device=device).unsqueeze(1).expand_as(hist_items)[in_window]
            ucm.view(-1).index_add_(0, b_pos * Cp + item_idx, w_long[in_window])
        else:
            pass
        keep_u = ucm > 1e-5
        rows_user = torch.arange(B, device=device).unsqueeze(1).expand(B, Cp)[keep_u]
        cols_user = torch.arange(Cp, device=device).unsqueeze(0).expand(B, Cp)[keep_u]
        vals_user = ucm[keep_u]

        rows = [rows_item, rows_user]
        cols = [cols_item, cols_user]
        vals = [vals_item, vals_user]
        edge_weights = [F.softplus(self.edge_scale_macro_item) * torch.ones(Cp, device=device)]
        num_edges = Cp

        # ---- (b) Social-circle hyperedges (ego-network circles, if available) ----
        if social_adj:
            uid_list = user_ids.detach().cpu().numpy().tolist()
            uid_to_b = {int(uid): b for b, uid in enumerate(uid_list)}
            # One social-circle hyperedge per user in the batch.
            s_rows: List[int] = []
            s_cols: List[int] = []
            for b, uid in enumerate(uid_list):
                s_rows.append(b)
                s_cols.append(num_edges + b)
                friends = social_adj.get(int(uid))
                if friends is None:
                    continue
                for fid in friends.tolist():
                    fb = uid_to_b.get(int(fid))
                    if fb is not None and fb != b:
                        s_rows.append(fb)
                        s_cols.append(num_edges + b)
            if s_rows:
                rows.append(torch.tensor(s_rows, device=device, dtype=torch.long))
                cols.append(torch.tensor(s_cols, device=device, dtype=torch.long))
                vals.append(torch.ones(len(s_rows), device=device, dtype=torch.float32))
                edge_weights.append(F.softplus(self.edge_scale_macro_social) * torch.ones(B, device=device))
                num_edges += B

        return SparseIncidence(
            rows=torch.cat(rows).long(),
            cols=torch.cat(cols).long(),
            vals=torch.cat(vals).float(),
            edge_weights=torch.cat(edge_weights).float(),
            num_nodes=num_nodes,
            num_edges=num_edges,
        )

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #
    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        item_categories: torch.Tensor,
        social_adj: Optional[Dict[int, np.ndarray]] = None,
        ref_time: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        device = batch["user_id"].device
        user_ids = batch["user_id"]
        hist_items = batch["hist_items"]
        hist_times = batch["hist_times"].to(torch.float64)
        hist_mods = batch["hist_mods"]
        hist_len = batch["hist_len"]
        B, L = hist_items.shape

        if ref_time is None:
            ref_time = batch["target_time"]
        ref_time = ref_time.to(torch.float64)

        pos = torch.arange(L, device=device).unsqueeze(0)
        valid = pos < hist_len.unsqueeze(1)                                # [B, L]

        # Active items in this batch -> local node indices B .. B+M-1.
        valid_items = hist_items[valid]
        if valid_items.numel() == 0:
            # Degenerate batch: fall back to a single dummy item node.
            valid_items = torch.zeros(1, dtype=torch.long, device=device)
            valid = valid.clone()
            valid[0, 0] = True
            hist_items = hist_items.clone()
            hist_items[0, 0] = 0
            hist_len = hist_len.clone()
            hist_len[0] = torch.clamp(hist_len[0], min=1)
        active_items, inv = torch.unique(valid_items, return_inverse=True)
        M = active_items.shape[0]
        inv_full = torch.full((B, L), -1, dtype=torch.long, device=device)
        inv_full[valid] = inv

        dt_sec = (ref_time.unsqueeze(1) - hist_times).clamp_min(0.0)
        dt_sec = torch.where(valid, dt_sec, torch.zeros_like(dt_sec))

        mod_weights = F.softplus(self.modality_weight_logits)
        mod_w = mod_weights[hist_mods] * valid.float()

        user_emb = self.user_embedding(user_ids)                           # [B, d]
        item_emb = self.item_embedding(active_items)                       # [M, d]
        z0 = torch.cat([user_emb, item_emb], dim=0)                        # [B+M, d]
        num_nodes = B + M

        inc_micro = self._build_micro(
            user_ids, hist_items, hist_times, hist_mods, valid, inv_full, dt_sec, mod_w, num_nodes, B
        )
        inc_meso = self._build_meso(
            user_emb, hist_items, valid, inv_full, dt_sec, mod_w, num_nodes, M
        )
        inc_macro = self._build_macro(
            user_ids, hist_items, valid, inv_full, dt_sec, mod_w,
            active_items, item_categories.to(device), social_adj, num_nodes,
        )

        # ---- Time-aware hypergraph convolution per granularity (Eq. 3) ----
        z_micro = z0
        for conv in self.micro_convs:
            z_micro = conv(z_micro, inc_micro)
        z_meso = z0
        for conv in self.meso_convs:
            z_meso = conv(z_meso, inc_meso)
        z_macro = z0
        for conv in self.macro_convs:
            z_macro = conv(z_macro, inc_macro)

        z_micro_u, z_meso_u, z_macro_u = z_micro[:B], z_meso[:B], z_macro[:B]

        # ---- Hierarchical context aggregation (Eq. 4) ----
        last_idx = (hist_len - 1).clamp_min(0)
        last_time = hist_times.gather(1, last_idx.unsqueeze(1)).squeeze(1)
        elapsed_hours = (ref_time - last_time).clamp_min(0.0) / 3600.0
        gate_input = torch.stack(
            [torch.log1p(elapsed_hours), elapsed_hours.clamp_max(24.0) / 24.0], dim=-1
        ).float()
        alpha = torch.softmax(self.temporal_gate(gate_input), dim=-1)      # [B, 3]
        if self.use_multi_scale:
            context = (
                alpha[:, 0:1] * z_micro_u + alpha[:, 1:2] * z_meso_u + alpha[:, 2:3] * z_macro_u
            )
            state_input = torch.cat([z_micro_u, z_meso_u, z_macro_u], dim=-1)
        else:
            # Ablation "w/o Multi-Scale": a single time-scale (micro) representation.
            alpha = torch.tensor([1.0, 0.0, 0.0], device=device).unsqueeze(0).expand(B, 3)
            context = z_micro_u
            state_input = torch.cat([z_micro_u, z_micro_u, z_micro_u], dim=-1)

        # ---- Initial interest state X_u(0) ----
        init_state = self.state_init(state_input)

        # ---- Local hypergraph variance for uncertainty-aware diffusion ----
        beta_m = F.softplus(self.beta_micro)
        in_win = valid & (dt_sec <= self.micro_window_sec)
        w_win = (mod_w * torch.exp(-beta_m * dt_sec / 3600.0) * in_win.float()).float()   # [B, L]
        safe_idx = torch.where(valid, inv_full, torch.zeros_like(inv_full)).long()
        pos_emb = item_emb[safe_idx]                                         # [B, L, d]
        w_sum = w_win.sum(dim=1, keepdim=True).clamp_min(1e-8)
        mean_emb = (w_win.unsqueeze(-1) * pos_emb).sum(dim=1, keepdim=True) / w_sum.unsqueeze(-1)
        var_vec = (w_win.unsqueeze(-1) * (pos_emb - mean_emb) ** 2).sum(dim=1) / w_sum

        return {
            "z_micro": z_micro_u,
            "z_meso": z_meso_u,
            "z_macro": z_macro_u,
            "alpha": alpha,
            "context": context,
            "init_state": init_state,
            "var_vec": var_vec,
            "elapsed_hours": elapsed_hours.float(),
            "active_items": active_items,
            "item_emb_active": item_emb,
            "num_nodes": num_nodes,
            "inc_micro": inc_micro,
            "inc_meso": inc_meso,
            "inc_macro": inc_macro,
            "B": B,
        }

    def uncertainty_features(
        self, x_state: torch.Tensor, enc: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Compute ``HGCN_uncert(X_u(t), G_t)`` before the final Softplus.

        The current SDE state ``x_state`` replaces the user-node features and is
        propagated through the micro/meso hypergraph structure together with item
        embeddings; the output is fused with the local hypergraph variance.
        """
        B = enc["B"]
        inc_combined = _concat_incidence(enc["inc_micro"], enc["inc_meso"])
        node_features = torch.cat([x_state, enc["item_emb_active"]], dim=0)
        h = self.uncert_conv(node_features, inc_combined)[:B]
        z = torch.cat([h, enc["var_vec"], x_state, enc["context"]], dim=-1)
        return self.uncert_proj(z)
