"""GETNext for next-location prediction."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Time2Vec(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.w0 = nn.Parameter(torch.randn(1) * 0.1)
        self.b0 = nn.Parameter(torch.zeros(1))
        self.w = nn.Parameter(torch.randn(d_model - 1) * 0.1)
        self.b = nn.Parameter(torch.zeros(d_model - 1))

    def forward(self, t_hours: torch.Tensor):
        t = (t_hours % 24.0) / 24.0
        v0 = (self.w0 * t + self.b0).unsqueeze(-1)
        vp = torch.sin(t.unsqueeze(-1) * self.w + self.b)
        return torch.cat([v0, vp], dim=-1)


class GETNext(nn.Module):
    """SIGIR 2022 Global Trajectory Flow Graph GCN + Time2Vec Causal Transformer."""
    def __init__(self, num_locs: int, num_users: int, adj_norm: torch.Tensor, d_model: int = 256, nhead: int = 8, num_layers: int = 3, dropout: float = 0.2):
        super().__init__()
        self.num_locs = num_locs
        self.adj_norm = adj_norm
        self.loc_emb = nn.Embedding(num_locs, d_model, padding_idx=0)
        self.gcn1 = nn.Linear(d_model, d_model)
        self.gcn2 = nn.Linear(d_model, d_model)
        self.user_emb = nn.Embedding(num_users + 1, d_model)
        self.time2vec = Time2Vec(d_model)
        self.coord_proj = nn.Linear(2, d_model)
        self.pos_emb = nn.Embedding(128, d_model)
        self.emb_norm = nn.LayerNorm(d_model)
        self.emb_drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.out_proj = nn.Linear(d_model, d_model)

    def _gcn_poi_table(self):
        with torch.amp.autocast("cuda", enabled=False):
            x = self.loc_emb.weight.float()
            h1 = F.gelu(torch.sparse.mm(self.adj_norm, self.gcn1(x).float()))
            h2 = torch.sparse.mm(self.adj_norm, self.gcn2(h1).float())
            return x + 0.5 * h2

    def forward(self, locs: torch.Tensor, times: torch.Tensor, t_hours: torch.Tensor, coords_norm: torch.Tensor, uids: torch.Tensor):
        B, L = locs.shape
        poi_table = self._gcn_poi_table().to(coords_norm.dtype)
        pos = torch.arange(L, device=locs.device).unsqueeze(0)
        h = F.embedding(locs, poi_table) + self.time2vec(t_hours).to(coords_norm.dtype) + self.coord_proj(coords_norm) + self.user_emb(uids).unsqueeze(1) + self.pos_emb(pos)
        h = self.emb_drop(self.emb_norm(h))
        causal = torch.triu(torch.ones((L, L), device=locs.device, dtype=torch.bool), diagonal=1)
        h = self.encoder(h, mask=causal, src_key_padding_mask=(locs == 0))
        return F.linear(self.out_proj(h), poi_table)


def build_flow_graph_sparse(in_locs: torch.Tensor, tgt_locs: torch.Tensor, num_locs: int, device: torch.device):
    """Build normalized global trajectory flow graph A_hat = D^{-1}(A + I) from training transitions ONLY."""
    valid = (in_locs > 0) & (tgt_locs > 0)
    src = in_locs[valid]
    dst = tgt_locs[valid]
    # Add self-loops for all locs
    self_idx = torch.arange(num_locs, device=device)
    rows = torch.cat([src, self_idx])
    cols = torch.cat([dst, self_idx])
    vals = torch.ones(len(rows), dtype=torch.float32, device=device)
    idx = torch.stack([rows, cols], dim=0)
    adj = torch.sparse_coo_tensor(idx, vals, (num_locs, num_locs), device=device).coalesce()
    deg = torch.sparse.sum(adj, dim=1).to_dense().clamp(min=1.0)
    norm_vals = adj.values() / deg[adj.indices()[0]]
    return torch.sparse_coo_tensor(adj.indices(), norm_vals, (num_locs, num_locs), device=device).coalesce()
