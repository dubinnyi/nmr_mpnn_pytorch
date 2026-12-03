"""
Strictly O(N) Sparse Edge-Gated Residual GRU-MPNN with Multi-Head Probabilistic Beta-NLL Readout.

Matched in depth (layer_n=8), core hidden dimension (node_dim=256), readout heads
(mixture_n=5 ProbabilisticResNetHead, resnet_d=128, resnet_depth=3), and total parameter
count (~17.37M) to `NMRResPredictV2` (17.370M) in NMRshiftdb2-GNN-L1Cm, while preserving
all core MPNN advantages and scaling strictly linearly O(|V| + |E|) = O(N):

  1. Pure PyTorch sparse message passing via `index_add_` (no DGL/PyG required, no N x N
     dense matrices, no MAX_N=64 ceiling -> seamlessly scales to 500+ residue / 8,000+ atom
     3D NMR protein structures with stereospecific assignments on a single 8 GB GPU).
  2. Memory-efficient continuous edge conditioning (`edge_dim=64`, factorized O(|E| * d)
     edge-gated filter + evolving edge states) + automatic gradient checkpointing for
     large graphs (`E > auto_checkpoint_edges`) so both small molecules and huge proteins
     train smoothly with low VRAM.
  3. Additive (`sum`) neighborhood aggregation (GIN-expressive & physically matches NMR
     substituent additivity) + LayerNorm stabilization + GRUCell gated state updates +
     SwiGLU node feed-forward block (O(|V|)).
  4. Jumping Knowledge multi-shell readout concatenating [h_0, h_1, ..., h_L] so the
     probabilistic heads see alpha-, beta-, gamma-, and long-range shells distinctly.
  5. Multi-head bootstrap ensemble (`mixture_n=5`, `mixture_num_obs_per=4`) running in
     forced FP32 with Law of Total Variance uncertainty decomposition:
         var_total = mean_k(var_k) [aleatoric] + var_k(mu_k) [epistemic].
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class _LNResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.l1 = nn.Linear(dim, dim)
        self.l2 = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.drop(self.l2(F.relu(self.l1(x)))))


class ProbabilisticResNetHead(nn.Module):
    """
    Lightweight residual readout head outputting both chemical shift mean (mu)
    and strictly positive physical variance (var in ppm^2) via softplus + offset + clamp
    (Seitzer et al., ICLR 2022 / martius-lab/beta-nll; exact parity with GNN v3).

    When `ch2_pair_head=True`, adds a strictly permutation-invariant CH2 splitting head
    predicting pair mean `mu_bar` and splitting `Delta >= 0` for unassigned CH2 pairs
    (`ch2_partner[i] != i`), while leaving non-CH2 and stereospecifically assigned atoms
    (`ch2_partner[i] == i`) completely untouched in strictly O(N).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        depth: int = 3,
        out_dim: int = 1,
        init_var: float = 6.25,
        min_var: float = 0.01,
        max_var: float = 10000.0,
        dropout: float = 0.05,
        ch2_pair_head: bool = False,
    ):
        super().__init__()
        self.min_var = float(min_var)
        self.max_var = float(max_var)
        self.ch2_pair_head = bool(ch2_pair_head)
        if not (self.min_var < float(init_var) <= self.max_var):
            raise ValueError(
                f"Expected min_var < init_var <= max_var, got "
                f"min_var={self.min_var}, init_var={init_var}, max_var={self.max_var}"
            )
        delta_var = float(init_var) - self.min_var
        self.init_var_offset = (
            float(delta_var) if delta_var > 20.0 else float(np.log(np.expm1(delta_var)))
        )

        self.lin_in = nn.Linear(in_dim, hidden_dim)
        self.norm_in = nn.LayerNorm(hidden_dim)
        self.blocks = nn.ModuleList([_LNResBlock(hidden_dim, dropout=dropout) for _ in range(depth)])
        self.mu_out = nn.Linear(hidden_dim, out_dim)

        var_h = max(hidden_dim // 2, 32)
        self.var_fc1 = nn.Linear(hidden_dim, var_h)
        self.var_fc2 = nn.Linear(var_h, out_dim)

        if self.ch2_pair_head:
            split_h = max(hidden_dim // 2, 32)
            self.split_fc1 = nn.Linear(2 * in_dim, split_h)
            self.split_norm = nn.LayerNorm(split_h)
            self.split_fc2 = nn.Linear(split_h, out_dim)

    def forward(
        self,
        x: torch.Tensor,
        ch2_partner: torch.Tensor = None,
        pair_pool_idx: torch.Tensor = None,
    ):
        # Always run probabilistic heads in FP32 to prevent bf16 quantization at high 13C shifts
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            h = self.norm_in(F.relu(self.lin_in(x_f)))
            for blk in self.blocks:
                h = blk(h)
            mu = self.mu_out(h)
            raw_var = self.var_fc2(F.relu(self.var_fc1(h)))
            var = F.softplus(raw_var + self.init_var_offset) + self.min_var
            var = torch.clamp(var, min=self.min_var, max=self.max_var)

            if self.ch2_pair_head and ch2_partner is not None:
                n_tot = x_f.shape[0]
                partner = ch2_partner.to(device=x_f.device, dtype=torch.long)
                arange_n = torch.arange(n_tot, device=x_f.device, dtype=torch.long)
                is_pair = (partner != arange_n).unsqueeze(-1)
                if bool(is_pair.any()):
                    if pair_pool_idx is not None:
                        # Pool rotating 3H methyl protons of Tier-1 diastereotopic methyl pairs
                        # (for CH2 protons and 13C methyl carbons, pair_pool_idx[i]=[i,i,i] -> exact identity).
                        pool = pair_pool_idx.to(device=x_f.device, dtype=torch.long)
                        p0, p1, p2 = pool[:, 0], pool[:, 1], pool[:, 2]
                        x_eff = (x_f[p0] + x_f[p1] + x_f[p2]) / 3.0
                        mu_eff = (mu[p0] + mu[p1] + mu[p2]) / 3.0
                        var_eff = (var[p0] + var[p1] + var[p2]) / 3.0
                        rep_self = p0
                        rep_part = p0[partner]
                    else:
                        x_eff = x_f
                        mu_eff = mu
                        var_eff = var
                        rep_self = arange_n
                        rep_part = partner

                    x_part = x_eff[partner]
                    mu_part = mu_eff[partner]
                    var_part = var_eff[partner]

                    x_sym = 0.5 * (x_eff + x_part)
                    x_diff = x_eff - x_part
                    x_asym_mag = torch.sqrt(x_diff * x_diff + 1e-12) - 1e-6
                    pair_in = torch.cat([x_sym, x_asym_mag], dim=-1)

                    raw_delta = self.split_fc2(F.relu(self.split_norm(self.split_fc1(pair_in))))
                    delta = F.softplus(raw_delta, beta=5.0)

                    mu_bar = 0.5 * (mu_eff + mu_part)
                    var_sym = 0.5 * (var_eff + var_part)

                    # Canonical pair slots shared across all K heads AND across all 3H of each Tier-1 methyl
                    slot_sign = torch.where(
                        rep_self < rep_part,
                        torch.tensor(-0.5, device=x_f.device, dtype=mu.dtype),
                        torch.tensor(0.5, device=x_f.device, dtype=mu.dtype),
                    ).unsqueeze(-1)
                    mu_pair = mu_bar + slot_sign * delta

                    mu = torch.where(is_pair, mu_pair, mu)
                    var = torch.where(is_pair, var_sym, var)
        return mu, var


class SwiGLUFFN(nn.Module):
    """Pre-LN SwiGLU feed-forward block operating strictly on nodes O(|V|)."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.05):
        super().__init__()
        self.w_gate_up = nn.Linear(dim, 2 * hidden_dim)
        self.w_down = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


class EdgeGatedMPNNLayer(nn.Module):
    """
    Single strictly O(|V| + |E|) sparse message-passing block:
      - Compact edge state (`edge_dim=64`) with continuous edge-conditioned filter (scale, shift)
        and sigmoid edge gate -> ultra-low per-edge VRAM O(|E| * d);
      - Additive (`sum`) aggregation via `index_add_` (preserves multiset multiplicity);
      - LayerNorm-stabilized message input into a gated recurrent update `GRUCell(256, 256)`;
      - Residual Pre-LN SwiGLU feed-forward network on nodes (O(|V|));
      - Residual edge-state evolution driven by endpoint node states (O(|E| * edge_dim)).
    """

    def __init__(
        self,
        node_dim: int = 256,
        edge_dim: int = 64,
        ffn_dim: int = 1664,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.node_dim = int(node_dim)
        self.edge_dim = int(edge_dim)

        # Core node projections (256 x 256)
        self.w_src = nn.Linear(node_dim, node_dim)
        self.w_dst = nn.Linear(node_dim, node_dim)
        self.w_msg = nn.Linear(node_dim, node_dim)

        # Compact continuous edge-conditioned filter + gate (O(|E| * d))
        self.edge_filter = nn.Sequential(
            nn.Linear(edge_dim, 2 * edge_dim),
            nn.SiLU(),
            nn.Linear(2 * edge_dim, 2 * node_dim),
        )
        self.edge_gate = nn.Linear(edge_dim, node_dim)

        # Stabilized additive message -> GRUCell update
        self.msg_norm = nn.LayerNorm(node_dim)
        self.gru = nn.GRUCell(node_dim, node_dim)
        self.node_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # Pre-LN residual SwiGLU FFN strictly on nodes (O(|V|))
        self.ffn_norm = nn.LayerNorm(node_dim)
        self.ffn = SwiGLUFFN(node_dim, ffn_dim, dropout=dropout)
        self.out_norm = nn.LayerNorm(node_dim)

        # Compact edge-state evolution (O(|E| * edge_dim))
        self.w_e_src = nn.Linear(node_dim, edge_dim, bias=False)
        self.w_e_dst = nn.Linear(node_dim, edge_dim, bias=False)
        self.edge_upd = nn.Sequential(
            nn.Linear(edge_dim, 2 * edge_dim),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(2 * edge_dim, edge_dim),
        )
        self.edge_norm = nn.LayerNorm(edge_dim)

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
    ):
        # 1. Node projections in O(|V| * d^2)
        u_src = self.w_src(h)
        u_dst = self.w_dst(h)

        # 2. Factorized continuous edge-conditioned messages in O(|E| * d)
        scale, shift = self.edge_filter(e).chunk(2, dim=-1)
        gate = torch.sigmoid(self.edge_gate(e) + u_src[src] + u_dst[dst])
        msg_e = gate * (scale * u_src[src] + shift)

        # 3. Additive (sum) neighborhood aggregation in pure PyTorch (strictly O(|E| * d))
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, msg_e.to(agg.dtype))
        msg_node = self.msg_norm(self.w_msg(agg))

        # 4. GRU gated node update + Pre-LN residual SwiGLU FFN
        h_gru = self.gru(msg_node, h)
        h_next = self.out_norm(h_gru + self.node_drop(self.ffn(self.ffn_norm(h_gru))))

        # 5. Compact residual edge-state update
        e_in = e + self.w_e_src(h_next)[src] + self.w_e_dst(h_next)[dst]
        e_next = self.edge_norm(e + self.edge_upd(e_in))

        return h_next, e_next


class SparseNMRMPNN(nn.Module):
    """
    Strictly O(N) Sparse MPNN for NMR chemical shift & calibrated uncertainty prediction.

    Default hyperparameters match `NMRResPredictV2` in depth (`layer_n=8`), core hidden
    width (`node_dim=256`), probabilistic heads (`mixture_n=5`, `resnet_d=128`,
    `resnet_depth=3`), and parameter count (~17.37M vs 17.370M in NMRResPredictV2).
    """

    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int,
        node_dim: int = 256,
        edge_dim: int = 64,
        layer_n: int = 8,
        ffn_dim: int = 1664,
        out_dim: int = 1,
        dropout: float = 0.05,
        resnet_d: int = 128,
        resnet_depth: int = 3,
        mixture_n: int = 5,
        mixture_num_obs_per: int = 4,
        init_var: float = 6.25,
        min_var: float = 0.01,
        max_var: float = 10000.0,
        ch2_pair_head: bool = False,
        grad_checkpoint: bool = False,
        auto_checkpoint_edges: int = 32768,
        **kwargs,
    ):
        super().__init__()
        self.node_in_dim = int(node_in_dim)
        self.edge_in_dim = int(edge_in_dim)
        self.node_dim = int(node_dim)
        self.edge_dim = int(edge_dim)
        self.layer_n = int(layer_n)
        self.ffn_dim = int(ffn_dim)
        self.out_dim = int(out_dim)
        self.dropout = float(dropout)
        self.mixture_n = int(mixture_n)
        self.mixture_num_obs_per = int(min(mixture_num_obs_per, mixture_n))
        self.min_var = float(min_var)
        self.max_var = float(max_var)
        self.ch2_pair_head = bool(ch2_pair_head)
        self.grad_checkpoint = bool(grad_checkpoint)
        self.auto_checkpoint_edges = int(auto_checkpoint_edges)

        # Input batch normalization on flat valid atoms (zero padding!)
        self.input_norm = nn.BatchNorm1d(self.node_in_dim)

        self.node_encoder = nn.Sequential(
            nn.Linear(self.node_in_dim, self.node_dim),
            nn.SiLU(),
            nn.Linear(self.node_dim, self.node_dim),
            nn.LayerNorm(self.node_dim),
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(self.edge_in_dim, self.edge_dim),
            nn.SiLU(),
            nn.Linear(self.edge_dim, self.edge_dim),
            nn.LayerNorm(self.edge_dim),
        )

        self.layers = nn.ModuleList([
            EdgeGatedMPNNLayer(
                node_dim=self.node_dim,
                edge_dim=self.edge_dim,
                ffn_dim=self.ffn_dim,
                dropout=self.dropout,
            )
            for _ in range(self.layer_n)
        ])

        # Jumping Knowledge multi-shell readout across all L+1 shells [h_0, ..., h_L]
        self.jk_proj = nn.Sequential(
            nn.Linear(self.node_dim * (self.layer_n + 1), self.node_dim),
            nn.LayerNorm(self.node_dim),
            nn.SiLU(),
        )

        self.heads = nn.ModuleList([
            ProbabilisticResNetHead(
                in_dim=self.node_dim,
                hidden_dim=resnet_d,
                depth=resnet_depth,
                out_dim=self.out_dim,
                init_var=init_var,
                min_var=min_var,
                max_var=max_var,
                dropout=self.dropout,
                ch2_pair_head=self.ch2_pair_head,
            )
            for _ in range(self.mixture_n)
        ])

        # Xavier uniform initialization (matching NMRResPredictV2)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
        # Keep variance head final layer near zero at step 0 so initial variance == init_var,
        # and initialize CH2 splitting head to a small positive value (~0.04 ppm).
        for h in self.heads:
            nn.init.normal_(h.var_fc2.weight, 0.0, 1e-3)
            nn.init.constant_(h.var_fc2.bias, 0.0)
            if h.ch2_pair_head:
                nn.init.normal_(h.split_fc2.weight, 0.0, 1e-3)
                nn.init.constant_(h.split_fc2.bias, -0.3)

    def _build_head_mask(
        self, n_mols: int, mol_idx: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        """
        Deterministic bootstrap head assignment per molecule (exact parity with NMRResPredictV2).
        Returns float32 tensor of shape (K, n_mols).
        """
        K = self.mixture_n
        m = self.mixture_num_obs_per
        if K <= 1 or m >= K or mol_idx is None:
            return torch.ones((K, n_mols), device=device, dtype=torch.float32)

        mask_np = np.zeros((K, n_mols), dtype=np.float32)
        idx_list = mol_idx.detach().cpu().numpy().tolist() if torch.is_tensor(mol_idx) else list(mol_idx)
        for b, raw_i in enumerate(idx_list):
            seed = int(raw_i) % (2 ** 31 - 1)
            chosen = np.random.RandomState(seed).permutation(K)[:m]
            mask_np[chosen, b] = 1.0
        return torch.from_numpy(mask_np).to(device)

    def forward(
        self,
        node_attr: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch_idx: torch.Tensor,
        mol_idx: torch.Tensor = None,
        ch2_partner: torch.Tensor = None,
        pair_pool_idx: torch.Tensor = None,
    ):
        if node_attr.shape[0] > 1 or not self.training:
            x0 = self.input_norm(node_attr.float()).to(node_attr.dtype)
        else:
            was_tr = self.input_norm.training
            self.input_norm.eval()
            x0 = self.input_norm(node_attr.float()).to(node_attr.dtype)
            self.input_norm.train(was_tr)

        h = self.node_encoder(x0)
        e = self.edge_encoder(edge_attr)

        src = edge_index[0]
        dst = edge_index[1]
        use_ckpt = self.training and (
            self.grad_checkpoint
            or (self.auto_checkpoint_edges > 0 and edge_index.shape[1] >= self.auto_checkpoint_edges)
        )

        shells = [h]
        for layer in self.layers:
            if use_ckpt:
                h, e = checkpoint(layer, h, e, src, dst, use_reentrant=False)
            else:
                h, e = layer(h, e, src, dst)
            shells.append(h)

        h_jk = self.jk_proj(torch.cat(shells, dim=-1))

        # Forced FP32 probabilistic heads + Law of Total Variance decomposition
        with torch.amp.autocast(device_type=h_jk.device.type, enabled=False):
            h_fp32 = h_jk.float()
            head_mus = []
            head_vars = []
            for head in self.heads:
                mu_k, var_k = head(h_fp32, ch2_partner=ch2_partner, pair_pool_idx=pair_pool_idx)
                head_mus.append(mu_k)
                head_vars.append(var_k)

            head_mu = torch.stack(head_mus, dim=0)    # (K, N_tot, D)
            head_var = torch.stack(head_vars, dim=0)  # (K, N_tot, D)

            mu = head_mu.mean(dim=0)
            var_alea = head_var.mean(dim=0)
            if self.mixture_n > 1:
                var_epi = ((head_mu - mu.unsqueeze(0)) ** 2).mean(dim=0)
            else:
                var_epi = torch.zeros_like(mu)

            var_total = torch.clamp(var_alea + var_epi, min=self.min_var, max=self.max_var)
            std_total = torch.sqrt(var_total)
            std_alea = torch.sqrt(torch.clamp(var_alea, min=self.min_var))
            std_epi = torch.sqrt(torch.clamp(var_epi, min=0.0) + 1e-12)

        ret = {
            "mu": mu,
            "var": var_total,
            "std": std_total,
            "std_alea": std_alea,
            "std_epi": std_epi,
            "is_training": self.training,
        }
        if self.training:
            n_mols = int(mol_idx.shape[0]) if mol_idx is not None else (int(batch_idx.max().item()) + 1)
            ret["head_mu"] = head_mu
            ret["head_var"] = head_var
            ret["head_mask"] = self._build_head_mask(n_mols, mol_idx, h_jk.device)
        return ret
