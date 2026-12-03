"""
Strictly O(N) Sparse Heteroscedastic Beta-NLL & Beta-Student-t-NLL Losses with
GNN v4 parity (`NMRshiftdb2-GNN-L1Cm`, commits dac2fbef & 8a3d395a):

  1. Continuous 1/n symmetry-equivalence signal weighting (`mask` carries `sym_weight`
     in `[0, 1]`, or binary `0/1` when disabled), propagating weights cleanly through
     Tier-1 alignment, per-molecule calibration `C_m`, and NLL normalization.
  2. Tier-1 hard permutation-invariant minimum-NLL alignment (`align_ch2_targets_sparse`,
     `align_ch2_targets_calibrated_sparse`) covering BOTH CH2 proton pairs (1H) AND
     diastereotopic methyl pairs (i-Pr, gem-diMe, -NMe2 on 1H & 13C), while leaving
     stereospecifically assigned atoms (`ch2_partner[i] == i`, e.g. 3D NMR proteins)
     untouched in strictly O(N).
  3. Tier-2 Universal Cycle-Decomposed Permutation-Mixture (Variant B):
       - Operates on flat CSR batches (zero `(B, MAX_N)` padding!) via Hungarian
         `linear_sum_assignment` per chemically homogeneous subgroup `(bucket, unit_size, w_key)`;
       - Exact combinatorial Bayesian cycle threshold:
             tau(C_j) = (L - 1) * ln((1 - eps_c) / eps_c) + ln(k! / ((k - L)! * L))
             p_swap(C_j) = sigmoid(dL(C_j) - tau(C_j))
       - Exact EM mixture loss `(1 - sg[p_swap]) * w_id * L(y_id) + sg[p_swap] * w_perm * L(y_perm)`
         with stop-gradient `beta`-weighting `sg[var^beta]` and mixture `C_m`;
       - Bounded EMA EM adaptation of per-bucket priors `eps_c in [0.01, 0.35]` +
         warmup auto-gate (`epoch >= 8` & `val_sc_cal <= 1.25`).
"""

import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn

_LOG_2PI = math.log(2.0 * math.pi)

PERM_BUCKETS_1H = [
    "CH3_Ac",
    "CH3_O",
    "CH3_N",
    "CH3_C",
    "CH2_ring",
    "CH2_acyc",
    "CH_arom",
    "CH_sp2",
    "CH_sp3_ring",
    "CH_sp3_acyc",
]

PERM_BUCKETS_13C = [
    "C_CH3_Ac",
    "C_CH3_O",
    "C_CH3_N",
    "C_CH3_C",
    "C_arom_CH",
    "C_arom_quat",
    "C=O",
    "C_sp2_CH",
    "C_sp2_other",
    "C_CH2_ring",
    "C_CH2_acyc",
    "C_CH_ring",
    "C_CH_acyc",
    "C_quat_sp3",
]


def get_perm_bucket_names(nucleus: str) -> List[str]:
    """Return ordered list of automatic Tier-2 chemical bucket names (1-indexed via names[bid - 1])."""
    return list(PERM_BUCKETS_1H) if str(nucleus) == "1H" else list(PERM_BUCKETS_13C)


def student_t_nll_const(nu: float) -> float:
    """
    Additive constant C_tilde(nu) for variance-matched Student-t NLL where
    the network predicts variance v = sigma^2 = (nu / (nu - 2)) * scale^2 (nu > 2):
        C_tilde(nu) = 0.5*ln(pi*(nu - 2)) + ln Gamma(nu/2) - ln Gamma((nu + 1)/2)
    """
    nu = float(nu)
    if nu <= 2.0:
        raise ValueError(f"Variance-matched Student-t NLL requires nu > 2.0, got {nu}")
    return float(
        0.5 * math.log(math.pi * (nu - 2.0))
        + math.lgamma(0.5 * nu)
        - math.lgamma(0.5 * (nu + 1.0))
    )


def _scatter_mol_sum(vals: torch.Tensor, batch_idx: torch.Tensor, num_graphs: int) -> torch.Tensor:
    """Sum node-level tensor along the node axis grouped by `batch_idx` in strictly O(N)."""
    if vals.ndim == 2:
        out = torch.zeros((num_graphs, vals.shape[1]), device=vals.device, dtype=vals.dtype)
        out.index_add_(0, batch_idx, vals)
        return out
    elif vals.ndim == 3:
        K, _, D = vals.shape
        out = torch.zeros((K, num_graphs, D), device=vals.device, dtype=vals.dtype)
        idx = batch_idx.view(1, -1, 1).expand(K, -1, D)
        out.scatter_add_(1, idx, vals)
        return out
    raise ValueError(f"Unsupported tensor rank for _scatter_mol_sum: {vals.ndim}")


def _log_n_lcycles(k: int, L: int) -> float:
    """Exact log number of distinct L-cycles in S_k: ln(k! / ((k - L)! * L))."""
    return math.lgamma(k + 1) - math.lgamma(k - L + 1) - math.log(float(L))


# ---------------------------------------------------------------------------
# Tier-1 Sparse Permutation-Invariant Alignment (CH2 + diastereotopic methyls)
# ---------------------------------------------------------------------------

def align_ch2_targets_sparse(
    mu: torch.Tensor,
    var: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    ch2_partner: torch.Tensor,
    c_m_per_node: Optional[torch.Tensor] = None,
    student_nu: Optional[float] = None,
    return_mask: bool = False,
):
    """
    Strictly O(N) permutation-invariant target alignment for Tier-1 diastereotopic pairs
    (CH2 protons on 1H; i-Pr / gem-diMe / -NMe2 methyls on 1H & 13C) on a flat batched
    sparse graph. Supports both binary 0/1 masks and continuous 1/n symmetry weights.
    """
    if ch2_partner is None:
        return (y, mask) if return_mask else y
    with torch.no_grad():
        N, _ = y.shape
        partner = ch2_partner.to(device=y.device, dtype=torch.long)
        arange_n = torch.arange(N, device=y.device, dtype=torch.long)

        y_swap = y[partner]
        mask_swap = mask[partner]

        is_pair = (partner != arange_n).unsqueeze(-1)
        both_active = is_pair & (mask > 0.0) & (mask_swap > 0.0)
        if not bool(both_active.any()):
            return (y, mask) if return_mask else y

        mu_eff = mu if c_m_per_node is None else (mu + c_m_per_node)
        var_c = torch.clamp(var, min=1e-12)
        inv_var = 1.0 / var_c
        log_var = torch.log(var_c)

        z2_dir = ((y - mu_eff) ** 2) * inv_var
        z2_swp = ((y_swap - mu_eff) ** 2) * inv_var
        if student_nu is not None:
            nu = float(student_nu)
            df_m2 = nu - 2.0
            nll_dir = 0.5 * log_var + 0.5 * (nu + 1.0) * torch.log1p(z2_dir / df_m2)
            nll_swp = 0.5 * log_var + 0.5 * (nu + 1.0) * torch.log1p(z2_swp / df_m2)
        else:
            nll_dir = 0.5 * (z2_dir + log_var)
            nll_swp = 0.5 * (z2_swp + log_var)

        cost_dir = mask * nll_dir
        cost_swp = mask_swap * nll_swp

        pair_dir = cost_dir + cost_dir[partner]
        pair_swp = cost_swp + cost_swp[partner]

        do_swap = both_active & (pair_swp < pair_dir)
        y_aligned = torch.where(do_swap, y_swap, y)
        if return_mask:
            mask_aligned = torch.where(do_swap, mask_swap, mask)
            return y_aligned, mask_aligned
        return y_aligned


def align_ch2_targets_calibrated_sparse(
    mu: torch.Tensor,
    var: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    ch2_partner: torch.Tensor,
    batch_idx: torch.Tensor,
    num_graphs: int,
    n_iters: int = 2,
    student_nu: Optional[float] = None,
    return_mask: bool = False,
):
    """
    Joint alternating minimization over per-molecule calibration offset C_m and Tier-1
    pair permutations in strictly O(N) time, respecting continuous 1/n symmetry weights.
    """
    if ch2_partner is None:
        return (y, mask) if return_mask else y
    with torch.no_grad():
        var_c = torch.clamp(var, min=1e-12)
        inv_var = 1.0 / var_c

        y_cur = y
        mask_cur = mask
        for _ in range(max(1, int(n_iters))):
            w = inv_var * mask_cur
            raw_sum_w = _scatter_mol_sum(w, batch_idx, num_graphs)
            active_mols = (raw_sum_w > 0).float()
            sum_w = torch.clamp(raw_sum_w, min=1e-8)
            sum_wd = _scatter_mol_sum((y_cur - mu) * w, batch_idx, num_graphs)
            c_m_mol = (sum_wd / sum_w) * active_mols
            c_m_node = c_m_mol[batch_idx]
            y_next, mask_next = align_ch2_targets_sparse(
                mu, var_c, y, mask, ch2_partner,
                c_m_per_node=c_m_node, student_nu=student_nu, return_mask=True,
            )
            if torch.equal(y_next, y_cur) and torch.equal(mask_next, mask_cur):
                break
            y_cur = y_next
            mask_cur = mask_next
        return (y_cur, mask_cur) if return_mask else y_cur


# ---------------------------------------------------------------------------
# Tier-2 Sparse Cycle-Decomposed Permutation-Mixture (Variant B, O(N) CSR)
# ---------------------------------------------------------------------------

def solve_cycle_perm_mixture_sparse_np(
    mu_np: np.ndarray,
    var_np: np.ndarray,
    y_np: np.ndarray,
    mask_np: np.ndarray,
    perm_bucket_np: np.ndarray,
    perm_unit_np: np.ndarray,
    n_nodes_np: np.ndarray,
    eps_by_bucket: np.ndarray,
    ch2_partner_np: Optional[np.ndarray] = None,
    student_nu: Optional[float] = None,
    c_m_mol_np: Optional[np.ndarray] = None,
    collect_stats: bool = True,
):
    """
    Pure-NumPy strictly-sparse (zero padding!) solver for Tier-2 Cycle-Decomposed
    Permutation-Mixture NLL (Variant B; exact mathematical parity with GNN v4 `nets.py`).

    Inputs (flat CSR arrays over a batch of B graphs with total nodes N_tot = sum(n_nodes)):
      - mu_np, var_np, y_np, mask_np: (N_tot, D) or (N_tot,) float arrays
      - perm_bucket_np, perm_unit_np: (N_tot,) int64 arrays (bucket 1..K; 0=excluded)
      - n_nodes_np: (B,) int64 per-molecule node counts
      - eps_by_bucket: 1D array of length K+1 giving prior swap probability eps_c (slot 0 unused)
      - ch2_partner_np: optional (N_tot,) int64 global-offset involution (to preserve CH2 slot order)
      - student_nu: None (Gaussian NLL) or float > 2.0 (variance-matched Student-t NLL)
      - c_m_mol_np: optional (B, D) or (B,) per-molecule calibration offset

    Returns `(y_perm_np, mask_perm_np, p_swap_np, batch_stats)`.
    """
    squeeze_out = (y_np.ndim == 1)
    if squeeze_out:
        mu_2d = mu_np[:, None]
        var_2d = var_np[:, None]
        y_2d = y_np[:, None]
        mask_2d = mask_np[:, None]
    else:
        mu_2d = mu_np
        var_2d = var_np
        y_2d = y_np
        mask_2d = mask_np

    N_tot, D = y_2d.shape
    y_perm = np.array(y_2d, dtype=np.float32, copy=True)
    mask_perm = np.array(mask_2d, dtype=np.float32, copy=True)
    p_swap = np.zeros((N_tot, D), dtype=np.float32)

    eps_arr = np.asarray(eps_by_bucket, dtype=np.float64)
    n_b_slots = len(eps_arr)
    tau0_arr = np.zeros(n_b_slots, dtype=np.float64)
    for c in range(1, n_b_slots):
        ec = float(np.clip(eps_arr[c], 1e-6, 1.0 - 1e-6))
        tau0_arr[c] = math.log((1.0 - ec) / ec)

    bstats = None
    if collect_stats:
        bstats = {
            "elig_groups": np.zeros(n_b_slots, dtype=np.int64),
            "elig_units": np.zeros(n_b_slots, dtype=np.int64),
            "sum_p_group": np.zeros(n_b_slots, dtype=np.float64),
            "sum_p_unit": np.zeros(n_b_slots, dtype=np.float64),
            "hard_groups": np.zeros(n_b_slots, dtype=np.int64),
            "hard_units": np.zeros(n_b_slots, dtype=np.int64),
            "sum_dnll_hard": np.zeros(n_b_slots, dtype=np.float64),
            "n_hard_cycles": np.zeros(n_b_slots, dtype=np.int64),
        }

    nu_f = float(student_nu) if student_nu is not None else None
    df_m2 = (nu_f - 2.0) if nu_f is not None else None
    half_nu1 = 0.5 * (nu_f + 1.0) if nu_f is not None else None

    if c_m_mol_np is not None:
        cm_arr = np.asarray(c_m_mol_np, dtype=np.float64)
        if cm_arr.ndim == 1:
            cm_arr = cm_arr[:, None]
    else:
        cm_arr = None

    n_nodes_arr = np.asarray(n_nodes_np, dtype=np.int64)
    B = len(n_nodes_arr)
    starts = np.empty(B + 1, dtype=np.int64)
    starts[0] = 0
    np.cumsum(n_nodes_arr, out=starts[1:])

    for d_i in range(D):
        for b in range(B):
            n0, n1 = int(starts[b]), int(starts[b + 1])
            bkt_row = perm_bucket_np[n0:n1]
            uid_row = perm_unit_np[n0:n1]
            msk_row = mask_2d[n0:n1, d_i]

            active_atoms = np.where((bkt_row > 0) & (uid_row >= 0) & (msk_row > 0.0))[0]
            if len(active_atoms) < 2:
                continue

            mu_row = mu_2d[n0:n1, d_i].astype(np.float64, copy=False)
            if cm_arr is not None:
                mu_row = mu_row + float(cm_arr[b, d_i])
            var_row = np.maximum(var_2d[n0:n1, d_i].astype(np.float64, copy=False), 1e-12)
            y_row = y_2d[n0:n1, d_i].astype(np.float64, copy=False)
            w_row = msk_row.astype(np.float64, copy=False)
            p_row = (ch2_partner_np[n0:n1] - n0) if ch2_partner_np is not None else None

            units_by_uid: Dict[int, Tuple[int, List[int]]] = {}
            for ai in active_atoms:
                ai_i = int(ai)
                uid = int(uid_row[ai_i])
                bid = int(bkt_row[ai_i])
                if uid not in units_by_uid:
                    units_by_uid[uid] = (bid, [ai_i])
                else:
                    units_by_uid[uid][1].append(ai_i)

            groups: Dict[Tuple[int, int, int], List[List[int]]] = {}
            for _uid, (bid, atoms) in units_by_uid.items():
                if bid <= 0 or bid >= n_b_slots:
                    continue
                if len(atoms) > 1:
                    if p_row is not None:
                        atoms.sort(key=lambda a: (1 if a > int(p_row[a]) else 0, a))
                    else:
                        atoms.sort()
                w_key = int(round(float(np.sum(w_row[atoms])) * 100.0))
                groups.setdefault((bid, len(atoms), w_key), []).append(atoms)

            for (bid, u_size, _w_key), unit_list in groups.items():
                k = len(unit_list)
                if k < 2:
                    continue

                if collect_stats:
                    bstats["elig_groups"][bid] += 1
                    bstats["elig_units"][bid] += k

                if u_size == 1:
                    u_idx = np.array([u[0] for u in unit_list], dtype=np.int64)
                    mu_u = mu_row[u_idx][:, None]
                    var_u = var_row[u_idx][:, None]
                    y_v = y_row[u_idx][None, :]
                    w_v = w_row[u_idx][None, :]
                    z2 = ((y_v - mu_u) ** 2) / var_u
                    if nu_f is not None:
                        C = w_v * (half_nu1 * np.log1p(z2 / df_m2))
                    else:
                        C = w_v * (0.5 * z2)
                else:
                    idx_mat = np.array(unit_list, dtype=np.int64)
                    mu_u = mu_row[idx_mat][:, None, :]
                    var_u = var_row[idx_mat][:, None, :]
                    y_v = y_row[idx_mat][None, :, :]
                    w_v = w_row[idx_mat][None, :, :]
                    z2 = ((y_v - mu_u) ** 2) / var_u
                    if nu_f is not None:
                        C = np.sum(w_v * (half_nu1 * np.log1p(z2 / df_m2)), axis=-1)
                    else:
                        C = np.sum(w_v * (0.5 * z2), axis=-1)

                # Fast-path: if identity is already row-wise optimal, Hungarian must return identity
                if np.all(np.argmin(C, axis=1) == np.arange(k)):
                    continue

                row_ind, col_ind = linear_sum_assignment(C)
                pi = np.empty(k, dtype=np.int64)
                pi[row_ind] = col_ind

                visited = np.zeros(k, dtype=bool)
                tau0 = tau0_arr[bid]
                prob_no_swap_group = 1.0
                any_hard_group = False

                for start in range(k):
                    if visited[start]:
                        continue
                    cyc = []
                    cur = start
                    while not visited[cur]:
                        visited[cur] = True
                        cyc.append(cur)
                        cur = int(pi[cur])
                    L = len(cyc)
                    if L < 2:
                        continue

                    dnll = 0.0
                    for u in cyc:
                        dnll += float(C[u, u] - C[u, pi[u]])
                    if dnll <= 1e-9:
                        continue

                    tau_c = (L - 1) * tau0 + _log_n_lcycles(k, L)
                    logit = dnll - tau_c
                    if logit >= 30.0:
                        pc = 1.0
                    elif logit <= -30.0:
                        pc = 0.0
                    else:
                        pc = 1.0 / (1.0 + math.exp(-logit))

                    prob_no_swap_group *= (1.0 - pc)
                    if pc > 0.5:
                        any_hard_group = True
                    if collect_stats:
                        bstats["sum_p_unit"][bid] += pc * L
                        if pc > 0.5:
                            bstats["hard_units"][bid] += L
                            bstats["sum_dnll_hard"][bid] += dnll
                            bstats["n_hard_cycles"][bid] += 1

                    if pc > 1e-4:
                        pc_f32 = np.float32(pc)
                        for u in cyc:
                            v = int(pi[u])
                            u_atoms = unit_list[u]
                            v_atoms = unit_list[v]
                            for ua, va in zip(u_atoms, v_atoms):
                                y_perm[n0 + ua, d_i] = np.float32(y_row[va])
                                mask_perm[n0 + ua, d_i] = np.float32(w_row[va])
                                p_swap[n0 + ua, d_i] = pc_f32

                if collect_stats:
                    p_grp = 1.0 - prob_no_swap_group
                    bstats["sum_p_group"][bid] += p_grp
                    if any_hard_group:
                        bstats["hard_groups"][bid] += 1

    if squeeze_out:
        return y_perm[:, 0], mask_perm[:, 0], p_swap[:, 0], bstats
    return y_perm, mask_perm, p_swap, bstats


class CyclePermutationMixture:
    """
    Tier-2 Variant B state manager (exact parity with GNN v4 `nets.CyclePermutationMixture`):
      - Maintains per-bucket prior swap probabilities `eps_by_bucket` (initialized to
        `init_eps=0.05` and updated per epoch via bounded EMA EM in `[min_eps, max_eps]`);
      - Supports warmup auto-gating (`active=False` initially in warmup until
        `epoch >= warmup_min_epoch` and `val_sc_cal <= warmup_max_scale`, then latched ON);
      - Records full per-epoch swap-rate & threshold history for visualization and stage handoff.
    """

    def __init__(
        self,
        nucleus: str,
        bucket_names: List[str],
        init_eps: float = 0.05,
        min_eps: float = 0.01,
        max_eps: float = 0.35,
        ema_alpha: float = 0.20,
        min_groups_for_em: int = 20,
        active: bool = False,
        warmup_min_epoch: int = 8,
        warmup_max_scale: float = 1.25,
        em_enabled: bool = True,
    ):
        self.nucleus = str(nucleus)
        self.bucket_names = list(bucket_names)
        self.n_buckets = len(self.bucket_names)
        self.init_eps = float(init_eps)
        self.min_eps = float(min_eps)
        self.max_eps = float(max_eps)
        self.ema_alpha = float(ema_alpha)
        self.min_groups_for_em = int(min_groups_for_em)
        self.active = bool(active)
        self.warmup_min_epoch = int(warmup_min_epoch)
        self.warmup_max_scale = float(warmup_max_scale)
        self.em_enabled = bool(em_enabled)
        self.activation_epoch: Optional[int] = 0 if self.active else None

        self.eps_by_bucket = np.full(self.n_buckets + 1, self.init_eps, dtype=np.float64)
        self.eps_by_bucket[0] = 0.0
        self.epoch_history: List[dict] = []
        self.reset_epoch_stats()

    def reset_epoch_stats(self):
        n = self.n_buckets + 1
        self._acc = {
            "elig_groups": np.zeros(n, dtype=np.int64),
            "elig_units": np.zeros(n, dtype=np.int64),
            "sum_p_group": np.zeros(n, dtype=np.float64),
            "sum_p_unit": np.zeros(n, dtype=np.float64),
            "hard_groups": np.zeros(n, dtype=np.int64),
            "hard_units": np.zeros(n, dtype=np.int64),
            "sum_dnll_hard": np.zeros(n, dtype=np.float64),
            "n_hard_cycles": np.zeros(n, dtype=np.int64),
        }

    def get_eps_dict(self) -> Dict[str, float]:
        return {self.bucket_names[c - 1]: float(self.eps_by_bucket[c]) for c in range(1, self.n_buckets + 1)}

    def get_tau0_dict(self) -> Dict[str, float]:
        out = {}
        for c in range(1, self.n_buckets + 1):
            ec = float(np.clip(self.eps_by_bucket[c], 1e-6, 1.0 - 1e-6))
            out[self.bucket_names[c - 1]] = float(math.log((1.0 - ec) / ec))
        return out

    def load_eps_dict(self, eps_dict: dict):
        if not isinstance(eps_dict, dict):
            return
        for c, name in enumerate(self.bucket_names, start=1):
            if name in eps_dict and np.isfinite(eps_dict[name]):
                self.eps_by_bucket[c] = float(np.clip(eps_dict[name], self.min_eps, self.max_eps))

    def maybe_activate_warmup(self, epoch_i: int, val_sc_cal: float, stage: str = "warmup") -> bool:
        if self.active:
            return False
        if stage != "warmup":
            self.active = True
            self.activation_epoch = int(epoch_i)
            return True
        if int(epoch_i) >= self.warmup_min_epoch and np.isfinite(val_sc_cal) and float(val_sc_cal) <= self.warmup_max_scale:
            self.active = True
            self.activation_epoch = int(epoch_i)
            print(
                f"  [Tier2 PermMix] ACTIVATED at warmup epoch {epoch_i} "
                f"(val_sc_cal={float(val_sc_cal):.3f} <= {self.warmup_max_scale:.2f}, "
                f"init eps={self.init_eps:.3f}, EM={'ON' if self.em_enabled else 'OFF'} "
                f"bounds=[{self.min_eps:.2f}, {self.max_eps:.2f}]).",
                flush=True,
            )
            return True
        return False

    def compute_batch_mixture_sparse(
        self,
        mu: torch.Tensor,
        var: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor,
        perm_bucket: torch.Tensor,
        perm_unit: torch.Tensor,
        n_nodes: torch.Tensor,
        ch2_partner: Optional[torch.Tensor] = None,
        c_m_mol: Optional[torch.Tensor] = None,
        student_nu: Optional[float] = None,
        update_stats: bool = True,
    ):
        with torch.no_grad():
            mu_np = mu.detach().cpu().numpy()
            var_np = var.detach().cpu().numpy()
            y_np = y.detach().cpu().numpy()
            mask_np = mask.detach().cpu().numpy()
            pb_np = perm_bucket.detach().cpu().numpy()
            pu_np = perm_unit.detach().cpu().numpy()
            nn_np = n_nodes.detach().cpu().numpy()
            ch2_np = ch2_partner.detach().cpu().numpy() if ch2_partner is not None else None
            cm_np = c_m_mol.detach().cpu().numpy() if c_m_mol is not None else None

            y_perm_np, mask_perm_np, p_swap_np, bstats = solve_cycle_perm_mixture_sparse_np(
                mu_np=mu_np,
                var_np=var_np,
                y_np=y_np,
                mask_np=mask_np,
                perm_bucket_np=pb_np,
                perm_unit_np=pu_np,
                n_nodes_np=nn_np,
                eps_by_bucket=self.eps_by_bucket,
                ch2_partner_np=ch2_np,
                student_nu=student_nu,
                c_m_mol_np=cm_np,
                collect_stats=bool(update_stats),
            )

            if update_stats and bstats is not None:
                for k in self._acc:
                    self._acc[k] += bstats[k]

            dev = y.device
            return (
                torch.from_numpy(y_perm_np).to(device=dev, dtype=y.dtype),
                torch.from_numpy(mask_perm_np).to(device=dev, dtype=mask.dtype),
                torch.from_numpy(p_swap_np).to(device=dev, dtype=y.dtype),
            )

    def end_epoch_em_update(self, epoch_i: int, history_csv_path: Optional[str] = None) -> List[dict]:
        acc = self._acc
        tot_g = int(np.sum(acc["elig_groups"][1:]))
        tot_u = int(np.sum(acc["elig_units"][1:]))
        rows: List[dict] = []

        if self.active and tot_g > 0:
            for c in range(1, self.n_buckets + 1):
                name = self.bucket_names[c - 1]
                ng = int(acc["elig_groups"][c])
                nu_cnt = int(acc["elig_units"][c])
                p_grp = float(acc["sum_p_group"][c] / ng) if ng > 0 else 0.0
                p_uni = float(acc["sum_p_unit"][c] / nu_cnt) if nu_cnt > 0 else 0.0
                h_grp = float(acc["hard_groups"][c] / ng) if ng > 0 else 0.0
                h_uni = float(acc["hard_units"][c] / nu_cnt) if nu_cnt > 0 else 0.0
                eps_before = float(self.eps_by_bucket[c])
                if self.em_enabled and ng >= self.min_groups_for_em:
                    eps_new = (1.0 - self.ema_alpha) * eps_before + self.ema_alpha * p_grp
                    eps_new = float(np.clip(eps_new, self.min_eps, self.max_eps))
                    self.eps_by_bucket[c] = eps_new
                else:
                    eps_new = eps_before
                tau0 = float(math.log((1.0 - eps_new) / eps_new))
                mean_dnll = (
                    float(acc["sum_dnll_hard"][c] / acc["n_hard_cycles"][c])
                    if acc["n_hard_cycles"][c] > 0 else 0.0
                )
                row = {
                    "epoch": int(epoch_i),
                    "active": 1,
                    "bucket": name,
                    "n_groups": ng,
                    "n_units": nu_cnt,
                    "swap_group_rate": p_grp,
                    "swap_unit_rate": p_uni,
                    "hard_group_rate": h_grp,
                    "hard_unit_rate": h_uni,
                    "eps": eps_new,
                    "tau0": tau0,
                    "mean_dnll_swapped": mean_dnll,
                }
                rows.append(row)
                self.epoch_history.append(row)

            overall_p_grp = float(np.sum(acc["sum_p_group"][1:]) / max(tot_g, 1))
            overall_h_grp = float(np.sum(acc["hard_groups"][1:]) / max(tot_g, 1))
            overall_p_uni = float(np.sum(acc["sum_p_unit"][1:]) / max(tot_u, 1))
            top_b = sorted(
                [r for r in rows if r["n_groups"] >= 10],
                key=lambda r: r["eps"],
                reverse=True,
            )[:4]
            top_str = ", ".join(
                f"{r['bucket']}:{r['swap_group_rate']*100:.1f}%(eps={r['eps']:.3f})" for r in top_b
            )
            print(
                f"  [Tier2 Ep {epoch_i:04d}] Swaps(train): groups={overall_p_grp*100:.2f}% "
                f"(hard={overall_h_grp*100:.2f}%), units={overall_p_uni*100:.2f}% | {top_str}",
                flush=True,
            )

            if history_csv_path and rows:
                os.makedirs(os.path.dirname(os.path.abspath(history_csv_path)), exist_ok=True)
                write_header = not os.path.exists(history_csv_path)
                pd.DataFrame(rows).to_csv(
                    history_csv_path, mode="a", header=write_header, index=False, float_format="%.6f"
                )

        self.reset_epoch_stats()
        return rows

    def to_dict(self) -> dict:
        return {
            "nucleus": self.nucleus,
            "bucket_names": list(self.bucket_names),
            "init_eps": self.init_eps,
            "min_eps": self.min_eps,
            "max_eps": self.max_eps,
            "ema_alpha": self.ema_alpha,
            "min_groups_for_em": self.min_groups_for_em,
            "active": self.active,
            "activation_epoch": self.activation_epoch,
            "warmup_min_epoch": self.warmup_min_epoch,
            "warmup_max_scale": self.warmup_max_scale,
            "em_enabled": self.em_enabled,
            "eps_by_bucket": self.get_eps_dict(),
            "tau0_by_bucket": self.get_tau0_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict):
        obj = cls(
            nucleus=d["nucleus"],
            bucket_names=d["bucket_names"],
            init_eps=d.get("init_eps", 0.05),
            min_eps=d.get("min_eps", 0.01),
            max_eps=d.get("max_eps", 0.35),
            ema_alpha=d.get("ema_alpha", 0.20),
            min_groups_for_em=d.get("min_groups_for_em", 20),
            active=d.get("active", False),
            warmup_min_epoch=d.get("warmup_min_epoch", 8),
            warmup_max_scale=d.get("warmup_max_scale", 1.25),
            em_enabled=d.get("em_enabled", True),
        )
        obj.activation_epoch = d.get("activation_epoch", obj.activation_epoch)
        obj.load_eps_dict(d.get("eps_by_bucket", {}))
        return obj


# ---------------------------------------------------------------------------
# Sparse Beta-NLL & Beta-Student-t-NLL Loss Modules (v4)
# ---------------------------------------------------------------------------

class BetaNLLLoss(nn.Module):
    """
    Sparse masked heteroscedastic beta-NLL (Gaussian or variance-matched Student-t)
    with 1/n symmetry weights, Tier-1 hard PIL, and Tier-2 Cycle Permutation-Mixture.
    Returns a 3-tuple `(train_loss, true_unweighted_nll, zero_penalty)` in FP32.
    """

    def __init__(
        self,
        beta: float = 0.5,
        min_var: float = 1e-4,
        include_const: bool = True,
        ch2_perm_invariant: bool = True,
        student_nu: Optional[float] = None,
        tier2_perm: Optional[CyclePermutationMixture] = None,
    ):
        super().__init__()
        if not (0.0 <= float(beta) <= 1.0):
            raise ValueError(f"beta must be in [0.0, 1.0], got {beta}")
        self.beta = float(beta)
        self.min_var = float(min_var)
        self.include_const = bool(include_const)
        self.ch2_perm_invariant = bool(ch2_perm_invariant)
        self.tier2_perm = tier2_perm
        if student_nu is not None:
            self.student_nu = float(student_nu)
            self._nll_const = student_t_nll_const(self.student_nu)
        else:
            self.student_nu = None
            self._nll_const = 0.5 * _LOG_2PI

    @staticmethod
    def _extract_ensemble_mu_var(pred: dict):
        if "mu" in pred:
            mu_ens = pred["mu"].float()
        else:
            mu_ens = pred["head_mu"].float().mean(dim=0)
        if "var" in pred:
            var_ens = pred["var"].float()
        elif "std" in pred:
            var_ens = pred["std"].float() ** 2
        else:
            h_mu = pred["head_mu"].float()
            h_var = pred["head_var"].float()
            var_ens = h_var.mean(dim=0) + ((h_mu - mu_ens.unsqueeze(0)) ** 2).mean(dim=0)
        return mu_ens, var_ens

    def _elem_nll(self, mu: torch.Tensor, var: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        z2 = ((y - mu) ** 2) / var
        if self.student_nu is not None:
            nu = self.student_nu
            nll_elem = 0.5 * torch.log(var) + 0.5 * (nu + 1.0) * torch.log1p(z2 / (nu - 2.0))
        else:
            nll_elem = 0.5 * (z2 + torch.log(var))
        if self.include_const:
            nll_elem = nll_elem + self._nll_const
        return nll_elem

    def _compute_loss(
        self,
        mu: torch.Tensor,
        var: torch.Tensor,
        y: torch.Tensor,
        eff_mask: torch.Tensor,
        y_perm: Optional[torch.Tensor] = None,
        eff_mask_perm: Optional[torch.Tensor] = None,
        p_swap: Optional[torch.Tensor] = None,
    ):
        var = torch.clamp(var, min=self.min_var)
        nll_id = self._elem_nll(mu, var, y)

        if p_swap is not None and y_perm is not None:
            w_id = (1.0 - p_swap) * eff_mask
            w_perm = p_swap * (eff_mask_perm if eff_mask_perm is not None else eff_mask)
            nll_perm = self._elem_nll(mu, var, y_perm)
            denom = torch.clamp((w_id + w_perm).sum(), min=1.0)
            mix_nll = nll_id * w_id + nll_perm * w_perm
            true_nll = mix_nll.sum() / denom
            if self.beta > 0.0:
                train_loss = (mix_nll * (var.detach() ** self.beta)).sum() / denom
            else:
                train_loss = true_nll
            return train_loss, true_nll

        denom = torch.clamp(eff_mask.sum(), min=1.0)
        true_nll = (nll_id * eff_mask).sum() / denom

        if self.beta > 0.0:
            weighted_elem = nll_id * (var.detach() ** self.beta)
            train_loss = (weighted_elem * eff_mask).sum() / denom
        else:
            train_loss = true_nll
        return train_loss, true_nll

    def forward(
        self,
        pred: dict,
        y: torch.Tensor,
        mask: torch.Tensor,
        batch_idx: torch.Tensor,
        num_graphs: int,
        ch2_partner: Optional[torch.Tensor] = None,
        perm_bucket: Optional[torch.Tensor] = None,
        perm_unit: Optional[torch.Tensor] = None,
        n_nodes: Optional[torch.Tensor] = None,
    ):
        y = y.float()
        mask = mask.float()
        mu_ens, var_ens = self._extract_ensemble_mu_var(pred)
        var_ens_c = torch.clamp(var_ens, min=self.min_var)

        if self.ch2_perm_invariant and ch2_partner is not None:
            y_aligned, mask_aligned = align_ch2_targets_sparse(
                mu_ens, var_ens_c, y, mask, ch2_partner,
                student_nu=self.student_nu, return_mask=True,
            )
        else:
            y_aligned = y
            mask_aligned = mask

        y_perm = None
        mask_perm = None
        p_swap = None
        if (
            self.tier2_perm is not None
            and self.tier2_perm.active
            and perm_bucket is not None
            and perm_unit is not None
            and n_nodes is not None
        ):
            y_perm, mask_perm, p_swap = self.tier2_perm.compute_batch_mixture_sparse(
                mu_ens, var_ens_c, y_aligned, mask_aligned,
                perm_bucket=perm_bucket,
                perm_unit=perm_unit,
                n_nodes=n_nodes,
                ch2_partner=ch2_partner,
                c_m_mol=None,
                student_nu=self.student_nu,
                update_stats=bool(pred.get("is_training", False)),
            )

        if pred.get("is_training", False) and ("head_mu" in pred) and ("head_var" in pred):
            head_mu = pred["head_mu"].float()
            head_var = pred["head_var"].float()
            head_mask_mol = pred["head_mask"].float()
            head_mask_node = head_mask_mol[:, batch_idx].unsqueeze(-1)
            eff_mask = mask_aligned.unsqueeze(0) * head_mask_node
            eff_mask_perm = (mask_perm.unsqueeze(0) * head_mask_node) if mask_perm is not None else None
            y_perm_k = y_perm.unsqueeze(0) if y_perm is not None else None
            p_swap_k = p_swap.unsqueeze(0) if p_swap is not None else None
            train_loss, true_nll = self._compute_loss(
                head_mu, head_var, y_aligned.unsqueeze(0), eff_mask,
                y_perm=y_perm_k, eff_mask_perm=eff_mask_perm, p_swap=p_swap_k,
            )
            zero_pen = torch.zeros((), device=head_mu.device, dtype=head_mu.dtype)
            return train_loss, true_nll, zero_pen

        train_loss, true_nll = self._compute_loss(
            mu_ens, var_ens, y_aligned, mask_aligned,
            y_perm=y_perm, eff_mask_perm=mask_perm, p_swap=p_swap,
        )
        zero_pen = torch.zeros((), device=mu_ens.device, dtype=mu_ens.dtype)
        return train_loss, true_nll, zero_pen


class BetaNLLCalibrationLoss(BetaNLLLoss):
    """Sparse MolCalib stage loss for Gaussian or Student-t beta-NLL with Tier-2 mixture & L1/L2 C_m penalty."""

    def __init__(
        self,
        beta: float = 0.5,
        min_var: float = 1e-4,
        lambda_penalty: float = 0.2,
        cm_norm: str = "L2",
        include_const: bool = True,
        ch2_perm_invariant: bool = True,
        student_nu: Optional[float] = None,
        tier2_perm: Optional[CyclePermutationMixture] = None,
    ):
        super().__init__(
            beta=beta,
            min_var=min_var,
            include_const=include_const,
            ch2_perm_invariant=ch2_perm_invariant,
            student_nu=student_nu,
            tier2_perm=tier2_perm,
        )
        self.lambda_penalty = float(lambda_penalty)
        self.cm_norm = str(cm_norm).upper()

    def _compute_calib_loss(
        self,
        mu: torch.Tensor,
        var: torch.Tensor,
        y: torch.Tensor,
        eff_mask: torch.Tensor,
        batch_idx: torch.Tensor,
        num_graphs: int,
        y_perm: Optional[torch.Tensor] = None,
        eff_mask_perm: Optional[torch.Tensor] = None,
        p_swap: Optional[torch.Tensor] = None,
    ):
        var = torch.clamp(var, min=self.min_var)
        inv_var_d = 1.0 / var.detach()

        if p_swap is not None and y_perm is not None:
            em_p = eff_mask_perm if eff_mask_perm is not None else eff_mask
            w_id = ((1.0 - p_swap) * eff_mask) * inv_var_d
            w_perm = (p_swap * em_p) * inv_var_d
            sum_w = _scatter_mol_sum(w_id + w_perm, batch_idx, num_graphs)
            sum_wd = _scatter_mol_sum(w_id * (y - mu) + w_perm * (y_perm - mu), batch_idx, num_graphs)
        else:
            w = inv_var_d * eff_mask
            sum_w = _scatter_mol_sum(w, batch_idx, num_graphs)
            sum_wd = _scatter_mol_sum((y - mu) * w, batch_idx, num_graphs)

        active_mols = (sum_w > 0).float()
        c_m_mol = (sum_wd / torch.clamp(sum_w, min=1e-8)) * active_mols

        if mu.ndim == 2:
            c_m_node = c_m_mol[batch_idx]
        else:
            c_m_node = c_m_mol[:, batch_idx, :]

        mu_calib = mu + c_m_node.detach()
        train_nll, true_nll = self._compute_loss(
            mu_calib, var, y, eff_mask,
            y_perm=y_perm, eff_mask_perm=eff_mask_perm, p_swap=p_swap,
        )

        mol_denom = torch.clamp(active_mols.sum(), min=1.0)
        if self.cm_norm == "L1":
            c_m_penalty = (c_m_mol.abs() * active_mols).sum() / mol_denom
        else:
            c_m_penalty = ((c_m_mol ** 2) * active_mols).sum() / mol_denom

        total_loss = train_nll + self.lambda_penalty * c_m_penalty
        return total_loss, true_nll, c_m_penalty

    def forward(
        self,
        pred: dict,
        y: torch.Tensor,
        mask: torch.Tensor,
        batch_idx: torch.Tensor,
        num_graphs: int,
        ch2_partner: Optional[torch.Tensor] = None,
        perm_bucket: Optional[torch.Tensor] = None,
        perm_unit: Optional[torch.Tensor] = None,
        n_nodes: Optional[torch.Tensor] = None,
    ):
        y = y.float()
        mask = mask.float()
        mu_ens, var_ens = self._extract_ensemble_mu_var(pred)
        var_ens_c = torch.clamp(var_ens, min=self.min_var)

        if self.ch2_perm_invariant and ch2_partner is not None:
            y_aligned, mask_aligned = align_ch2_targets_calibrated_sparse(
                mu_ens, var_ens_c, y, mask, ch2_partner,
                batch_idx=batch_idx, num_graphs=num_graphs,
                student_nu=self.student_nu, return_mask=True,
            )
        else:
            y_aligned = y
            mask_aligned = mask

        y_perm = None
        mask_perm = None
        p_swap = None
        if (
            self.tier2_perm is not None
            and self.tier2_perm.active
            and perm_bucket is not None
            and perm_unit is not None
            and n_nodes is not None
        ):
            with torch.no_grad():
                w_e = mask_aligned / var_ens_c
                sw_e = _scatter_mol_sum(w_e, batch_idx, num_graphs)
                swd_e = _scatter_mol_sum((y_aligned - mu_ens) * w_e, batch_idx, num_graphs)
                cm_ens_mol = (swd_e / torch.clamp(sw_e, min=1e-8)) * (sw_e > 0).float()
            y_perm, mask_perm, p_swap = self.tier2_perm.compute_batch_mixture_sparse(
                mu_ens, var_ens_c, y_aligned, mask_aligned,
                perm_bucket=perm_bucket,
                perm_unit=perm_unit,
                n_nodes=n_nodes,
                ch2_partner=ch2_partner,
                c_m_mol=cm_ens_mol,
                student_nu=self.student_nu,
                update_stats=bool(pred.get("is_training", False)),
            )

        if pred.get("is_training", False) and ("head_mu" in pred) and ("head_var" in pred):
            head_mu = pred["head_mu"].float()
            head_var = pred["head_var"].float()
            head_mask_mol = pred["head_mask"].float()
            head_mask_node = head_mask_mol[:, batch_idx].unsqueeze(-1)
            eff_mask = mask_aligned.unsqueeze(0) * head_mask_node
            eff_mask_perm = (mask_perm.unsqueeze(0) * head_mask_node) if mask_perm is not None else None
            y_perm_k = y_perm.unsqueeze(0) if y_perm is not None else None
            p_swap_k = p_swap.unsqueeze(0) if p_swap is not None else None
            return self._compute_calib_loss(
                head_mu, head_var, y_aligned.unsqueeze(0), eff_mask, batch_idx, num_graphs,
                y_perm=y_perm_k, eff_mask_perm=eff_mask_perm, p_swap=p_swap_k,
            )

        return self._compute_calib_loss(
            mu_ens, var_ens, y_aligned, mask_aligned, batch_idx, num_graphs,
            y_perm=y_perm, eff_mask_perm=mask_perm, p_swap=p_swap,
        )


class BetaStudentTNLLLoss(BetaNLLLoss):
    """Variance-matched heteroscedastic beta-Student-t-NLL loss (nu > 2)."""

    def __init__(
        self,
        nu: float = 3.0,
        beta: float = 0.5,
        min_var: float = 1e-4,
        include_const: bool = True,
        ch2_perm_invariant: bool = True,
        tier2_perm: Optional[CyclePermutationMixture] = None,
    ):
        super().__init__(
            beta=beta,
            min_var=min_var,
            include_const=include_const,
            ch2_perm_invariant=ch2_perm_invariant,
            student_nu=float(nu),
            tier2_perm=tier2_perm,
        )


class BetaStudentTNLLCalibrationLoss(BetaNLLCalibrationLoss):
    """MolCalib stage loss for variance-matched beta-Student-t-NLL (nu > 2)."""

    def __init__(
        self,
        nu: float = 3.0,
        beta: float = 0.5,
        min_var: float = 1e-4,
        lambda_penalty: float = 0.2,
        cm_norm: str = "L2",
        include_const: bool = True,
        ch2_perm_invariant: bool = True,
        tier2_perm: Optional[CyclePermutationMixture] = None,
    ):
        super().__init__(
            beta=beta,
            min_var=min_var,
            lambda_penalty=lambda_penalty,
            cm_norm=cm_norm,
            include_const=include_const,
            ch2_perm_invariant=ch2_perm_invariant,
            student_nu=float(nu),
            tier2_perm=tier2_perm,
        )
