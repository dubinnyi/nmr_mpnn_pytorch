"""
Strictly O(N) Sparse Heteroscedastic Beta-NLL and MolCalib Losses (Seitzer et al., ICLR 2022).

Exact mathematical parity with `BetaNLLLoss` and `BetaNLLCalibrationLoss` from
NMRshiftdb2-GNN-L1Cm/nets.py, generalized to variable-size unpadded sparse graph batches
via `batch_idx` scatter operations (`index_add_`).

Supports:
  - Multi-head bootstrap ensembles (`head_mu`, `head_var`, `head_mask`) during training
    and moment-matched Law-of-Total-Variance ensemble evaluation (`mu`, `var`);
  - Sparse CH2 permutation-invariant minimum-NLL target alignment (`ch2_perm_invariant`),
    which automatically leaves stereospecifically assigned atoms (`ch2_partner[i] == i`,
    e.g. protein HB2/HB3) untouched;
  - Per-molecule inverse-variance weighted shift calibration `C_m` with physical-unit
    L1 (`|C_m|`) or L2 (`C_m^2`) penalty (`BetaNLLCalibrationLoss`).
"""

import math
import torch
import torch.nn as nn

_LOG_2PI = math.log(2.0 * math.pi)


def _scatter_mol_sum(vals: torch.Tensor, batch_idx: torch.Tensor, num_graphs: int) -> torch.Tensor:
    """
    Sum node-level tensor along the node axis grouped by `batch_idx` in strictly O(N).
    Supports shapes:
      - (N, D)    -> (B, D)
      - (K, N, D) -> (K, B, D)
    """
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


def align_ch2_targets_sparse(
    mu: torch.Tensor,
    var: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    ch2_partner: torch.Tensor,
    c_m_per_node: torch.Tensor = None,
) -> torch.Tensor:
    """
    Strictly O(N) permutation-invariant target alignment for CH2 proton pairs (h1, h2)
    on a flat batched sparse graph.

    `ch2_partner` is an involution of shape (N_tot,) with global batch node indices:
      - partner[h1] = h2, partner[h2] = h1 for unassigned CH2 pairs;
      - partner[i] = i for non-CH2 atoms and stereospecifically assigned protein protons.
    """
    if ch2_partner is None:
        return y
    with torch.no_grad():
        N, D = y.shape
        partner = ch2_partner.to(device=y.device, dtype=torch.long)
        arange_n = torch.arange(N, device=y.device, dtype=torch.long)

        y_swap = y[partner]
        mask_swap = mask[partner]

        is_ch2 = (partner != arange_n).unsqueeze(-1)
        both_active = is_ch2 & (mask > 0.5) & (mask_swap > 0.5)
        if not bool(both_active.any()):
            return y

        mu_eff = mu if c_m_per_node is None else (mu + c_m_per_node)
        inv_var = 1.0 / torch.clamp(var, min=1e-12)

        cost_dir = ((y - mu_eff) ** 2) * inv_var
        cost_swp = ((y_swap - mu_eff) ** 2) * inv_var

        pair_dir = cost_dir + cost_dir[partner]
        pair_swp = cost_swp + cost_swp[partner]

        do_swap = both_active & (pair_swp < pair_dir)
        return torch.where(do_swap, y_swap, y)


def align_ch2_targets_calibrated_sparse(
    mu: torch.Tensor,
    var: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    ch2_partner: torch.Tensor,
    batch_idx: torch.Tensor,
    num_graphs: int,
    n_iters: int = 2,
) -> torch.Tensor:
    """
    Joint alternating minimization over per-molecule calibration offset C_m and CH2 pair
    permutations in strictly O(N) time.
    """
    if ch2_partner is None:
        return y
    with torch.no_grad():
        var_c = torch.clamp(var, min=1e-12)
        w = (1.0 / var_c) * mask
        raw_sum_w = _scatter_mol_sum(w, batch_idx, num_graphs)  # (B, D)
        active_mols = (raw_sum_w > 0).float()
        sum_w = torch.clamp(raw_sum_w, min=1e-8)

        y_cur = y
        for _ in range(max(1, int(n_iters))):
            sum_wd = _scatter_mol_sum((y_cur - mu) * w, batch_idx, num_graphs)
            c_m_mol = (sum_wd / sum_w) * active_mols  # (B, D)
            c_m_node = c_m_mol[batch_idx]             # (N, D)
            y_next = align_ch2_targets_sparse(mu, var_c, y, mask, ch2_partner, c_m_per_node=c_m_node)
            if torch.equal(y_next, y_cur):
                break
            y_cur = y_next
        return y_cur


class BetaNLLLoss(nn.Module):
    """
    Sparse masked heteroscedastic Gaussian beta-NLL loss (Seitzer et al., ICLR 2022):
        L_{beta-NLL} = sg[var^beta] * 0.5 * ((y - mu)^2 / var + log(var) + log(2*pi))

    Returns a 3-tuple `(train_loss, true_unweighted_nll, zero_penalty)` in FP32.
    """

    def __init__(
        self,
        beta: float = 0.5,
        min_var: float = 1e-4,
        include_const: bool = True,
        ch2_perm_invariant: bool = True,
    ):
        super().__init__()
        if not (0.0 <= float(beta) <= 1.0):
            raise ValueError(f"beta must be in [0.0, 1.0], got {beta}")
        self.beta = float(beta)
        self.min_var = float(min_var)
        self.include_const = bool(include_const)
        self.ch2_perm_invariant = bool(ch2_perm_invariant)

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

    def _compute_loss(self, mu: torch.Tensor, var: torch.Tensor, y: torch.Tensor, eff_mask: torch.Tensor):
        var = torch.clamp(var, min=self.min_var)
        nll_elem = 0.5 * ((y - mu) ** 2 / var + torch.log(var))
        if self.include_const:
            nll_elem = nll_elem + 0.5 * _LOG_2PI

        denom = torch.clamp(eff_mask.sum(), min=1.0)
        true_nll = (nll_elem * eff_mask).sum() / denom

        if self.beta > 0.0:
            weighted_elem = nll_elem * (var.detach() ** self.beta)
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
        ch2_partner: torch.Tensor = None,
    ):
        y = y.float()
        mask = mask.float()
        mu_ens, var_ens = self._extract_ensemble_mu_var(pred)

        if self.ch2_perm_invariant and ch2_partner is not None:
            y_aligned = align_ch2_targets_sparse(
                mu_ens, torch.clamp(var_ens, min=self.min_var), y, mask, ch2_partner
            )
        else:
            y_aligned = y

        if pred.get("is_training", False) and ("head_mu" in pred) and ("head_var" in pred):
            head_mu = pred["head_mu"].float()       # (K, N, D)
            head_var = pred["head_var"].float()     # (K, N, D)
            head_mask_mol = pred["head_mask"].float()  # (K, B)
            head_mask_node = head_mask_mol[:, batch_idx].unsqueeze(-1)  # (K, N, 1)
            eff_mask = mask.unsqueeze(0) * head_mask_node
            train_loss, true_nll = self._compute_loss(head_mu, head_var, y_aligned.unsqueeze(0), eff_mask)
            zero_pen = torch.zeros((), device=head_mu.device, dtype=head_mu.dtype)
            return train_loss, true_nll, zero_pen

        train_loss, true_nll = self._compute_loss(mu_ens, var_ens, y_aligned, mask)
        zero_pen = torch.zeros((), device=mu_ens.device, dtype=mu_ens.dtype)
        return train_loss, true_nll, zero_pen


class BetaNLLCalibrationLoss(BetaNLLLoss):
    """
    Sparse MolCalib stage loss for beta-NLL (exact parity with NMRshiftdb2-GNN-L1Cm):
      1) Optionally jointly aligns CH2 pairs and per-molecule offset C_m;
      2) Computes inverse-variance weighted per-molecule shift c_m (in ppm, with grad wrt mu):
             c_m = sum_{i in m}(w_i * (y_i - mu_i)) / sum_{i in m}(w_i), w_i = 1 / sg[var_i]
      3) Evaluates heteroscedastic beta-NLL on calibrated shifts mu_cal = mu + sg[c_m];
      4) Adds physical-unit regularization lambda_penalty * mean(|c_m|) [L1] or mean(c_m^2) [L2].
    """

    def __init__(
        self,
        beta: float = 0.5,
        min_var: float = 1e-4,
        lambda_penalty: float = 0.2,
        cm_norm: str = "L2",
        include_const: bool = True,
        ch2_perm_invariant: bool = True,
    ):
        super().__init__(
            beta=beta,
            min_var=min_var,
            include_const=include_const,
            ch2_perm_invariant=ch2_perm_invariant,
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
    ):
        var = torch.clamp(var, min=self.min_var)
        w = (1.0 / var.detach()) * eff_mask
        delta = (y - mu) * eff_mask

        sum_w = _scatter_mol_sum(w, batch_idx, num_graphs)          # (B, D) or (K, B, D)
        sum_wd = _scatter_mol_sum(delta * w, batch_idx, num_graphs) # (B, D) or (K, B, D)
        active_mols = (sum_w > 0).float()
        c_m_mol = (sum_wd / torch.clamp(sum_w, min=1e-8)) * active_mols

        if mu.ndim == 2:
            c_m_node = c_m_mol[batch_idx]
        else:
            c_m_node = c_m_mol[:, batch_idx, :]

        mu_calib = mu + c_m_node.detach()
        train_nll, true_nll = self._compute_loss(mu_calib, var, y, eff_mask)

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
        ch2_partner: torch.Tensor = None,
    ):
        y = y.float()
        mask = mask.float()
        mu_ens, var_ens = self._extract_ensemble_mu_var(pred)

        if self.ch2_perm_invariant and ch2_partner is not None:
            y_aligned = align_ch2_targets_calibrated_sparse(
                mu_ens,
                torch.clamp(var_ens, min=self.min_var),
                y,
                mask,
                ch2_partner,
                batch_idx=batch_idx,
                num_graphs=num_graphs,
            )
        else:
            y_aligned = y

        if pred.get("is_training", False) and ("head_mu" in pred) and ("head_var" in pred):
            head_mu = pred["head_mu"].float()
            head_var = pred["head_var"].float()
            head_mask_mol = pred["head_mask"].float()
            head_mask_node = head_mask_mol[:, batch_idx].unsqueeze(-1)
            eff_mask = mask.unsqueeze(0) * head_mask_node
            return self._compute_calib_loss(
                head_mu, head_var, y_aligned.unsqueeze(0), eff_mask, batch_idx, num_graphs
            )

        return self._compute_calib_loss(mu_ens, var_ens, y_aligned, mask, batch_idx, num_graphs)
