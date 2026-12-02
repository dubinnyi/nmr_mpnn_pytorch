"""
Strictly O(N) Sparse Heteroscedastic Beta-NLL & Beta-Student-t-NLL Losses
(exact parity with GNN v3 / commit e1ce1b4 in NMRshiftdb2-GNN-L1Cm).

Supports:
  - Gaussian beta-NLL (`student_nu=None`):
        L_G = 0.5 * ((y - mu)^2 / var + log(var) + log(2*pi))
  - Variance-matched Student-t beta-t-NLL (`student_nu > 2.0`, where var = sigma^2 = (nu/(nu-2))*s^2):
        L_t = 0.5 * log(var) + 0.5*(nu + 1)*log1p((y - mu)^2 / ((nu - 2)*var)) + C_tilde(nu)
    with stop-gradient beta-weighting `sg[var^beta] * L`;
  - Multi-head bootstrap ensembles (`head_mu`, `head_var`, `head_mask`) during training
    and moment-matched Law-of-Total-Variance ensemble evaluation (`mu`, `var`);
  - Sparse CH2 permutation-invariant minimum-NLL target alignment (`ch2_perm_invariant`),
    which automatically leaves stereospecifically assigned atoms (`ch2_partner[i] == i`,
    e.g. protein HB2/HB3) untouched;
  - Per-molecule inverse-variance weighted shift calibration `C_m` with physical-unit
    L1 (`|C_m|`) or L2 (`C_m^2`) penalty (`BetaNLLCalibrationLoss` / `BetaStudentTNLLCalibrationLoss`).
"""

import math
from typing import Optional
import torch
import torch.nn as nn

_LOG_2PI = math.log(2.0 * math.pi)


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


def align_ch2_targets_sparse(
    mu: torch.Tensor,
    var: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    ch2_partner: torch.Tensor,
    c_m_per_node: Optional[torch.Tensor] = None,
    student_nu: Optional[float] = None,
) -> torch.Tensor:
    """
    Strictly O(N) permutation-invariant target alignment for CH2 proton pairs (h1, h2)
    on a flat batched sparse graph (Gaussian when student_nu=None, Student-t when student_nu>2).
    """
    if ch2_partner is None:
        return y
    with torch.no_grad():
        N, _ = y.shape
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

        z2_dir = ((y - mu_eff) ** 2) * inv_var
        z2_swp = ((y_swap - mu_eff) ** 2) * inv_var
        if student_nu is not None:
            df_m2 = float(student_nu) - 2.0
            cost_dir = torch.log1p(z2_dir / df_m2)
            cost_swp = torch.log1p(z2_swp / df_m2)
        else:
            cost_dir = z2_dir
            cost_swp = z2_swp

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
    student_nu: Optional[float] = None,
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
        raw_sum_w = _scatter_mol_sum(w, batch_idx, num_graphs)
        active_mols = (raw_sum_w > 0).float()
        sum_w = torch.clamp(raw_sum_w, min=1e-8)

        y_cur = y
        for _ in range(max(1, int(n_iters))):
            sum_wd = _scatter_mol_sum((y_cur - mu) * w, batch_idx, num_graphs)
            c_m_mol = (sum_wd / sum_w) * active_mols
            c_m_node = c_m_mol[batch_idx]
            y_next = align_ch2_targets_sparse(
                mu, var_c, y, mask, ch2_partner, c_m_per_node=c_m_node, student_nu=student_nu
            )
            if torch.equal(y_next, y_cur):
                break
            y_cur = y_next
        return y_cur


class BetaNLLLoss(nn.Module):
    """
    Sparse masked heteroscedastic beta-NLL (Gaussian or variance-matched Student-t).
    Returns a 3-tuple `(train_loss, true_unweighted_nll, zero_penalty)` in FP32.
    """

    def __init__(
        self,
        beta: float = 0.5,
        min_var: float = 1e-4,
        include_const: bool = True,
        ch2_perm_invariant: bool = True,
        student_nu: Optional[float] = None,
    ):
        super().__init__()
        if not (0.0 <= float(beta) <= 1.0):
            raise ValueError(f"beta must be in [0.0, 1.0], got {beta}")
        self.beta = float(beta)
        self.min_var = float(min_var)
        self.include_const = bool(include_const)
        self.ch2_perm_invariant = bool(ch2_perm_invariant)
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

    def _compute_loss(self, mu: torch.Tensor, var: torch.Tensor, y: torch.Tensor, eff_mask: torch.Tensor):
        var = torch.clamp(var, min=self.min_var)
        z2 = ((y - mu) ** 2) / var
        if self.student_nu is not None:
            nu = self.student_nu
            nll_elem = 0.5 * torch.log(var) + 0.5 * (nu + 1.0) * torch.log1p(z2 / (nu - 2.0))
        else:
            nll_elem = 0.5 * (z2 + torch.log(var))
        if self.include_const:
            nll_elem = nll_elem + self._nll_const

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
                mu_ens, torch.clamp(var_ens, min=self.min_var), y, mask, ch2_partner,
                student_nu=self.student_nu,
            )
        else:
            y_aligned = y

        if pred.get("is_training", False) and ("head_mu" in pred) and ("head_var" in pred):
            head_mu = pred["head_mu"].float()
            head_var = pred["head_var"].float()
            head_mask_mol = pred["head_mask"].float()
            head_mask_node = head_mask_mol[:, batch_idx].unsqueeze(-1)
            eff_mask = mask.unsqueeze(0) * head_mask_node
            train_loss, true_nll = self._compute_loss(head_mu, head_var, y_aligned.unsqueeze(0), eff_mask)
            zero_pen = torch.zeros((), device=head_mu.device, dtype=head_mu.dtype)
            return train_loss, true_nll, zero_pen

        train_loss, true_nll = self._compute_loss(mu_ens, var_ens, y_aligned, mask)
        zero_pen = torch.zeros((), device=mu_ens.device, dtype=mu_ens.dtype)
        return train_loss, true_nll, zero_pen


class BetaNLLCalibrationLoss(BetaNLLLoss):
    """Sparse MolCalib stage loss for Gaussian or Student-t beta-NLL with L1/L2 C_m penalty."""

    def __init__(
        self,
        beta: float = 0.5,
        min_var: float = 1e-4,
        lambda_penalty: float = 0.2,
        cm_norm: str = "L2",
        include_const: bool = True,
        ch2_perm_invariant: bool = True,
        student_nu: Optional[float] = None,
    ):
        super().__init__(
            beta=beta,
            min_var=min_var,
            include_const=include_const,
            ch2_perm_invariant=ch2_perm_invariant,
            student_nu=student_nu,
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

        sum_w = _scatter_mol_sum(w, batch_idx, num_graphs)
        sum_wd = _scatter_mol_sum(delta * w, batch_idx, num_graphs)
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
                student_nu=self.student_nu,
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


class BetaStudentTNLLLoss(BetaNLLLoss):
    """Variance-matched heteroscedastic beta-Student-t-NLL loss (nu > 2)."""

    def __init__(
        self,
        nu: float = 3.0,
        beta: float = 0.5,
        min_var: float = 1e-4,
        include_const: bool = True,
        ch2_perm_invariant: bool = True,
    ):
        super().__init__(
            beta=beta,
            min_var=min_var,
            include_const=include_const,
            ch2_perm_invariant=ch2_perm_invariant,
            student_nu=float(nu),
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
    ):
        super().__init__(
            beta=beta,
            min_var=min_var,
            lambda_penalty=lambda_penalty,
            cm_norm=cm_norm,
            include_const=include_const,
            ch2_perm_invariant=ch2_perm_invariant,
            student_nu=float(nu),
        )
