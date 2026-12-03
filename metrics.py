"""
Evaluation metrics, uncertainty calibration analysis, Z-score plotting, Tier-2
permutation-mixture reporting, and Student-t EarlyStopping — exact parity with
NMRshiftdb2-GNN-L1Cm v4 (`plot_z_score.py` & `graph_conv_many_nuc_util.py`),
adapted to flat unpadded O(N) sparse predictions.

Includes:
  - 1/n symmetry-equivalence signal weighting (`sym_weight`) for C_m, NLL, MAE,
    RMSE, sigma, coverage, and weighted Student-t ECDF fitting (plus unweighted
    atom-level metrics recorded alongside for v3 transparency);
  - Tier-1 CH2 + diastereotopic methyl permutation-invariant target alignment on
    flat DataFrames;
  - Tier-2 cycle-decomposed permutation-mixture evaluation & 3-panel report PNG
    (`evaluate_and_plot_tier2_swaps_df`, `plot_tier2_swaps_from_tables`);
  - Uncertainty error diagnostics: mean sigma_total / sigma_alea / sigma_epi,
    empirical 68%/95% coverage, Spearman rank correlation(|err|, sigma),
    uncertainty rejection-rate MAE curve (0%, 5%, 20%, 50% per Kwon et al. 2020);
  - Free-bounds Student-t ECDF fit (nu, loc, scale, cdf_lo, cdf_hi) on raw &
    calibrated z-scores;
  - `EarlyStopping` with base-training guard (min_epochs & scale <= 3.0), relative
    Student-t df divergence (rel_d_nu = (tr_nu - te_nu) / te_nu), minimum test df
    (te_nu >= min_te_nu), best-state locking & restoration.
"""

import copy
import math
import os
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.optimize import least_squares

from losses import solve_cycle_perm_mixture_sparse_np, student_t_nll_const


def align_ch2_df_values(
    df: pd.DataFrame,
    std_real: np.ndarray,
    apply_cm: bool = False,
    group_cols: Tuple[str, ...] = ("m_pos",),
    n_iters: int = 2,
    student_nu: Optional[float] = None,
    return_weights: bool = False,
):
    """
    Vectorized Tier-1 (CH2 + diastereotopic methyl) permutation-invariant target
    alignment on a flat prediction DataFrame. Respects `sym_weight` (1/n signal
    weights) when present. Leaves unpaired and stereospecifically assigned atoms
    (`ch2_partner == atom_idx`) completely untouched. Strictly O(N log N).
    """
    y = df["value"].to_numpy(dtype=np.float64)
    n = len(y)
    sym_w = (
        df["sym_weight"].to_numpy(dtype=np.float64)
        if "sym_weight" in df.columns
        else np.ones(n, dtype=np.float64)
    )
    if n == 0 or "ch2_partner" not in df.columns or "atom_idx" not in df.columns:
        return (y, sym_w) if return_weights else y

    atom_idx = df["atom_idx"].to_numpy(dtype=np.int64)
    partner_atom = df["ch2_partner"].to_numpy(dtype=np.int64)
    if np.all(partner_atom == atom_idx):
        return (y, sym_w) if return_weights else y

    eff_cols = [c for c in group_cols if c in df.columns]
    if "nuc_i" in df.columns and "nuc_i" not in eff_cols:
        eff_cols.append("nuc_i")

    if len(eff_cols) == 1:
        gid, _ = pd.factorize(df[eff_cols[0]].to_numpy(), sort=False)
        gid = gid.astype(np.int64)
    else:
        gid = df.groupby(eff_cols, sort=False).ngroup().to_numpy(dtype=np.int64)
    n_groups = int(gid.max()) + 1 if n > 0 else 0

    stride = int(max(int(atom_idx.max()), int(partner_atom.max()))) + 1
    self_key = gid * stride + atom_idx
    part_key = gid * stride + partner_atom

    order = np.argsort(self_key, kind="mergesort")
    sorted_keys = self_key[order]
    pos = np.searchsorted(sorted_keys, part_key)
    in_bounds = pos < n
    safe_pos = np.where(in_bounds, pos, 0)
    found = in_bounds & (sorted_keys[safe_pos] == part_key)

    row_arange = np.arange(n, dtype=np.int64)
    part_row = np.where(found, order[safe_pos], row_arange)
    is_pair = (
        (partner_atom != atom_idx)
        & found
        & (part_row != row_arange)
        & (part_row[part_row] == row_arange)
    )
    if not np.any(is_pair):
        return (y, sym_w) if return_weights else y

    mu = df["pred_mu"].to_numpy(dtype=np.float64)
    sig = np.maximum(np.asarray(std_real, dtype=np.float64), 1e-12)
    var = sig * sig
    inv_var = 1.0 / var
    log_var = np.log(var)
    y_swap = y[part_row]
    w_swap = sym_w[part_row]
    nu_f = float(student_nu) if student_nu is not None else None
    df_m2 = (nu_f - 2.0) if nu_f is not None else None

    def _elem_nll(target_arr, mu_arr):
        z2 = ((target_arr - mu_arr) ** 2) * inv_var
        if nu_f is not None:
            return 0.5 * log_var + 0.5 * (nu_f + 1.0) * np.log1p(z2 / df_m2)
        return 0.5 * (z2 + log_var)

    if not apply_cm:
        cost_dir = sym_w * _elem_nll(y, mu)
        cost_swp = w_swap * _elem_nll(y_swap, mu)
        pair_dir = cost_dir + cost_dir[part_row]
        pair_swp = cost_swp + cost_swp[part_row]
        do_swap = is_pair & (pair_swp < pair_dir)
        y_out = np.where(do_swap, y_swap, y)
        if return_weights:
            return y_out, np.where(do_swap, w_swap, sym_w)
        return y_out

    y_cur = y.copy()
    w_cur = sym_w.copy()
    for _ in range(max(1, int(n_iters))):
        eff_iv = w_cur * inv_var
        sum_w_g = np.maximum(np.bincount(gid, weights=eff_iv, minlength=n_groups), 1e-12)
        sum_wd_g = np.bincount(gid, weights=eff_iv * (y_cur - mu), minlength=n_groups)
        cm_atom = (sum_wd_g / sum_w_g)[gid]
        mu_eff = mu + cm_atom
        cost_dir = sym_w * _elem_nll(y, mu_eff)
        cost_swp = w_swap * _elem_nll(y_swap, mu_eff)
        pair_dir = cost_dir + cost_dir[part_row]
        pair_swp = cost_swp + cost_swp[part_row]
        do_swap = is_pair & (pair_swp < pair_dir)
        y_next = np.where(do_swap, y_swap, y)
        w_next = np.where(do_swap, w_swap, sym_w)
        if np.array_equal(y_next, y_cur) and np.array_equal(w_next, w_cur):
            break
        y_cur = y_next
        w_cur = w_next
    return (y_cur, w_cur) if return_weights else y_cur


def fit_student_t_ecdf(
    z_values: np.ndarray,
    n_grid: int = 2000,
    free_bounds: bool = True,
    return_bounds: bool = False,
    weights: Optional[np.ndarray] = None,
):
    """
    Fit Student-t (nu, loc, scale) directly to (optionally weighted) ECDF via
    nonlinear least squares (exact parity with NMRshiftdb2-GNN-L1Cm v4 `plot_z_score.py`).
    """
    arr = np.asarray(z_values, dtype=np.float64)
    if weights is not None:
        w_arr = np.asarray(weights, dtype=np.float64)
        valid = np.isfinite(arr) & np.isfinite(w_arr) & (w_arr > 0.0)
        arr = arr[valid]
        w_arr = w_arr[valid]
    else:
        arr = arr[np.isfinite(arr)]
        w_arr = None
    n = len(arr)
    if n < 5:
        return (np.nan, np.nan, np.nan, np.nan, np.nan) if return_bounds else (np.nan, np.nan, np.nan)

    if w_arr is not None:
        order = np.argsort(arr)
        a_sort = arr[order]
        w_sort = w_arr[order]
        w_sum = float(np.sum(w_sort))
        ecdf_all = (np.cumsum(w_sort) - 0.5 * w_sort) / w_sum
        if n > n_grid:
            q_grid = np.linspace(0.5 / n_grid, 1.0 - 0.5 / n_grid, n_grid)
            idx = np.clip(np.searchsorted(ecdf_all, q_grid), 0, n - 1)
            x = a_sort[idx]
            y = ecdf_all[idx]
        else:
            x = a_sort
            y = ecdf_all
        loc0 = float(np.interp(0.5, ecdf_all, a_sort))
        q25 = float(np.interp(0.25, ecdf_all, a_sort))
        q75 = float(np.interp(0.75, ecdf_all, a_sort))
        iqr_sc = float((q75 - q25) / 1.3489795003921634)
        w_mean = float(np.sum(a_sort * w_sort) / w_sum)
        std_sc = float(np.sqrt(np.sum(((a_sort - w_mean) ** 2) * w_sort) / w_sum))
    else:
        a_sort = np.sort(arr)
        if n > n_grid:
            idx = np.linspace(0, n - 1, n_grid).astype(np.int64)
            x = a_sort[idx]
            y = (idx + 0.5) / float(n)
        else:
            x = a_sort
            y = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
        loc0 = float(np.median(a_sort))
        q75, q25 = np.percentile(a_sort, [75.0, 25.0])
        iqr_sc = float((q75 - q25) / 1.3489795003921634)
        std_sc = float(np.std(a_sort))

    sc0 = max(iqr_sc, std_sc * 0.5, 1e-4)
    if not np.isfinite(sc0) or sc0 <= 0.0:
        return (np.nan, np.nan, np.nan, np.nan, np.nan) if return_bounds else (np.nan, np.nan, np.nan)

    try:
        if free_bounds:
            def _resid(params):
                nu, loc, sc, cdf_lo, cdf_hi = params
                return (stats.t.cdf(x, nu, loc, sc) - cdf_lo) / (cdf_hi - cdf_lo) - y

            res = least_squares(
                _resid,
                x0=[4.0, loc0, sc0, 0.0, 1.0],
                bounds=([1.05, -np.inf, 1e-6, -0.15, 0.75], [100.0, np.inf, np.inf, 0.25, 1.15]),
                method="trf",
            )
            nu, loc, scale, cdf_lo, cdf_hi = [float(v) for v in res.x]
        else:
            def _resid(params):
                return stats.t.cdf(x, params[0], params[1], params[2]) - y

            res = least_squares(
                _resid,
                x0=[4.0, loc0, sc0],
                bounds=([1.05, -np.inf, 1e-6], [100.0, np.inf, np.inf]),
                method="trf",
            )
            nu, loc, scale = float(res.x[0]), float(res.x[1]), float(res.x[2])
            cdf_lo, cdf_hi = 0.0, 1.0

        if np.isfinite(nu) and np.isfinite(loc) and np.isfinite(scale):
            return (nu, loc, scale, cdf_lo, cdf_hi) if return_bounds else (nu, loc, scale)
    except Exception:
        pass

    try:
        nu, loc, scale = stats.t.fit(a_sort[:50000] if n > 50000 else a_sort)
        return (
            (float(nu), float(loc), float(scale), 0.0, 1.0)
            if return_bounds
            else (float(nu), float(loc), float(scale))
        )
    except Exception:
        return (np.nan, np.nan, np.nan, np.nan, np.nan) if return_bounds else (np.nan, np.nan, np.nan)


def compute_rejection_curve(
    abs_err: np.ndarray,
    sigma: np.ndarray,
    rates: Tuple[float, ...] = (0.0, 0.05, 0.20, 0.50),
    weights: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute selective prediction MAE after rejecting the top `rate` fraction of highest-
    uncertainty atoms (matching Table 4 of Kwon et al. 2020), respecting optional 1/n weights.
    """
    out: Dict[str, float] = {}
    n = len(abs_err)
    if n == 0:
        for r in rates:
            out[f"mae_rej{int(round(r * 100)):02d}"] = np.nan
        return out
    order = np.argsort(sigma, kind="mergesort")
    sorted_err = abs_err[order]
    sorted_w = weights[order] if weights is not None else None
    for r in rates:
        keep = max(1, int(round(n * (1.0 - r))))
        if sorted_w is not None:
            wk = sorted_w[:keep]
            ws = max(float(np.sum(wk)), 1e-12)
            out[f"mae_rej{int(round(r * 100)):02d}"] = float(np.sum(sorted_err[:keep] * wk) / ws)
        else:
            out[f"mae_rej{int(round(r * 100)):02d}"] = float(np.mean(sorted_err[:keep]))
    return out


def compute_split_metrics(
    df: pd.DataFrame,
    std_reg: float,
    protocol: str = "warmup",
    cm_norm: str = "L2",
    lambda_penalty: float = 0.0,
    ch2_perm_invariant: bool = True,
    student_nu: Optional[float] = 3.0,
) -> Dict[str, float]:
    """
    Compute full signal-weighted (1/n `sym_weight` when present), molecule-calibrated,
    uncertainty-error, and Student-t metrics on a single split prediction DataFrame
    (exact parity with GNN v4), plus unweighted atom-level metrics (`*_atom`) for
    direct comparison with v3.
    """
    if len(df) == 0:
        return {}

    std_real = df["pred_std"].to_numpy(dtype=np.float64)
    std_align = np.maximum(std_real, float(std_reg))
    pred_mu = df["pred_mu"].to_numpy(dtype=np.float64)

    if ch2_perm_invariant:
        y_raw, sw_raw = align_ch2_df_values(
            df, std_align, apply_cm=False, student_nu=student_nu, return_weights=True
        )
        y_cal, sw_cal = align_ch2_df_values(
            df, std_align, apply_cm=True, student_nu=student_nu, return_weights=True
        )
    else:
        y_raw = df["value"].to_numpy(dtype=np.float64)
        y_cal = y_raw
        sw_raw = (
            df["sym_weight"].to_numpy(dtype=np.float64)
            if "sym_weight" in df.columns
            else np.ones(len(df), dtype=np.float64)
        )
        sw_cal = sw_raw

    has_sym_w = bool(np.any(np.abs(sw_cal - 1.0) > 1e-6))
    w_raw_sum = max(float(np.sum(sw_raw)), 1e-12)
    w_cal_sum = max(float(np.sum(sw_cal)), 1e-12)

    delta_raw = y_raw - pred_mu
    delta_for_cm = y_cal - pred_mu
    var_real = np.maximum(std_real ** 2, float(std_reg) ** 2)
    w = sw_cal / var_real

    m_pos = df["m_pos"].to_numpy()
    gid, _ = pd.factorize(m_pos, sort=False)
    n_mols = int(gid.max()) + 1
    sum_w = np.maximum(np.bincount(gid, weights=w, minlength=n_mols), 1e-12)
    sum_wd = np.bincount(gid, weights=delta_for_cm * w, minlength=n_mols)
    cm_per_mol = sum_wd / sum_w
    atom_cm = cm_per_mol[gid]
    delta_cal = delta_for_cm - atom_cm

    log_2pi = np.log(2.0 * np.pi)
    nll_raw_gauss_el = 0.5 * (delta_raw ** 2 / var_real + np.log(var_real) + log_2pi)
    nll_cal_gauss_el = 0.5 * (delta_cal ** 2 / var_real + np.log(var_real) + log_2pi)
    nll_raw_gauss = float(np.sum(nll_raw_gauss_el * sw_raw) / w_raw_sum)
    nll_cal_gauss = float(np.sum(nll_cal_gauss_el * sw_cal) / w_cal_sum)

    nu_eval = float(student_nu) if student_nu is not None else 3.0
    c_t = student_t_nll_const(nu_eval)
    nll_raw_t_el = (
        0.5 * np.log(var_real)
        + 0.5 * (nu_eval + 1.0) * np.log1p((delta_raw ** 2) / ((nu_eval - 2.0) * var_real))
        + c_t
    )
    nll_cal_t_el = (
        0.5 * np.log(var_real)
        + 0.5 * (nu_eval + 1.0) * np.log1p((delta_cal ** 2) / ((nu_eval - 2.0) * var_real))
        + c_t
    )
    nll_raw_t = float(np.sum(nll_raw_t_el * sw_raw) / w_raw_sum)
    nll_cal_t = float(np.sum(nll_cal_t_el * sw_cal) / w_cal_sum)
    nll_cal_t_atom = float(np.mean(nll_cal_t_el))
    nll_raw = nll_raw_t if student_nu is not None else nll_raw_gauss
    nll_cal = nll_cal_t if student_nu is not None else nll_cal_gauss

    z_raw_all = delta_raw / std_real
    z_cal_all = delta_cal / std_real
    m_zr = np.isfinite(z_raw_all)
    m_zc = np.isfinite(z_cal_all)
    z_raw = z_raw_all[m_zr]
    z_cal = z_cal_all[m_zc]
    w_zr = sw_raw[m_zr] if has_sym_w else None
    w_zc = sw_cal[m_zc] if has_sym_w else None

    nu_raw, loc_raw, sc_raw, cdf_lo_raw, cdf_hi_raw = fit_student_t_ecdf(
        z_raw, free_bounds=True, return_bounds=True, weights=w_zr
    )
    nu_cal, loc_cal, sc_cal, cdf_lo_cal, cdf_hi_cal = fit_student_t_ecdf(
        z_cal, free_bounds=True, return_bounds=True, weights=w_zc
    )

    cm_vals = cm_per_mol[np.isfinite(cm_per_mol)]
    if str(cm_norm).upper() == "L1":
        cm_norm_val = float(np.mean(np.abs(cm_vals))) if len(cm_vals) > 0 else 0.0
    else:
        cm_norm_val = float(np.mean(cm_vals ** 2)) if len(cm_vals) > 0 else 0.0

    pen_weighted = float(lambda_penalty) * cm_norm_val
    tot_loss = (nll_cal + pen_weighted) if protocol == "molcalib" else nll_raw

    if len(cm_vals) > 1:
        q_lo, q_hi = np.percentile(cm_vals, [1, 99])
        cm99 = cm_vals[(cm_vals >= q_lo) & (cm_vals <= q_hi)]
        cm_std_99 = float(np.std(cm99)) if len(cm99) > 0 else np.nan
    else:
        cm_std_99 = float(np.std(cm_vals)) if len(cm_vals) > 0 else np.nan

    abs_err_raw = np.abs(delta_raw)
    abs_err_cal = np.abs(delta_cal)
    spearman_raw = float(stats.spearmanr(abs_err_raw, std_real).statistic) if len(abs_err_raw) > 2 else np.nan
    spearman_cal = float(stats.spearmanr(abs_err_cal, std_real).statistic) if len(abs_err_cal) > 2 else np.nan

    if len(z_raw) > 0:
        w_cr = sw_raw[m_zr]
        w_cr_s = max(float(np.sum(w_cr)), 1e-12)
        cov68 = float(np.sum((np.abs(z_raw) <= 1.0) * w_cr) / w_cr_s)
        cov95 = float(np.sum((np.abs(z_raw) <= 1.96) * w_cr) / w_cr_s)
    else:
        cov68 = cov95 = np.nan

    if len(z_cal) > 0:
        w_cc = sw_cal[m_zc]
        w_cc_s = max(float(np.sum(w_cc)), 1e-12)
        cov68_cal = float(np.sum((np.abs(z_cal) <= 1.0) * w_cc) / w_cc_s)
        cov95_cal = float(np.sum((np.abs(z_cal) <= 1.96) * w_cc) / w_cc_s)
    else:
        cov68_cal = cov95_cal = np.nan

    out = {
        "n_atoms": int(len(df)),
        "n_eff_signals": float(w_cal_sum),
        "n_mols": int(n_mols),
        "mae": float(np.sum(abs_err_raw * sw_raw) / w_raw_sum),
        "rmse": float(np.sqrt(np.sum((delta_raw ** 2) * sw_raw) / w_raw_sum)),
        "abs_err_90": float(np.percentile(abs_err_raw, 90)),
        "mae_cal": float(np.sum(abs_err_cal * sw_cal) / w_cal_sum),
        "rmse_cal": float(np.sqrt(np.sum((delta_cal ** 2) * sw_cal) / w_cal_sum)),
        "mae_atom": float(np.mean(abs_err_raw)),
        "mae_cal_atom": float(np.mean(abs_err_cal)),
        "rmse_cal_atom": float(np.sqrt(np.mean(delta_cal ** 2))),
        "nll_raw": nll_raw,
        "nll_cal": nll_cal,
        "nll_raw_gauss": nll_raw_gauss,
        "nll_cal_gauss": nll_cal_gauss,
        "nll_raw_t": nll_raw_t,
        "nll_cal_t": nll_cal_t,
        "nll_cal_t_atom": nll_cal_t_atom,
        "pen": pen_weighted,
        "tot_loss": tot_loss,
        "std_mean": float(np.sum(std_real * sw_cal) / w_cal_sum),
        "std_mean_atom": float(np.mean(std_real)),
        "std_min": float(np.min(std_real)),
        "std_max": float(np.max(std_real)),
        "cov68": cov68,
        "cov95": cov95,
        "cov68_cal": cov68_cal,
        "cov95_cal": cov95_cal,
        "spearman_raw": spearman_raw,
        "spearman_cal": spearman_cal,
        "cm_mean": float(np.mean(cm_vals)) if len(cm_vals) > 0 else np.nan,
        "cm_std": float(np.std(cm_vals)) if len(cm_vals) > 0 else np.nan,
        "cm_std_99": cm_std_99,
        "nu_raw": float(nu_raw),
        "loc_raw": float(loc_raw),
        "sc_raw": float(sc_raw),
        "cdf_lo_raw": float(cdf_lo_raw),
        "cdf_hi_raw": float(cdf_hi_raw),
        "nu_cal": float(nu_cal),
        "loc_cal": float(loc_cal),
        "sc_cal": float(sc_cal),
        "cdf_lo_cal": float(cdf_lo_cal),
        "cdf_hi_cal": float(cdf_hi_cal),
    }
    if "pred_std_alea" in df.columns:
        out["std_alea_mean"] = float(np.sum(df["pred_std_alea"].to_numpy(dtype=np.float64) * sw_cal) / w_cal_sum)
    if "pred_std_epi" in df.columns:
        out["std_epi_mean"] = float(np.sum(df["pred_std_epi"].to_numpy(dtype=np.float64) * sw_cal) / w_cal_sum)

    out.update(compute_rejection_curve(abs_err_raw, std_real, weights=(sw_raw if has_sym_w else None)))
    return out


def compute_and_append_epoch_metrics(
    res_train_df: pd.DataFrame,
    res_eval_df: pd.DataFrame,
    epoch_i: int,
    std_reg: float,
    protocol: str,
    cm_norm: str = "L2",
    lambda_penalty: float = 0.0,
    loss_type: str = "beta_t_nll",
    beta: float = 0.5,
    student_nu: Optional[float] = 3.0,
    ch2_perm_invariant: bool = True,
    metrics_csv_path: Optional[str] = None,
) -> Dict[str, float]:
    """
    Compute train + eval metrics row matching NMRshiftdb2-GNN-L1Cm v4 schema and optionally
    append to `<checkpoint_prefix>_metrics.csv`.
    """
    row: Dict[str, object] = {
        "epoch": int(epoch_i),
        "protocol": protocol,
        "loss_type": loss_type,
        "beta": float(beta),
        "student_nu": float(student_nu) if student_nu is not None else np.nan,
        "cm_norm": cm_norm,
        "lambda_penalty": float(lambda_penalty),
    }

    for tag, df in [("tr", res_train_df), ("te", res_eval_df)]:
        m = compute_split_metrics(
            df,
            std_reg=std_reg,
            protocol=protocol,
            cm_norm=cm_norm,
            lambda_penalty=lambda_penalty,
            ch2_perm_invariant=ch2_perm_invariant,
            student_nu=student_nu,
        )
        for k, v in m.items():
            row[f"{tag}_{k}"] = v

    row["d_nu_cal"] = row.get("tr_nu_cal", np.nan) - row.get("te_nu_cal", np.nan)
    row["d_nu_raw"] = row.get("tr_nu_raw", np.nan) - row.get("te_nu_raw", np.nan)
    te_nu_cal = row.get("te_nu_cal", np.nan)
    te_nu_raw = row.get("te_nu_raw", np.nan)
    row["rel_d_nu_cal"] = (
        (row["d_nu_cal"] / te_nu_cal) if (np.isfinite(te_nu_cal) and te_nu_cal > 0) else np.nan
    )
    row["rel_d_nu_raw"] = (
        (row["d_nu_raw"] / te_nu_raw) if (np.isfinite(te_nu_raw) and te_nu_raw > 0) else np.nan
    )
    tr_sc_cal = row.get("tr_sc_cal", np.nan)
    te_sc_cal = row.get("te_sc_cal", np.nan)
    row["ratio_sc_cal"] = (
        (te_sc_cal / tr_sc_cal) if (tr_sc_cal and np.isfinite(tr_sc_cal) and tr_sc_cal != 0) else np.nan
    )

    if metrics_csv_path:
        os.makedirs(os.path.dirname(os.path.abspath(metrics_csv_path)), exist_ok=True)
        row_df = pd.DataFrame([row])
        write_header = not os.path.exists(metrics_csv_path)
        row_df.to_csv(metrics_csv_path, mode="a", header=write_header, index=False, float_format="%.6f")

    print(
        f"  [Metrics Ep {epoch_i:04d}] "
        f"te_mae={row.get('te_mae', np.nan):.4f} | te_mae_cal={row.get('te_mae_cal', np.nan):.4f} "
        f"(atom={row.get('te_mae_cal_atom', np.nan):.4f}) | "
        f"te_rmse_cal={row.get('te_rmse_cal', np.nan):.4f} | "
        f"te_nll={row.get('te_nll_cal' if protocol == 'molcalib' else 'te_nll_raw', np.nan):.4f} | "
        f"sig={row.get('te_std_mean', np.nan):.3f} (alea={row.get('te_std_alea_mean', np.nan):.3f}, "
        f"epi={row.get('te_std_epi_mean', np.nan):.3f}) | "
        f"cov68c={row.get('te_cov68_cal', np.nan):.3f} cov95c={row.get('te_cov95_cal', np.nan):.3f} | "
        f"rho={row.get('te_spearman_cal', np.nan):.3f} | "
        f"rel_d_nu_cal={row.get('rel_d_nu_cal', np.nan):.3f} (te_nu={row.get('te_nu_cal', np.nan):.2f})",
        flush=True,
    )
    return row


def save_zscore_and_stats_plots(
    res_train_df: pd.DataFrame,
    res_eval_df: pd.DataFrame,
    std_reg: float,
    apply_cm: bool,
    out_z_path: str,
    out_stats_path: str,
    title_label: str = "",
    ch2_perm_invariant: bool = True,
    student_nu: Optional[float] = 3.0,
):
    """Generate symmetry-weighted Z-score histogram/ECDF + Sigma/C_m plots (parity with GNN v4)."""
    def _prep(df):
        std_real = df["pred_std"].to_numpy(dtype=np.float64)
        pred_mu = df["pred_mu"].to_numpy(dtype=np.float64)
        if ch2_perm_invariant:
            y, sym_w = align_ch2_df_values(
                df, np.maximum(std_real, float(std_reg)),
                apply_cm=apply_cm, student_nu=student_nu, return_weights=True,
            )
        else:
            y = df["value"].to_numpy(dtype=np.float64)
            sym_w = (
                df["sym_weight"].to_numpy(dtype=np.float64)
                if "sym_weight" in df.columns
                else np.ones(len(df), dtype=np.float64)
            )
        delta = y - pred_mu
        w = sym_w / np.maximum(std_real ** 2, float(std_reg) ** 2)
        gid, _ = pd.factorize(df["m_pos"].to_numpy(), sort=False)
        n_mols = int(gid.max()) + 1 if len(df) > 0 else 0
        cm_mol = np.bincount(gid, weights=delta * w, minlength=n_mols) / np.maximum(
            np.bincount(gid, weights=w, minlength=n_mols), 1e-12
        )
        eff_delta = delta - cm_mol[gid] if apply_cm else delta
        z_all = eff_delta / std_real
        has_w = bool(np.any(np.abs(sym_w - 1.0) > 1e-6))
        mz = np.isfinite(z_all)
        ms = np.isfinite(std_real)
        return (
            z_all[mz],
            (sym_w[mz] if has_w else None),
            std_real[ms],
            (sym_w[ms] if has_w else None),
            cm_mol[np.isfinite(cm_mol)],
            len(df),
            n_mols,
        )

    z_tr, wz_tr, sig_tr, ws_tr, cm_tr, na_tr, nm_tr = _prep(res_train_df)
    z_te, wz_te, sig_te, ws_te, cm_te, na_te, nm_te = _prep(res_eval_df)
    if len(z_tr) < 5 or len(z_te) < 5:
        return

    os.makedirs(os.path.dirname(os.path.abspath(out_z_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_stats_path)), exist_ok=True)

    fig_z, axes_z = plt.subplots(2, 2, figsize=(14, 10))
    x = np.linspace(-8, 8, 1000)
    for col, (z_vals, w_vals, label, na, nm) in enumerate(
        [(z_tr, wz_tr, "Train", na_tr, nm_tr), (z_te, wz_te, "Eval", na_te, nm_te)]
    ):
        nu, loc, sc, clo, chi = fit_student_t_ecdf(z_vals, free_bounds=True, return_bounds=True, weights=w_vals)
        ax_h, ax_c = axes_z[0, col], axes_z[1, col]
        in_r = (z_vals >= -8) & (z_vals <= 8)
        if np.any(in_r):
            w_in = w_vals[in_r] if w_vals is not None else None
            ax_h.hist(z_vals[in_r], bins=200, range=(-8, 8), weights=w_in, density=True, alpha=0.5, color="gray", label="Data (z)")
        if np.isfinite(nu):
            ax_h.plot(x, stats.t.pdf(x, nu, loc, sc), "b-", lw=2, label=f"Student-t (df={nu:.2f}, sc={sc:.3f})")
            ax_c.plot(
                x, np.clip((stats.t.cdf(x, nu, loc, sc) - clo) / (chi - clo), 0.0, 1.0), "b-", lw=2, label="Student-t CDF"
            )
        ax_h.plot(x, stats.norm.pdf(x, 0, 1), "r--", lw=2, label="Ideal N(0,1)")
        ax_h.set_title(f"{title_label}\n{label} Z-score ({na} atoms, {nm} mols)", fontsize=10)
        ax_h.set_xlim(-8, 8)
        ax_h.grid(alpha=0.3)
        ax_h.legend(loc="upper right")

        if w_vals is not None:
            ord_z = np.argsort(z_vals)
            xs = z_vals[ord_z]
            ws = w_vals[ord_z]
            ye = (np.cumsum(ws) - 0.5 * ws) / np.sum(ws)
        else:
            xs = np.sort(z_vals)
            ye = np.arange(1, len(xs) + 1) / len(xs)
        m = (xs >= -8) & (xs <= 8)
        ax_c.plot(xs[m], ye[m], color="gray", lw=2, label="Empirical CDF")
        ax_c.plot(x, stats.norm.cdf(x, 0, 1), "r--", lw=2, label="Ideal N(0,1)")
        ax_c.set_xlim(-8, 8)
        ax_c.grid(alpha=0.3)
        ax_c.legend(loc="lower right")
    plt.tight_layout()
    fig_z.savefig(out_z_path, dpi=200)
    plt.close(fig_z)

    fig_s, axes_s = plt.subplots(2, 2, figsize=(14, 10))
    for col, (sigs, ws, cms, label) in enumerate(
        [(sig_tr, ws_tr, cm_tr, "Train"), (sig_te, ws_te, cm_te, "Eval")]
    ):
        ax_sig, ax_cm = axes_s[0, col], axes_s[1, col]
        q99 = np.percentile(sigs, 99) if len(sigs) > 0 else 1.0
        keep = sigs <= q99 * 1.5
        wf = ws[keep] if ws is not None else None
        ax_sig.hist(sigs[keep], bins=100, weights=wf, color="teal", alpha=0.7)
        mean_sig = float(np.sum(sigs * ws) / np.sum(ws)) if ws is not None else float(np.mean(sigs))
        ax_sig.axvline(mean_sig, color="red", linestyle="dashed", lw=2, label=f"Mean: {mean_sig:.3f}")
        ax_sig.axvline(std_reg, color="black", linestyle="dotted", lw=2, label=f"Min: {std_reg:.3f}")
        ax_sig.set_title(f"{title_label}\n{label}: Sigma [ppm]", fontsize=10)
        ax_sig.grid(alpha=0.3)
        ax_sig.legend(loc="upper right")

        if len(cms) > 1:
            ql, qh = np.percentile(cms, [1, 99])
            cmf = cms[(cms >= ql) & (cms <= qh)]
        else:
            cmf = cms
        ax_cm.hist(cmf, bins=100, color="orange", alpha=0.7)
        ax_cm.axvline(np.mean(cmf), color="red", linestyle="dashed", lw=2, label=f"Mean: {np.mean(cmf):.3f}")
        ax_cm.set_title(f"{label}: Per-Molecule C_m [ppm] (std={np.std(cmf):.3f})", fontsize=10)
        ax_cm.grid(alpha=0.3)
        ax_cm.legend(loc="upper right")
    plt.tight_layout()
    fig_s.savefig(out_stats_path, dpi=200)
    plt.close(fig_s)


def _eval_tier2_split_stats_df(
    df: pd.DataFrame,
    tier2_perm,
    std_reg: float = 0.01,
    apply_cm: bool = False,
    student_nu: Optional[float] = None,
):
    """
    Evaluate Tier-2 Cycle-Decomposed Permutation-Mixture statistics directly on a flat
    sparse prediction DataFrame (`pred_df`). Uses O(N) CSR `solve_cycle_perm_mixture_sparse_np`.
    Returns `(per_bucket_rows_dict, overall_dict)` or `(None, None)` if perm columns are absent.
    """
    if (
        df is None
        or len(df) == 0
        or "perm_bucket" not in df.columns
        or "perm_unit" not in df.columns
    ):
        return None, None

    # Ensure contiguous per-molecule slices sorted by (m_pos, atom_idx)
    if "atom_idx" in df.columns:
        df_s = df.sort_values(["m_pos", "atom_idx"], kind="mergesort").reset_index(drop=True)
    else:
        df_s = df.sort_values(["m_pos"], kind="mergesort").reset_index(drop=True)

    mu = df_s["pred_mu"].to_numpy(dtype=np.float64)
    std = np.maximum(df_s["pred_std"].to_numpy(dtype=np.float64), max(float(std_reg), 1e-6))
    var = std * std
    perm_bucket = df_s["perm_bucket"].to_numpy(dtype=np.int64)
    perm_unit = df_s["perm_unit"].to_numpy(dtype=np.int64)

    y_al, w_al = align_ch2_df_values(
        df_s, std, apply_cm=apply_cm, student_nu=student_nu, return_weights=True
    )

    m_pos = df_s["m_pos"].to_numpy()
    gid, _ = pd.factorize(m_pos, sort=False)
    gid = gid.astype(np.int64)
    n_mols = int(gid.max()) + 1
    n_nodes_np = np.bincount(gid, minlength=n_mols).astype(np.int64)

    cm_mol = None
    cm_atom = None
    if apply_cm:
        w_iv = w_al / np.maximum(var, 1e-12)
        sw = np.bincount(gid, weights=w_iv, minlength=n_mols)
        cm_mol = np.where(
            sw > 0.0,
            np.bincount(gid, weights=w_iv * (y_al - mu), minlength=n_mols) / np.maximum(sw, 1e-12),
            0.0,
        )
        cm_atom = cm_mol[gid]

    # Map molecule-local ch2_partner -> flat row-index partner so canonical CH2 slot order is preserved
    ch2_partner_row = None
    if "ch2_partner" in df_s.columns and "atom_idx" in df_s.columns:
        atom_idx = df_s["atom_idx"].to_numpy(dtype=np.int64)
        partner_atom = df_s["ch2_partner"].to_numpy(dtype=np.int64)
        n = len(df_s)
        stride = int(max(int(atom_idx.max()), int(partner_atom.max()))) + 1
        self_key = gid * stride + atom_idx
        part_key = gid * stride + partner_atom
        order = np.argsort(self_key, kind="mergesort")
        sorted_keys = self_key[order]
        pos = np.searchsorted(sorted_keys, part_key)
        in_b = pos < n
        safe_pos = np.where(in_b, pos, 0)
        found = in_b & (sorted_keys[safe_pos] == part_key)
        row_arange = np.arange(n, dtype=np.int64)
        ch2_partner_row = np.where(found, order[safe_pos], row_arange)

    y_perm, _w_perm, p_swap, bstats = solve_cycle_perm_mixture_sparse_np(
        mu_np=mu.astype(np.float32),
        var_np=var.astype(np.float32),
        y_np=y_al.astype(np.float32),
        mask_np=w_al.astype(np.float32),
        perm_bucket_np=perm_bucket,
        perm_unit_np=perm_unit,
        n_nodes_np=n_nodes_np,
        eps_by_bucket=tier2_perm.eps_by_bucket,
        ch2_partner_np=ch2_partner_row,
        student_nu=student_nu,
        c_m_mol_np=cm_mol,
        collect_stats=True,
    )

    mu_eff = (mu + cm_atom) if cm_atom is not None else mu
    err_id = np.abs(y_al - mu_eff)
    y_mix_hard = np.where(p_swap > 0.5, y_perm.astype(np.float64), y_al)
    err_perm = np.abs(y_mix_hard - mu_eff)

    active = w_al > 0.0
    w_tot = max(float(np.sum(w_al[active])), 1e-12)
    mae_id_all = float(np.sum(err_id[active] * w_al[active]) / w_tot)
    mae_perm_all = float(np.sum(err_perm[active] * w_al[active]) / w_tot)

    by_bucket = {}
    for c, name in enumerate(tier2_perm.bucket_names, start=1):
        ng = int(bstats["elig_groups"][c])
        nu_cnt = int(bstats["elig_units"][c])
        p_grp = float(bstats["sum_p_group"][c] / ng) if ng > 0 else 0.0
        p_uni = float(bstats["sum_p_unit"][c] / nu_cnt) if nu_cnt > 0 else 0.0
        h_grp = float(bstats["hard_groups"][c] / ng) if ng > 0 else 0.0
        h_uni = float(bstats["hard_units"][c] / nu_cnt) if nu_cnt > 0 else 0.0
        mean_dnll = (
            float(bstats["sum_dnll_hard"][c] / bstats["n_hard_cycles"][c])
            if bstats["n_hard_cycles"][c] > 0 else 0.0
        )
        b_mask = (perm_bucket == c) & active
        if np.any(b_mask):
            wb = w_al[b_mask]
            wbs = max(float(np.sum(wb)), 1e-12)
            mae_b_id = float(np.sum(err_id[b_mask] * wb) / wbs)
            mae_b_perm = float(np.sum(err_perm[b_mask] * wb) / wbs)
        else:
            mae_b_id = np.nan
            mae_b_perm = np.nan
        by_bucket[name] = {
            "n_groups": ng,
            "n_units": nu_cnt,
            "swap_group_pct": p_grp * 100.0,
            "hard_group_pct": h_grp * 100.0,
            "swap_unit_pct": p_uni * 100.0,
            "hard_unit_pct": h_uni * 100.0,
            "mean_dnll_swapped": mean_dnll,
            "mae_id": mae_b_id,
            "mae_perm": mae_b_perm,
        }

    tot_g = int(np.sum(bstats["elig_groups"][1:]))
    tot_u = int(np.sum(bstats["elig_units"][1:]))
    overall = {
        "n_groups": tot_g,
        "n_units": tot_u,
        "swap_group_pct": float(np.sum(bstats["sum_p_group"][1:]) / max(tot_g, 1)) * 100.0,
        "hard_group_pct": float(np.sum(bstats["hard_groups"][1:]) / max(tot_g, 1)) * 100.0,
        "swap_unit_pct": float(np.sum(bstats["sum_p_unit"][1:]) / max(tot_u, 1)) * 100.0,
        "mae_id": mae_id_all,
        "mae_perm": mae_perm_all,
    }
    return by_bucket, overall


def plot_tier2_swaps_from_tables(
    sum_df: pd.DataFrame,
    out_png_path: str,
    hist_df: Optional[pd.DataFrame] = None,
    tr_avg_pct: Optional[float] = None,
    te_avg_pct: Optional[float] = None,
    min_eps: float = 0.01,
    max_eps: float = 0.35,
    init_eps: float = 0.05,
    activation_epoch: Optional[int] = None,
    title_label: str = "",
):
    """
    Render the 3-panel Tier-2 Cycle Permutation-Mixture report PNG (exact parity with
    GNN v4 `plot_z_score.plot_tier2_swaps_from_tables`, incl. commit 61e0be03):
      - Top-left : % Swapped Groups per chemical bucket (Train vs Eval/Test);
      - Top-right: Learned EM prior eps_c & LLR threshold tau0_c (nats), tightly scaled;
      - Bottom   : EM adaptation trajectory of eps_c across epochs, auto-zoomed to moving buckets.
    """
    if sum_df is None or len(sum_df) == 0:
        return

    sum_df = sum_df.copy().reset_index(drop=True)
    if tr_avg_pct is None and "tr_n_groups" in sum_df.columns and sum_df["tr_n_groups"].sum() > 0:
        tr_avg_pct = float((sum_df["tr_n_groups"] * sum_df["tr_swap_grp_pct"]).sum() / sum_df["tr_n_groups"].sum())
    if te_avg_pct is None and "te_n_groups" in sum_df.columns and sum_df["te_n_groups"].sum() > 0:
        te_avg_pct = float((sum_df["te_n_groups"] * sum_df["te_swap_grp_pct"]).sum() / sum_df["te_n_groups"].sum())

    has_traj = (hist_df is not None) and (len(hist_df) > 0) and (hist_df["epoch"].nunique() >= 2)
    act_str = f"activated@ep{activation_epoch}" if activation_epoch is not None else "inactive"

    os.makedirs(os.path.dirname(os.path.abspath(out_png_path)), exist_ok=True)
    n_b = len(sum_df)
    bar_h_fig = max(5.2, 0.42 * n_b + 1.8)
    if has_traj:
        fig = plt.figure(figsize=(15.5, bar_h_fig + 4.8))
        gs = fig.add_gridspec(2, 2, height_ratios=[bar_h_fig, 4.2], hspace=0.34, wspace=0.32)
        ax_sw = fig.add_subplot(gs[0, 0])
        ax_th = fig.add_subplot(gs[0, 1])
        ax_tr = fig.add_subplot(gs[1, :])
    else:
        fig, (ax_sw, ax_th) = plt.subplots(1, 2, figsize=(15.5, bar_h_fig))
        ax_tr = None

    y_pos = np.arange(n_b)
    labels = [
        f"{r['bucket']}  (n={int(r['tr_n_groups'])}/{int(r['te_n_groups'])})"
        for _, r in sum_df.iterrows()
    ]

    h = 0.36
    ax_sw.barh(y_pos - h / 2, sum_df["tr_swap_grp_pct"].values, height=h, color="#2b6cb0", alpha=0.88, label="Train (% groups)")
    ax_sw.barh(y_pos + h / 2, sum_df["te_swap_grp_pct"].values, height=h, color="#dd6b20", alpha=0.88, label="Eval/Test (% groups)")
    if tr_avg_pct is not None:
        ax_sw.axvline(tr_avg_pct, color="#2b6cb0", linestyle="--", linewidth=1.2, alpha=0.7,
                      label=f"Train avg ({tr_avg_pct:.1f}%)")
    if te_avg_pct is not None:
        ax_sw.axvline(te_avg_pct, color="#dd6b20", linestyle=":", linewidth=1.4, alpha=0.8,
                      label=f"Eval avg ({te_avg_pct:.1f}%)")

    max_sw = max(float(sum_df[["tr_swap_grp_pct", "te_swap_grp_pct"]].max().max()), 1.0)
    for i, (_, r) in enumerate(sum_df.iterrows()):
        v_max = max(float(r["tr_swap_grp_pct"]), float(r["te_swap_grp_pct"]))
        ax_sw.text(
            v_max + max_sw * 0.015, i,
            f"{r['tr_swap_grp_pct']:.1f}% / {r['te_swap_grp_pct']:.1f}%",
            va="center", ha="left", fontsize=8, color="#222222",
        )
    ax_sw.set_yticks(y_pos)
    ax_sw.set_yticklabels(labels, fontsize=9)
    ax_sw.invert_yaxis()
    ax_sw.set_xlim(0.0, max_sw * 1.28)
    ax_sw.set_xlabel("Posterior Swapped Groups (%)")
    ax_sw.set_title("Tier-2 Swapped Groups by Bucket (Train / Eval)", fontsize=10.5, fontweight="bold")
    ax_sw.grid(axis="x", alpha=0.3)
    ax_sw.legend(loc="lower right", fontsize=8)

    eps_vals = sum_df["eps"].values.astype(float)
    tau0_vals = sum_df["tau0_nats"].values.astype(float)
    max_eps_data = float(np.max(eps_vals))
    if max_eps_data <= 0.06:
        x_lim_eps = 0.16
    elif max_eps_data <= 0.085:
        x_lim_eps = 0.18
    elif max_eps_data <= 0.11:
        x_lim_eps = 0.20
    else:
        x_lim_eps = max(max_eps_data * 1.65, 0.20)

    ax_th.axvspan(min_eps, min(max_eps, x_lim_eps), color="#edf2f7", alpha=0.65,
                  label=f"EM bounds [{min_eps:.2f}, {max_eps:.2f}]")
    ax_th.axvline(min_eps, color="#718096", linestyle=":", linewidth=1.0, alpha=0.75)
    if max_eps <= x_lim_eps:
        ax_th.axvline(max_eps, color="#718096", linestyle=":", linewidth=1.0, alpha=0.75)
    ax_th.barh(y_pos, eps_vals, height=0.58, color="#2f855a", alpha=0.85, label=r"Learned $\varepsilon_c$")
    ax_th.axvline(init_eps, color="#e53e3e", linestyle="--", linewidth=1.4,
                  label=f"Init $\\varepsilon_0$={init_eps:.2f} ($\\tau_0$={np.log((1-init_eps)/init_eps):.2f} nats)")

    for i, (ec, tc) in enumerate(zip(eps_vals, tau0_vals)):
        ax_th.text(
            ec + x_lim_eps * 0.015, i,
            f"ε={ec:.3f}  (τ₀={tc:.2f} nats)",
            va="center", ha="left", fontsize=8.5, color="#1a202c",
        )
    ax_th.set_yticks(y_pos)
    ax_th.set_yticklabels(sum_df["bucket"].values, fontsize=9)
    ax_th.invert_yaxis()
    ax_th.set_xlim(0.0, x_lim_eps)
    ax_th.set_xlabel(r"Learned Prior Swap Probability $\varepsilon_c$  (annotated with $\tau_0 = \ln\frac{1-\varepsilon_c}{\varepsilon_c}$)")
    ax_th.set_title("Learned Per-Bucket EM Priors & LLR Thresholds", fontsize=10.5, fontweight="bold")
    ax_th.grid(axis="x", alpha=0.3)
    ax_th.legend(loc="lower right", fontsize=8)

    if ax_tr is not None and has_traj:
        avail_buckets = set(hist_df["bucket"].unique())
        moved_stats = []
        for bname in sum_df["bucket"].values:
            if bname not in avail_buckets:
                continue
            bdf_tmp = hist_df[hist_df["bucket"] == bname].sort_values("epoch")
            if len(bdf_tmp) == 0:
                continue
            max_e = float(bdf_tmp["eps"].max())
            last_e = float(bdf_tmp["eps"].iloc[-1])
            if max_e > min_eps + 0.0005:
                moved_stats.append((last_e, max_e, bname))
        moved_stats.sort(key=lambda x: (x[0], x[1]), reverse=True)
        top_buckets = [b for _, _, b in moved_stats[:8]]
        if len(top_buckets) < 8:
            for bname in sum_df["bucket"].values:
                if bname in avail_buckets and bname not in top_buckets:
                    top_buckets.append(bname)
                if len(top_buckets) >= 8:
                    break

        cmap = plt.get_cmap("tab10")
        traj_vals = []
        for bi, bname in enumerate(top_buckets):
            bdf = hist_df[hist_df["bucket"] == bname].sort_values("epoch")
            if len(bdf) == 0:
                continue
            yv = bdf["eps"].values.astype(float)
            traj_vals.extend(yv.tolist())
            ax_tr.plot(
                bdf["epoch"].values, yv,
                marker="o", markersize=3.5, linewidth=1.9, color=cmap(bi % 10),
                zorder=3 + (len(top_buckets) - bi),
                label=f"{bname} (final ε={yv[-1]:.3f})",
            )

        traj_max = max(traj_vals) if traj_vals else init_eps
        if init_eps <= traj_max * 1.25:
            y_top = max(traj_max, init_eps) * 1.15
        else:
            y_top = max(traj_max * 1.22, min_eps + 0.012)
        y_top = min(1.0, max(y_top, min_eps + 0.010))

        ax_tr.axhline(min_eps, color="#718096", linestyle=":", linewidth=1.1, alpha=0.85,
                      zorder=1, label=f"EM floor ε_min={min_eps:.2f}")
        if init_eps <= y_top * 1.02:
            ax_tr.axhline(init_eps, color="#e53e3e", linestyle="--", linewidth=1.1, alpha=0.75,
                          zorder=1, label=f"Init ε₀={init_eps:.2f}")
        if activation_epoch is not None:
            ax_tr.axvline(activation_epoch, color="#4a5568", linestyle="-.", linewidth=1.3, alpha=0.8,
                          zorder=2, label=f"Tier-2 active @ ep {activation_epoch}")

        ax_tr.set_xlabel("Epoch")
        ax_tr.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax_tr.set_ylabel(r"Learned $\varepsilon_c$")
        ax_tr.set_ylim(0.0, y_top)
        ax_tr.set_title("EM Adaptation Trajectory of Per-Bucket Swap Priors Across Training Epochs", fontsize=10.5, fontweight="bold")
        ax_tr.grid(alpha=0.3)
        ax_tr.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=4, fontsize=8.2, frameon=True)

    fig.suptitle(f"Tier-2 Cycle Permutation-Mixture Report — {title_label} ({act_str})", fontsize=12, fontweight="bold", y=0.995)
    fig.savefig(out_png_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Tier-2 permutation report plot saved to: '{out_png_path}'", flush=True)


def evaluate_and_plot_tier2_swaps_df(
    res_train_df: pd.DataFrame,
    res_eval_df: pd.DataFrame,
    tier2_perm,
    out_png_path: str,
    out_csv_path: Optional[str] = None,
    std_reg: float = 0.01,
    apply_cm: bool = False,
    student_nu: Optional[float] = None,
    title_label: str = "",
    history_csv_path: Optional[str] = None,
):
    """
    Generate the Tier-2 Permutation-Mixture report from flat Train & Eval/Test DataFrames:
      1) Evaluates per-bucket % swapped groups/units, mean dNLL, and MAE id->perm;
      2) Saves summary CSV (`out_csv_path`) and prints console summary table;
      3) Renders 3-panel PNG report (`out_png_path`) via `plot_tier2_swaps_from_tables`.
    """
    if tier2_perm is None:
        return None

    tr_bkt, tr_all = _eval_tier2_split_stats_df(
        res_train_df, tier2_perm, std_reg=std_reg, apply_cm=apply_cm, student_nu=student_nu
    )
    te_bkt, te_all = _eval_tier2_split_stats_df(
        res_eval_df, tier2_perm, std_reg=std_reg, apply_cm=apply_cm, student_nu=student_nu
    )
    if tr_bkt is None and te_bkt is None:
        return None

    eps_map = tier2_perm.get_eps_dict()
    tau0_map = tier2_perm.get_tau0_dict()
    summary_rows = []
    for name in tier2_perm.bucket_names:
        tr_r = tr_bkt.get(name, {}) if tr_bkt is not None else {}
        te_r = te_bkt.get(name, {}) if te_bkt is not None else {}
        if tr_r.get("n_groups", 0) == 0 and te_r.get("n_groups", 0) == 0:
            continue
        summary_rows.append({
            "bucket": name,
            "eps": eps_map[name],
            "tau0_nats": tau0_map[name],
            "tr_n_groups": tr_r.get("n_groups", 0),
            "tr_swap_grp_pct": tr_r.get("swap_group_pct", 0.0),
            "tr_hard_grp_pct": tr_r.get("hard_group_pct", 0.0),
            "tr_swap_unit_pct": tr_r.get("swap_unit_pct", 0.0),
            "tr_mean_dnll": tr_r.get("mean_dnll_swapped", 0.0),
            "tr_mae_id": tr_r.get("mae_id", np.nan),
            "tr_mae_perm": tr_r.get("mae_perm", np.nan),
            "te_n_groups": te_r.get("n_groups", 0),
            "te_swap_grp_pct": te_r.get("swap_group_pct", 0.0),
            "te_hard_grp_pct": te_r.get("hard_group_pct", 0.0),
            "te_swap_unit_pct": te_r.get("swap_unit_pct", 0.0),
            "te_mean_dnll": te_r.get("mean_dnll_swapped", 0.0),
            "te_mae_id": te_r.get("mae_id", np.nan),
            "te_mae_perm": te_r.get("mae_perm", np.nan),
        })

    if not summary_rows:
        return None

    sum_df = pd.DataFrame(summary_rows).sort_values(
        by=["te_swap_grp_pct", "tr_swap_grp_pct"], ascending=False
    ).reset_index(drop=True)

    if out_csv_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_csv_path)), exist_ok=True)
        sum_df.to_csv(out_csv_path, index=False, float_format="%.5f")

    print("\n" + "-" * 96)
    act_str = f"activated@ep{tier2_perm.activation_epoch}" if tier2_perm.activation_epoch is not None else "inactive"
    print(
        f"[Tier-2 PermMix Summary | {title_label} | {act_str} | "
        f"EM={'ON' if tier2_perm.em_enabled else 'OFF'} bounds=[{tier2_perm.min_eps:.2f}, {tier2_perm.max_eps:.2f}]]"
    )
    if tr_all is not None and te_all is not None:
        print(
            f"  Overall Train: swap_grp={tr_all['swap_group_pct']:.2f}% (hard={tr_all['hard_group_pct']:.2f}%), "
            f"MAE id->perm: {tr_all['mae_id']:.4f} -> {tr_all['mae_perm']:.4f}"
        )
        print(
            f"  Overall Eval : swap_grp={te_all['swap_group_pct']:.2f}% (hard={te_all['hard_group_pct']:.2f}%), "
            f"MAE id->perm: {te_all['mae_id']:.4f} -> {te_all['mae_perm']:.4f}"
        )
    print(
        f"  {'Bucket':14s} | {'eps':6s} | {'tau0':6s} | {'Tr_nG':6s} | {'Tr_sw%':7s} | "
        f"{'Te_nG':6s} | {'Te_sw%':7s} | {'Te_dNLL':7s} | {'Te_MAE id->perm':16s}"
    )
    print("  " + "-" * 90)
    for _, r in sum_df.iterrows():
        print(
            f"  {r['bucket']:14s} | {r['eps']:6.3f} | {r['tau0_nats']:6.2f} | {int(r['tr_n_groups']):6d} | "
            f"{r['tr_swap_grp_pct']:6.2f}% | {int(r['te_n_groups']):6d} | {r['te_swap_grp_pct']:6.2f}% | "
            f"{r['te_mean_dnll']:7.2f} | {r['te_mae_id']:6.3f} -> {r['te_mae_perm']:6.3f}"
        )
    print("-" * 96, flush=True)

    hist_df = None
    if getattr(tier2_perm, "epoch_history", None):
        hist_df = pd.DataFrame(tier2_perm.epoch_history)
    elif history_csv_path and os.path.exists(history_csv_path):
        try:
            hist_df = pd.read_csv(history_csv_path)
        except Exception:
            hist_df = None

    if out_png_path:
        plot_tier2_swaps_from_tables(
            sum_df=sum_df,
            out_png_path=out_png_path,
            hist_df=hist_df,
            tr_avg_pct=(tr_all["swap_group_pct"] if tr_all is not None else None),
            te_avg_pct=(te_all["swap_group_pct"] if te_all is not None else None),
            min_eps=float(tier2_perm.min_eps),
            max_eps=float(tier2_perm.max_eps),
            init_eps=float(tier2_perm.init_eps),
            activation_epoch=tier2_perm.activation_epoch,
            title_label=title_label,
        )
    if out_csv_path:
        print(f"Tier-2 permutation summary CSV saved to: '{out_csv_path}'", flush=True)
    return sum_df


class EarlyStopping:
    """
    Exact port of NMRshiftdb2-GNN-L1Cm beta-NLL EarlyStopping criteria:
      1) Base training guard: disarms stopping counters while `epoch < min_epochs` or
         `tr_sc > 3.0` (initial convergence);
      2) Relative Student-t df divergence `rel_d_nu = (df_train - df_val) / df_val`
         (defaults: 0.18 warmup, 0.25 molcalib; optional legacy absolute `max_d_nu`);
      3) Minimum validation degrees of freedom `te_nu >= min_te_nu` (default 1.5),
         with `df_patience = 3` consecutive checks;
      4) Quality metric tracking (unweighted Val NLL for warmup, Val Total Loss for
         molcalib) with `patience = 15`, `min_delta = 1e-4`, locking `best_state`
         whenever df divergence is violated and restoring `best_state` on termination.
    """

    def __init__(
        self,
        patience: int = 15,
        min_delta: float = 1e-4,
        stage: str = "warmup",
        max_d_nu: Optional[float] = None,
        max_rel_d_nu: Optional[float] = None,
        df_patience: int = 3,
        min_te_nu: float = 1.5,
        min_epochs: int = 10,
        eval_every: int = 1,
    ):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.stage = stage
        self.df_patience = int(df_patience)
        self.min_te_nu = float(min_te_nu)
        self.min_epochs = int(min_epochs)
        self.eval_every = max(1, int(eval_every))

        if max_rel_d_nu is not None:
            self.use_rel_d_nu = True
            self.max_rel_d_nu = float(max_rel_d_nu)
            self.max_d_nu = None
        elif max_d_nu is not None:
            self.use_rel_d_nu = False
            self.max_d_nu = float(max_d_nu)
            self.max_rel_d_nu = None
        else:
            self.use_rel_d_nu = True
            self.max_rel_d_nu = 0.18 if stage == "warmup" else 0.25
            self.max_d_nu = None

        self.counter = 0
        self.df_counter = 0
        self.best_loss: Optional[float] = None
        self.best_epoch = 0
        self.early_stop = False
        self.stop_reason = ""
        self.best_state = None
        self.initial_d_nu: Optional[float] = None
        self.initial_rel_d_nu: Optional[float] = None
        self.rel_d_nu_limit = self.max_rel_d_nu if self.use_rel_d_nu else None
        self.d_nu_limit = (
            None if self.use_rel_d_nu else (self.max_d_nu if stage == "warmup" else 2.0 * self.max_d_nu)
        )
        self.is_overfitting_df = False
        self.metric_name = "Val Total Loss" if stage == "molcalib" else "Val NLL"

    def __call__(
        self,
        val_loss: float,
        model,
        epoch_i: int = 0,
        metrics_row: Optional[dict] = None,
    ):
        if not np.isfinite(val_loss):
            print(f"  [EarlyStop] WARNING: Val Loss = {val_loss} at epoch {epoch_i}! Skipping check.")
            return

        if self.stage == "molcalib" and metrics_row is not None and np.isfinite(metrics_row.get("te_tot_loss", np.nan)):
            target_val = float(metrics_row["te_tot_loss"])
        else:
            target_val = float(val_loss)

        # GNN v3 parity: monitor calibrated z-scores (z_cal) in BOTH warmup and molcalib
        # so transient global offset drift (C_m) does not cause noisy nu_raw -> 100 spikes.
        sc_key = "tr_sc_cal"
        tr_sc = metrics_row.get(sc_key, 1.0) if metrics_row is not None else 1.0
        in_base_training = (epoch_i < self.min_epochs) or (np.isfinite(tr_sc) and tr_sc > 3.0)

        df_enabled = (
            (self.use_rel_d_nu and self.max_rel_d_nu is not None and self.max_rel_d_nu > 0)
            or ((not self.use_rel_d_nu) and self.max_d_nu is not None and self.max_d_nu > 0)
        )

        if metrics_row is not None and df_enabled:
            d_nu_key = "d_nu_cal"
            rel_key = "rel_d_nu_cal"
            tr_nu_key = "tr_nu_cal"
            te_nu_key = "te_nu_cal"

            d_nu = metrics_row.get(d_nu_key, np.nan)
            tr_nu = metrics_row.get(tr_nu_key, np.nan)
            te_nu = metrics_row.get(te_nu_key, np.nan)
            rel_d_nu = metrics_row.get(rel_key, np.nan)
            if not np.isfinite(rel_d_nu) and np.isfinite(d_nu) and np.isfinite(te_nu) and te_nu > 0:
                rel_d_nu = d_nu / te_nu

            if (
                np.isfinite(d_nu)
                and np.isfinite(tr_nu)
                and np.isfinite(te_nu)
                and te_nu > 0
                and tr_nu < 20.0
                and te_nu < 20.0
            ):
                if self.use_rel_d_nu:
                    if self.initial_rel_d_nu is None and (not np.isfinite(tr_sc) or tr_sc <= 3.0):
                        self.initial_rel_d_nu = max(0.0, float(rel_d_nu))
                        if self.stage == "molcalib":
                            self.rel_d_nu_limit = min(
                                max(self.max_rel_d_nu, self.initial_rel_d_nu + 0.5 * self.max_rel_d_nu),
                                1.5 * self.max_rel_d_nu,
                            )
                        else:
                            self.rel_d_nu_limit = self.max_rel_d_nu
                        print(
                            f"  [EarlyStop DF] Initial {rel_key}={rel_d_nu:.3f} "
                            f"(tr_nu={tr_nu:.2f}, te_nu={te_nu:.2f}). Threshold: {self.rel_d_nu_limit:.3f}"
                        )
                else:
                    if self.initial_d_nu is None and (not np.isfinite(tr_sc) or tr_sc <= 3.0):
                        self.initial_d_nu = max(0.0, float(d_nu))
                        if self.stage == "molcalib":
                            cap = 2.0 * self.max_d_nu
                            self.d_nu_limit = (
                                min(max(self.initial_d_nu + self.max_d_nu, 1.5 * self.max_d_nu), cap)
                                if self.initial_d_nu < cap - 0.10
                                else (self.initial_d_nu + 0.5 * self.max_d_nu)
                            )
                        else:
                            self.d_nu_limit = self.max_d_nu

                if in_base_training:
                    self.is_overfitting_df = False
                    self.df_counter = 0
                    print(
                        f"  [EarlyStop Base] Epoch {epoch_i} < min_epochs ({self.min_epochs}) "
                        f"or scale={float(tr_sc) if np.isfinite(tr_sc) else 0.0:.2f} > 3.0: disarmed."
                    )
                else:
                    if self.use_rel_d_nu:
                        div_viol = rel_d_nu > self.rel_d_nu_limit
                        df_viol = div_viol or (te_nu < self.min_te_nu)
                        detail = (
                            f"{rel_key}={rel_d_nu:.3f} > {self.rel_d_nu_limit:.3f} (d_nu={d_nu:.2f})"
                            if div_viol
                            else f"{te_nu_key}={te_nu:.2f} < {self.min_te_nu:.2f}"
                        )
                    else:
                        div_viol = d_nu > self.d_nu_limit
                        df_viol = div_viol or (te_nu < self.min_te_nu)
                        detail = (
                            f"{d_nu_key}={d_nu:.2f} > {self.d_nu_limit:.2f}"
                            if div_viol
                            else f"{te_nu_key}={te_nu:.2f} < {self.min_te_nu:.2f}"
                        )

                    if df_viol:
                        self.is_overfitting_df = True
                        self.df_counter += 1
                        print(
                            f"  [EarlyStop DF] Overfitting threshold exceeded ({detail}, "
                            f"tr_nu={tr_nu:.2f}, te_nu={te_nu:.2f}). "
                            f"DF counter: {self.df_counter}/{self.df_patience} (best locked at ep {self.best_epoch})."
                        )
                        if self.df_counter >= self.df_patience:
                            self.early_stop = True
                            self.stop_reason = (
                                f"Student-t df divergence exceeded ({detail}) for {self.df_counter} checks."
                            )
                            return
                    else:
                        self.is_overfitting_df = False
                        self.df_counter = 0

        if self.best_loss is None:
            self.best_loss = target_val
            self.best_epoch = epoch_i
            self.best_state = copy.deepcopy(model.state_dict())
            print(f"  [EarlyStop] Initialized at ep {epoch_i}: {self.metric_name} = {self.best_loss:.4f}")
        elif target_val < self.best_loss - self.min_delta:
            if not self.is_overfitting_df:
                print(
                    f"  [EarlyStop] Improved at ep {epoch_i}: {self.metric_name} "
                    f"{self.best_loss:.4f} -> {target_val:.4f}"
                )
                self.best_loss = target_val
                self.best_epoch = epoch_i
                self.best_state = copy.deepcopy(model.state_dict())
                self.counter = 0
            else:
                self.counter += 1
                print(
                    f"  [EarlyStop] {self.metric_name}={target_val:.4f}, NOT updating best "
                    f"due to df overfitting (locked at ep {self.best_epoch}: {self.best_loss:.4f})."
                )
        else:
            if in_base_training:
                self.counter = 0
            else:
                self.counter += 1
                print(
                    f"  [EarlyStop] No improvement ({target_val:.4f}). "
                    f"Counter: {self.counter}/{self.patience} (best {self.best_loss:.4f} at ep {self.best_epoch})."
                )
                if self.counter >= self.patience:
                    self.early_stop = True
                    self.stop_reason = (
                        f"{self.metric_name} did not improve for {self.patience * self.eval_every} epochs."
                    )
