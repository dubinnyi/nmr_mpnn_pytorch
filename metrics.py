"""
Evaluation metrics, uncertainty calibration analysis, Z-score plotting, and Student-t
EarlyStopping — exact parity with NMRshiftdb2-GNN-L1Cm (`plot_z_score.py` &
`graph_conv_many_nuc_util.py`), adapted to flat unpadded O(N) sparse predictions.

Includes:
  - Raw & per-molecule C_m-calibrated MAE, RMSE, pattern MAE, and exact Gaussian NLL;
  - CH2 permutation-invariant target alignment on flat DataFrames;
  - Uncertainty error diagnostics: mean sigma_total / sigma_alea / sigma_epi,
    empirical 68%/95% coverage, Spearman rank correlation(|err|, sigma),
    uncertainty rejection-rate MAE curve (0%, 5%, 20%, 50% per Kwon et al. 2020);
  - Free-bounds Student-t ECDF fit (nu, loc, scale, cdf_lo, cdf_hi) on raw & calibrated
    z-scores;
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
import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.optimize import least_squares

from losses import student_t_nll_const


def align_ch2_df_values(
    df: pd.DataFrame,
    std_real: np.ndarray,
    apply_cm: bool = False,
    group_cols: Tuple[str, ...] = ("m_pos",),
    n_iters: int = 2,
    student_nu: Optional[float] = None,
) -> np.ndarray:
    """
    Vectorized CH2 permutation-invariant target alignment on a flat prediction DataFrame.
    Leaves non-CH2 atoms and stereospecifically assigned atoms (`ch2_partner == atom_idx`)
    completely untouched. Strictly O(N log N).
    """
    y = df["value"].to_numpy(dtype=np.float64)
    n = len(y)
    if n == 0 or "ch2_partner" not in df.columns or "atom_idx" not in df.columns:
        return y

    atom_idx = df["atom_idx"].to_numpy(dtype=np.int64)
    partner_atom = df["ch2_partner"].to_numpy(dtype=np.int64)
    if np.all(partner_atom == atom_idx):
        return y

    eff_cols = list(group_cols)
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
        return y

    mu = df["pred_mu"].to_numpy(dtype=np.float64)
    sig = np.maximum(np.asarray(std_real, dtype=np.float64), 1e-12)
    inv_var = 1.0 / (sig * sig)
    y_swap = y[part_row]
    df_m2 = (float(student_nu) - 2.0) if student_nu is not None else None

    def _pair_cost(target_arr, mu_arr):
        z2 = ((target_arr - mu_arr) ** 2) * inv_var
        return np.log1p(z2 / df_m2) if df_m2 is not None else z2

    if not apply_cm:
        cost_dir = _pair_cost(y, mu)
        cost_swp = _pair_cost(y_swap, mu)
        pair_dir = cost_dir + cost_dir[part_row]
        pair_swp = cost_swp + cost_swp[part_row]
        do_swap = is_pair & (pair_swp < pair_dir)
        return np.where(do_swap, y_swap, y)

    sum_w_g = np.maximum(np.bincount(gid, weights=inv_var, minlength=n_groups), 1e-12)
    y_cur = y.copy()
    for _ in range(max(1, int(n_iters))):
        sum_wd_g = np.bincount(gid, weights=inv_var * (y_cur - mu), minlength=n_groups)
        cm_atom = (sum_wd_g / sum_w_g)[gid]
        mu_eff = mu + cm_atom
        cost_dir = _pair_cost(y, mu_eff)
        cost_swp = _pair_cost(y_swap, mu_eff)
        pair_dir = cost_dir + cost_dir[part_row]
        pair_swp = cost_swp + cost_swp[part_row]
        do_swap = is_pair & (pair_swp < pair_dir)
        y_next = np.where(do_swap, y_swap, y)
        if np.array_equal(y_next, y_cur):
            break
        y_cur = y_next
    return y_cur


def fit_student_t_ecdf(
    z_values: np.ndarray,
    n_grid: int = 2000,
    free_bounds: bool = True,
    return_bounds: bool = False,
):
    """
    Fit Student-t (nu, loc, scale) directly to ECDF via nonlinear least squares
    (exact parity with NMRshiftdb2-GNN-L1Cm/plot_z_score.py).
    """
    arr = np.asarray(z_values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 5:
        return (np.nan, np.nan, np.nan, np.nan, np.nan) if return_bounds else (np.nan, np.nan, np.nan)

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
    abs_err: np.ndarray, sigma: np.ndarray, rates: Tuple[float, ...] = (0.0, 0.05, 0.20, 0.50)
) -> Dict[str, float]:
    """
    Compute selective prediction MAE after rejecting the top `rate` fraction of highest-
    uncertainty atoms (matching Table 4 of Kwon et al. 2020).
    """
    out: Dict[str, float] = {}
    n = len(abs_err)
    if n == 0:
        for r in rates:
            out[f"mae_rej{int(round(r * 100)):02d}"] = np.nan
        return out
    order = np.argsort(sigma, kind="mergesort")
    sorted_err = abs_err[order]
    for r in rates:
        keep = max(1, int(round(n * (1.0 - r))))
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
    Compute full atom-level, molecule-calibrated, uncertainty-error, and Student-t metrics
    on a single split prediction DataFrame (exact parity with GNN v3).
    """
    if len(df) == 0:
        return {}

    std_real = df["pred_std"].to_numpy(dtype=np.float64)
    std_align = np.maximum(std_real, float(std_reg))
    pred_mu = df["pred_mu"].to_numpy(dtype=np.float64)

    if ch2_perm_invariant:
        y_raw = align_ch2_df_values(df, std_align, apply_cm=False, student_nu=student_nu)
        y_cal = align_ch2_df_values(df, std_align, apply_cm=True, student_nu=student_nu)
    else:
        y_raw = df["value"].to_numpy(dtype=np.float64)
        y_cal = y_raw

    delta_raw = y_raw - pred_mu
    delta_for_cm = y_cal - pred_mu
    w = 1.0 / np.maximum(std_real ** 2, float(std_reg) ** 2)

    m_pos = df["m_pos"].to_numpy()
    gid, _ = pd.factorize(m_pos, sort=False)
    n_mols = int(gid.max()) + 1
    sum_w = np.maximum(np.bincount(gid, weights=w, minlength=n_mols), 1e-12)
    sum_wd = np.bincount(gid, weights=delta_for_cm * w, minlength=n_mols)
    cm_per_mol = sum_wd / sum_w
    atom_cm = cm_per_mol[gid]
    delta_cal = delta_for_cm - atom_cm

    var_real = np.maximum(std_real ** 2, float(std_reg) ** 2)
    log_2pi = np.log(2.0 * np.pi)
    nll_raw_gauss = float(np.mean(0.5 * (delta_raw ** 2 / var_real + np.log(var_real) + log_2pi)))
    nll_cal_gauss = float(np.mean(0.5 * (delta_cal ** 2 / var_real + np.log(var_real) + log_2pi)))

    nu_eval = float(student_nu) if student_nu is not None else 3.0
    c_t = student_t_nll_const(nu_eval)
    nll_raw_t = float(
        np.mean(
            0.5 * np.log(var_real)
            + 0.5 * (nu_eval + 1.0) * np.log1p((delta_raw ** 2) / ((nu_eval - 2.0) * var_real))
            + c_t
        )
    )
    nll_cal_t = float(
        np.mean(
            0.5 * np.log(var_real)
            + 0.5 * (nu_eval + 1.0) * np.log1p((delta_cal ** 2) / ((nu_eval - 2.0) * var_real))
            + c_t
        )
    )
    nll_raw = nll_raw_t if student_nu is not None else nll_raw_gauss
    nll_cal = nll_cal_t if student_nu is not None else nll_cal_gauss

    z_raw = delta_raw / std_real
    z_raw = z_raw[np.isfinite(z_raw)]
    z_cal = delta_cal / std_real
    z_cal = z_cal[np.isfinite(z_cal)]

    nu_raw, loc_raw, sc_raw, cdf_lo_raw, cdf_hi_raw = fit_student_t_ecdf(
        z_raw, free_bounds=True, return_bounds=True
    )
    nu_cal, loc_cal, sc_cal, cdf_lo_cal, cdf_hi_cal = fit_student_t_ecdf(
        z_cal, free_bounds=True, return_bounds=True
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

    out = {
        "n_atoms": int(len(df)),
        "n_mols": int(n_mols),
        "mae": float(np.mean(abs_err_raw)),
        "rmse": float(np.sqrt(np.mean(delta_raw ** 2))),
        "abs_err_90": float(np.percentile(abs_err_raw, 90)),
        "mae_cal": float(np.mean(abs_err_cal)),
        "rmse_cal": float(np.sqrt(np.mean(delta_cal ** 2))),
        "nll_raw": nll_raw,
        "nll_cal": nll_cal,
        "nll_raw_gauss": nll_raw_gauss,
        "nll_cal_gauss": nll_cal_gauss,
        "nll_raw_t": nll_raw_t,
        "nll_cal_t": nll_cal_t,
        "pen": pen_weighted,
        "tot_loss": tot_loss,
        "std_mean": float(np.mean(std_real)),
        "std_min": float(np.min(std_real)),
        "std_max": float(np.max(std_real)),
        "cov68": float(np.mean(np.abs(z_raw) <= 1.0)) if len(z_raw) > 0 else np.nan,
        "cov95": float(np.mean(np.abs(z_raw) <= 1.96)) if len(z_raw) > 0 else np.nan,
        "cov68_cal": float(np.mean(np.abs(z_cal) <= 1.0)) if len(z_cal) > 0 else np.nan,
        "cov95_cal": float(np.mean(np.abs(z_cal) <= 1.96)) if len(z_cal) > 0 else np.nan,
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
        out["std_alea_mean"] = float(np.mean(df["pred_std_alea"].to_numpy(dtype=np.float64)))
    if "pred_std_epi" in df.columns:
        out["std_epi_mean"] = float(np.mean(df["pred_std_epi"].to_numpy(dtype=np.float64)))

    out.update(compute_rejection_curve(abs_err_raw, std_real))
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
    Compute train + eval metrics row matching NMRshiftdb2-GNN-L1Cm v3 schema and optionally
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
        f"te_mae={row.get('te_mae', np.nan):.4f} | te_mae_cal={row.get('te_mae_cal', np.nan):.4f} | "
        f"te_rmse_cal={row.get('te_rmse_cal', np.nan):.4f} | "
        f"te_nll={row.get('te_nll_cal' if protocol == 'molcalib' else 'te_nll_raw', np.nan):.4f} | "
        f"sig={row.get('te_std_mean', np.nan):.3f} (alea={row.get('te_std_alea_mean', np.nan):.3f}, "
        f"epi={row.get('te_std_epi_mean', np.nan):.3f}) | "
        f"cov68c={row.get('te_cov68_cal', np.nan):.3f} cov95c={row.get('te_cov95_cal', np.nan):.3f} | "
        f"rho={row.get('te_spearman_cal', np.nan):.3f} | "
        f"rel_d_nu_cal={row.get('rel_d_nu_cal', np.nan):.3f} (te_nu={row.get('te_nu_cal', np.nan):.2f})"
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
    """Generate Z-score histogram/ECDF + Sigma/C_m plots (parity with NMRshiftdb2-GNN-L1Cm)."""
    def _prep(df):
        std_real = df["pred_std"].to_numpy(dtype=np.float64)
        pred_mu = df["pred_mu"].to_numpy(dtype=np.float64)
        if ch2_perm_invariant:
            y = align_ch2_df_values(df, np.maximum(std_real, float(std_reg)), apply_cm=apply_cm, student_nu=student_nu)
        else:
            y = df["value"].to_numpy(dtype=np.float64)
        delta = y - pred_mu
        w = 1.0 / np.maximum(std_real ** 2, float(std_reg) ** 2)
        gid, _ = pd.factorize(df["m_pos"].to_numpy(), sort=False)
        n_mols = int(gid.max()) + 1 if len(df) > 0 else 0
        cm_mol = np.bincount(gid, weights=delta * w, minlength=n_mols) / np.maximum(
            np.bincount(gid, weights=w, minlength=n_mols), 1e-12
        )
        eff_delta = delta - cm_mol[gid] if apply_cm else delta
        z = eff_delta / std_real
        z = z[np.isfinite(z)]
        return z, std_real[np.isfinite(std_real)], cm_mol[np.isfinite(cm_mol)], len(df), n_mols

    z_tr, sig_tr, cm_tr, na_tr, nm_tr = _prep(res_train_df)
    z_te, sig_te, cm_te, na_te, nm_te = _prep(res_eval_df)
    if len(z_tr) < 5 or len(z_te) < 5:
        return

    os.makedirs(os.path.dirname(os.path.abspath(out_z_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_stats_path)), exist_ok=True)

    fig_z, axes_z = plt.subplots(2, 2, figsize=(14, 10))
    x = np.linspace(-8, 8, 1000)
    for col, (z_vals, label, na, nm) in enumerate(
        [(z_tr, "Train", na_tr, nm_tr), (z_te, "Eval", na_te, nm_te)]
    ):
        nu, loc, sc, clo, chi = fit_student_t_ecdf(z_vals, free_bounds=True, return_bounds=True)
        ax_h, ax_c = axes_z[0, col], axes_z[1, col]
        in_r = (z_vals >= -8) & (z_vals <= 8)
        if np.any(in_r):
            ax_h.hist(z_vals[in_r], bins=200, range=(-8, 8), density=True, alpha=0.5, color="gray", label="Data (z)")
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
    for col, (sigs, cms, label) in enumerate([(sig_tr, cm_tr, "Train"), (sig_te, cm_te, "Eval")]):
        ax_sig, ax_cm = axes_s[0, col], axes_s[1, col]
        q99 = np.percentile(sigs, 99) if len(sigs) > 0 else 1.0
        ax_sig.hist(sigs[sigs <= q99 * 1.5], bins=100, color="teal", alpha=0.7)
        ax_sig.axvline(np.mean(sigs), color="red", linestyle="dashed", lw=2, label=f"Mean: {np.mean(sigs):.3f}")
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
