"""
Analytical Student-t NLL statistical consistency test and p-value distribution audit
for SparseNMRMPNN across the full NMRshiftdb2 database (Train + Val + Test).

Exact mathematical parity with NMRshiftdb2-GNN-L1Cm (`nmr_consistency_test.py` and
`exp_50_25_25_v3`):
  1. Vectorized CH2 permutation-invariant alignment (`apply_cm=True`, `student_nu=3.0`)
     on 1H predictions.
  2. Per-spectrum leverage-adjusted Studentized residuals:
         w_i = 1 / sigma_i^2,   C_m = sum(w_i * (y_i - mu_i)) / sum(w_i)
         h_i = w_i / sum(w_j)
         z_stud_i = (y_i - mu_i - C_m) / (sigma_i * sqrt(max(1 - h_i, 1e-6)))
  3. Null distribution calibrated strictly on Val (Test untouched):
       - Free-bounds Student-t ECDF fit -> (nu, loc, scale, cdf_lo, cdf_hi)
       - Y_i = ((nu + 1) / 2) * ln(1 + t_i^2 / nu),  t_i = (z_stud_i - loc) / scale
       - Trim Val molecules with max |z_stud| > 10.0 for unbiased ANOVA ICC(1) rho_icc
         and cross-nucleus rho_hc = max(0, pearsonr(mean_Y_1H, mean_Y_13C)).
  4. Per-spectrum and per-unique-molecule (1H_only, 13C_only, BOTH) test statistics:
       - n_eff = max(n - 1, 1),  T_nll = (n_eff / n) * sum(Y_i)
       - Closed-form exact cumulants kappa_1(nu), kappa_2(nu) via digamma/polygamma
       - Analytical Gamma moment-matching p-values:
           * p_iid_tot : i.i.d. Student-t NLL (matches Gil-Pelaez & 100k MC to ~2e-4)
           * p_icc_tot : correlation-adjusted ICC-NLL (used for bad-record rejection
                         at alpha = 0.05: masked_icc = (p_icc_tot < 0.05))
           * p_fisher  : exact chi2 Fisher combined probability
  5. Exports per-spectrum CSVs, full unique-molecule CSV, JSON summary, GNN v3
     cross-comparison on overlapping SMILES, and p-value histograms separately for
     1H only, 13C only, and BOTH (1H+13C).
"""

import argparse
import glob
import json
import os
import re
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.integrate as integrate
import scipy.special as sp
import scipy.stats as stats

from metrics import align_ch2_df_values, fit_student_t_ecdf


# ---------------------------------------------------------------------------
# Analytical Student-t NLL cumulants & p-values
# ---------------------------------------------------------------------------

def student_nll_cumulants(nu: float) -> Tuple[float, float]:
    """Exact mean (kappa_1) and variance (kappa_2) of Y = ((nu+1)/2)*ln(1 + t^2/nu), t ~ t_nu."""
    a = 0.5 * float(nu)
    b = 0.5 * (float(nu) + 1.0)
    k1 = b * (sp.digamma(b) - sp.digamma(a))
    k2 = (b ** 2) * (sp.polygamma(1, a) - sp.polygamma(1, b))
    return float(k1), float(k2)


def gil_pelaez_nll_pvalue(t_obs: float, terms: List[Tuple[float, float]]) -> float:
    """EXACT analytical i.i.d. p-value P(T >= t_obs) via Gil-Pelaez CF inversion."""
    active = [(float(n), float(nu)) for n, nu in terms if n > 0]
    if not active:
        return np.nan
    if t_obs <= 0.0:
        return 1.0

    log_consts = []
    for n_k, nu_k in active:
        a, b = 0.5 * nu_k, 0.5 * (nu_k + 1.0)
        log_consts.append((n_k, a, b, b, sp.gammaln(b) - sp.gammaln(a)))

    def integrand(u):
        log_phi = 0.0j
        for n_k, a, b, c, lc in log_consts:
            z = -1j * c * u
            log_phi += n_k * (sp.loggamma(a + z) - sp.loggamma(b + z) + lc)
        return np.imag(np.exp(-1j * u * t_obs + log_phi)) / u

    total_int = 0.0
    for a_u, b_u in [(0.0, 10.0), (10.0, 40.0), (40.0, 120.0)]:
        part, _ = integrate.quad(integrand, a_u, b_u, limit=200, epsabs=1e-9, epsrel=1e-8)
        total_int += part
    return float(np.clip(0.5 + total_int / np.pi, 0.0, 1.0))


def gamma_nll_pvalue_vec(
    t_obs,
    n_h,
    nu_h: float,
    n_c=0.0,
    nu_c: float = 3.0,
    rho_h: float = 0.0,
    rho_c: float = 0.0,
    rho_hc: float = 0.0,
) -> np.ndarray:
    """
    Vectorized closed-form analytical Gamma moment-matching p-value for Student-t NLL sum.
    When rho_h = rho_c = rho_hc = 0, matches exact Gil-Pelaez i.i.d. p-value to ~2e-4 near 0.05.
    When rho_h, rho_c, rho_hc > 0, accounts for intra-molecular and cross-nucleus correlation.
    """
    t_obs = np.asarray(t_obs, dtype=np.float64)
    n_h = np.asarray(n_h, dtype=np.float64)
    n_c = np.asarray(n_c, dtype=np.float64)

    k1_h, k2_h = student_nll_cumulants(nu_h)
    k1_c, k2_c = student_nll_cumulants(nu_c)

    mu_tot = n_h * k1_h + n_c * k1_c
    var_h = np.where(n_h > 0, n_h * k2_h * (1.0 + np.maximum(n_h - 1.0, 0.0) * rho_h), 0.0)
    var_c = np.where(n_c > 0, n_c * k2_c * (1.0 + np.maximum(n_c - 1.0, 0.0) * rho_c), 0.0)
    cov_hc = np.where((n_h > 0) & (n_c > 0), 2.0 * rho_hc * np.sqrt(var_h * var_c), 0.0)
    var_tot = np.maximum(var_h + var_c + cov_hc, 1e-12)

    shape = (mu_tot ** 2) / var_tot
    scale = var_tot / np.maximum(mu_tot, 1e-12)
    return stats.gamma.sf(t_obs, a=shape, scale=scale)


def compute_icc_oneway(mol_ids: np.ndarray, values: np.ndarray) -> float:
    """One-way random-effects intraclass correlation ICC(1) across molecules."""
    tmp = pd.DataFrame({"m": mol_ids, "v": values})
    ms = tmp.groupby("m", sort=False)["v"].agg(["count", "mean"])
    N = len(tmp)
    k = len(ms)
    if k <= 1 or N <= k:
        return 0.0
    gm = float(np.mean(values))
    ssb = float(np.sum(ms["count"] * (ms["mean"] - gm) ** 2))
    ssw = float(np.sum((tmp["v"].values - tmp["m"].map(ms["mean"]).values) ** 2))
    msb = ssb / (k - 1)
    msw = ssw / (N - k)
    n0 = (N - float(np.sum(ms["count"] ** 2)) / N) / (k - 1)
    return float(max(0.0, (msb - msw) / (msb + (n0 - 1.0) * msw)))


def mc_lookup_pvalues(
    t_obs_arr: np.ndarray, n_eff_arr: np.ndarray, nu: float, n_sim: int = 100_000, seed: int = 42
) -> np.ndarray:
    """Classic 100k Monte Carlo lookup table for cross-validating analytical Gamma p-values."""
    rng = np.random.RandomState(seed)
    uniq_n = sorted(set(int(round(x)) for x in n_eff_arr if x > 0))
    max_n = max(uniq_n)
    t_draws = rng.standard_t(nu, size=(n_sim, max_n))
    y_draws = 0.5 * (nu + 1.0) * np.log1p((t_draws ** 2) / nu)
    csum = np.cumsum(y_draws, axis=1)
    tables = {n: np.sort(csum[:, n - 1]) for n in uniq_n}

    p_mc = np.empty(len(t_obs_arr), dtype=np.float64)
    for i, (tv, nv) in enumerate(zip(t_obs_arr, n_eff_arr)):
        n_int = int(round(nv))
        tab = tables[n_int]
        idx_pos = np.searchsorted(tab, tv, side="left")
        p_mc[i] = (n_sim - idx_pos + 0.5) / (n_sim + 1.0)
    return p_mc


# ---------------------------------------------------------------------------
# Checkpoint discovery & prediction loading
# ---------------------------------------------------------------------------

def find_latest_prefix(ckpt_dir: str, nuc: str, protocol: str = "molcalib") -> str:
    pattern = os.path.join(ckpt_dir, f"mpnn_{nuc}_{protocol}_*.best_preds_test.csv")
    matches = sorted(glob.glob(pattern), key=os.path.getmtime)
    if not matches:
        raise FileNotFoundError(f"No prediction CSV matching {pattern}")
    latest = matches[-1]
    return re.sub(r"\.best_preds_test\.csv$", "", latest)


def load_mpnn_nucleus_predictions(
    nuc: str,
    prefix: str,
    npz_path: str,
    student_nu_ch2: Optional[float] = 3.0,
) -> pd.DataFrame:
    """Load Train+Val+Test MPNN predictions, attach NPZ metadata, align CH2, compute z_stud."""
    npz = np.load(npz_path, allow_pickle=True)
    smi_arr = npz["smi"]
    mol_id_arr = npz["mol_id"]
    n_node_arr = npz["n_node"].astype(np.int64)
    has_3d_arr = npz["has_3d"].astype(bool)

    dfs = []
    for sp_name in ["train", "val", "test"]:
        path = f"{prefix}.best_preds_{sp_name}.csv"
        df = pd.read_csv(path)
        df["split"] = sp_name
        dfs.append(df)
    full = pd.concat(dfs, ignore_index=True)

    midx = full["mol_idx"].to_numpy(dtype=np.int64)
    full["canon_smi"] = smi_arr[midx]
    full["mol_id"] = mol_id_arr[midx]
    full["n_node"] = n_node_arr[midx]
    full["has_3d"] = has_3d_arr[midx]

    sig = full["pred_std"].to_numpy(dtype=np.float64)
    mu = full["pred_mu"].to_numpy(dtype=np.float64)

    y_raw = align_ch2_df_values(
        full, sig, apply_cm=False, group_cols=("split", "m_pos"), student_nu=student_nu_ch2
    )
    y_cal = align_ch2_df_values(
        full, sig, apply_cm=True, group_cols=("split", "m_pos"), student_nu=student_nu_ch2
    )
    delta_raw = y_raw - mu
    delta = y_cal - mu
    w = 1.0 / np.maximum(sig ** 2, 1e-12)

    full["delta"] = delta
    full["w"] = w
    full["wd"] = w * delta
    g = full.groupby(["split", "m_pos"], sort=False)
    sw = g["w"].transform("sum").to_numpy(dtype=np.float64)
    cm = g["wd"].transform("sum").to_numpy(dtype=np.float64) / np.maximum(sw, 1e-12)
    h = w / np.maximum(sw, 1e-12)

    full["cm"] = cm
    full["h"] = h
    full["z_raw"] = delta_raw / np.maximum(sig, 1e-12)
    full["z_cal"] = (delta - cm) / np.maximum(sig, 1e-12)
    full["z_stud"] = (delta - cm) / (np.maximum(sig, 1e-12) * np.sqrt(np.maximum(1.0 - h, 1e-6)))
    return full


# ---------------------------------------------------------------------------
# Null calibration & per-spectrum / per-molecule aggregation
# ---------------------------------------------------------------------------

def calibrate_null_on_val(
    df_1h: pd.DataFrame,
    df_13c: pd.DataFrame,
    z_col: str = "z_stud",
    trim_abs: float = 10.0,
) -> Dict:
    """
    Calibrate Student-t null (nu, loc, scale, cdf_lo, cdf_hi) via free-bounds ECDF fit,
    intra-molecular ICC(1) rho_icc, and cross-nucleus rho_hc strictly on Val.
    """
    params: Dict = {}
    val_mol_y: Dict[str, pd.Series] = {}

    for nuc, df in [("1H", df_1h), ("13C", df_13c)]:
        sub = df[df["split"] == "val"].copy()
        nu, loc, sc, cdf_lo, cdf_hi = fit_student_t_ecdf(
            sub[z_col].to_numpy(), free_bounds=True, return_bounds=True
        )
        t_v = (sub[z_col].to_numpy(dtype=np.float64) - loc) / sc
        sub["Y"] = 0.5 * (nu + 1.0) * np.log1p((t_v ** 2) / nu)

        if trim_abs is not None:
            bad_mols = set(sub.loc[sub[z_col].abs() > trim_abs, "m_pos"].unique())
            sub_clean = sub[~sub["m_pos"].isin(bad_mols)]
        else:
            sub_clean = sub

        rho_icc = compute_icc_oneway(
            sub_clean["m_pos"].to_numpy(), sub_clean["Y"].to_numpy(dtype=np.float64)
        )
        k1, k2 = student_nll_cumulants(nu)
        params[nuc] = {
            "nu": float(nu),
            "loc": float(loc),
            "scale": float(sc),
            "cdf_lo": float(cdf_lo),
            "cdf_hi": float(cdf_hi),
            "cut_pct": float((cdf_lo + (1.0 - cdf_hi)) * 100.0),
            "rho_icc": float(rho_icc),
            "k1": float(k1),
            "k2": float(k2),
            "val_n_atoms": int(len(sub)),
            "val_n_spectra": int(sub["m_pos"].nunique()),
            "val_n_trimmed_gt10": int(sub["m_pos"].nunique() - sub_clean["m_pos"].nunique()),
        }
        val_mol_y[nuc] = sub_clean.groupby("canon_smi")["Y"].mean()

    both_val = pd.concat(
        [val_mol_y["1H"].rename("y_h"), val_mol_y["13C"].rename("y_c")], axis=1
    ).dropna()
    rho_hc = (
        float(max(0.0, stats.pearsonr(both_val["y_h"], both_val["y_c"]).statistic))
        if len(both_val) >= 10
        else 0.0
    )
    params["rho_hc"] = rho_hc
    params["val_n_both_clean"] = int(len(both_val))
    return params


def build_spectrum_table(
    df: pd.DataFrame,
    p_nuc: Dict,
    z_col: str = "z_stud",
    calibrate_cm: bool = True,
) -> pd.DataFrame:
    """Aggregate atom-level predictions into per-spectrum NLL & Fisher test statistics."""
    nu, loc, sc = p_nuc["nu"], p_nuc["loc"], p_nuc["scale"]
    z_vals = df[z_col].to_numpy(dtype=np.float64)
    t_v = (z_vals - loc) / sc
    y_nll = 0.5 * (nu + 1.0) * np.log1p((t_v ** 2) / nu)
    p_atom = 2.0 * stats.t.sf(np.abs(t_v), nu)
    neg2lnp = -2.0 * np.log(np.maximum(p_atom, 1e-300))

    tmp = pd.DataFrame(
        {
            "split": df["split"].values,
            "m_pos": df["m_pos"].values,
            "mol_idx": df["mol_idx"].values,
            "mol_id": df["mol_id"].values,
            "canon_smi": df["canon_smi"].values,
            "n_node": df["n_node"].values,
            "has_3d": df["has_3d"].values,
            "Y": y_nll,
            "F": neg2lnp,
            "abs_z": np.abs(z_vals),
            "cm": df["cm"].values,
        }
    )
    agg = (
        tmp.groupby(["split", "m_pos", "canon_smi"], sort=False)
        .agg(
            mol_idx=("mol_idx", "first"),
            mol_id=("mol_id", "first"),
            n_node=("n_node", "first"),
            has_3d=("has_3d", "first"),
            n=("Y", "count"),
            S_raw=("Y", "sum"),
            F_raw=("F", "sum"),
            max_abs_z=("abs_z", "max"),
            cm=("cm", "first"),
        )
        .reset_index()
    )

    if calibrate_cm:
        agg["n_eff"] = np.maximum(agg["n"] - 1.0, 1.0)
        dof_scale = agg["n_eff"] / agg["n"]
    else:
        agg["n_eff"] = agg["n"].astype(np.float64)
        dof_scale = 1.0

    agg["T_nll"] = agg["S_raw"] * dof_scale
    agg["F_stat"] = agg["F_raw"] * dof_scale
    return agg


# ---------------------------------------------------------------------------
# Plotting: Publication-grade p-value histograms separately for 1H, 13C, BOTH
# ---------------------------------------------------------------------------

def plot_p_value_histograms(
    merged: pd.DataFrame,
    out_path: str,
    alpha: float = 0.05,
):
    """
    2x3 figure with columns [1H only, 13C only, BOTH (1H+13C)]:
      Row 1: Full p_icc histogram on [0, 1] (50 bins, width=0.02)
             - All database molecules (bars; red highlight for p < alpha)
             - Test (25% holdout) step overlay (unbiased out-of-sample check)
             - Uniform(0, 1) null reference line (density = 1.0)
      Row 2: Tail significance histogram of -log10(p_icc) in [0, 12+] (log-y count)
             - All molecules (blue/green/purple for p >= alpha, crimson for p < alpha)
             - Theoretical Uniform(0,1) decay M * ln(10) * 10^-x * dx
             - Vertical thresholds at p = 0.05, 0.01, 0.001
    """
    groups = [
        ("1H_only", "1H only", "#2563eb"),
        ("13C_only", "13C only", "#059669"),
        ("BOTH", "BOTH (1H + 13C)", "#7c3aed"),
    ]

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
        }
    )

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.8), dpi=180)

    # Row 1: Linear p_icc in [0, 1], 50 bins (width 0.02; bin edges align cleanly with 0.05? Wait:
    # 40 bins gives width 0.025 so 0.05 is an EXACT bin edge (2 bins below 0.05, 38 above)!)
    bins_lin = np.linspace(0.0, 1.0, 41)  # bin width = 0.025 -> exact edge at 0.05!
    bw_lin = bins_lin[1] - bins_lin[0]

    for col_idx, (grp_key, grp_label, color) in enumerate(groups):
        ax = axes[0, col_idx]
        sub_all = merged[merged["group"] == grp_key]
        sub_test = sub_all[sub_all["split"] == "test"]
        sub_train = sub_all[sub_all["split"] == "train"]

        p_all = sub_all["p_icc_tot"].to_numpy(dtype=np.float64)
        p_test = sub_test["p_icc_tot"].to_numpy(dtype=np.float64)
        p_train = sub_train["p_icc_tot"].to_numpy(dtype=np.float64)

        counts_all, _ = np.histogram(p_all, bins=bins_lin)
        dens_all = counts_all / (len(p_all) * bw_lin)
        dens_test, _ = np.histogram(p_test, bins=bins_lin, density=True)
        dens_train, _ = np.histogram(p_train, bins=bins_lin, density=True)

        centers = 0.5 * (bins_lin[:-1] + bins_lin[1:])
        fail_bins = bins_lin[1:] <= alpha + 1e-12
        pass_bins = ~fail_bins

        ax.bar(
            centers[pass_bins], dens_all[pass_bins], width=bw_lin * 0.94, color=color, alpha=0.55,
            edgecolor="white", linewidth=0.45, zorder=2,
            label=f"Все молекулы, p ≥ {alpha:.2f} (M={len(p_all):,})"
        )
        ax.bar(
            centers[fail_bins], dens_all[fail_bins], width=bw_lin * 0.94, color="#dc2626", alpha=0.85,
            edgecolor="white", linewidth=0.45, zorder=2,
            label=f"Отброс p_icc < {alpha:.2f}"
        )

        # Step overlays for Test (unbiased) and Train
        ax.step(
            bins_lin[:-1], dens_test, where="post", color="#111827", lw=1.9, zorder=4,
            label=f"Test 25% (M={len(p_test):,})"
        )
        ax.plot([bins_lin[-2], bins_lin[-1]], [dens_test[-1], dens_test[-1]], color="#111827", lw=1.9, zorder=4)

        ax.step(
            bins_lin[:-1], dens_train, where="post", color="#6b7280", lw=1.1, ls="--", zorder=3,
            label=f"Train 50% (M={len(p_train):,})"
        )
        ax.plot([bins_lin[-2], bins_lin[-1]], [dens_train[-1], dens_train[-1]], color="#6b7280", lw=1.1, ls="--", zorder=3)

        ax.axhline(1.0, color="#1f2937", ls=":", lw=1.3, zorder=3, label="Uniform(0, 1) (идеал H0)")
        ax.axvline(alpha, color="#dc2626", ls="--", lw=1.4, zorder=5)

        n_fail_all = int((p_all < alpha).sum())
        n_fail_test = int((p_test < alpha).sum())
        n_fail_01 = int((p_all < 0.01).sum())
        n_fail_001 = int((p_all < 0.001).sum())

        info_txt = (
            f"All p < 0.05: {n_fail_all:,} ({n_fail_all/len(p_all)*100:.2f}%)\n"
            f"Test p < 0.05: {n_fail_test:,} ({n_fail_test/len(p_test)*100:.2f}%)\n"
            f"All p < 0.01: {n_fail_01:,} ({n_fail_01/len(p_all)*100:.2f}%)\n"
            f"All p < 0.001: {n_fail_001:,} ({n_fail_001/len(p_all)*100:.2f}%)"
        )
        ax.text(
            0.98, 0.97, info_txt, transform=ax.transAxes,
            ha="right", va="top", fontsize=8.4,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#d1d5db", alpha=0.94),
            zorder=6,
        )

        ax.set_title(f"{grp_label} — Распределение $p_{{\\mathrm{{ICC}}}}$ на $[0, 1]$", fontweight="bold")
        ax.set_xlabel("p-value (ICC-adjusted Student-t NLL)")
        if col_idx == 0:
            ax.set_ylabel("Плотность вероятности (площадь = 1)")
        ymax = max(float(dens_all.max()), float(dens_test.max()), float(dens_train.max()), 1.45) * 1.38
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, ymax)
        ax.grid(alpha=0.22, zorder=0)
        ax.legend(loc="upper left", bbox_to_anchor=(0.06, 0.99), fontsize=7.6, framealpha=0.94)

    # Row 2: -log10(p_icc) tail histogram (0..7, overflow clipped at 7.125)
    max_neglog = 7.0
    bins_log = np.arange(0.0, max_neglog + 0.26, 0.25)  # width 0.25; last bin [7.0, 7.25] holds >= 7.0
    bw_log = bins_log[1] - bins_log[0]
    thr_05 = -np.log10(alpha)  # 1.30103

    for col_idx, (grp_key, grp_label, color) in enumerate(groups):
        ax = axes[1, col_idx]
        sub_all = merged[merged["group"] == grp_key]
        p_all = sub_all["p_icc_tot"].to_numpy(dtype=np.float64)
        p_iid = sub_all["p_iid_tot"].to_numpy(dtype=np.float64)

        neglog_icc = np.clip(-np.log10(np.maximum(p_all, 1e-300)), 0.0, max_neglog + 0.12)
        neglog_iid = np.clip(-np.log10(np.maximum(p_iid, 1e-300)), 0.0, max_neglog + 0.12)

        counts_icc, _ = np.histogram(neglog_icc, bins=bins_log)
        counts_iid, _ = np.histogram(neglog_iid, bins=bins_log)

        pass_mask = p_all >= alpha
        c_pass, _ = np.histogram(neglog_icc[pass_mask], bins=bins_log)
        c_fail, _ = np.histogram(neglog_icc[~pass_mask], bins=bins_log)

        centers = 0.5 * (bins_log[:-1] + bins_log[1:])
        ax.bar(
            centers, c_pass, width=bw_log * 0.90, color=color, alpha=0.65,
            edgecolor="white", linewidth=0.45, label=f"Прошли тест (p_icc ≥ {alpha:.2f})", zorder=2
        )
        ax.bar(
            centers, c_fail, bottom=c_pass, width=bw_log * 0.90, color="#dc2626", alpha=0.85,
            edgecolor="white", linewidth=0.45, label=f"Отброс (p_icc < {alpha:.2f})", zorder=3
        )

        ax.step(
            bins_log[:-1], counts_iid, where="post", color="#f59e0b", lw=1.6, ls="-", zorder=4,
            label="Наивный p_iid (без ICC)"
        )
        ax.plot([bins_log[-2], bins_log[-1]], [counts_iid[-1], counts_iid[-1]], color="#f59e0b", lw=1.6, zorder=4)

        x_lo = bins_log[:-1]
        x_hi = bins_log[1:].copy()
        x_hi[-1] = np.inf
        exp_unif = len(p_all) * (np.power(10.0, -x_lo) - np.where(np.isfinite(x_hi), np.power(10.0, -x_hi), 0.0))
        valid_u = exp_unif >= 0.3
        ax.plot(
            centers[valid_u], exp_unif[valid_u], "k--", lw=1.5, zorder=5,
            label="Ожидание Uniform(0, 1)"
        )

        for p_thr, ls_thr, lbl_thr in [(0.05, "--", "0.05"), (0.01, "-.", "0.01"), (0.001, ":", "1e-3")]:
            x_t = -np.log10(p_thr)
            ax.axvline(x_t, color="#991b1b", ls=ls_thr, lw=1.1, alpha=0.75, zorder=5)
            ax.text(
                x_t + 0.08, 0.95, f"p={lbl_thr}",
                transform=ax.get_xaxis_transform(), rotation=90,
                ha="left", va="top", fontsize=8.0, color="#991b1b"
            )

        min_p_grp = float(np.min(p_all))
        ax.set_yscale("log")
        ax.set_xlim(0.0, max_neglog + 0.25)
        ax.set_ylim(0.5, max(float(counts_icc.max()), float(counts_iid.max())) * 2.4)
        ax.set_xticks([0, 1, 2, 3, 4, 5, 6, 7.125])
        ax.set_xticklabels(["0", "1", "2", "3", "4", "5", "6", "≥7"])
        ax.set_title(
            f"{grp_label} — Хвост $-\\log_{{10}}(p_{{\\mathrm{{ICC}}}})$ (min $p$ = {min_p_grp:.1e})",
            fontweight="bold",
        )
        ax.set_xlabel("$-\\log_{10}(p)$  (правее = сильнее несоответствие модели и БД)")
        if col_idx == 0:
            ax.set_ylabel("Число молекул (лог. шкала)")
        ax.grid(alpha=0.22, which="both", zorder=0)
        ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        f"SparseNMRMPNN (50/25/25): Статистическая значимость (p-value) всех {len(merged):,} уникальных молекул NMRshiftdb2",
        fontsize=13.5,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.965])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_calibration_and_comparison(
    merged: pd.DataFrame,
    gnn_r1: Optional[pd.DataFrame],
    out_path: str,
    alpha: float = 0.05,
):
    """
    2x3 diagnostic figure for [1H only, 13C only, BOTH (1H+13C)]:
      Row 1: Zoomed low-p histogram on [0, 0.15] comparing p_icc vs p_iid on Test (25%)
             relative to Uniform(0,1).
      Row 2: Empirical CDF (PIT check) of p_icc on Train, Val, Test (+ GNN v3 Test dashed)
             vs Uniform(0,1) diagonal.
    """
    groups = [
        ("1H_only", "1H only", "#2563eb"),
        ("13C_only", "13C only", "#059669"),
        ("BOTH", "BOTH (1H + 13C)", "#7c3aed"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.2), dpi=180)
    bins_zoom = np.linspace(0.0, 0.15, 31)  # bin width 0.005 -> exact edge at 0.05
    bw_z = bins_zoom[1] - bins_zoom[0]

    for col_idx, (grp_key, grp_label, color) in enumerate(groups):
        # Row 1: Zoomed [0, 0.15] on Test (unbiased) comparing p_icc vs p_iid
        ax = axes[0, col_idx]
        sub_te = merged[(merged["group"] == grp_key) & (merged["split"] == "test")]
        p_icc = sub_te["p_icc_tot"].to_numpy(dtype=np.float64)
        p_iid = sub_te["p_iid_tot"].to_numpy(dtype=np.float64)

        c_icc, _ = np.histogram(p_icc, bins=bins_zoom)
        c_iid, _ = np.histogram(p_iid, bins=bins_zoom)
        d_icc = c_icc / (len(p_icc) * bw_z)
        d_iid = c_iid / (len(p_iid) * bw_z)
        centers = 0.5 * (bins_zoom[:-1] + bins_zoom[1:])

        fail_z = bins_zoom[1:] <= alpha + 1e-12
        pass_z = ~fail_z
        ax.bar(
            centers[pass_z], d_icc[pass_z], width=bw_z * 0.92, color=color, alpha=0.68,
            edgecolor="white", lw=0.4, zorder=2,
            label=f"p_icc ≥ {alpha:.2f} (Test fail={np.mean(p_icc<alpha)*100:.2f}%)"
        )
        ax.bar(
            centers[fail_z], d_icc[fail_z], width=bw_z * 0.92, color="#dc2626", alpha=0.80,
            edgecolor="white", lw=0.4, zorder=2,
            label=f"p_icc < {alpha:.2f} (отброс)"
        )
        ax.step(
            bins_zoom[:-1], d_iid, where="post", color="#f59e0b", lw=1.9, zorder=4,
            label=f"p_iid без ICC (Test fail={np.mean(p_iid<alpha)*100:.2f}%)"
        )
        ax.plot([bins_zoom[-2], bins_zoom[-1]], [d_iid[-1], d_iid[-1]], color="#f59e0b", lw=1.9, zorder=4)

        ax.axhline(1.0, color="#1f2937", ls=":", lw=1.4, label="Uniform(0, 1)")
        ax.axvline(alpha, color="#dc2626", ls="--", lw=1.4, zorder=5)

        ax.set_title(f"{grp_label} — Test (25%): p ∈ [0, 0.15] (ICC vs i.i.d.)", fontweight="bold")
        ax.set_xlabel("p-value")
        if col_idx == 0:
            ax.set_ylabel("Плотность вероятности")
        ymax = max(float(d_icc.max()), float(d_iid.max()), 1.5) * 1.15
        ax.set_xlim(0.0, 0.15)
        ax.set_ylim(0.0, ymax)
        ax.grid(alpha=0.22)
        ax.legend(loc="upper right", fontsize=8.3, framealpha=0.92)

        # Row 2: Empirical CDF (PIT check) by Split + GNN v3 Test
        ax2 = axes[1, col_idx]
        ax2.plot([0, 1], [0, 1], "k--", lw=1.3, label="Идеал Uniform(0, 1)")
        for sp_name, sp_col, sp_ls, sp_lw in [
            ("test", color, "-", 2.2),
            ("val", "#111827", "-.", 1.6),
            ("train", "#6b7280", ":", 1.5),
        ]:
            sub_s = merged[(merged["group"] == grp_key) & (merged["split"] == sp_name)]
            u = np.sort(sub_s["p_icc_tot"].to_numpy(dtype=np.float64))
            y_ecdf = np.arange(1, len(u) + 1) / len(u)
            fail_pct = float(np.mean(u < alpha) * 100.0)
            ax2.plot(
                u, y_ecdf, color=sp_col, ls=sp_ls, lw=sp_lw,
                label=f"MPNN {sp_name} (M={len(u):,}, <0.05: {fail_pct:.2f}%)"
            )

        if gnn_r1 is not None:
            sub_g = gnn_r1[(gnn_r1["group"] == grp_key) & (gnn_r1["split"] == "test")]
            if len(sub_g) > 0:
                ug = np.sort(sub_g["p_icc_tot"].to_numpy(dtype=np.float64))
                yg = np.arange(1, len(ug) + 1) / len(ug)
                ax2.plot(
                    ug, yg, color="#dc2626", ls="--", lw=1.4, alpha=0.85,
                    label=f"GNN v3 test (M={len(ug):,}, <0.05: {np.mean(ug<alpha)*100:.2f}%)"
                )

        ax2.axvline(alpha, color="#dc2626", ls=":", lw=1.1, alpha=0.7)
        ax2.set_title(f"{grp_label} — Эмпирическая CDF $p_{{\\mathrm{{ICC}}}}$ (PIT-калибровка)", fontweight="bold")
        ax2.set_xlabel("$p_{\\mathrm{ICC}}$")
        if col_idx == 0:
            ax2.set_ylabel("Эмпирическая доля молекул ($P \\leq p$)")
        ax2.set_xlim(0.0, 1.0)
        ax2.set_ylim(0.0, 1.0)
        ax2.grid(alpha=0.22)
        ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        "Калибровка p-значений SparseNMRMPNN: эффект ICC-поправки на Test и PIT-диагностика по сплитам (vs GNN v3)",
        fontsize=13.0,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.965])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main audit pipeline
# ---------------------------------------------------------------------------

def run_audit(args):
    prefix_1h = args.prefix_1h or find_latest_prefix("checkpoints_1H", "1H", "molcalib")
    prefix_13c = args.prefix_13c or find_latest_prefix("checkpoints_13C", "13C", "molcalib")
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading 1H predictions : {prefix_1h}.best_preds_{{train,val,test}}.csv")
    print(f"Loading 13C predictions: {prefix_13c}.best_preds_{{train,val,test}}.csv")

    df_1h = load_mpnn_nucleus_predictions("1H", prefix_1h, args.npz_1h, student_nu_ch2=args.student_nu)
    df_13c = load_mpnn_nucleus_predictions("13C", prefix_13c, args.npz_13c, student_nu_ch2=args.student_nu)

    # 1. Calibrate null strictly on Val
    null_params = calibrate_null_on_val(df_1h, df_13c, z_col="z_stud", trim_abs=args.trim_abs)
    print("\n" + "=" * 96)
    print("VAL-CALIBRATED NULL DISTRIBUTION PARAMETERS (z_stud, |z|<=10 trimmed; Test untouched)")
    print("=" * 96)
    for nuc in ["1H", "13C"]:
        p = null_params[nuc]
        print(
            f"  {nuc:<3}: nu={p['nu']:.3f}, loc={p['loc']:+.4f}, scale={p['scale']:.4f}, "
            f"cdf=[{p['cdf_lo']:.4f}, {p['cdf_hi']:.4f}] (cut={p['cut_pct']:.2f}%) | "
            f"k1={p['k1']:.4f}, k2={p['k2']:.4f} | ICC(Y)={p['rho_icc']:.4f} "
            f"(val trimmed>10: {p['val_n_trimmed_gt10']}/{p['val_n_spectra']})"
        )
    print(
        f"  Cross-nucleus Val Pearson Corr(mean_Y_1H, mean_Y_13C): "
        f"rho_HC={null_params['rho_hc']:.4f} (on {null_params['val_n_both_clean']} clean Val BOTH mols)"
    )

    nu_h = null_params["1H"]["nu"]
    nu_c = null_params["13C"]["nu"]
    rho_h = null_params["1H"]["rho_icc"]
    rho_c = null_params["13C"]["rho_icc"]
    rho_hc = null_params["rho_hc"]
    alpha = float(args.alpha)

    # 2. Per-spectrum tables (all 13,525 1H and 33,098 13C spectra)
    spec_h = build_spectrum_table(df_1h, null_params["1H"], z_col="z_stud", calibrate_cm=True)
    spec_c = build_spectrum_table(df_13c, null_params["13C"], z_col="z_stud", calibrate_cm=True)

    spec_h["p_iid"] = gamma_nll_pvalue_vec(spec_h["T_nll"], spec_h["n_eff"], nu_h)
    spec_h["p_icc"] = gamma_nll_pvalue_vec(spec_h["T_nll"], spec_h["n_eff"], nu_h, rho_h=rho_h)
    spec_h["p_fisher"] = stats.chi2.sf(spec_h["F_stat"], df=2.0 * spec_h["n_eff"])

    spec_c["p_iid"] = gamma_nll_pvalue_vec(spec_c["T_nll"], 0.0, nu_h, spec_c["n_eff"], nu_c)
    spec_c["p_icc"] = gamma_nll_pvalue_vec(spec_c["T_nll"], 0.0, nu_h, spec_c["n_eff"], nu_c, rho_c=rho_c)
    spec_c["p_fisher"] = stats.chi2.sf(spec_c["F_stat"], df=2.0 * spec_c["n_eff"])

    # 3. Unique-molecule table (exact parity with GNN v3: first spectrum per (split, canon_smi))
    mol_h = spec_h.drop_duplicates(subset=["split", "canon_smi"], keep="first").copy()
    mol_c = spec_c.drop_duplicates(subset=["split", "canon_smi"], keep="first").copy()

    keep_cols = [
        "split", "canon_smi", "m_pos", "mol_idx", "mol_id", "n_node", "has_3d",
        "n", "n_eff", "T_nll", "F_stat", "max_abs_z", "cm", "p_iid", "p_icc",
    ]
    merged = pd.merge(
        mol_h[keep_cols],
        mol_c[keep_cols],
        on=["split", "canon_smi"],
        how="outer",
        suffixes=("_1H", "_13C"),
    )

    has_h = merged["n_1H"].notna()
    has_c = merged["n_13C"].notna()
    merged["group"] = np.where(has_h & has_c, "BOTH", np.where(has_h, "1H_only", "13C_only"))
    merged["n_node"] = merged["n_node_13C"].fillna(merged["n_node_1H"]).astype(np.int64)
    merged["has_3d"] = np.where(merged["has_3d_13C"].notna(), merged["has_3d_13C"], merged["has_3d_1H"]).astype(bool)

    for col in ["n_eff_1H", "n_eff_13C", "T_nll_1H", "T_nll_13C", "F_stat_1H", "F_stat_13C"]:
        merged[col] = merged[col].fillna(0.0)
    merged["T_nll_tot"] = merged["T_nll_1H"] + merged["T_nll_13C"]
    merged["F_stat_tot"] = merged["F_stat_1H"] + merged["F_stat_13C"]
    merged["n_eff_tot"] = merged["n_eff_1H"] + merged["n_eff_13C"]
    merged["max_abs_z_tot"] = np.nanmax(
        np.vstack([merged["max_abs_z_1H"].to_numpy(), merged["max_abs_z_13C"].to_numpy()]), axis=0
    )

    merged["p_iid_tot"] = gamma_nll_pvalue_vec(
        merged["T_nll_tot"], merged["n_eff_1H"], nu_h, merged["n_eff_13C"], nu_c
    )
    merged["p_icc_tot"] = gamma_nll_pvalue_vec(
        merged["T_nll_tot"], merged["n_eff_1H"], nu_h, merged["n_eff_13C"], nu_c,
        rho_h=rho_h, rho_c=rho_c, rho_hc=rho_hc,
    )
    merged["p_fisher"] = stats.chi2.sf(merged["F_stat_tot"], df=2.0 * merged["n_eff_tot"])
    merged["masked_icc"] = merged["p_icc_tot"] < alpha
    merged["masked_iid"] = merged["p_iid_tot"] < alpha

    # Exact GNN v3 spectrum-level masking flag: (single-nuc p_icc < alpha) OR (molecule failed joint test)
    bad_smis = set(merged.loc[merged["masked_icc"], "canon_smi"].tolist())
    spec_h["masked"] = (spec_h["p_icc"] < alpha) | spec_h["canon_smi"].isin(bad_smis)
    spec_c["masked"] = (spec_c["p_icc"] < alpha) | spec_c["canon_smi"].isin(bad_smis)

    # 4. Analytical validation (Gamma vs Exact Gil-Pelaez vs 100k MC on Test)
    print("\n" + "=" * 96)
    print("VALIDATION: ANALYTICAL GAMMA vs EXACT GIL-PELAEZ vs 100k MONTE CARLO (on Test)")
    print("=" * 96)
    ver = merged[merged["split"] == "test"].copy()
    validation_report = {}
    for grp_key, nu_k, n_col, t_col in [
        ("1H_only", nu_h, "n_eff_1H", "T_nll_1H"),
        ("13C_only", nu_c, "n_eff_13C", "T_nll_13C"),
    ]:
        sub = ver[ver["group"] == grp_key]
        p_mc = mc_lookup_pvalues(sub[t_col].to_numpy(), sub[n_col].to_numpy(), nu_k, n_sim=100_000)
        p_ga = sub["p_iid_tot"].to_numpy()
        q_idx = np.argsort(p_ga)[np.linspace(0, len(p_ga) - 1, 50, dtype=int)]
        p_gp = np.array(
            [gil_pelaez_nll_pvalue(sub[t_col].to_numpy()[i], [(sub[n_col].to_numpy()[i], nu_k)]) for i in q_idx]
        )
        max_dp = float(np.max(np.abs(p_ga[q_idx] - p_gp)))
        mae_mc = float(np.mean(np.abs(p_ga - p_mc)))
        agree = float(np.mean((p_ga < alpha) == (p_mc < alpha)) * 100.0)
        validation_report[grp_key] = {"max_dp_gil_pelaez": max_dp, "mae_vs_100k_mc": mae_mc, "agree_at_alpha_pct": agree}
        print(
            f"  {grp_key:<10} (M={len(sub):4d}): Gamma vs Gil-Pelaez max|dp|={max_dp:.5f} | "
            f"Gamma vs 100k MC MAE={mae_mc:.5f}, agree@{alpha}={agree:.2f}%"
        )

    sub_b = ver[ver["group"] == "BOTH"]
    q_idx = np.argsort(sub_b["p_iid_tot"].to_numpy())[np.linspace(0, len(sub_b) - 1, 50, dtype=int)]
    p_gp_b = np.array(
        [
            gil_pelaez_nll_pvalue(
                sub_b["T_nll_tot"].to_numpy()[i],
                [(sub_b["n_eff_1H"].to_numpy()[i], nu_h), (sub_b["n_eff_13C"].to_numpy()[i], nu_c)],
            )
            for i in q_idx
        ]
    )
    max_dp_b = float(np.max(np.abs(sub_b["p_iid_tot"].to_numpy()[q_idx] - p_gp_b)))
    agree_b = float(np.mean((sub_b["p_iid_tot"].to_numpy()[q_idx] < alpha) == (p_gp_b < alpha)) * 100.0)
    validation_report["BOTH"] = {"max_dp_gil_pelaez": max_dp_b, "agree_at_alpha_pct": agree_b}
    print(f"  {'BOTH':<10} (M={len(sub_b):4d}): Gamma vs Gil-Pelaez (50 pts) max|dp|={max_dp_b:.5f}, agree@{alpha}={agree_b:.2f}%")

    # 5. Summary tables across splits, groups, thresholds, and molecule sizes
    thresholds = [0.05, 0.01, 0.005, 0.001, 1e-4, 1e-6]
    summary_stats: Dict = {
        "prefix_1h": prefix_1h,
        "prefix_13c": prefix_13c,
        "alpha": alpha,
        "null_params": null_params,
        "validation": validation_report,
        "by_split": {},
        "spectra_level": {},
        "by_size": {},
    }

    print("\n" + "=" * 96)
    print(f"DATABASE CONSISTENCY TEST RESULTS (alpha = {alpha}, UNIQUE MOLECULES = {len(merged):,})")
    print("=" * 96)
    for sp_key, sp_label, sp_mask in [
        ("all", "ALL DATABASE (Train+Val+Test)", np.ones(len(merged), dtype=bool)),
        ("test", "TEST (25% holdout)", merged["split"] == "test"),
        ("val", "VAL (25% calibration)", merged["split"] == "val"),
        ("train", "TRAIN (50%)", merged["split"] == "train"),
    ]:
        sub_sp = merged[sp_mask]
        summary_stats["by_split"][sp_key] = {}
        print(f"\n--- {sp_label} (M={len(sub_sp):,}) ---")
        print(
            f"  {'Group':<12} {'M':>6}  {'ICC<0.05':>15}  {'ICC<0.01':>15}  "
            f"{'ICC<0.001':>15}  {'i.i.d.<0.05':>15}  {'Fisher<0.05':>15}  {'med(p_icc)':>10}"
        )
        for grp in ["1H_only", "13C_only", "BOTH", "TOTAL"]:
            g = sub_sp if grp == "TOTAL" else sub_sp[sub_sp["group"] == grp]
            m_cnt = len(g)
            p_icc = g["p_icc_tot"].to_numpy()
            p_iid = g["p_iid_tot"].to_numpy()
            p_fis = g["p_fisher"].to_numpy()

            entry = {
                "M": int(m_cnt),
                "median_p_icc": float(np.median(p_icc)),
                "mean_p_icc": float(np.mean(p_icc)),
                "median_p_iid": float(np.median(p_iid)),
                "icc_fail": {str(t): int((p_icc < t).sum()) for t in thresholds},
                "icc_fail_pct": {str(t): float(np.mean(p_icc < t) * 100.0) for t in thresholds},
                "iid_fail": {str(t): int((p_iid < t).sum()) for t in thresholds},
                "iid_fail_pct": {str(t): float(np.mean(p_iid < t) * 100.0) for t in thresholds},
                "fisher_fail_05": int((p_fis < alpha).sum()),
                "fisher_fail_05_pct": float(np.mean(p_fis < alpha) * 100.0),
            }
            if grp == "BOTH" and m_cnt > 0:
                entry["both_1h_icc_fail_05"] = int((g["p_icc_1H"] < alpha).sum())
                entry["both_1h_icc_fail_05_pct"] = float((g["p_icc_1H"] < alpha).mean() * 100.0)
                entry["both_13c_icc_fail_05"] = int((g["p_icc_13C"] < alpha).sum())
                entry["both_13c_icc_fail_05_pct"] = float((g["p_icc_13C"] < alpha).mean() * 100.0)
                entry["both_either_icc_fail_05"] = int(((g["p_icc_1H"] < alpha) | (g["p_icc_13C"] < alpha)).sum())
                entry["both_both_icc_fail_05"] = int(((g["p_icc_1H"] < alpha) & (g["p_icc_13C"] < alpha)).sum())

            summary_stats["by_split"][sp_key][grp] = entry

            f05 = entry["icc_fail"]["0.05"]
            f01 = entry["icc_fail"]["0.01"]
            f001 = entry["icc_fail"]["0.001"]
            fiid = entry["iid_fail"]["0.05"]
            ffis = entry["fisher_fail_05"]
            print(
                f"  {grp:<12} {m_cnt:6d}  "
                f"{f05:5d} ({f05/m_cnt*100:5.2f}%)  "
                f"{f01:5d} ({f01/m_cnt*100:5.2f}%)  "
                f"{f001:5d} ({f001/m_cnt*100:5.2f}%)  "
                f"{fiid:5d} ({fiid/m_cnt*100:5.2f}%)  "
                f"{ffis:5d} ({ffis/m_cnt*100:5.2f}%)  "
                f"{entry['median_p_icc']:10.4f}"
            )
        gb = summary_stats["by_split"][sp_key]["BOTH"]
        print(
            f"    [BOTH breakdown] 1H_icc<0.05: {gb['both_1h_icc_fail_05']} ({gb['both_1h_icc_fail_05_pct']:.2f}%), "
            f"13C_icc<0.05: {gb['both_13c_icc_fail_05']} ({gb['both_13c_icc_fail_05_pct']:.2f}%), "
            f"both_nuclei_fail: {gb['both_both_icc_fail_05']}, joint_icc<0.05: {gb['icc_fail']['0.05']} ({gb['icc_fail_pct']['0.05']:.2f}%)"
        )

    # All-spectra summary (including duplicate spectra per SMILES)
    print("\n--- ALL SPECTRA LEVEL (including duplicate spectra per SMILES) ---")
    for nuc, sp_df in [("1H", spec_h), ("13C", spec_c)]:
        n_tot = len(sp_df)
        n_icc = int((sp_df["p_icc"] < alpha).sum())
        n_iid = int((sp_df["p_iid"] < alpha).sum())
        n_msk = int(sp_df["masked"].sum())
        summary_stats["spectra_level"][nuc] = {
            "n_spectra": n_tot,
            "p_icc_lt_05": n_icc,
            "p_icc_lt_05_pct": float(n_icc / n_tot * 100.0),
            "p_iid_lt_05": n_iid,
            "p_iid_lt_05_pct": float(n_iid / n_tot * 100.0),
            "masked_joint_or_single": n_msk,
            "masked_joint_or_single_pct": float(n_msk / n_tot * 100.0),
        }
        print(
            f"  {nuc:<3} (M={n_tot:5d}): single-nuc p_icc<0.05 = {n_icc:5d} ({n_icc/n_tot*100:5.2f}%) | "
            f"masked (single OR joint) = {n_msk:5d} ({n_msk/n_tot*100:5.2f}%) | "
            f"p_iid<0.05 = {n_iid:5d} ({n_iid/n_tot*100:5.2f}%)"
        )

    # Size breakdown (n_node <= 64 vs n_node > 64)
    print("\n--- MOLECULE SIZE BREAKDOWN (<=64 atoms vs >64 atoms) ---")
    for sz_key, mask in [("le_64", merged["n_node"] <= 64), ("gt_64", merged["n_node"] > 64)]:
        sub_sz = merged[mask]
        summary_stats["by_size"][sz_key] = {}
        for grp in ["1H_only", "13C_only", "BOTH", "TOTAL"]:
            g = sub_sz if grp == "TOTAL" else sub_sz[sub_sz["group"] == grp]
            if len(g) == 0:
                continue
            f_icc = int((g["p_icc_tot"] < alpha).sum())
            f_01 = int((g["p_icc_tot"] < 0.01).sum())
            summary_stats["by_size"][sz_key][grp] = {
                "M": int(len(g)),
                "icc_fail_05": f_icc,
                "icc_fail_05_pct": float(f_icc / len(g) * 100.0),
                "icc_fail_01": f_01,
                "icc_fail_01_pct": float(f_01 / len(g) * 100.0),
            }
        tot_e = summary_stats["by_size"][sz_key]["TOTAL"]
        print(
            f"  {sz_key:<6}: M={tot_e['M']:5d}, p_icc<0.05 = {tot_e['icc_fail_05']:4d} ({tot_e['icc_fail_05_pct']:5.2f}%), "
            f"p_icc<0.01 = {tot_e['icc_fail_01']:4d} ({tot_e['icc_fail_01_pct']:5.2f}%)"
        )

    # 6. Cross-comparison with GNN v3 round1_molecules_test.csv (read-only)
    gnn_r1 = None
    gnn_csv = os.path.join(args.gnn_v3_dir, "round1_molecules_test.csv") if args.gnn_v3_dir else None
    if gnn_csv and os.path.exists(gnn_csv):
        gnn_r1 = pd.read_csv(gnn_csv)
        ov = pd.merge(
            merged[["split", "canon_smi", "group", "p_icc_tot", "masked_icc", "n_node"]],
            gnn_r1[["split", "canon_smi", "group", "p_icc_tot", "masked_icc"]],
            on=["split", "canon_smi"],
            how="inner",
            suffixes=("_mpnn", "_gnn"),
        )
        print("\n" + "=" * 96)
        print(f"CROSS-COMPARISON WITH GNN v3 R1 (overlapping unique SMILES: M={len(ov):,})")
        print("=" * 96)
        vs_gnn: Dict = {}
        for grp in ["1H_only", "13C_only", "BOTH", "TOTAL"]:
            sub = ov if grp == "TOTAL" else ov[ov["group_mpnn"] == grp]
            m1 = sub["masked_icc_mpnn"].astype(bool).to_numpy()
            m2 = sub["masked_icc_gnn"].astype(bool).to_numpy()
            both_m = int((m1 & m2).sum())
            only_mpnn = int((m1 & ~m2).sum())
            only_gnn = int((~m1 & m2).sum())
            union_m = int((m1 | m2).sum())
            jacc = float(both_m / union_m) if union_m > 0 else np.nan
            agree_pct = float(np.mean(m1 == m2) * 100.0)
            # Spearman correlation of p_icc_tot between MPNN and GNN v3
            rho_p = float(stats.spearmanr(sub["p_icc_tot_mpnn"], sub["p_icc_tot_gnn"]).statistic)
            vs_gnn[grp] = {
                "M_overlap": int(len(sub)),
                "mpnn_masked": int(m1.sum()),
                "gnn_masked": int(m2.sum()),
                "both_masked": both_m,
                "only_mpnn_masked": only_mpnn,
                "only_gnn_masked": only_gnn,
                "jaccard": jacc,
                "agreement_pct": agree_pct,
                "spearman_p_icc": rho_p,
            }
            print(
                f"  {grp:<10} (M={len(sub):5d}): MPNN={m1.sum():4d}, GNN={m2.sum():4d}, "
                f"Both={both_m:4d}, MPNN-only={only_mpnn:3d}, GNN-only={only_gnn:3d} | "
                f"Jaccard={jacc:.3f}, Agree={agree_pct:.2f}%, Spearman(p)={rho_p:.3f}"
            )
        summary_stats["vs_gnn_v3"] = vs_gnn

    # 7. Top-15 most inconsistent molecules in database
    top_bad = merged.sort_values(["p_icc_tot", "T_nll_tot"], ascending=[True, False]).head(15)
    summary_stats["top15_inconsistent"] = [
        {
            "split": str(r["split"]),
            "group": str(r["group"]),
            "canon_smi": str(r["canon_smi"]),
            "n_node": int(r["n_node"]),
            "n_1H": int(r["n_1H"]) if pd.notna(r["n_1H"]) else 0,
            "n_13C": int(r["n_13C"]) if pd.notna(r["n_13C"]) else 0,
            "T_nll_tot": float(r["T_nll_tot"]),
            "max_abs_z": float(r["max_abs_z_tot"]),
            "p_icc_tot": float(r["p_icc_tot"]),
        }
        for _, r in top_bad.iterrows()
    ]

    # 8. Save CSV & JSON outputs
    spec_h_csv = os.path.join(args.out_dir, "mpnn_spectra_1H.csv")
    spec_c_csv = os.path.join(args.out_dir, "mpnn_spectra_13C.csv")
    mol_csv = os.path.join(args.out_dir, "mpnn_molecules_all.csv")
    json_path = os.path.join(args.out_dir, "consistency_summary.json")

    spec_h.to_csv(spec_h_csv, index=False, float_format="%.6g")
    spec_c.to_csv(spec_c_csv, index=False, float_format="%.6g")
    merged.to_csv(mol_csv, index=False, float_format="%.6g")
    with open(json_path, "w") as f:
        json.dump(summary_stats, f, indent=2)

    # 9. Generate histograms & calibration diagnostic plots
    hist_png = os.path.join(args.out_dir, "p_value_histograms_by_group.png")
    diag_png = os.path.join(args.out_dir, "p_value_calibration_and_comparison.png")
    plot_p_value_histograms(merged, hist_png, alpha=alpha)
    plot_calibration_and_comparison(merged, gnn_r1, diag_png, alpha=alpha)

    print("\n" + "=" * 96)
    print("SAVED ARTIFACTS:")
    print(f"  Molecules CSV : {mol_csv}")
    print(f"  1H Spectra CSV: {spec_h_csv}")
    print(f"  13C Spectra   : {spec_c_csv}")
    print(f"  Summary JSON  : {json_path}")
    print(f"  Histograms PNG: {hist_png}")
    print(f"  Diagnostic PNG: {diag_png}")
    print("=" * 96)


def parse_args():
    p = argparse.ArgumentParser(description="SparseNMRMPNN database statistical consistency test & p-value histograms")
    p.add_argument("--prefix-1h", default=None, help="Checkpoint prediction prefix for 1H (auto-detected if omitted)")
    p.add_argument("--prefix-13c", default=None, help="Checkpoint prediction prefix for 13C (auto-detected if omitted)")
    p.add_argument("--npz-1h", default="data/dataset_1H_50_25_25.npz")
    p.add_argument("--npz-13c", default="data/dataset_13C_50_25_25.npz")
    p.add_argument("--alpha", type=float, default=0.05, help="Bad-record rejection threshold (default 0.05)")
    p.add_argument("--student-nu", type=float, default=3.0, help="Student-t nu for CH2 alignment")
    p.add_argument("--trim-abs", type=float, default=10.0, help="Val max |z_stud| trim threshold for ICC")
    p.add_argument("--out-dir", default="consistency_analysis")
    p.add_argument(
        "--gnn-v3-dir",
        default="/home/maxim/Article/Yamp_Henlea/Peak300_Article-2/NMRshiftdb2-GNN-L1Cm/exp_50_25_25_v3",
        help="Read-only GNN v3 experiment directory for cross-comparison",
    )
    return p.parse_args()


if __name__ == "__main__":
    run_audit(parse_args())
