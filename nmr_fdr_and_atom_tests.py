"""
Multiple-testing (Benjamini-Hochberg FDR, Holm-Bonferroni) and per-atom maximum
outlier tests (with within-molecule atom-count Sidak/Bonferroni correction) for
SparseNMRMPNN across the NMRshiftdb2 database, explicitly quantifying Train
in-sample bias vs unbiased out-of-sample (Test & Val+Test) splits.

Computes both:
  1. Tail-accurate Val-calibrated Student-t MLE(|z| <= 10) null (primary):
       1H: nu ~ 2.888, scale ~ 0.6328;  13C: nu ~ 2.964, scale ~ 0.7019
       (matches empirical Val & Test |z_stud| quantiles from 50% through 99.95%,
        giving Test p_icc < 0.05 = 5.21%, median = 0.495).
  2. GNN v3 ECDF free-bounds null (reference comparison):
       1H: nu ~ 2.293, scale ~ 0.6134;  13C: nu ~ 2.597, scale ~ 0.6893.

Tests evaluated separately for 1H_only, 13C_only, BOTH, and TOTAL — and separately
across Test (25%), Val (25%), Out-of-Sample Val+Test (50%), Train (50% biased),
and ALL (100% pooled) at both Unique-Molecule (33,388) and All-Spectra (46,623) levels:
  - Molecular ICC-NLL (p_icc_tot) + BH-FDR (q = 0.05, 0.10, 0.20) & Bonferroni/Holm
  - Molecular naive i.i.d. NLL (p_iid_tot) + BH-FDR (contrast reference)
  - Per-atom max test with within-molecule atom-count correction:
      * Exact Sidak:  p_max_sidak = 1 - (1 - min_i p_atom_i)^n_tot
      * Within-mol Bonferroni: p_max_bonf = min(1, n_tot * min_i p_atom_i)
    followed by database-wide BH-FDR across molecules/spectra
  - Global raw atom-level BH-FDR across all 183,123 1H + 402,784 13C atoms.
"""

import argparse
import json
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats

from nmr_consistency_test import (
    compute_icc_oneway,
    find_latest_prefix,
    gamma_nll_pvalue_vec,
    load_mpnn_nucleus_predictions,
    student_nll_cumulants,
)


# ---------------------------------------------------------------------------
# Multiple-testing utilities (BH-FDR & Holm-Bonferroni)
# ---------------------------------------------------------------------------

def bh_qvalues(pvals: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Hochberg adjusted q-values (step-up FDR)."""
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    ranks = np.arange(1, n + 1, dtype=np.float64)
    q_sorted = ps * (float(n) / ranks)
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    out = np.empty(n, dtype=np.float64)
    out[order] = q_sorted
    return out


def holm_pvalues(pvals: np.ndarray) -> np.ndarray:
    """Exact Holm-Bonferroni step-down FWER adjusted p-values."""
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    mult = np.arange(n, 0, -1, dtype=np.float64)
    h_sorted = np.maximum.accumulate(ps * mult)
    h_sorted = np.clip(h_sorted, 0.0, 1.0)
    out = np.empty(n, dtype=np.float64)
    out[order] = h_sorted
    return out


def sidak_min_p(p_min: np.ndarray, n_atoms: np.ndarray) -> np.ndarray:
    """Numerically exact 1 - (1 - p_min)^n = -expm1(n * log1p(-p_min))."""
    p_c = np.clip(np.asarray(p_min, dtype=np.float64), 0.0, 1.0 - 1e-16)
    n_f = np.asarray(n_atoms, dtype=np.float64)
    return np.clip(-np.expm1(n_f * np.log1p(-p_c)), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Null calibration (MLE |z| <= 10 on Val) & table construction
# ---------------------------------------------------------------------------

def calibrate_mle_null_on_val(
    df_1h: pd.DataFrame, df_13c: pd.DataFrame, trim_abs: float = 10.0
) -> Dict:
    """Calibrate Student-t via MLE on Val atoms with |z_stud| <= trim_abs, plus ANOVA ICC & rho_HC."""
    params: Dict = {}
    val_mol_y: Dict[str, pd.Series] = {}

    for nuc, df in [("1H", df_1h), ("13C", df_13c)]:
        sub = df[df["split"] == "val"].copy()
        zv = sub["z_stud"].to_numpy(dtype=np.float64)
        nu, loc, sc = stats.t.fit(zv[np.abs(zv) <= trim_abs])
        tv = (zv - loc) / sc
        sub["Y"] = 0.5 * (nu + 1.0) * np.log1p((tv ** 2) / nu)
        bad_mols = set(sub.loc[sub["z_stud"].abs() > trim_abs, "m_pos"].unique())
        sub_clean = sub[~sub["m_pos"].isin(bad_mols)]
        rho_icc = compute_icc_oneway(
            sub_clean["m_pos"].to_numpy(), sub_clean["Y"].to_numpy(dtype=np.float64)
        )
        k1, k2 = student_nll_cumulants(nu)
        params[nuc] = {
            "nu": float(nu),
            "loc": float(loc),
            "scale": float(sc),
            "rho_icc": float(rho_icc),
            "k1": float(k1),
            "k2": float(k2),
        }
        val_mol_y[nuc] = sub_clean.groupby("canon_smi")["Y"].mean()

    both_val = pd.concat(
        [val_mol_y["1H"].rename("y_h"), val_mol_y["13C"].rename("y_c")], axis=1
    ).dropna()
    params["rho_hc"] = (
        float(max(0.0, stats.pearsonr(both_val["y_h"], both_val["y_c"]).statistic))
        if len(both_val) >= 10
        else 0.0
    )
    return params


def build_atom_and_spectrum_tables(
    df: pd.DataFrame, p_nuc: Dict, tag: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-atom p_atom and aggregate per-spectrum T_nll, p_min, p_max_sidak, p_max_bonf."""
    nu, loc, sc = p_nuc["nu"], p_nuc["loc"], p_nuc["scale"]
    z = df["z_stud"].to_numpy(dtype=np.float64)
    t = (z - loc) / sc
    abs_t = np.abs(t)
    abs_z = np.abs(z)
    abs_err_cal = np.abs(df["delta"].to_numpy(dtype=np.float64) - df["cm"].to_numpy(dtype=np.float64))

    p_atom = 2.0 * stats.t.sf(abs_t, nu)
    y_nll = 0.5 * (nu + 1.0) * np.log1p((t ** 2) / nu)

    atom_df = pd.DataFrame(
        {
            "split": df["split"].values,
            "m_pos": df["m_pos"].values,
            "mol_idx": df["mol_idx"].values,
            "mol_id": df["mol_id"].values,
            "canon_smi": df["canon_smi"].values,
            "n_node": df["n_node"].values,
            "atom_idx": df["atom_idx"].values,
            "abs_z": abs_z,
            "abs_t": abs_t,
            "abs_err_cal": abs_err_cal,
            "Y": y_nll,
            "p_atom": p_atom,
        }
    )

    spec = (
        atom_df.groupby(["split", "m_pos", "canon_smi"], sort=False)
        .agg(
            mol_idx=("mol_idx", "first"),
            mol_id=("mol_id", "first"),
            n_node=("n_node", "first"),
            n=("Y", "count"),
            S_raw=("Y", "sum"),
            p_min=("p_atom", "min"),
            max_abs_z=("abs_z", "max"),
            max_abs_t=("abs_t", "max"),
            max_abs_err=("abs_err_cal", "max"),
            med_abs_err=("abs_err_cal", "median"),
        )
        .reset_index()
    )
    spec["n_eff"] = np.maximum(spec["n"] - 1.0, 1.0)
    spec["T_nll"] = spec["S_raw"] * (spec["n_eff"] / spec["n"])
    spec["p_max_sidak"] = sidak_min_p(spec["p_min"].to_numpy(), spec["n"].to_numpy())
    spec["p_max_bonf"] = np.minimum(1.0, spec["n"].to_numpy() * spec["p_min"].to_numpy())
    spec["p_iid"] = gamma_nll_pvalue_vec(spec["T_nll"], spec["n_eff"], nu)
    spec["p_icc"] = gamma_nll_pvalue_vec(spec["T_nll"], spec["n_eff"], nu, rho_h=p_nuc["rho_icc"])
    spec["null_tag"] = tag
    return atom_df, spec


def build_unique_molecule_table(spec_h: pd.DataFrame, spec_c: pd.DataFrame, params: Dict) -> pd.DataFrame:
    """Merge deduplicated 1H and 13C primary spectra into unique-molecule table with joint p_icc & p_max."""
    mol_h = spec_h.drop_duplicates(subset=["split", "canon_smi"], keep="first").copy()
    mol_c = spec_c.drop_duplicates(subset=["split", "canon_smi"], keep="first").copy()

    keep = [
        "split", "canon_smi", "m_pos", "mol_idx", "mol_id", "n_node",
        "n", "n_eff", "T_nll", "p_min", "p_max_sidak", "p_max_bonf",
        "p_icc", "p_iid", "max_abs_z", "max_abs_err", "med_abs_err",
    ]
    mg = pd.merge(mol_h[keep], mol_c[keep], on=["split", "canon_smi"], how="outer", suffixes=("_1H", "_13C"))

    has_h = mg["n_1H"].notna()
    has_c = mg["n_13C"].notna()
    mg["group"] = np.where(has_h & has_c, "BOTH", np.where(has_h, "1H_only", "13C_only"))
    mg["n_node"] = np.where(mg["n_node_13C"].notna(), mg["n_node_13C"], mg["n_node_1H"]).astype(np.int64)

    for col in ["n_1H", "n_13C", "n_eff_1H", "n_eff_13C", "T_nll_1H", "T_nll_13C"]:
        mg[col] = mg[col].fillna(0.0)
    mg["n_tot"] = (mg["n_1H"] + mg["n_13C"]).astype(np.int64)
    mg["T_nll_tot"] = mg["T_nll_1H"] + mg["T_nll_13C"]

    mg["max_abs_z_tot"] = np.nanmax(
        np.vstack([mg["max_abs_z_1H"].to_numpy(), mg["max_abs_z_13C"].to_numpy()]), axis=0
    )
    mg["p_min_tot"] = np.nanmin(
        np.vstack([mg["p_min_1H"].to_numpy(), mg["p_min_13C"].to_numpy()]), axis=0
    )
    # Within-molecule atom-count correction across all n_tot = n_1H + n_13C tested atoms
    mg["p_max_sidak"] = sidak_min_p(mg["p_min_tot"].to_numpy(), mg["n_tot"].to_numpy())
    mg["p_max_bonf"] = np.minimum(1.0, mg["n_tot"].to_numpy() * mg["p_min_tot"].to_numpy())

    nu_h, nu_c = params["1H"]["nu"], params["13C"]["nu"]
    rho_h, rho_c, rho_hc = params["1H"]["rho_icc"], params["13C"]["rho_icc"], params["rho_hc"]

    mg["p_iid_tot"] = gamma_nll_pvalue_vec(mg["T_nll_tot"], mg["n_eff_1H"], nu_h, mg["n_eff_13C"], nu_c)
    mg["p_icc_tot"] = gamma_nll_pvalue_vec(
        mg["T_nll_tot"], mg["n_eff_1H"], nu_h, mg["n_eff_13C"], nu_c,
        rho_h=rho_h, rho_c=rho_c, rho_hc=rho_hc,
    )
    return mg


def add_scope_fdr_columns(df: pd.DataFrame, p_cols: List[str]) -> pd.DataFrame:
    """Attach BH-FDR q-values and Holm p-values computed in ALL, OOS(Val+Test), and per-split scopes."""
    df = df.copy()
    is_oos = df["split"].isin(["val", "test"]).to_numpy()
    for pcol in p_cols:
        base = pcol.replace("p_", "", 1)
        df[f"q_{base}_all"] = bh_qvalues(df[pcol].to_numpy())
        df[f"holm_{base}_all"] = holm_pvalues(df[pcol].to_numpy())

        q_oos = np.full(len(df), np.nan, dtype=np.float64)
        q_oos[is_oos] = bh_qvalues(df.loc[is_oos, pcol].to_numpy())
        df[f"q_{base}_oos"] = q_oos

        q_sp = np.empty(len(df), dtype=np.float64)
        for sp_name in ["train", "val", "test"]:
            m = (df["split"] == sp_name).to_numpy()
            q_sp[m] = bh_qvalues(df.loc[m, pcol].to_numpy())
        df[f"q_{base}_within_split"] = q_sp
    return df


def summarize_scope(df: pd.DataFrame, p_col: str) -> Dict:
    p = df[p_col].to_numpy(dtype=np.float64)
    n = len(p)
    q = bh_qvalues(p)
    h = holm_pvalues(p)
    return {
        "M": int(n),
        "median_p": float(np.median(p)),
        "lt_0.05": int((p < 0.05).sum()),
        "lt_0.05_pct": float(np.mean(p < 0.05) * 100.0),
        "lt_0.01": int((p < 0.01).sum()),
        "lt_0.01_pct": float(np.mean(p < 0.01) * 100.0),
        "lt_0.005": int((p < 0.005).sum()),
        "lt_0.005_pct": float(np.mean(p < 0.005) * 100.0),
        "lt_0.001": int((p < 0.001).sum()),
        "lt_0.001_pct": float(np.mean(p < 0.001) * 100.0),
        "bh_0.05": int((q <= 0.05).sum()),
        "bh_0.10": int((q <= 0.10).sum()),
        "bh_0.20": int((q <= 0.20).sum()),
        "holm_0.05": int((h <= 0.05).sum()),
        "bonf_0.05": int((p < 0.05 / max(n, 1)).sum()),
        "min_p": float(np.min(p)),
        "min_q": float(np.min(q)),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_atommax_and_complementarity(mg: pd.DataFrame, out_path: str):
    """
    2x3 figure for [1H_only, 13C_only, BOTH]:
      Row 1: Histogram of p_max_sidak on [0, 1] comparing OOS (Val+Test, unbiased) vs Train (biased)
      Row 2: Complementarity scatter: -log10(p_icc_tot) vs -log10(p_max_sidak),
             highlighting BH-FDR molecular hits vs local single-atom typo outliers.
    """
    groups = [
        ("1H_only", "1H only", "#2563eb"),
        ("13C_only", "13C only", "#059669"),
        ("BOTH", "BOTH (1H + 13C)", "#7c3aed"),
    ]
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.2, "axes.labelsize": 10.2})
    fig, axes = plt.subplots(2, 3, figsize=(17.8, 10.2), dpi=180)
    bins = np.linspace(0.0, 1.0, 41)  # width 0.025, exact edge at 0.05
    bw = bins[1] - bins[0]
    centers = 0.5 * (bins[:-1] + bins[1:])
    fail_b = bins[1:] <= 0.05 + 1e-12
    pass_b = ~fail_b

    for ci, (gkey, glbl, col) in enumerate(groups):
        sub = mg[mg["group"] == gkey]
        oos = sub[sub["split"].isin(["val", "test"])]
        tr = sub[sub["split"] == "train"]

        # Row 1: p_max_sidak distribution
        ax = axes[0, ci]
        p_oos = oos["p_max_sidak"].to_numpy()
        p_tr = tr["p_max_sidak"].to_numpy()
        d_oos, _ = np.histogram(p_oos, bins=bins, density=True)
        d_tr, _ = np.histogram(p_tr, bins=bins, density=True)

        ax.bar(
            centers[pass_b], d_oos[pass_b], width=bw * 0.94, color=col, alpha=0.55,
            edgecolor="white", lw=0.4, label=f"Val+Test OOS (M={len(p_oos):,})"
        )
        ax.bar(
            centers[fail_b], d_oos[fail_b], width=bw * 0.94, color="#dc2626", alpha=0.85,
            edgecolor="white", lw=0.4, label="OOS p_max_sidak < 0.05"
        )
        ax.step(bins[:-1], d_tr, where="post", color="#374151", lw=1.6, ls="--", label=f"Train bias (M={len(p_tr):,})")
        ax.plot([bins[-2], bins[-1]], [d_tr[-1], d_tr[-1]], color="#374151", lw=1.6, ls="--")
        ax.axhline(1.0, color="#111827", ls=":", lw=1.2, label="Uniform(0, 1)")
        ax.axvline(0.05, color="#dc2626", ls="--", lw=1.3)

        txt = (
            f"OOS <0.05: {(p_oos<0.05).sum():,} ({(p_oos<0.05).mean()*100:.2f}%)\n"
            f"OOS <0.01: {(p_oos<0.01).sum():,} ({(p_oos<0.01).mean()*100:.2f}%)\n"
            f"Train <0.05: {(p_tr<0.05).sum():,} ({(p_tr<0.05).mean()*100:.2f}%)\n"
            f"med(OOS)={np.median(p_oos):.2f}, med(Tr)={np.median(p_tr):.2f}"
        )
        ax.text(
            0.07, 0.97, txt, transform=ax.transAxes, ha="left", va="top", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#d1d5db", alpha=0.94),
            zorder=6,
        )
        ax.set_title(f"{glbl} — Поатомный $p_{{\\max,\\mathrm{{Sidak}}}}$ (поправка на $n$)", fontweight="bold")
        ax.set_xlabel("$p_{\\max,\\mathrm{Sidak}} = 1 - (1 - \\min_i p_{\\mathrm{atom},i})^n$")
        if ci == 0:
            ax.set_ylabel("Плотность вероятности")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, max(float(d_oos.max()), float(d_tr.max()), 1.5) * 1.38)
        ax.grid(alpha=0.22)
        ax.legend(loc="upper left", bbox_to_anchor=(0.45, 0.985), fontsize=7.5, framealpha=0.94)

        # Row 2: Scatter -log10(p_icc_tot) vs -log10(p_max_sidak)
        ax2 = axes[1, ci]
        x_tr = -np.log10(np.maximum(tr["p_icc_tot"].to_numpy(), 1e-12))
        y_tr = -np.log10(np.maximum(tr["p_max_sidak"].to_numpy(), 1e-12))
        x_oo = -np.log10(np.maximum(oos["p_icc_tot"].to_numpy(), 1e-12))
        y_oo = -np.log10(np.maximum(oos["p_max_sidak"].to_numpy(), 1e-12))

        ax2.scatter(x_tr, y_tr, s=8, alpha=0.20, color="#9ca3af", edgecolors="none", label="Train (50% in-sample)", zorder=1)
        ax2.scatter(x_oo, y_oo, s=11, alpha=0.45, color=col, edgecolors="none", label="Val+Test (50% OOS)", zorder=2)

        # Highlight OOS BH-FDR q_icc <= 0.10 and local single-atom typos (p_max < 0.005 & p_icc >= 0.05)
        bh_mask = oos["q_icc_tot_oos"].to_numpy() <= 0.10
        local_mask = (oos["p_max_sidak"].to_numpy() < 0.005) & (oos["p_icc_tot"].to_numpy() >= 0.05)
        if np.any(bh_mask):
            ax2.scatter(
                x_oo[bh_mask], y_oo[bh_mask], s=38, color="#dc2626", edgecolors="black", lw=0.6,
                label=f"OOS BH-FDR q_icc ≤ 0.10 ({int(bh_mask.sum())})", zorder=5
            )
        if np.any(local_mask):
            ax2.scatter(
                x_oo[local_mask], y_oo[local_mask], s=42, marker="^", color="#f59e0b", edgecolors="black", lw=0.6,
                label=f"Локальный пик: p_max<0.005, p_icc≥0.05 ({int(local_mask.sum())})", zorder=5
            )

        ax2.axvline(-np.log10(0.05), color="#dc2626", ls="--", lw=1.1, alpha=0.75)
        ax2.axhline(-np.log10(0.005), color="#d97706", ls="--", lw=1.1, alpha=0.75)
        ax2.text(-np.log10(0.05) + 0.08, 0.04, "p_icc=0.05", transform=ax2.get_xaxis_transform(),
                 fontsize=7.8, color="#991b1b", rotation=90, va="bottom")
        ax2.text(0.98, -np.log10(0.005) + 0.08, "p_max=0.005", transform=ax2.get_yaxis_transform(),
                 fontsize=7.8, color="#92400e", ha="right", va="bottom")

        ax2.set_title(f"{glbl} — Молекулярный $p_{{\\mathrm{{ICC}}}}$ vs пиковый $p_{{\\max,\\mathrm{{Sidak}}}}$", fontweight="bold")
        ax2.set_xlabel("$-\\log_{10}(p_{\\mathrm{ICC}})$  (глобальная ошибка структуры)")
        if ci == 0:
            ax2.set_ylabel("$-\\log_{10}(p_{\\max,\\mathrm{Sidak}})$  (ошибка 1–2 атомов)")
        xmax = max(float(x_oo.max()), float(x_tr.max()), 5.0) * 1.08
        ymax = max(float(y_oo.max()), float(y_tr.max()), 3.8) * 1.12
        ax2.set_xlim(-0.1, xmax)
        ax2.set_ylim(-0.1, ymax)
        ax2.grid(alpha=0.22)
        ax2.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    fig.suptitle(
        "Поатомный тест с поправкой на число атомов ($p_{\\max,\\mathrm{Sidak}}$) и его комплементарность к $p_{\\mathrm{ICC}}$ (MLE $|z|\\leq 10$)",
        fontsize=13.0, fontweight="bold", y=0.992,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.965])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_train_bias_and_bh_curves(mg_mle: pd.DataFrame, mg_free: pd.DataFrame, out_path: str):
    """
    1x3 diagnostic figure:
      Panel 1: Train in-sample bias vs Test & Val (% flagged across groups for p_icc<0.05 & p_max<0.05)
      Panel 2: BH-FDR rank curve (p_(k) vs k) for p_icc_tot comparing OOS (Val+Test) vs ALL (diluted) vs Train
      Panel 3: BH-FDR rank curve (p_(k) vs k) comparing p_icc (MLE vs ECDF_free) vs p_max_sidak on OOS (Val+Test).
    """
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.2, "axes.labelsize": 10.2})
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.8), dpi=180)

    # Panel 1: Split bias bar chart
    ax = axes[0]
    cats = ["1H only\n(p_icc)", "13C only\n(p_icc)", "BOTH\n(p_icc)", "TOTAL\n(p_icc)", "TOTAL\n(p_max)"]
    x = np.arange(len(cats))
    w = 0.25
    split_specs = [("test", "Test (25% OOS)", "#2563eb"), ("val", "Val (25% OOS)", "#059669"), ("train", "Train (50% biased)", "#dc2626")]
    for si, (sp_k, sp_l, sp_c) in enumerate(split_specs):
        sub_s = mg_mle[mg_mle["split"] == sp_k]
        vals = [
            float((sub_s[sub_s["group"] == "1H_only"]["p_icc_tot"] < 0.05).mean() * 100.0),
            float((sub_s[sub_s["group"] == "13C_only"]["p_icc_tot"] < 0.05).mean() * 100.0),
            float((sub_s[sub_s["group"] == "BOTH"]["p_icc_tot"] < 0.05).mean() * 100.0),
            float((sub_s["p_icc_tot"] < 0.05).mean() * 100.0),
            float((sub_s["p_max_sidak"] < 0.05).mean() * 100.0),
        ]
        bars = ax.bar(x + (si - 1) * w, vals, width=w * 0.92, color=sp_c, alpha=0.82, label=sp_l)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6)

    ax.axhline(5.0, color="#111827", ls=":", lw=1.3, label="Ожидание H0 (5.0%)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.0)
    ax.set_ylabel("Доля молекул с p < 0.05 (%)")
    ax.set_ylim(0, 8.6)
    ax.set_title("Эффект Train-bias: Test vs Val vs Train", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.2, framealpha=0.92)

    # Panel 2: BH-FDR rank plot for p_icc_tot (MLE): OOS vs ALL vs Train
    ax2 = axes[1]
    k_max = 250
    ks = np.arange(1, k_max + 1, dtype=np.float64)
    oos = mg_mle[mg_mle["split"].isin(["val", "test"])]
    tr = mg_mle[mg_mle["split"] == "train"]

    for df_s, lbl, col, ls in [
        (oos, f"Val+Test OOS (M={len(oos):,})", "#2563eb", "-"),
        (mg_mle, f"ALL pooled (M={len(mg_mle):,})", "#7c3aed", "-."),
        (tr, f"Train in-sample (M={len(tr):,})", "#dc2626", ":"),
    ]:
        ps = np.sort(df_s["p_icc_tot"].to_numpy())[:k_max]
        ax2.plot(ks, ps, color=col, ls=ls, lw=2.0, label=lbl)

    # BH reference lines for OOS (M = 16,747)
    m_oos = len(oos)
    ax2.plot(ks, 0.05 * ks / m_oos, color="#111827", ls="--", lw=1.2, label="BH q=0.05 (OOS)")
    ax2.plot(ks, 0.10 * ks / m_oos, color="#4b5563", ls="--", lw=1.1, label="BH q=0.10 (OOS)")
    ax2.plot(ks, 0.20 * ks / m_oos, color="#9ca3af", ls="--", lw=1.0, label="BH q=0.20 (OOS)")
    ax2.axhline(0.05 / m_oos, color="#991b1b", ls=":", lw=1.1, label=f"Bonf 0.05/M_OOS ({0.05/m_oos:.1e})")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(1, k_max)
    ax2.set_ylim(1e-8, 5e-2)
    ax2.set_xlabel("Ранг молекулы $k$ (отсортировано по $p_{(k)}$)")
    ax2.set_ylabel("Отсортированное $p_{(k)}$")
    ax2.set_title("BH-FDR кривая $p_{\\mathrm{ICC}}$: разбавление из-за Train", fontweight="bold")
    ax2.grid(alpha=0.25, which="both")
    ax2.legend(loc="lower right", fontsize=7.6, framealpha=0.93)

    # Panel 3: OOS (Val+Test) comparison: p_icc (MLE) vs p_icc (ECDF_free) vs p_max_sidak (MLE) vs p_iid (MLE)
    ax3 = axes[2]
    oos_free = mg_free[mg_free["split"].isin(["val", "test"])]
    for arr, lbl, col, ls in [
        (np.sort(oos["p_icc_tot"].to_numpy())[:k_max], "p_icc (MLE |z|≤10)", "#2563eb", "-"),
        (np.sort(oos_free["p_icc_tot"].to_numpy())[:k_max], "p_icc (ECDF_free / GNN v3)", "#0891b2", "-."),
        (np.sort(oos["p_max_sidak"].to_numpy())[:k_max], "p_max_sidak (поатомный, MLE)", "#d97706", "-"),
        (np.sort(oos["p_iid_tot"].to_numpy())[:k_max], "p_iid без ICC (завышенный)", "#9ca3af", ":"),
    ]:
        ax3.plot(ks, np.maximum(arr, 1e-12), color=col, ls=ls, lw=2.0, label=lbl)

    ax3.plot(ks, 0.05 * ks / m_oos, color="#111827", ls="--", lw=1.2, label="BH q=0.05 (OOS)")
    ax3.plot(ks, 0.10 * ks / m_oos, color="#4b5563", ls="--", lw=1.1, label="BH q=0.10 (OOS)")
    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xlim(1, k_max)
    ax3.set_ylim(1e-12, 5e-2)
    ax3.set_xlabel("Ранг молекулы $k$ на OOS (Val+Test, M=16 747)")
    ax3.set_ylabel("Отсортированное $p_{(k)}$")
    ax3.set_title("Сравнение мощности тестов под BH-FDR (Val+Test)", fontweight="bold")
    ax3.grid(alpha=0.25, which="both")
    ax3.legend(loc="lower right", fontsize=7.6, framealpha=0.93)

    fig.suptitle(
        "Влияние Train-bias на поправку BH-FDR и сравнение молекулярного vs поатомного тестов",
        fontsize=13.0, fontweight="bold", y=0.992,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="BH-FDR and per-atom max tests with Train-bias quantification")
    parser.add_argument("--prefix-1h", default=None)
    parser.add_argument("--prefix-13c", default=None)
    parser.add_argument("--npz-1h", default="data/dataset_1H_50_25_25.npz")
    parser.add_argument("--npz-13c", default="data/dataset_13C_50_25_25.npz")
    parser.add_argument("--summary-json", default="consistency_analysis/consistency_summary.json")
    parser.add_argument("--out-dir", default="consistency_analysis/fdr_and_atom_tests")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    prefix_1h = args.prefix_1h or find_latest_prefix("checkpoints_1H", "1H", "molcalib")
    prefix_13c = args.prefix_13c or find_latest_prefix("checkpoints_13C", "13C", "molcalib")

    with open(args.summary_json) as f:
        base_summ = json.load(f)
    free_params = base_summ["null_params"]

    print(f"Loading 1H : {prefix_1h}")
    print(f"Loading 13C: {prefix_13c}")
    df_1h = load_mpnn_nucleus_predictions("1H", prefix_1h, args.npz_1h, student_nu_ch2=3.0)
    df_13c = load_mpnn_nucleus_predictions("13C", prefix_13c, args.npz_13c, student_nu_ch2=3.0)

    mle_params = calibrate_mle_null_on_val(df_1h, df_13c, trim_abs=10.0)
    print("\n" + "=" * 100)
    print("VAL-CALIBRATED NULL MODELS: MLE(|z|<=10) [primary] vs ECDF_free [GNN v3 ref]")
    print("=" * 100)
    for nuc in ["1H", "13C"]:
        pm, pf = mle_params[nuc], free_params[nuc]
        print(
            f"  {nuc:<3} MLE(|z|<=10): nu={pm['nu']:.3f}, loc={pm['loc']:+.4f}, sc={pm['scale']:.4f}, "
            f"ICC={pm['rho_icc']:.4f}  |  ECDF_free: nu={pf['nu']:.3f}, sc={pf['scale']:.4f}, ICC={pf['rho_icc']:.4f}"
        )
    print(f"  rho_HC: MLE={mle_params['rho_hc']:.4f}  |  ECDF_free={free_params['rho_hc']:.4f}")

    # Build primary (MLE |z|<=10) atom, spectrum, and unique-molecule tables
    atom_1h_mle, spec_1h_mle = build_atom_and_spectrum_tables(df_1h, mle_params["1H"], "mle10")
    atom_13c_mle, spec_13c_mle = build_atom_and_spectrum_tables(df_13c, mle_params["13C"], "mle10")
    mg_mle = build_unique_molecule_table(spec_1h_mle, spec_13c_mle, mle_params)
    mg_mle = add_scope_fdr_columns(mg_mle, ["p_icc_tot", "p_iid_tot", "p_max_sidak", "p_max_bonf"])
    spec_1h_mle = add_scope_fdr_columns(spec_1h_mle, ["p_icc", "p_max_sidak", "p_max_bonf"])
    spec_13c_mle = add_scope_fdr_columns(spec_13c_mle, ["p_icc", "p_max_sidak", "p_max_bonf"])

    # Build reference (ECDF_free) unique-molecule table for side-by-side comparison
    _, spec_1h_free = build_atom_and_spectrum_tables(df_1h, free_params["1H"], "ecdf_free")
    _, spec_13c_free = build_atom_and_spectrum_tables(df_13c, free_params["13C"], "ecdf_free")
    mg_free = build_unique_molecule_table(spec_1h_free, spec_13c_free, free_params)
    mg_free = add_scope_fdr_columns(mg_free, ["p_icc_tot", "p_iid_tot", "p_max_sidak"])

    # Attach reference columns to primary molecule CSV
    mg_mle["p_icc_tot_free"] = mg_free["p_icc_tot"].to_numpy()
    mg_mle["q_icc_tot_free_all"] = mg_free["q_icc_tot_all"].to_numpy()
    mg_mle["q_icc_tot_free_oos"] = mg_free["q_icc_tot_oos"].to_numpy()
    mg_mle["p_max_sidak_free"] = mg_free["p_max_sidak"].to_numpy()

    summary: Dict = {
        "mle_null_params": mle_params,
        "free_null_params": free_params,
        "unique_molecules_mle": {},
        "unique_molecules_free": {},
        "all_spectra_mle": {},
        "raw_atom_level_mle": {},
        "complementarity_oos_mle": {},
        "train_bias_ratios": {},
    }

    scopes = [
        ("all", "ALL (Train+Val+Test, 100%, biased)", np.ones(len(mg_mle), dtype=bool)),
        ("val_test", "Val+Test (50% OOS, unbiased)", mg_mle["split"].isin(["val", "test"]).to_numpy()),
        ("test", "Test (25% holdout, unbiased)", (mg_mle["split"] == "test").to_numpy()),
        ("val", "Val (25% calib, OOS)", (mg_mle["split"] == "val").to_numpy()),
        ("train", "Train (50% in-sample, biased)", (mg_mle["split"] == "train").to_numpy()),
    ]

    print("\n" + "=" * 100)
    print("UNIQUE MOLECULES — PRIMARY NULL: MLE(|z|<=10) (nu_1H=2.888, nu_13C=2.964)")
    print("=" * 100)
    for skey, slbl, smask in scopes:
        sub_sp = mg_mle[smask]
        sub_fr = mg_free[smask]
        summary["unique_molecules_mle"][skey] = {}
        summary["unique_molecules_free"][skey] = {}
        print(f"\n--- {slbl} (M={len(sub_sp):,}) ---")
        print(
            f"  {'Group':<10} {'M':>6} | "
            f"{'p_icc<0.05':>12} {'BH5':>4} {'BH10':>4} {'BH20':>4} {'Holm':>4} | "
            f"{'p_max<0.05':>12} {'<0.01':>5} {'<5e-3':>5} {'<1e-3':>5} {'BH5':>4} {'BH20':>4} | "
            f"{'iid_BH5':>7}"
        )
        for grp in ["1H_only", "13C_only", "BOTH", "TOTAL"]:
            g = sub_sp if grp == "TOTAL" else sub_sp[sub_sp["group"] == grp]
            gf = sub_fr if grp == "TOTAL" else sub_fr[sub_fr["group"] == grp]
            st_icc = summarize_scope(g, "p_icc_tot")
            st_max = summarize_scope(g, "p_max_sidak")
            st_bon = summarize_scope(g, "p_max_bonf")
            st_iid = summarize_scope(g, "p_iid_tot")
            summary["unique_molecules_mle"][skey][grp] = {
                "p_icc_tot": st_icc,
                "p_max_sidak": st_max,
                "p_max_bonf": st_bon,
                "p_iid_tot": st_iid,
            }
            summary["unique_molecules_free"][skey][grp] = {
                "p_icc_tot": summarize_scope(gf, "p_icc_tot"),
                "p_max_sidak": summarize_scope(gf, "p_max_sidak"),
            }
            print(
                f"  {grp:<10} {st_icc['M']:6d} | "
                f"{st_icc['lt_0.05']:4d} ({st_icc['lt_0.05_pct']:4.2f}%) "
                f"{st_icc['bh_0.05']:4d} {st_icc['bh_0.10']:4d} {st_icc['bh_0.20']:4d} {st_icc['holm_0.05']:4d} | "
                f"{st_max['lt_0.05']:4d} ({st_max['lt_0.05_pct']:4.2f}%) "
                f"{st_max['lt_0.01']:5d} {st_max['lt_0.005']:5d} {st_max['lt_0.001']:5d} "
                f"{st_max['bh_0.05']:4d} {st_max['bh_0.20']:4d} | "
                f"{st_iid['bh_0.05']:7d}"
            )

    # All-spectra level (catches corrupted duplicate spectra like arginine 174 ppm!)
    print("\n" + "=" * 100)
    print("ALL SPECTRA LEVEL (including duplicate spectra per SMILES) — MLE(|z|<=10)")
    print("=" * 100)
    for nuc, sp_df, at_df in [("1H", spec_1h_mle, atom_1h_mle), ("13C", spec_13c_mle, atom_13c_mle)]:
        summary["all_spectra_mle"][nuc] = {}
        summary["raw_atom_level_mle"][nuc] = {}
        for skey, mask_fn in [
            ("all", lambda d: np.ones(len(d), dtype=bool)),
            ("val_test", lambda d: d["split"].isin(["val", "test"]).to_numpy()),
            ("test", lambda d: (d["split"] == "test").to_numpy()),
            ("train", lambda d: (d["split"] == "train").to_numpy()),
        ]:
            sd = sp_df[mask_fn(sp_df)]
            ad = at_df[mask_fn(at_df)]
            st_s_icc = summarize_scope(sd, "p_icc")
            st_s_max = summarize_scope(sd, "p_max_sidak")
            st_a = summarize_scope(ad, "p_atom")
            summary["all_spectra_mle"][nuc][skey] = {"p_icc": st_s_icc, "p_max_sidak": st_s_max}
            summary["raw_atom_level_mle"][nuc][skey] = st_a
            print(
                f"  {nuc:<3} [{skey:<8}] specs={st_s_icc['M']:5d}: "
                f"p_icc BH@5%={st_s_icc['bh_0.05']:3d}, @10%={st_s_icc['bh_0.10']:3d}, @20%={st_s_icc['bh_0.20']:3d} | "
                f"p_max<0.01={st_s_max['lt_0.01']:3d}, <1e-3={st_s_max['lt_0.001']:2d}, BH@5%={st_s_max['bh_0.05']:2d} | "
                f"raw atoms={st_a['M']:6d}: p_atom<1e-3={st_a['lt_0.001']:3d}, BH_atom@5%={st_a['bh_0.05']:2d}"
            )

    # Quantify Train bias & OOS complementarity
    oos = mg_mle[mg_mle["split"].isin(["val", "test"])].copy()
    tr = mg_mle[mg_mle["split"] == "train"].copy()
    summary["train_bias_ratios"] = {
        "p_icc_lt_0.05_oos_vs_train_ratio": float((oos["p_icc_tot"] < 0.05).mean() / max((tr["p_icc_tot"] < 0.05).mean(), 1e-12)),
        "p_icc_lt_0.01_oos_vs_train_ratio": float((oos["p_icc_tot"] < 0.01).mean() / max((tr["p_icc_tot"] < 0.01).mean(), 1e-12)),
        "p_max_lt_0.05_oos_vs_train_ratio": float((oos["p_max_sidak"] < 0.05).mean() / max((tr["p_max_sidak"] < 0.05).mean(), 1e-12)),
        "p_max_lt_0.01_oos_vs_train_ratio": float((oos["p_max_sidak"] < 0.01).mean() / max((tr["p_max_sidak"] < 0.01).mean(), 1e-12)),
        "bh05_oos_count": int((oos["q_icc_tot_oos"] <= 0.05).sum()),
        "bh05_all_pooled_count": int((mg_mle["q_icc_tot_all"] <= 0.05).sum()),
        "bh05_train_only_count": int((tr["q_icc_tot_within_split"] <= 0.05).sum()),
    }

    # Complementarity on OOS: global (BH q_icc<=0.10 or p_icc<0.05) vs local single-atom (p_max_sidak < 0.005 / 0.01)
    m_icc_bh10 = oos["q_icc_tot_oos"] <= 0.10
    m_icc_05 = oos["p_icc_tot"] < 0.05
    m_max_005 = oos["p_max_sidak"] < 0.005
    m_max_01 = oos["p_max_sidak"] < 0.01
    summary["complementarity_oos_mle"] = {
        "M_oos": int(len(oos)),
        "bh10_icc": int(m_icc_bh10.sum()),
        "p_icc_lt_0.05": int(m_icc_05.sum()),
        "p_max_lt_0.01": int(m_max_01.sum()),
        "p_max_lt_0.005": int(m_max_005.sum()),
        "p_max_lt_0.01_missed_by_p_icc_0.05": int((m_max_01 & ~m_icc_05).sum()),
        "p_max_lt_0.005_missed_by_p_icc_0.05": int((m_max_005 & ~m_icc_05).sum()),
        "p_max_lt_0.005_missed_by_bh10_icc": int((m_max_005 & ~m_icc_bh10).sum()),
        "union_bh10_or_pmax005": int((m_icc_bh10 | m_max_005).sum()),
    }
    print("\n--- COMPLEMENTARITY ON UNBIASED OOS (Val+Test, M=16,747) ---")
    for k, v in summary["complementarity_oos_mle"].items():
        print(f"  {k}: {v}")

    # Curated candidate list of high-confidence bad molecules (BH q_icc <= 0.10 on OOS/ALL OR p_max_sidak < 0.005)
    cand_mask = (
        (mg_mle["q_icc_tot_oos"] <= 0.10)
        | (mg_mle["q_icc_tot_all"] <= 0.10)
        | (mg_mle["p_max_sidak"] < 0.005)
    )
    cands = mg_mle[cand_mask].copy()
    cands["flag_reason"] = np.where(
        ((cands["q_icc_tot_oos"] <= 0.10) | (cands["q_icc_tot_all"] <= 0.10)) & (cands["p_max_sidak"] < 0.005),
        "BOTH_global_BH10_and_atom_max",
        np.where(
            (cands["q_icc_tot_oos"] <= 0.10) | (cands["q_icc_tot_all"] <= 0.10),
            "GLOBAL_BH_FDR_q<=0.10",
            "LOCAL_atom_p_max<0.005",
        ),
    )
    cands = cands.sort_values(["p_icc_tot", "p_max_sidak"], ascending=[True, True])
    summary["n_curated_candidates"] = int(len(cands))
    summary["curated_candidates_by_reason"] = cands["flag_reason"].value_counts().to_dict()
    summary["curated_candidates_by_split"] = cands["split"].value_counts().to_dict()

    # Save top examples of both regimes into summary JSON
    top_global = oos[oos["q_icc_tot_oos"] <= 0.05].sort_values("p_icc_tot").head(10)
    top_local = oos[(oos["p_max_sidak"] < 0.005) & (oos["p_icc_tot"] >= 0.05)].sort_values("p_max_sidak").head(10)
    summary["examples_oos_global_bh05"] = [
        {
            "split": str(r["split"]), "group": str(r["group"]), "canon_smi": str(r["canon_smi"]),
            "n_tot": int(r["n_tot"]), "max_abs_z": float(r["max_abs_z_tot"]),
            "max_err_1H": None if pd.isna(r["max_abs_err_1H"]) else float(r["max_abs_err_1H"]),
            "max_err_13C": None if pd.isna(r["max_abs_err_13C"]) else float(r["max_abs_err_13C"]),
            "p_icc_tot": float(r["p_icc_tot"]), "q_icc_oos": float(r["q_icc_tot_oos"]),
            "p_max_sidak": float(r["p_max_sidak"]),
        }
        for _, r in top_global.iterrows()
    ]
    summary["examples_oos_local_missed_by_picc05"] = [
        {
            "split": str(r["split"]), "group": str(r["group"]), "canon_smi": str(r["canon_smi"]),
            "n_tot": int(r["n_tot"]), "max_abs_z": float(r["max_abs_z_tot"]),
            "max_err_1H": None if pd.isna(r["max_abs_err_1H"]) else float(r["max_abs_err_1H"]),
            "med_err_1H": None if pd.isna(r["med_abs_err_1H"]) else float(r["med_abs_err_1H"]),
            "max_err_13C": None if pd.isna(r["max_abs_err_13C"]) else float(r["max_abs_err_13C"]),
            "med_err_13C": None if pd.isna(r["med_abs_err_13C"]) else float(r["med_abs_err_13C"]),
            "p_icc_tot": float(r["p_icc_tot"]), "p_max_sidak": float(r["p_max_sidak"]),
        }
        for _, r in top_local.iterrows()
    ]

    # Save CSVs & JSON
    mol_csv = os.path.join(args.out_dir, "molecules_fdr_and_atommax.csv")
    s1h_csv = os.path.join(args.out_dir, "spectra_1H_fdr_and_atommax.csv")
    s13_csv = os.path.join(args.out_dir, "spectra_13C_fdr_and_atommax.csv")
    cand_csv = os.path.join(args.out_dir, "flagged_candidates_summary.csv")
    json_path = os.path.join(args.out_dir, "fdr_atom_summary.json")

    mg_mle.to_csv(mol_csv, index=False, float_format="%.6g")
    spec_1h_mle.to_csv(s1h_csv, index=False, float_format="%.6g")
    spec_13c_mle.to_csv(s13_csv, index=False, float_format="%.6g")
    cands.to_csv(cand_csv, index=False, float_format="%.6g")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Plots
    p1 = os.path.join(args.out_dir, "fdr_and_atommax_histograms.png")
    p2 = os.path.join(args.out_dir, "train_bias_and_bh_fdr_curves.png")
    plot_atommax_and_complementarity(mg_mle, p1)
    plot_train_bias_and_bh_curves(mg_mle, mg_free, p2)

    print("\n" + "=" * 100)
    print("SAVED ARTIFACTS:")
    for lbl, path in [
        ("Molecules CSV ", mol_csv),
        ("1H Spectra CSV", s1h_csv),
        ("13C Spectra   ", s13_csv),
        ("Candidates CSV", cand_csv),
        ("Summary JSON  ", json_path),
        ("Atom-Max PNG  ", p1),
        ("BH & Bias PNG ", p2),
    ]:
        print(f"  {lbl}: {path}")
    print("=" * 100)


if __name__ == "__main__":
    main()
