"""
Comprehensive head-to-head comparison script:
  O(N) SparseNMRMPNN (`nmr_mpnn_pytorch`)  vs  GNN v3 (`NMRshiftdb2-GNN-L1Cm/exp_50_25_25_v3`)

Computes:
  1. Full held-out test metrics for both models (both warmup and molcalib stages);
  2. Exact paired comparison on the strict intersection of canonical SMILES in the
     50/25/25 test split (`N <= 64`), including per-molecule win rate & Wilcoxon test;
  3. Large-molecule (`N > 64`) subset performance of SparseNMRMPNN (out of reach of GNN v3);
  4. CH2 diastereotopic splitting diagnostics for 1H (correlation & MAE on split CH2 pairs);
  5. Calibration, uncertainty decomposition (aleatoric vs epistemic), Student-t ECDF fit,
     Spearman rank correlation, and Kwon et al. selective-prediction rejection curves;
  6. Saves JSON report and publication-ready comparison plots to `comparison_vs_gnn_v3/`.
"""

import argparse
import glob
import json
import os
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats

from metrics import align_ch2_df_values, compute_split_metrics


def _latest_prefix(ckpt_dir: str, pattern: str) -> Optional[str]:
    files = sorted(glob.glob(os.path.join(ckpt_dir, pattern)))
    if not files:
        return None
    latest = files[-1]
    return latest[:-len(".summary.json")]


def _compute_ch2_splitting_stats(df: pd.DataFrame, std_reg: float, student_nu: float = 3.0) -> Dict[str, float]:
    """Evaluate CH2 diastereotopic splitting accuracy on active CH2 proton pairs."""
    if len(df) == 0 or "ch2_partner" not in df.columns:
        return {}
    std_real = np.maximum(df["pred_std"].to_numpy(dtype=np.float64), float(std_reg))
    y_cal = align_ch2_df_values(df, std_real, apply_cm=True, student_nu=student_nu)
    df_c = df.copy()
    df_c["y_cal"] = y_cal

    atom_idx = df_c["atom_idx"].to_numpy(dtype=np.int64)
    partner = df_c["ch2_partner"].to_numpy(dtype=np.int64)
    m_pos = df_c["m_pos"].to_numpy(dtype=np.int64)

    # Index rows by (m_pos, atom_idx)
    lookup = {(int(m), int(a)): idx for idx, (m, a) in enumerate(zip(m_pos, atom_idx))}
    pred_mu = df_c["pred_mu"].to_numpy(dtype=np.float64)

    true_d, pred_d = [], []
    split_true_d, split_pred_d = [], []
    equal_pred_d = []

    for i in range(len(df_c)):
        a, p, m = int(atom_idx[i]), int(partner[i]), int(m_pos[i])
        if p <= a:
            continue
        j = lookup.get((m, p), None)
        if j is None:
            continue
        td = abs(float(y_cal[i] - y_cal[j]))
        pd_val = abs(float(pred_mu[i] - pred_mu[j]))
        true_d.append(td)
        pred_d.append(pd_val)
        if td > 0.01:
            split_true_d.append(td)
            split_pred_d.append(pd_val)
        else:
            equal_pred_d.append(pd_val)

    if not true_d:
        return {}
    true_d = np.array(true_d)
    pred_d = np.array(pred_d)
    res = {
        "n_ch2_pairs_total": int(len(true_d)),
        "n_ch2_pairs_split_gt0p01": int(len(split_true_d)),
        "n_ch2_pairs_equal": int(len(equal_pred_d)),
        "all_delta_mae": float(np.mean(np.abs(pred_d - true_d))),
        "all_delta_pearson": float(stats.pearsonr(true_d, pred_d).statistic) if len(true_d) > 2 else np.nan,
        "all_delta_spearman": float(stats.spearmanr(true_d, pred_d).statistic) if len(true_d) > 2 else np.nan,
        "equal_pairs_mean_pred_delta": float(np.mean(equal_pred_d)) if equal_pred_d else np.nan,
    }
    if split_true_d:
        st = np.array(split_true_d)
        sp = np.array(split_pred_d)
        res.update({
            "split_true_delta_mean": float(np.mean(st)),
            "split_pred_delta_mean": float(np.mean(sp)),
            "split_delta_mae": float(np.mean(np.abs(sp - st))),
            "split_delta_pearson": float(stats.pearsonr(st, sp).statistic) if len(st) > 2 else np.nan,
            "split_delta_spearman": float(stats.spearmanr(st, sp).statistic) if len(st) > 2 else np.nan,
        })
    return res


def _per_molecule_mae_cal(df: pd.DataFrame, std_reg: float, student_nu: float = 3.0) -> pd.Series:
    """Return Series indexed by `canon_smi` with mean calibrated MAE across spectra of that molecule."""
    std_real = np.maximum(df["pred_std"].to_numpy(dtype=np.float64), float(std_reg))
    pred_mu = df["pred_mu"].to_numpy(dtype=np.float64)
    y_cal = align_ch2_df_values(df, std_real, apply_cm=True, student_nu=student_nu)
    delta = y_cal - pred_mu
    w = 1.0 / (std_real ** 2)
    gid, _ = pd.factorize(df["m_pos"].to_numpy(), sort=False)
    n_mols = int(gid.max()) + 1
    cm = np.bincount(gid, weights=delta * w, minlength=n_mols) / np.maximum(
        np.bincount(gid, weights=w, minlength=n_mols), 1e-12
    )
    abs_err_cal = np.abs(delta - cm[gid])
    tmp = pd.DataFrame({"canon_smi": df["canon_smi"].values, "abs_err_cal": abs_err_cal})
    return tmp.groupby("canon_smi")["abs_err_cal"].mean()


def compare_nucleus(
    nuc: str,
    mpnn_root: str,
    gnn_root: str,
    gnn_state: dict,
    cv7_idx_df: pd.DataFrame,
    student_nu: float = 3.0,
) -> dict:
    std_reg = 0.1 if nuc == "13C" else 0.01
    lam = 0.2 if nuc == "13C" else 5.0

    # 1. Load SparseNMRMPNN results (warmup & molcalib)
    ckpt_dir = os.path.join(mpnn_root, f"checkpoints_{nuc}")
    mpnn_w_pref = _latest_prefix(ckpt_dir, f"mpnn_{nuc}_warmup_*.summary.json")
    mpnn_mc_pref = _latest_prefix(ckpt_dir, f"mpnn_{nuc}_molcalib_*.summary.json")
    if mpnn_mc_pref is None:
        raise FileNotFoundError(f"No MPNN molcalib summary found in {ckpt_dir}")

    mpnn_w_sum = json.load(open(f"{mpnn_w_pref}.summary.json")) if mpnn_w_pref else {}
    mpnn_mc_sum = json.load(open(f"{mpnn_mc_pref}.summary.json"))
    mpnn_mc_meta = json.load(open(f"{mpnn_mc_pref}.json"))

    mpnn_test_df = pd.read_csv(f"{mpnn_mc_pref}.best_preds_test.csv")
    ds_npz = np.load(os.path.join(mpnn_root, "data", f"dataset_{nuc}_50_25_25.npz"), allow_pickle=False)
    smis_all = ds_npz["smi"]
    n_node_all = ds_npz["n_node"]
    has_3d_all = ds_npz["has_3d"]
    mpnn_test_df["canon_smi"] = smis_all[mpnn_test_df["mol_idx"].to_numpy(dtype=np.int64)]
    mpnn_test_df["n_node"] = n_node_all[mpnn_test_df["mol_idx"].to_numpy(dtype=np.int64)]
    mpnn_test_df["has_3d"] = has_3d_all[mpnn_test_df["mol_idx"].to_numpy(dtype=np.int64)]

    # 2. Load GNN v3 Round 1 (full cv7) results
    nuc_low = nuc.lower()
    gnn_w_pref = os.path.join(gnn_root, gnn_state[f"r1_{nuc_low}_w"])
    gnn_mc_pref = os.path.join(gnn_root, gnn_state[f"r1_{nuc_low}_mc"])
    gnn_mc_meta = json.load(open(f"{gnn_mc_pref}.json"))
    gnn_test_df = pd.read_csv(f"{gnn_mc_pref}.best_preds_test.csv")

    idx_sub = cv7_idx_df[(cv7_idx_df["nuc"] == nuc) & (cv7_idx_df["split"] == "test")][["m_pos", "canon_smi"]]
    mpos_to_smi = dict(zip(idx_sub["m_pos"].astype(int), idx_sub["canon_smi"].astype(str)))
    gnn_test_df["canon_smi"] = gnn_test_df["m_pos"].astype(int).map(mpos_to_smi)

    # Full test-set metrics (using identical compute_split_metrics function)
    mpnn_full_m = compute_split_metrics(
        mpnn_test_df, std_reg=std_reg, protocol="molcalib", cm_norm="L2",
        lambda_penalty=lam, ch2_perm_invariant=True, student_nu=student_nu,
    )
    gnn_full_m = compute_split_metrics(
        gnn_test_df, std_reg=std_reg, protocol="molcalib", cm_norm="L2",
        lambda_penalty=lam, ch2_perm_invariant=True, student_nu=student_nu,
    )

    # Exact paired intersection by canonical SMILES (N <= 64)
    common_smis = set(mpnn_test_df["canon_smi"].dropna()) & set(gnn_test_df["canon_smi"].dropna())
    mpnn_common_df = mpnn_test_df[mpnn_test_df["canon_smi"].isin(common_smis)].copy()
    gnn_common_df = gnn_test_df[gnn_test_df["canon_smi"].isin(common_smis)].copy()

    mpnn_common_m = compute_split_metrics(
        mpnn_common_df, std_reg=std_reg, protocol="molcalib", cm_norm="L2",
        lambda_penalty=lam, ch2_perm_invariant=True, student_nu=student_nu,
    )
    gnn_common_m = compute_split_metrics(
        gnn_common_df, std_reg=std_reg, protocol="molcalib", cm_norm="L2",
        lambda_penalty=lam, ch2_perm_invariant=True, student_nu=student_nu,
    )

    # Strict spectrum-for-spectrum matched intersection: identical (canon_smi, sorted rounded shifts)
    # Separates architecture difference from the 73 mis-indexed 13C spectra dropped by MPNN converter
    def _spec_sigs(df):
        sigs = {}
        for mpos, grp in df.groupby("m_pos"):
            smi = grp["canon_smi"].iloc[0]
            vals = tuple(sorted(round(float(v), 2) for v in grp["value"].values))
            sigs[int(mpos)] = (smi, vals)
        return sigs

    mp_sigs = _spec_sigs(mpnn_test_df)
    gn_sigs = _spec_sigs(gnn_test_df)
    exact_sigs = set(mp_sigs.values()) & set(gn_sigs.values())
    mp_exact_df = mpnn_test_df[mpnn_test_df["m_pos"].isin({k for k, v in mp_sigs.items() if v in exact_sigs})].copy()
    gn_exact_df = gnn_test_df[gnn_test_df["m_pos"].isin({k for k, v in gn_sigs.items() if v in exact_sigs})].copy()
    gn_unmatched_df = gnn_test_df[~gnn_test_df["m_pos"].isin({k for k, v in gn_sigs.items() if v in exact_sigs})].copy()

    mpnn_exact_m = compute_split_metrics(
        mp_exact_df, std_reg=std_reg, protocol="molcalib", cm_norm="L2",
        lambda_penalty=lam, ch2_perm_invariant=True, student_nu=student_nu,
    )
    gnn_exact_m = compute_split_metrics(
        gn_exact_df, std_reg=std_reg, protocol="molcalib", cm_norm="L2",
        lambda_penalty=lam, ch2_perm_invariant=True, student_nu=student_nu,
    )
    gnn_unmatched_m = (
        compute_split_metrics(
            gn_unmatched_df, std_reg=std_reg, protocol="molcalib", cm_norm="L2",
            lambda_penalty=lam, ch2_perm_invariant=True, student_nu=student_nu,
        )
        if len(gn_unmatched_df) > 0
        else {}
    )

    # Per-molecule paired win rate & Wilcoxon signed-rank test on exact spectrum-matched set
    mpnn_mol_mae = _per_molecule_mae_cal(mp_exact_df, std_reg, student_nu)
    gnn_mol_mae = _per_molecule_mae_cal(gn_exact_df, std_reg, student_nu)
    aligned = pd.DataFrame({"mpnn": mpnn_mol_mae, "gnn_v3": gnn_mol_mae}).dropna()
    diff = aligned["mpnn"] - aligned["gnn_v3"]
    wilcox = stats.wilcoxon(aligned["mpnn"], aligned["gnn_v3"]) if len(aligned) > 10 else None
    paired_stats = {
        "n_common_unique_smiles": int(len(aligned)),
        "mpnn_median_mol_mae_cal": float(aligned["mpnn"].median()),
        "gnn_v3_median_mol_mae_cal": float(aligned["gnn_v3"].median()),
        "mpnn_win_rate_pct": float(100.0 * (diff < 0).mean()),
        "gnn_v3_win_rate_pct": float(100.0 * (diff > 0).mean()),
        "median_diff_mpnn_minus_gnn": float(diff.median()),
        "mean_diff_mpnn_minus_gnn": float(diff.mean()),
        "wilcoxon_pvalue": float(wilcox.pvalue) if wilcox is not None else np.nan,
    }

    # Large molecules (N > 64) — unique to SparseNMRMPNN!
    mpnn_large_df = mpnn_test_df[mpnn_test_df["n_node"] > 64].copy()
    mpnn_large_m = (
        compute_split_metrics(
            mpnn_large_df, std_reg=std_reg, protocol="molcalib", cm_norm="L2",
            lambda_penalty=lam, ch2_perm_invariant=True, student_nu=student_nu,
        )
        if len(mpnn_large_df) > 0
        else {}
    )

    # CH2 diastereotopic diagnostics (for 1H)
    ch2_stats = {}
    if nuc == "1H":
        ch2_stats = {
            "mpnn_full": _compute_ch2_splitting_stats(mpnn_test_df, std_reg, student_nu),
            "mpnn_common": _compute_ch2_splitting_stats(mpnn_common_df, std_reg, student_nu),
            "gnn_v3_common": _compute_ch2_splitting_stats(gnn_common_df, std_reg, student_nu),
        }

    return {
        "nucleus": nuc,
        "mpnn": {
            "warmup_prefix": mpnn_w_pref,
            "molcalib_prefix": mpnn_mc_pref,
            "n_params": mpnn_mc_meta.get("n_params"),
            "warmup_epochs": mpnn_w_sum.get("epochs_run"),
            "warmup_best_ep": mpnn_w_sum.get("best_epoch"),
            "warmup_min": mpnn_w_sum.get("elapsed_min"),
            "molcalib_epochs": mpnn_mc_sum.get("epochs_run"),
            "molcalib_best_ep": mpnn_mc_sum.get("best_epoch"),
            "molcalib_min": mpnn_mc_sum.get("elapsed_min"),
            "total_min": round((mpnn_w_sum.get("elapsed_min", 0.0) or 0.0) + (mpnn_mc_sum.get("elapsed_min", 0.0) or 0.0), 2),
            "warmup_stop_reason": mpnn_w_sum.get("stop_reason"),
            "molcalib_stop_reason": mpnn_mc_sum.get("stop_reason"),
            "full_test": mpnn_full_m,
            "common_test": mpnn_common_m,
            "exact_matched_test": mpnn_exact_m,
            "large_n_gt64_test": mpnn_large_m,
        },
        "gnn_v3_r1": {
            "warmup_prefix": gnn_w_pref,
            "molcalib_prefix": gnn_mc_pref,
            "total_min": gnn_state.get(f"r1_{nuc_low}_min"),
            "net_params": gnn_mc_meta.get("net_params"),
            "full_test": gnn_full_m,
            "common_test": gnn_common_m,
            "exact_matched_test": gnn_exact_m,
            "unmatched_test": gnn_unmatched_m,
        },
        "paired_common": paired_stats,
        "ch2_splitting": ch2_stats,
        "_aligned_mol_mae": aligned,
    }


def make_comparison_plot(results: Dict[str, dict], out_png: str):
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    for row_i, nuc in enumerate(["1H", "13C"]):
        if nuc not in results:
            continue
        r = results[nuc]
        m_c = r["mpnn"]["exact_matched_test"]
        g_c = r["gnn_v3_r1"]["exact_matched_test"]
        aligned = r["_aligned_mol_mae"]

        # Col 0: MAE_raw, MAE_cal, RMSE_cal bars
        ax = axes[row_i, 0]
        labels = ["MAE_raw", "MAE_cal", "RMSE_cal"]
        x = np.arange(len(labels))
        w = 0.35
        mv = [m_c["mae"], m_c["mae_cal"], m_c["rmse_cal"]]
        gv = [g_c["mae"], g_c["mae_cal"], g_c["rmse_cal"]]
        ax.bar(x - w / 2, gv, w, label="GNN v3 (PolyGNN)", color="#4C72B0")
        ax.bar(x + w / 2, mv, w, label="SparseNMRMPNN (O(N))", color="#DD8452")
        for xi, (g_val, m_val) in enumerate(zip(gv, mv)):
            ax.text(xi - w / 2, g_val, f"{g_val:.3f}", ha="center", va="bottom", fontsize=8)
            ax.text(xi + w / 2, m_val, f"{m_val:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Error [ppm]")
        ax.set_title(f"{nuc}: Common Test Set (N={r['paired_common']['n_common_unique_smiles']} mols)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

        # Col 1: Selective Prediction Rejection Curve (0/5/20/50%)
        ax = axes[row_i, 1]
        rates = [0, 5, 20, 50]
        m_rej = [m_c[f"mae_rej{rt:02d}"] for rt in rates]
        g_rej = [g_c[f"mae_rej{rt:02d}"] for rt in rates]
        ax.plot(rates, g_rej, "o-", lw=2, color="#4C72B0", label=f"GNN v3 (rho={g_c['spearman_cal']:.3f})")
        ax.plot(rates, m_rej, "s-", lw=2, color="#DD8452", label=f"SparseNMRMPNN (rho={m_c['spearman_cal']:.3f})")
        ax.set_xlabel("Uncertainty Rejection Rate (%)")
        ax.set_ylabel("MAE_raw [ppm]")
        ax.set_title(f"{nuc}: Uncertainty Rejection Curve")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

        # Col 2: Paired per-molecule MAE_cal scatter
        ax = axes[row_i, 2]
        cap = np.percentile(np.concatenate([aligned["gnn_v3"].values, aligned["mpnn"].values]), 98)
        ax.scatter(aligned["gnn_v3"], aligned["mpnn"], s=6, alpha=0.25, color="#55A868")
        ax.plot([0, cap], [0, cap], "r--", lw=1.5)
        ax.set_xlim(0, cap)
        ax.set_ylim(0, cap)
        ax.set_xlabel("GNN v3 mol MAE_cal [ppm]")
        ax.set_ylabel("SparseNMRMPNN mol MAE_cal [ppm]")
        ax.set_title(
            f"{nuc}: Per-Mol Paired MAE_cal\n"
            f"(MPNN wins {r['paired_common']['mpnn_win_rate_pct']:.1f}% of mols)"
        )
        ax.grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    default_gnn = os.path.abspath(os.path.join(root, "..", "NMRshiftdb2-GNN-L1Cm"))

    parser = argparse.ArgumentParser(description="Compare SparseNMRMPNN vs GNN v3 (exp_50_25_25_v3)")
    parser.add_argument("--gnn_root", type=str, default=default_gnn)
    parser.add_argument("--out_dir", type=str, default=os.path.join(root, "comparison_vs_gnn_v3"))
    args = parser.parse_args()

    gnn_state = json.load(open(os.path.join(args.gnn_root, "exp_50_25_25_v3", "state.json")))
    cv7_idx_df = pd.read_csv(os.path.join(args.gnn_root, "exp_50_25_25_v3", "cv7_mol_index.csv"))

    results = {}
    for nuc in ["1H", "13C"]:
        ckpt_dir = os.path.join(root, f"checkpoints_{nuc}")
        if _latest_prefix(ckpt_dir, f"mpnn_{nuc}_molcalib_*.summary.json") is not None:
            results[nuc] = compare_nucleus(nuc, root, args.gnn_root, gnn_state, cv7_idx_df, student_nu=3.0)

    os.makedirs(args.out_dir, exist_ok=True)
    if results:
        make_comparison_plot(results, os.path.join(args.out_dir, "mpnn_vs_gnn_v3_summary.png"))

    serializable = {}
    for nuc, r in results.items():
        r_copy = {k: v for k, v in r.items() if not k.startswith("_")}
        serializable[nuc] = r_copy

    out_json = os.path.join(args.out_dir, "comparison_summary.json")
    with open(out_json, "w") as f:
        json.dump(serializable, f, indent=2)

    print(f"Saved comparison report to {out_json}\n")
    for nuc, r in serializable.items():
        print("=" * 84)
        print(f"NUCLEUS: {nuc} | COMMON PAIRED TEST SET ({r['paired_common']['n_common_unique_smiles']} unique SMILES)")
        print("=" * 84)
        for label, d in [("GNN v3 (R1 ALL)   ", r["gnn_v3_r1"]["full_test"]),
                         ("GNN v3 (EXACT)    ", r["gnn_v3_r1"]["exact_matched_test"]),
                         ("MPNN   (EXACT)    ", r["mpnn"]["exact_matched_test"]),
                         ("MPNN   (ALL test) ", r["mpnn"]["full_test"]),
                         ("MPNN   (N > 64)   ", r["mpnn"]["large_n_gt64_test"]),
                         ("GNN v3 (UNMATCHED)", r["gnn_v3_r1"]["unmatched_test"])]:
            if not d:
                continue
            print(
                f"  {label}: n_mols={d['n_mols']:4d}, n_at={d['n_atoms']:6d} | "
                f"MAE={d['mae']:.4f}, MAE_cal={d['mae_cal']:.4f}, RMSE_cal={d['rmse_cal']:.4f} | "
                f"NLL_t={d['nll_cal_t']:.4f}, NLL_g={d['nll_cal_gauss']:.4f} | "
                f"sig={d['std_mean']:.4f} (alea={d.get('std_alea_mean',0):.4f}, epi={d.get('std_epi_mean',0):.4f}) | "
                f"cov68c={100*d['cov68_cal']:.1f}%, cov95c={100*d['cov95_cal']:.1f}% | "
                f"rho={d['spearman_cal']:.4f}, nu={d['nu_cal']:.2f} | "
                f"rej={d['mae_rej00']:.3f}/{d['mae_rej05']:.3f}/{d['mae_rej20']:.3f}/{d['mae_rej50']:.3f}"
            )
        p = r["paired_common"]
        print(
            f"  PAIRED WIN RATE: MPNN wins {p['mpnn_win_rate_pct']:.1f}% vs GNN v3 {p['gnn_v3_win_rate_pct']:.1f}% "
            f"(median mol MAE_cal: MPNN={p['mpnn_median_mol_mae_cal']:.4f} vs GNN={p['gnn_v3_median_mol_mae_cal']:.4f}, "
            f"Wilcoxon p={p['wilcoxon_pvalue']:.3e})"
        )
        print(
            f"  TIME (min): MPNN={r['mpnn']['total_min']} min "
            f"(w={r['mpnn']['warmup_epochs']}ep/{r['mpnn']['warmup_min']}m + mc={r['mpnn']['molcalib_epochs']}ep/{r['mpnn']['molcalib_min']}m) "
            f"vs GNN v3={r['gnn_v3_r1']['total_min']} min"
        )
        if r["ch2_splitting"]:
            print("  CH2 SPLITTING:", json.dumps(r["ch2_splitting"], indent=4))


if __name__ == "__main__":
    main()
