"""
Post-training evaluation & audit for SparseNMRMPNN Round 2 (cleaned dataset):
  1. Evaluates the best Round 2 `molcalib` 1H and 13C models back on the FULL
     unmasked 50/25/25 datasets (`data/dataset_{1H,13C}_50_25_25.npz`), saving
     `round2_clean/r2_on_full_{1H,13C}_{train,val,test}.csv`.
  2. Computes full atom-level, molecule-calibrated, uncertainty, and Student-t
     metrics comparing:
       - MPNN Round 1 (full)
       - MPNN Round 2 (on cleaned test/val/train)
       - MPNN Round 2 (returned to full unmasked test/val/train)
       - GNN v3 Round 1 & Round 2 (from `NMRshiftdb2-GNN-L1Cm/exp_50_25_25_v3`,
         read-only) — including exact spectrum-matched overlap on full Test!
  3. Runs Round 2 statistical consistency tests (`MLE |z| <= 10`, clean-null and
     full-null) on all 33,388 unique molecules & 46,623 spectra, quantifying
     Round 1 -> Round 2 mask stability (persistent, recovered, new-fail, Jaccard,
     retention %) and `|z| > 10` gross-outlier tracking.
  4. Saves JSON summary and a publication-grade Round 1 vs Round 2 vs GNN v3 plot.
"""

import argparse
import glob
import json
import os
import re
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
from torch.utils.data import DataLoader

from dataset import load_3way_datasets
from metrics import compute_split_metrics
from model import SparseNMRMPNN
from nmr_consistency_test import compute_icc_oneway, gamma_nll_pvalue_vec, load_mpnn_nucleus_predictions
from nmr_fdr_and_atom_tests import (
    add_scope_fdr_columns,
    build_atom_and_spectrum_tables,
    build_unique_molecule_table,
    calibrate_mle_null_on_val,
    summarize_scope,
)
from run_code import run_epoch
from util import collate_sparse_graphs


def find_latest_molcalib_prefix(ckpt_dir: str, nuc: str) -> str:
    matches = sorted(
        glob.glob(os.path.join(ckpt_dir, f"mpnn_{nuc}*_molcalib_*.best.state")),
        key=os.path.getmtime,
    )
    if not matches:
        raise FileNotFoundError(f"No molcalib .best.state found in {ckpt_dir} for {nuc}")
    return re.sub(r"\.best\.state$", "", matches[-1])


def eval_ckpt_on_full_npz(
    prefix: str, nuc: str, full_npz: str, out_prefix: str, batch_size: int = 64, device_str: str = "cuda"
) -> Dict[str, Dict]:
    """Run inference of a trained SparseNMRMPNN checkpoint on all splits of `full_npz`."""
    with open(f"{prefix}.json") as f:
        meta = json.load(f)

    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    net = SparseNMRMPNN(**meta["net_params"]).to(device)
    sd = torch.load(f"{prefix}.best.state", map_location=device, weights_only=True)
    net.load_state_dict(sd, strict=True)
    net.eval()

    ds_train, ds_val, ds_test, _ = load_3way_datasets(
        full_npz,
        min_signals=meta["args"].get("min_signals", 5),
        sym_weight=bool(meta.get("sym_weight", False)),
        include_me_pairs=bool(meta.get("diastereo_me_pairs", False)),
        return_perm_buckets=bool(meta.get("tier2_perm_enabled", False)),
    )
    min_std_ppm = meta["net_params"]["min_var"] ** 0.5
    cm_norm = meta.get("cm_norm", "L2")
    lam = float(meta.get("lambda_penalty", 0.2 if nuc == "13C" else 5.0))
    ch2_perm = bool(meta.get("ch2_perm_invariant", True))
    student_nu = meta.get("student_nu", 3.0)

    metrics_by_split = {}
    for sp_name, ds in [("train", ds_train), ("val", ds_val), ("test", ds_test)]:
        dl = DataLoader(
            ds, batch_size=batch_size, shuffle=False,
            collate_fn=collate_sparse_graphs, pin_memory=(device.type == "cuda"), num_workers=4,
        )
        with torch.no_grad():
            res = run_epoch(
                net, optimizer=None, criterion=None, dl=dl, device=device,
                pred_only=True, return_df=True, nucleus=nuc, desc=f"eval_full_{nuc}_{sp_name}",
                progress_bar=False,
            )
        df = res["pred_df"]
        csv_path = f"{out_prefix}.best_preds_{sp_name}.csv"
        df.to_csv(csv_path, index=False)
        m = compute_split_metrics(
            df, std_reg=min_std_ppm, protocol="molcalib", cm_norm=cm_norm,
            lambda_penalty=lam, ch2_perm_invariant=ch2_perm, student_nu=student_nu,
        )
        metrics_by_split[sp_name] = m
        print(
            f"  [R2 on FULL | {nuc:<3} | {sp_name:<5}] M={m['n_mols']:5d}, "
            f"MAE_raw={m['mae']:.4f}, MAE_cal={m['mae_cal']:.4f}, RMSE_cal={m['rmse_cal']:.4f}, "
            f"NLL_t={m['nll_cal_t']:.4f}, Spearman={m['spearman_cal']:.4f}, nu_cal={m['nu_cal']:.2f}",
            flush=True,
        )
    return metrics_by_split


def compute_mask_stability(
    r1_df: pd.DataFrame, r2_df: pd.DataFrame, r1_col: str, r2_col: str
) -> Dict:
    """Compare Round 1 vs Round 2 binary masks across all/train/val/test and 1H_only/13C_only/BOTH/TOTAL."""
    ov = pd.merge(
        r1_df[["split", "canon_smi", "group", r1_col]].rename(columns={r1_col: "m1"}),
        r2_df[["split", "canon_smi", r2_col]].rename(columns={r2_col: "m2"}),
        on=["split", "canon_smi"],
        how="inner",
    )
    out: Dict = {}
    for sp_k, mask in [
        ("all", np.ones(len(ov), dtype=bool)),
        ("val_test", ov["split"].isin(["val", "test"]).to_numpy()),
        ("test", (ov["split"] == "test").to_numpy()),
        ("val", (ov["split"] == "val").to_numpy()),
        ("train", (ov["split"] == "train").to_numpy()),
    ]:
        sub_sp = ov[mask]
        out[sp_k] = {}
        for grp in ["1H_only", "13C_only", "BOTH", "TOTAL"]:
            g = sub_sp if grp == "TOTAL" else sub_sp[sub_sp["group"] == grp]
            m1 = g["m1"].astype(bool).to_numpy()
            m2 = g["m2"].astype(bool).to_numpy()
            both = int((m1 & m2).sum())
            rec = int((m1 & ~m2).sum())
            newf = int((~m1 & m2).sum())
            union = int((m1 | m2).sum())
            out[sp_k][grp] = {
                "M": int(len(g)),
                "M1": int(m1.sum()),
                "M2": int(m2.sum()),
                "persistent_both": both,
                "recovered_M1_only": rec,
                "new_fail_M2_only": newf,
                "always_passed": int((~m1 & ~m2).sum()),
                "jaccard": float(both / union) if union > 0 else np.nan,
                "retention_pct": float(both / max(int(m1.sum()), 1) * 100.0),
            }
    return out


def plot_round1_vs_round2(summary: Dict, r2_mol_clean_null: pd.DataFrame, out_path: str):
    """2x3 summary figure: Round 1 vs Round 2 vs GNN v3 R2 metrics, mask stability, and R2 p_icc histograms."""
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.0, "axes.labelsize": 10.0})
    fig, axes = plt.subplots(2, 3, figsize=(17.8, 9.8), dpi=180)

    # Row 1, Panel 1: 1H Test metrics (MAE_cal, RMSE_cal, NLL_t shifted)
    # Row 1, Panel 2: 13C Test metrics
    for ci, (nuc, y_lbl) in enumerate([("1H", "ppm"), ("13C", "ppm")]):
        ax = axes[0, ci]
        r1 = summary["metrics"][nuc]["r1_full"]["test"]
        r2_c = summary["metrics"][nuc]["r2_clean"]["test"]
        r2_f = summary["metrics"][nuc]["r2_on_full"]["test"]
        gnn_r2_c = summary.get("gnn_v3_reference", {}).get("round2_clean", {}).get(nuc, {}).get("test", {})
        gnn_r2_f = summary.get("gnn_v3_reference", {}).get("round2_full_returned", {}).get(nuc, {}).get("test", {})

        cats = ["MAE_raw", "MAE_cal", "RMSE_cal"]
        x = np.arange(len(cats))
        series = [
            ("MPNN R1 (full)", [r1["mae"], r1["mae_cal"], r1["rmse_cal"]], "#94a3b8"),
            ("MPNN R2 (on full)", [r2_f["mae"], r2_f["mae_cal"], r2_f["rmse_cal"]], "#2563eb"),
            ("MPNN R2 (clean)", [r2_c["mae"], r2_c["mae_cal"], r2_c["rmse_cal"]], "#059669"),
        ]
        if gnn_r2_f:
            series.append(("GNN v3 R2 (full)", [gnn_r2_f["mae_raw"], gnn_r2_f["mae_cal"], gnn_r2_f["rmse_cal"]], "#f59e0b"))
        if gnn_r2_c:
            series.append(("GNN v3 R2 (clean)", [gnn_r2_c["mae_raw"], gnn_r2_c["mae_cal"], gnn_r2_c["rmse_cal"]], "#dc2626"))

        w = 0.80 / len(series)
        for si, (lbl, vals, col) in enumerate(series):
            off = (si - (len(series) - 1) / 2.0) * w
            bars = ax.bar(x + off, vals, width=w * 0.92, color=col, alpha=0.86, label=lbl)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}" if nuc == "1H" else f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7.2, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(cats)
        ax.set_ylabel(f"Ошибка ({y_lbl})")
        ax.set_ylim(0, max(v for _, vals, _ in series for v in vals) * 1.28)
        ax.set_title(f"{nuc} Test: MPNN R1 vs R2 vs GNN v3 R2", fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    # Row 1, Panel 3: Mask stability (R1 -> R2 clean null) by group
    ax = axes[0, 2]
    stab = summary["mask_stability_r2_clean_null"]["all"]
    grps = ["1H_only", "13C_only", "BOTH", "TOTAL"]
    x = np.arange(len(grps))
    pers = [stab[g]["persistent_both"] for g in grps]
    rec = [stab[g]["recovered_M1_only"] for g in grps]
    newf = [stab[g]["new_fail_M2_only"] for g in grps]
    ax.bar(x - 0.25, pers, width=0.24, color="#dc2626", alpha=0.88, label="Устойчиво плохие (R1∩R2)")
    ax.bar(x, rec, width=0.24, color="#10b981", alpha=0.85, label="Восстановились (только R1)")
    ax.bar(x + 0.25, newf, width=0.24, color="#f59e0b", alpha=0.85, label="Новые выбросы (только R2)")
    for i, g in enumerate(grps):
        ax.text(i, max(pers[i], rec[i], newf[i]) * 1.04 + 12,
                f"Ret={stab[g]['retention_pct']:.0f}%\nJ={stab[g]['jaccard']:.2f}",
                ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(grps)
    ax.set_ylabel("Число уникальных молекул")
    ax.set_ylim(0, max(pers + rec + newf) * 1.25)
    ax.set_title("Стабильность маски R1 → R2 (clean null, ALL)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

    # Row 2: R2 (on full, clean null) p_icc histograms for 1H_only, 13C_only, BOTH
    bins = np.linspace(0.0, 1.0, 41)
    bw = bins[1] - bins[0]
    centers = 0.5 * (bins[:-1] + bins[1:])
    fail_b = bins[1:] <= 0.05 + 1e-12
    pass_b = ~fail_b
    for ci, (gkey, glbl, col) in enumerate([("1H_only", "1H only", "#2563eb"), ("13C_only", "13C only", "#059669"), ("BOTH", "BOTH (1H+13C)", "#7c3aed")]):
        ax = axes[1, ci]
        sub = r2_mol_clean_null[r2_mol_clean_null["group"] == gkey]
        te = sub[sub["split"] == "test"]
        p_all = sub["p_icc_tot"].to_numpy()
        p_te = te["p_icc_tot"].to_numpy()
        d_all, _ = np.histogram(p_all, bins=bins, density=True)
        d_te, _ = np.histogram(p_te, bins=bins, density=True)

        ax.bar(centers[pass_b], d_all[pass_b], width=bw * 0.94, color=col, alpha=0.55, edgecolor="white", lw=0.4, label=f"Все (M={len(p_all):,})")
        ax.bar(centers[fail_b], d_all[fail_b], width=bw * 0.94, color="#dc2626", alpha=0.85, edgecolor="white", lw=0.4, label="p_icc < 0.05")
        ax.step(bins[:-1], d_te, where="post", color="#111827", lw=1.8, label=f"Test 25% (M={len(p_te):,})")
        ax.plot([bins[-2], bins[-1]], [d_te[-1], d_te[-1]], color="#111827", lw=1.8)
        ax.axhline(1.0, color="#1f2937", ls=":", lw=1.2)
        ax.axvline(0.05, color="#dc2626", ls="--", lw=1.3)

        txt = (
            f"All <0.05: {(p_all<0.05).sum():,} ({(p_all<0.05).mean()*100:.2f}%)\n"
            f"Test <0.05: {(p_te<0.05).sum():,} ({(p_te<0.05).mean()*100:.2f}%)\n"
            f"OOS BH@5%: {int((sub['q_icc_tot_oos']<=0.05).sum())}"
        )
        ax.text(0.97, 0.96, txt, transform=ax.transAxes, ha="right", va="top", fontsize=8.2,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#d1d5db", alpha=0.94))
        ax.set_title(f"Round 2 (clean null): {glbl} — $p_{{\\mathrm{{ICC}}}}$", fontweight="bold")
        ax.set_xlabel("$p_{\\mathrm{ICC}}$ (возврат R2 на полную БД)")
        if ci == 0:
            ax.set_ylabel("Плотность вероятности")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, max(float(d_all.max()), float(d_te.max()), 1.5) * 1.35)
        ax.grid(alpha=0.22)
        ax.legend(loc="upper left", bbox_to_anchor=(0.06, 0.98), fontsize=7.6, framealpha=0.93)

    fig.suptitle(
        "SparseNMRMPNN Round 2 (очищенная выборка MLE |z|≤10 + p_max): метрики, стабильность маски и p-value",
        fontsize=13.0, fontweight="bold", y=0.992,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.965])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Round 2 SparseNMRMPNN back on full 50/25/25 database")
    parser.add_argument("--r1-ckpt-1h", default="checkpoints_1H")
    parser.add_argument("--r1-ckpt-13c", default="checkpoints_13C")
    parser.add_argument("--r2-ckpt-1h", default="checkpoints_1H_r2")
    parser.add_argument("--r2-ckpt-13c", default="checkpoints_13C_r2")
    parser.add_argument("--out-dir", default="round2_clean")
    parser.add_argument(
        "--gnn-v3-dir",
        default="/home/maxim/Article/Yamp_Henlea/Peak300_Article-2/NMRshiftdb2-GNN-L1Cm/exp_50_25_25_v3",
    )
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    r1_p1h = find_latest_molcalib_prefix(args.r1_ckpt_1h, "1H")
    r1_p13 = find_latest_molcalib_prefix(args.r1_ckpt_13c, "13C")
    r2_p1h = find_latest_molcalib_prefix(args.r2_ckpt_1h, "1H")
    r2_p13 = find_latest_molcalib_prefix(args.r2_ckpt_13c, "13C")
    print(f"R1 1H : {r1_p1h}\nR1 13C: {r1_p13}\nR2 1H : {r2_p1h}\nR2 13C: {r2_p13}", flush=True)

    # 1. Evaluate R2 checkpoints on FULL unmasked datasets
    print("\n" + "=" * 96)
    print("EVALUATING ROUND 2 MODELS ON FULL UNMASKED 50/25/25 DATASETS")
    print("=" * 96, flush=True)
    r2_full_p1h = os.path.join(args.out_dir, "r2_on_full_1H")
    r2_full_p13 = os.path.join(args.out_dir, "r2_on_full_13C")
    m_r2_full_1h = eval_ckpt_on_full_npz(r2_p1h, "1H", "data/dataset_1H_50_25_25.npz", r2_full_p1h)
    m_r2_full_13c = eval_ckpt_on_full_npz(r2_p13, "13C", "data/dataset_13C_50_25_25.npz", r2_full_p13)

    # Load R1 full & R2 clean summaries directly from their saved .summary.json
    def _load_summary(pref):
        with open(f"{pref}.summary.json") as f:
            return json.load(f)

    s_r1_1h = _load_summary(r1_p1h)
    s_r1_13c = _load_summary(r1_p13)
    s_r2_1h = _load_summary(r2_p1h)
    s_r2_13c = _load_summary(r2_p13)

    # Compute exact R1 full metrics on val/test & R2 clean metrics on val/test
    def _eval_saved_csvs(pref, npz_path, nuc):
        with open(f"{pref}.json") as f:
            meta = json.load(f)
        out = {}
        for sp in ["train", "val", "test"]:
            df = pd.read_csv(f"{pref}.best_preds_{sp}.csv")
            out[sp] = compute_split_metrics(
                df, std_reg=meta["net_params"]["min_var"] ** 0.5, protocol="molcalib",
                cm_norm=meta.get("cm_norm", "L2"),
                lambda_penalty=float(meta.get("lambda_penalty", 0.2 if nuc == "13C" else 5.0)),
                ch2_perm_invariant=bool(meta.get("ch2_perm_invariant", True)),
                student_nu=meta.get("student_nu", 3.0),
            )
        return out

    m_r1_1h = _eval_saved_csvs(r1_p1h, "data/dataset_1H_50_25_25.npz", "1H")
    m_r1_13c = _eval_saved_csvs(r1_p13, "data/dataset_13C_50_25_25.npz", "13C")
    m_r2_clean_1h = _eval_saved_csvs(r2_p1h, "data/dataset_1H_50_25_25_r2clean.npz", "1H")
    m_r2_clean_13c = _eval_saved_csvs(r2_p13, "data/dataset_13C_50_25_25_r2clean.npz", "13C")

    # 2. Load R2 predictions on FULL and CLEAN for statistical consistency tests
    df_r2_full_1h = load_mpnn_nucleus_predictions("1H", r2_full_p1h, "data/dataset_1H_50_25_25.npz", student_nu_ch2=3.0)
    df_r2_full_13c = load_mpnn_nucleus_predictions("13C", r2_full_p13, "data/dataset_13C_50_25_25.npz", student_nu_ch2=3.0)
    df_r2_clean_1h = load_mpnn_nucleus_predictions("1H", r2_p1h, "data/dataset_1H_50_25_25_r2clean.npz", student_nu_ch2=3.0)
    df_r2_clean_13c = load_mpnn_nucleus_predictions("13C", r2_p13, "data/dataset_13C_50_25_25_r2clean.npz", student_nu_ch2=3.0)

    # Calibrate BOTH clean-null (on R2 clean Val) and full-null (on R2 full Val)
    null_clean = calibrate_mle_null_on_val(df_r2_clean_1h, df_r2_clean_13c, trim_abs=10.0)
    null_full = calibrate_mle_null_on_val(df_r2_full_1h, df_r2_full_13c, trim_abs=10.0)

    r1_mol = pd.read_csv(os.path.join(args.out_dir, "round1_mask_molecules.csv"))
    r1_s1h = pd.read_csv(os.path.join(args.out_dir, "round1_mask_spectra_1H.csv"))
    r1_s13 = pd.read_csv(os.path.join(args.out_dir, "round1_mask_spectra_13C.csv"))

    r2_tables = {}
    for null_name, null_p in [("clean_null", null_clean), ("full_null", null_full)]:
        _, sp1h = build_atom_and_spectrum_tables(df_r2_full_1h, null_p["1H"], f"r2_{null_name}")
        _, sp13 = build_atom_and_spectrum_tables(df_r2_full_13c, null_p["13C"], f"r2_{null_name}")
        mg = build_unique_molecule_table(sp1h, sp13, null_p)
        mg = add_scope_fdr_columns(mg, ["p_icc_tot", "p_max_sidak"])
        mg["r2_masked_icc"] = mg["p_icc_tot"] < 0.05
        mg["r2_masked_combined"] = (mg["p_icc_tot"] < 0.05) | (mg["p_max_sidak"] < 0.005)
        mg.to_csv(os.path.join(args.out_dir, f"round2_molecules_{null_name}.csv"), index=False, float_format="%.6g")
        sp1h.to_csv(os.path.join(args.out_dir, f"round2_spectra_1H_{null_name}.csv"), index=False, float_format="%.6g")
        sp13.to_csv(os.path.join(args.out_dir, f"round2_spectra_13C_{null_name}.csv"), index=False, float_format="%.6g")
        r2_tables[null_name] = (mg, sp1h, sp13)

    # 3. Mask stability (combined rule AND pure p_icc<0.05)
    stab_clean = compute_mask_stability(r1_mol, r2_tables["clean_null"][0], "r1_masked", "r2_masked_combined")
    stab_full = compute_mask_stability(r1_mol, r2_tables["full_null"][0], "r1_masked", "r2_masked_combined")
    stab_clean_icc = compute_mask_stability(r1_mol, r2_tables["clean_null"][0], "r1_mask_icc", "r2_masked_icc")

    # 4. Gross outliers |z| > 10 tracking (exact parity with GNN v3)
    gross_tracking = {}
    for nuc, r1_sp, r2_c_sp, r2_f_sp in [
        ("1H", r1_s1h, r2_tables["clean_null"][1], r2_tables["full_null"][1]),
        ("13C", r1_s13, r2_tables["clean_null"][2], r2_tables["full_null"][2]),
    ]:
        bad_c = set(r2_tables["clean_null"][0].loc[r2_tables["clean_null"][0]["r2_masked_combined"], "canon_smi"])
        bad_f = set(r2_tables["full_null"][0].loc[r2_tables["full_null"][0]["r2_masked_combined"], "canon_smi"])
        m2_c = (r2_c_sp["p_icc"] < 0.05) | (r2_c_sp["p_max_sidak"] < 0.005) | r2_c_sp["canon_smi"].isin(bad_c)
        m2_f = (r2_f_sp["p_icc"] < 0.05) | (r2_f_sp["p_max_sidak"] < 0.005) | r2_f_sp["canon_smi"].isin(bad_f)

        ov = pd.merge(
            r1_sp[["mol_idx", "max_abs_z", "r1_masked"]],
            pd.DataFrame({"mol_idx": r2_c_sp["mol_idx"], "r2_max_z": r2_c_sp["max_abs_z"], "m2_c": m2_c, "m2_f": m2_f}),
            on="mol_idx", how="inner",
        )
        g1 = ov["max_abs_z"] > 10.0
        g2 = ov["r2_max_z"] > 10.0
        gross_tracking[nuc] = {
            "r1_gross_spectra_gt10": int(g1.sum()),
            "caught_by_M1": int((g1 & ov["r1_masked"]).sum()),
            "caught_by_M2_clean_null": int((g1 & ov["m2_c"]).sum()),
            "caught_by_M2_full_null": int((g1 & ov["m2_f"]).sum()),
            "r2_gross_spectra_gt10": int(g2.sum()),
            "r2_gross_caught_by_M2_clean_null": int((g2 & ov["m2_c"]).sum()),
            "r2_gross_caught_by_M2_full_null": int((g2 & ov["m2_f"]).sum()),
        }

    # 5. Load GNN v3 reference summary (read-only) if present
    gnn_ref = {}
    gnn_sum_path = os.path.join(args.gnn_v3_dir, "experiment_summary.json")
    if os.path.exists(gnn_sum_path):
        with open(gnn_sum_path) as f:
            gs = json.load(f)
        gnn_ref = {
            "round1": gs.get("round1", {}),
            "round2_clean": gs.get("round2_clean", {}),
            "round2_full_returned": gs.get("round2_full_returned", {}),
            "mask_comparison_r2_clean_null": gs.get("mask_comparison_r2_clean_null", {}),
            "gross_outliers_gt10_tracking": gs.get("gross_outliers_gt10_tracking", {}),
        }

    # 6. Exact spectrum-matched overlap on FULL test vs GNN v3 R2 (r2_on_full_cv7_*_test.csv)
    matched_vs_gnn_r2 = {}
    for nuc, r2_full_pref in [("1H", r2_full_p1h), ("13C", r2_full_p13)]:
        gnn_csv = os.path.join(args.gnn_v3_dir, f"r2_on_full_cv7_{nuc}_test.csv")
        gnn_idx_csv = os.path.join(args.gnn_v3_dir, "cv7_mol_index.csv")
        if os.path.exists(gnn_csv) and os.path.exists(gnn_idx_csv):
            gdf = pd.read_csv(gnn_csv)
            gidx = pd.read_csv(gnn_idx_csv)
            gidx = gidx[(gidx["nuc"] == nuc) & (gidx["split"] == "test")][["m_pos", "canon_smi"]]
            gdf = gdf.merge(gidx, on="m_pos", how="left")

            mdf = pd.read_csv(f"{r2_full_pref}.best_preds_test.csv")
            npz = np.load(f"data/dataset_{nuc}_50_25_25.npz", allow_pickle=True)
            mdf["canon_smi"] = npz["smi"][mdf["mol_idx"].to_numpy(dtype=np.int64)]

            common_smis = set(gdf["canon_smi"].dropna().unique()) & set(mdf["canon_smi"].dropna().unique())
            gdf_c = gdf[gdf["canon_smi"].isin(common_smis)].copy()
            mdf_c = mdf[mdf["canon_smi"].isin(common_smis)].copy()
            min_std = 0.01 if nuc == "1H" else 0.1
            matched_vs_gnn_r2[nuc] = {
                "common_unique_smiles": int(len(common_smis)),
                "mpnn_r2": compute_split_metrics(mdf_c, std_reg=min_std, protocol="molcalib", student_nu=3.0),
                "gnn_v3_r2": compute_split_metrics(gdf_c, std_reg=min_std, protocol="molcalib", student_nu=3.0),
            }

    summary = {
        "checkpoints": {"r1_1h": r1_p1h, "r1_13c": r1_p13, "r2_1h": r2_p1h, "r2_13c": r2_p13},
        "elapsed_min": {
            "r1_1h": s_r1_1h.get("elapsed_min"), "r1_13c": s_r1_13c.get("elapsed_min"),
            "r2_1h": s_r2_1h.get("elapsed_min"), "r2_13c": s_r2_13c.get("elapsed_min"),
        },
        "metrics": {
            "1H": {"r1_full": m_r1_1h, "r2_clean": m_r2_clean_1h, "r2_on_full": m_r2_full_1h},
            "13C": {"r1_full": m_r1_13c, "r2_clean": m_r2_clean_13c, "r2_on_full": m_r2_full_13c},
        },
        "r2_null_clean": null_clean,
        "r2_null_full": null_full,
        "r2_clean_null_summary_oos": {
            grp: summarize_scope(
                r2_tables["clean_null"][0][
                    r2_tables["clean_null"][0]["split"].isin(["val", "test"])
                    & (True if grp == "TOTAL" else (r2_tables["clean_null"][0]["group"] == grp))
                ],
                "p_icc_tot",
            )
            for grp in ["1H_only", "13C_only", "BOTH", "TOTAL"]
        },
        "mask_stability_r2_clean_null": stab_clean,
        "mask_stability_r2_full_null": stab_full,
        "mask_stability_r2_clean_null_icc_only": stab_clean_icc,
        "gross_outliers_gt10_tracking": gross_tracking,
        "matched_full_test_vs_gnn_v3_r2": matched_vs_gnn_r2,
        "gnn_v3_reference": gnn_ref,
    }

    sum_path = os.path.join(args.out_dir, "round2_evaluation_summary.json")
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)

    plot_path = os.path.join(args.out_dir, "round1_vs_round2_summary.png")
    plot_round1_vs_round2(summary, r2_tables["clean_null"][0], plot_path)

    print("\n" + "=" * 96)
    print("ROUND 2 EVALUATION COMPLETE")
    print("=" * 96)
    for nuc in ["1H", "13C"]:
        r1t = summary["metrics"][nuc]["r1_full"]["test"]
        r2ct = summary["metrics"][nuc]["r2_clean"]["test"]
        r2ft = summary["metrics"][nuc]["r2_on_full"]["test"]
        print(
            f"  {nuc:<3} TEST | R1(full): MAE_cal={r1t['mae_cal']:.4f}, RMSE_cal={r1t['rmse_cal']:.4f}, NLL_t={r1t['nll_cal_t']:.4f}, rho={r1t['spearman_cal']:.4f}\n"
            f"           | R2(full): MAE_cal={r2ft['mae_cal']:.4f}, RMSE_cal={r2ft['rmse_cal']:.4f}, NLL_t={r2ft['nll_cal_t']:.4f}, rho={r2ft['spearman_cal']:.4f}\n"
            f"           | R2(cln) : MAE_cal={r2ct['mae_cal']:.4f}, RMSE_cal={r2ct['rmse_cal']:.4f}, NLL_t={r2ct['nll_cal_t']:.4f}, rho={r2ct['spearman_cal']:.4f}"
        )
    st_all = stab_clean["all"]["TOTAL"]
    print(
        f"\n  Mask Stability R1->R2 (clean null, ALL): M1={st_all['M1']}, M2={st_all['M2']}, "
        f"persistent={st_all['persistent_both']} (retention={st_all['retention_pct']:.1f}%, Jaccard={st_all['jaccard']:.3f})"
    )
    print(f"  Summary JSON: {sum_path}")
    print(f"  Summary PNG : {plot_path}")


if __name__ == "__main__":
    main()
