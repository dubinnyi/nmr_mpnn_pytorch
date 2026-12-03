"""
Build cleaned Round 2 sparse CSR `.npz` datasets for SparseNMRMPNN using the
MLE(|z| <= 10) Val-calibrated combined filter:
  - Molecule-level mask: (p_icc_tot < 0.05) OR (p_max_sidak < 0.005)
  - Spectrum-level mask (1H & 13C, across Train + Val + Test):
      masked = (p_icc < 0.05) OR (p_max_sidak < 0.005) OR (canon_smi in bad_smis)

Preserves exact CSR graph structure, splits (50/25/25), CH2 partner involutions,
and records `orig_mol_idx` in each cleaned `.npz` for exact provenance back to
Round 1 (`data/dataset_{1H,13C}_50_25_25.npz`).
"""

import argparse
import json
import os

import numpy as np
import pandas as pd


SPLIT_INT_TO_NAME = {0: "train", 1: "val", 2: "test"}


def filter_csr_npz(src_npz: str, dst_npz: str, keep_mol_indices: np.ndarray, filter_meta: dict):
    """Slice CSR `.npz` strictly by sorted `keep_mol_indices` with full integrity verification."""
    raw = np.load(src_npz, allow_pickle=False)
    arrays = {k: raw[k] for k in raw.files}

    n_total = len(arrays["n_node"])
    keep_idx = np.sort(np.unique(np.asarray(keep_mol_indices, dtype=np.int64)))
    assert len(keep_idx) > 0 and keep_idx[0] >= 0 and keep_idx[-1] < n_total

    n_node = arrays["n_node"]
    n_edge = arrays["n_edge"]
    n_csum = np.concatenate([[0], np.cumsum(n_node, dtype=np.int64)])
    e_csum = np.concatenate([[0], np.cumsum(n_edge, dtype=np.int64)])

    # Build node & edge slice index arrays cleanly in O(N + E)
    kept_n_node = n_node[keep_idx]
    kept_n_edge = n_edge[keep_idx]
    tot_nodes = int(kept_n_node.sum())
    tot_edges = int(kept_n_edge.sum())

    node_attr = np.empty((tot_nodes, arrays["node_attr"].shape[1]), dtype=arrays["node_attr"].dtype)
    shift = np.empty(tot_nodes, dtype=arrays["shift"].dtype)
    mask = np.empty(tot_nodes, dtype=arrays["mask"].dtype)
    ch2_partner = np.empty(tot_nodes, dtype=arrays["ch2_partner"].dtype)

    # Preserve optional GNN v4 per-atom CSR arrays when present in src_npz
    opt_node_keys = [
        k for k in ("sym_weight", "ch2_partner_ch2only", "pair_pool_idx", "perm_bucket", "perm_unit")
        if k in arrays
    ]
    opt_node_bufs = {}
    for k in opt_node_keys:
        src_arr = arrays[k]
        shape = (tot_nodes,) + src_arr.shape[1:]
        opt_node_bufs[k] = np.empty(shape, dtype=src_arr.dtype)

    edge_attr = np.empty((tot_edges, arrays["edge_attr"].shape[1]), dtype=arrays["edge_attr"].dtype)
    src = np.empty(tot_edges, dtype=arrays["src"].dtype)
    dst = np.empty(tot_edges, dtype=arrays["dst"].dtype)

    no = 0
    eo = 0
    for idx in keep_idx:
        n0, n1 = int(n_csum[idx]), int(n_csum[idx + 1])
        dn = n1 - n0
        node_attr[no : no + dn] = arrays["node_attr"][n0:n1]
        shift[no : no + dn] = arrays["shift"][n0:n1]
        mask[no : no + dn] = arrays["mask"][n0:n1]
        ch2_partner[no : no + dn] = arrays["ch2_partner"][n0:n1]
        for k in opt_node_keys:
            opt_node_bufs[k][no : no + dn] = arrays[k][n0:n1]
        no += dn

        e0, e1 = int(e_csum[idx]), int(e_csum[idx + 1])
        de = e1 - e0
        edge_attr[eo : eo + de] = arrays["edge_attr"][e0:e1]
        src[eo : eo + de] = arrays["src"][e0:e1]
        dst[eo : eo + de] = arrays["dst"][e0:e1]
        eo += de

    assert no == tot_nodes and eo == tot_edges

    meta = json.loads(str(arrays["meta_json"])) if "meta_json" in arrays else {}
    meta["round2_clean"] = filter_meta

    out = {
        "n_node": kept_n_node,
        "n_edge": kept_n_edge,
        "node_attr": node_attr,
        "edge_attr": edge_attr,
        "src": src,
        "dst": dst,
        "shift": shift,
        "mask": mask,
        "ch2_partner": ch2_partner,
        "split": arrays["split"][keep_idx],
        "has_3d": arrays["has_3d"][keep_idx],
        "smi": arrays["smi"][keep_idx],
        "mol_id": arrays["mol_id"][keep_idx],
        "source": arrays["source"][keep_idx] if "source" in arrays else np.array([], dtype="<U1"),
        "orig_mol_idx": keep_idx,
        "meta_json": np.array(json.dumps(meta)),
    }
    out.update(opt_node_bufs)
    os.makedirs(os.path.dirname(os.path.abspath(dst_npz)), exist_ok=True)
    np.savez_compressed(dst_npz, **out)

    # Sanity verification
    chk = np.load(dst_npz, allow_pickle=False)
    assert len(chk["n_node"]) == len(keep_idx)
    assert int(chk["n_node"].sum()) == chk["node_attr"].shape[0]
    assert int(chk["n_edge"].sum()) == chk["edge_attr"].shape[0]
    return {
        "n_before": int(n_total),
        "n_after": int(len(keep_idx)),
        "n_dropped": int(n_total - len(keep_idx)),
        "dropped_pct": float((n_total - len(keep_idx)) / n_total * 100.0),
        "atoms_labeled_before": int(arrays["mask"].sum()),
        "atoms_labeled_after": int(mask.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description="Build cleaned Round 2 sparse .npz datasets")
    parser.add_argument("--fdr-dir", default="consistency_analysis/fdr_and_atom_tests")
    parser.add_argument("--p-icc-alpha", type=float, default=0.05)
    parser.add_argument("--p-max-alpha", type=float, default=0.005)
    parser.add_argument("--out-dir", default="round2_clean")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    alpha_icc = float(args.p_icc_alpha)
    alpha_max = float(args.p_max_alpha)

    mol_df = pd.read_csv(os.path.join(args.fdr_dir, "molecules_fdr_and_atommax.csv"))
    s1h_df = pd.read_csv(os.path.join(args.fdr_dir, "spectra_1H_fdr_and_atommax.csv"))
    s13_df = pd.read_csv(os.path.join(args.fdr_dir, "spectra_13C_fdr_and_atommax.csv"))

    # Molecule-level mask: global p_icc_tot < 0.05 OR local single-atom p_max_sidak < 0.005
    mol_df["r1_mask_icc"] = mol_df["p_icc_tot"] < alpha_icc
    mol_df["r1_mask_pmax"] = mol_df["p_max_sidak"] < alpha_max
    mol_df["r1_masked"] = mol_df["r1_mask_icc"] | mol_df["r1_mask_pmax"]
    bad_smis = set(mol_df.loc[mol_df["r1_masked"], "canon_smi"].tolist())

    report = {
        "rule": f"MLE(|z|<=10): (p_icc < {alpha_icc}) OR (p_max_sidak < {alpha_max}) [joint molecule OR single spectrum]",
        "p_icc_alpha": alpha_icc,
        "p_max_alpha": alpha_max,
        "splits_masked": ["train", "val", "test"],
        "unique_molecules": {
            "total": int(len(mol_df)),
            "masked_total": int(mol_df["r1_masked"].sum()),
            "masked_pct": float(mol_df["r1_masked"].mean() * 100.0),
            "masked_icc_only": int((mol_df["r1_mask_icc"] & ~mol_df["r1_mask_pmax"]).sum()),
            "masked_pmax_only": int((~mol_df["r1_mask_icc"] & mol_df["r1_mask_pmax"]).sum()),
            "masked_both": int((mol_df["r1_mask_icc"] & mol_df["r1_mask_pmax"]).sum()),
            "by_group": {},
            "by_split": {},
        },
        "nuclei": {},
    }

    for grp in ["1H_only", "13C_only", "BOTH"]:
        g = mol_df[mol_df["group"] == grp]
        report["unique_molecules"]["by_group"][grp] = {
            "M": int(len(g)),
            "masked": int(g["r1_masked"].sum()),
            "masked_pct": float(g["r1_masked"].mean() * 100.0),
            "pmax_only_added": int((~g["r1_mask_icc"] & g["r1_mask_pmax"]).sum()),
        }
    for sp in ["train", "val", "test"]:
        g = mol_df[mol_df["split"] == sp]
        report["unique_molecules"]["by_split"][sp] = {
            "M": int(len(g)),
            "masked": int(g["r1_masked"].sum()),
            "masked_pct": float(g["r1_masked"].mean() * 100.0),
            "pmax_only_added": int((~g["r1_mask_icc"] & g["r1_mask_pmax"]).sum()),
        }

    print("=" * 95)
    print(f"ROUND 2 CLEANING MASK: {report['rule']}")
    print("=" * 95)
    u = report["unique_molecules"]
    print(
        f"Unique molecules: {u['masked_total']:,} / {u['total']:,} ({u['masked_pct']:.2f}%) masked "
        f"[p_icc-only={u['masked_icc_only']}, both={u['masked_both']}, p_max-only added={u['masked_pmax_only']}]"
    )

    for nuc, sdf in [("1H", s1h_df), ("13C", s13_df)]:
        sdf = sdf.copy()
        sdf["mask_single_icc"] = sdf["p_icc"] < alpha_icc
        sdf["mask_single_pmax"] = sdf["p_max_sidak"] < alpha_max
        sdf["mask_mol_joint"] = sdf["canon_smi"].isin(bad_smis)
        sdf["r1_masked"] = sdf["mask_single_icc"] | sdf["mask_single_pmax"] | sdf["mask_mol_joint"]

        src_npz = f"data/dataset_{nuc}_50_25_25.npz"
        dst_npz = f"data/dataset_{nuc}_50_25_25_r2clean.npz"

        raw = np.load(src_npz, allow_pickle=False)
        n_total = len(raw["n_node"])
        # Note: verify all mol_idx in sdf match n_total (all spectra in dataset have >=5 signals)
        masked_mol_idx = set(sdf.loc[sdf["r1_masked"], "mol_idx"].astype(int).tolist())
        keep_indices = np.array([i for i in range(n_total) if i not in masked_mol_idx], dtype=np.int64)

        split_stats = {}
        splits_raw = raw["split"]
        for sp_i, sp_name in SPLIT_INT_TO_NAME.items():
            before_sp = int((splits_raw == sp_i).sum())
            after_sp = int((splits_raw[keep_indices] == sp_i).sum())
            split_stats[sp_name] = {
                "before": before_sp,
                "after": after_sp,
                "dropped": before_sp - after_sp,
                "dropped_pct": float((before_sp - after_sp) / before_sp * 100.0),
            }

        csr_stats = filter_csr_npz(
            src_npz,
            dst_npz,
            keep_indices,
            filter_meta={
                "rule": report["rule"],
                "n_before": int(n_total),
                "n_after": int(len(keep_indices)),
                "n_dropped": int(n_total - len(keep_indices)),
                "split_stats": split_stats,
            },
        )
        csr_stats["split_stats"] = split_stats
        csr_stats["single_pmax_only_added"] = int(
            (sdf["mask_single_pmax"] & ~sdf["mask_single_icc"] & ~sdf["mask_mol_joint"]).sum()
        )
        csr_stats["dst_npz"] = dst_npz
        report["nuclei"][nuc] = csr_stats

        sdf.to_csv(os.path.join(args.out_dir, f"round1_mask_spectra_{nuc}.csv"), index=False, float_format="%.6g")
        print(f"\n[{nuc}] {src_npz} -> {dst_npz}")
        print(
            f"  TOTAL: {csr_stats['n_before']:,} -> {csr_stats['n_after']:,} "
            f"(dropped {csr_stats['n_dropped']:,} / {csr_stats['dropped_pct']:.2f}%, "
            f"labeled atoms: {csr_stats['atoms_labeled_before']:,} -> {csr_stats['atoms_labeled_after']:,})"
        )
        for sp_name, ss in split_stats.items():
            print(f"    {sp_name:<5}: {ss['before']:5d} -> {ss['after']:5d} (dropped {ss['dropped']:4d}, {ss['dropped_pct']:.2f}%)")

    mol_df.to_csv(os.path.join(args.out_dir, "round1_mask_molecules.csv"), index=False, float_format="%.6g")
    rep_path = os.path.join(args.out_dir, "round2_mask_report.json")
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved Round 2 mask report: {rep_path}")


if __name__ == "__main__":
    main()
