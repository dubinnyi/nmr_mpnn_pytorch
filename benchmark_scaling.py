"""
Empirical O(N) scalability benchmark for SparseNMRMPNN up to protein-sized 3D graphs
(N = 64 .. 8,192 atoms, e.g. 500+ residue folded NMR protein with 5.0 A spatial cutoff
and stereospecific proton assignments).
"""

import time
import numpy as np
import torch
from scipy.spatial import cKDTree

from losses import BetaNLLCalibrationLoss, BetaNLLLoss
from model import SparseNMRMPNN


def make_synthetic_protein_graph(n_atoms: int, node_in_dim: int = 146, edge_in_dim: int = 27, r_cut: float = 5.0, max_nb: int = 32, seed: int = 42):
    """
    Generate a realistic folded globular protein-density 3D point cloud (~0.10 atoms/A^3,
    matching typical folded protein packing density) and build sparse O(N) radius edges
    via cKDTree, with stereospecific assignments (ch2_partner[i] == i).
    """
    rng = np.random.RandomState(seed)
    # Globular sphere volume V = N / 0.10 A^3 -> R = (3V / 4pi)^(1/3)
    radius = (3.0 * (n_atoms / 0.10) / (4.0 * np.pi)) ** (1.0 / 3.0)
    # Uniform points inside sphere
    u = rng.uniform(0.0, 1.0, size=n_atoms)
    dirs = rng.normal(size=(n_atoms, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-8
    pos = dirs * (radius * (u ** (1.0 / 3.0)))[:, None]

    tree = cKDTree(pos)
    k = min(n_atoms, max_nb + 1)
    dists, idxs = tree.query(pos, k=k, distance_upper_bound=r_cut)
    src_l, dst_l = [], []
    for i in range(n_atoms):
        valid = (idxs[i] < n_atoms) & (idxs[i] != i) & np.isfinite(dists[i]) & (dists[i] > 0.1)
        js = idxs[i, valid]
        if len(js) > 0:
            src_l.append(np.full(len(js), i, dtype=np.int64))
            dst_l.append(js.astype(np.int64))
    src = np.concatenate(src_l)
    dst = np.concatenate(dst_l)
    n_edges = len(src)

    return {
        "node_attr": torch.randn(n_atoms, node_in_dim, dtype=torch.float32),
        "edge_index": torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long),
        "edge_attr": torch.randn(n_edges, edge_in_dim, dtype=torch.float32),
        "shift": torch.randn(n_atoms, 1, dtype=torch.float32) * 20.0 + 50.0,
        "mask": torch.ones(n_atoms, 1, dtype=torch.float32),
        "ch2_partner": torch.arange(n_atoms, dtype=torch.long),  # stereospecific: no swapping
        "batch_idx": torch.zeros(n_atoms, dtype=torch.long),
        "mol_idx": torch.tensor([0], dtype=torch.long),
        "num_graphs": 1,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16

    net = SparseNMRMPNN(
        node_in_dim=146,
        edge_in_dim=27,
        node_dim=256,
        edge_dim=64,
        layer_n=8,
        ffn_dim=1664,
        out_dim=1,
        dropout=0.05,
        resnet_d=128,
        resnet_depth=3,
        mixture_n=5,
        mixture_num_obs_per=4,
        min_var=0.01,
        init_var=6.25,
        max_var=10000.0,
        grad_checkpoint=True,
    ).to(device)
    criterion = BetaNLLCalibrationLoss(beta=0.5, min_var=0.01, lambda_penalty=0.2, cm_norm="L2", ch2_perm_invariant=True)

    tot_p = sum(p.numel() for p in net.parameters())
    enc_p = sum(p.numel() for p in net.layers.parameters())
    head_p = sum(p.numel() for p in net.heads.parameters())
    print(f"SparseNMRMPNN params: total={tot_p:,} ({tot_p/1e6:.3f}M) | 8L MPNN={enc_p:,} ({enc_p/1e6:.3f}M) | 5 heads={head_p:,} ({head_p/1e6:.3f}M)")
    print(f"Device: {device} | AMP dtype: {amp_dtype}\n")
    print(f"{'N_atoms':>8} | {'E_edges':>9} | {'E/N':>5} | {'Fwd+Bwd (ms)':>12} | {'ms / 1k at':>10} | {'Peak VRAM (MB)':>14} | {'MB / 1k at':>10}")
    print("-" * 86)

    for n_atoms in [64, 256, 1024, 2048, 4096, 8192]:
        batch = make_synthetic_protein_graph(n_atoms)
        n_edges = batch["edge_index"].shape[1]
        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(device)

        # Warmup
        net.train()
        net.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_cuda, dtype=amp_dtype):
            pred = net(batch["node_attr"], batch["edge_index"], batch["edge_attr"], batch["batch_idx"], batch["mol_idx"])
            loss, _, _ = criterion(pred, batch["shift"], batch["mask"], batch["batch_idx"], 1, batch["ch2_partner"])
        loss.backward()
        if use_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        # Timed measurement (average of 3 runs)
        n_rep = 3
        t0 = time.perf_counter()
        for _ in range(n_rep):
            net.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda, dtype=amp_dtype):
                pred = net(batch["node_attr"], batch["edge_index"], batch["edge_attr"], batch["batch_idx"], batch["mol_idx"])
                loss, _, _ = criterion(pred, batch["shift"], batch["mask"], batch["batch_idx"], 1, batch["ch2_partner"])
            loss.backward()
        if use_cuda:
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n_rep
        peak_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if use_cuda else 0.0

        print(
            f"{n_atoms:>8d} | {n_edges:>9d} | {n_edges/n_atoms:>5.1f} | "
            f"{dt_ms:>12.2f} | {dt_ms / (n_atoms/1000.0):>10.2f} | "
            f"{peak_mb:>14.1f} | {peak_mb / (n_atoms/1000.0):>10.1f}"
        )


if __name__ == "__main__":
    main()
