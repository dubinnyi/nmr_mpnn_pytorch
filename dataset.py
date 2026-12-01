"""
Strictly O(N) sparse CSR PyTorch Dataset for NMRShiftDB2 (and future 3D NMR proteins).

Loads compressed sparse `.npz` files produced by `data/nmrshiftdb2.py` without padding
and supports deterministic 50/25/25 (`train`/`val`/`test`) splits.
"""

import json
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

SPLIT_NAME_TO_INT = {"train": 0, "val": 1, "test": 2}


class SparseGraphDataset(Dataset):
    """
    Zero-padding sparse molecular graph dataset.
    Each item returns a dictionary of unbatched per-molecule tensors:
      - node_attr:    (N, F_node) float32
      - edge_index:   (2, E) int64
      - edge_attr:    (E, F_edge) float32
      - shift:        (N, 1) float32
      - mask:         (N, 1) float32
      - ch2_partner:  (N,) int64   (local involution; partner[i]==i for non-CH2 or stereospecific)
      - mol_idx:      int64        (global dataset index for deterministic bootstrap heads)
      - n_nodes:      int
    """

    def __init__(
        self,
        npz_path: str,
        split: Optional[str] = None,
        min_signals: int = 0,
        loaded_arrays: Optional[Dict[str, np.ndarray]] = None,
    ):
        super().__init__()
        self.npz_path = npz_path
        self.split = split

        if loaded_arrays is None:
            raw = np.load(npz_path, allow_pickle=False)
            arrays = {k: raw[k] for k in raw.files}
        else:
            arrays = loaded_arrays

        self._arrays = arrays
        self.n_node = arrays["n_node"]
        self.n_edge = arrays["n_edge"]
        self.node_attr = arrays["node_attr"]
        self.edge_attr = arrays["edge_attr"]
        self.src = arrays["src"]
        self.dst = arrays["dst"]
        self.shift = arrays["shift"]
        self.mask = arrays["mask"]
        self.ch2_partner = arrays["ch2_partner"]
        self.splits = arrays["split"]
        self.has_3d = arrays["has_3d"]
        self.smi = arrays["smi"]
        self.mol_id = arrays["mol_id"]
        self.meta = json.loads(str(arrays["meta_json"])) if "meta_json" in arrays else {}

        self.n_csum = np.concatenate([[0], np.cumsum(self.n_node, dtype=np.int64)])
        self.e_csum = np.concatenate([[0], np.cumsum(self.n_edge, dtype=np.int64)])

        n_total = len(self.n_node)
        keep = np.ones(n_total, dtype=bool)
        if split is not None and split != "all":
            if split not in SPLIT_NAME_TO_INT:
                raise ValueError(f"Unknown split '{split}', expected one of {list(SPLIT_NAME_TO_INT)} or 'all'")
            keep &= self.splits == SPLIT_NAME_TO_INT[split]

        if min_signals > 0:
            # Fast O(M) labeled-signal count per molecule using prefix sums
            mask_csum = np.concatenate([[0], np.cumsum(self.mask.astype(np.int64))])
            sig_counts = mask_csum[self.n_csum[1:]] - mask_csum[self.n_csum[:-1]]
            keep &= sig_counts >= int(min_signals)

        self.indices = np.nonzero(keep)[0].astype(np.int64)

    @property
    def node_dim(self) -> int:
        return int(self.node_attr.shape[1])

    @property
    def edge_dim(self) -> int:
        return int(self.edge_attr.shape[1])

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, pos: int) -> dict:
        idx = int(self.indices[pos])
        n0, n1 = int(self.n_csum[idx]), int(self.n_csum[idx + 1])
        e0, e1 = int(self.e_csum[idx]), int(self.e_csum[idx + 1])

        node_attr = torch.from_numpy(np.ascontiguousarray(self.node_attr[n0:n1])).float()
        edge_index = torch.stack(
            [
                torch.from_numpy(np.ascontiguousarray(self.src[e0:e1])).long(),
                torch.from_numpy(np.ascontiguousarray(self.dst[e0:e1])).long(),
            ],
            dim=0,
        )
        edge_attr = torch.from_numpy(np.ascontiguousarray(self.edge_attr[e0:e1])).float()
        shift = torch.from_numpy(np.ascontiguousarray(self.shift[n0:n1])).float().unsqueeze(-1)
        mask = torch.from_numpy(np.ascontiguousarray(self.mask[n0:n1])).float().unsqueeze(-1)
        ch2_partner = torch.from_numpy(np.ascontiguousarray(self.ch2_partner[n0:n1])).long()

        return {
            "node_attr": node_attr,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "shift": shift,
            "mask": mask,
            "ch2_partner": ch2_partner,
            "mol_idx": idx,
            "n_nodes": n1 - n0,
        }


def load_3way_datasets(npz_path: str, min_signals: int = 5):
    """
    Load `.npz` once into memory and return `(ds_train, ds_val, ds_test, meta)` sharing
    the underlying read-only NumPy buffers (zero duplication, fast startup).
    """
    raw = np.load(npz_path, allow_pickle=False)
    arrays = {k: raw[k] for k in raw.files}
    ds_train = SparseGraphDataset(npz_path, split="train", min_signals=min_signals, loaded_arrays=arrays)
    ds_val = SparseGraphDataset(npz_path, split="val", min_signals=min_signals, loaded_arrays=arrays)
    ds_test = SparseGraphDataset(npz_path, split="test", min_signals=min_signals, loaded_arrays=arrays)
    return ds_train, ds_val, ds_test, ds_train.meta
