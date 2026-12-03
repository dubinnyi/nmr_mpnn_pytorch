"""
Strictly O(N) sparse CSR PyTorch Dataset for NMRShiftDB2 (and future 3D NMR proteins).

Loads compressed sparse `.npz` files produced by `data/nmrshiftdb2.py` without padding
and supports deterministic 50/25/25 (`train`/`val`/`test`) splits plus v4 features:
  - Continuous 1/n symmetry-equivalence signal weights (`sym_weight`, fallback to binary mask);
  - Tier-1 diastereotopic CH2 + methyl pairs (`ch2_partner`, `pair_pool_idx` for 3H pooling);
  - Tier-2 chemical permutation buckets & atomic signal units (`perm_bucket`, `perm_unit`).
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
      - node_attr:     (N, F_node) float32
      - edge_index:    (2, E) int64
      - edge_attr:     (E, F_edge) float32
      - shift:         (N, 1) float32
      - mask:          (N, 1) float32  (continuous 1/n sym_weight when enabled, else 0/1)
      - ch2_partner:   (N,) int64      (Tier-1 involution; partner[i]==i for unpaired/stereospecific)
      - pair_pool_idx: (N, 3) int64    (3H methyl pooling indices; [i,i,i] for non-methyl atoms)
      - perm_bucket:   (N,) int64      (Tier-2 chemical bucket ID 1..K; 0=excluded)
      - perm_unit:     (N,) int64      (Tier-2 atomic signal-unit ID >=0; -1=excluded)
      - mol_idx:       int64           (global dataset index for deterministic bootstrap heads)
      - n_nodes:       int
    """

    def __init__(
        self,
        npz_path: str,
        split: Optional[str] = None,
        min_signals: int = 0,
        loaded_arrays: Optional[Dict[str, np.ndarray]] = None,
        sym_weight: bool = True,
        include_me_pairs: bool = True,
        return_perm_buckets: bool = True,
    ):
        super().__init__()
        self.npz_path = npz_path
        self.split = split
        self.use_sym_weight = bool(sym_weight)
        self.include_me_pairs = bool(include_me_pairs)
        self.return_perm_buckets = bool(return_perm_buckets)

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
        self.sym_weight_arr = arrays.get("sym_weight", None)
        self.ch2_partner = arrays["ch2_partner"]
        self.ch2_partner_ch2only = arrays.get("ch2_partner_ch2only", None)
        self.pair_pool_idx = arrays.get("pair_pool_idx", None)
        self.perm_bucket = arrays.get("perm_bucket", None)
        self.perm_unit = arrays.get("perm_unit", None)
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
            # Fast O(M) labeled-signal count per molecule using prefix sums on binary observation mask
            mask_csum = np.concatenate([[0], np.cumsum((self.mask > 0).astype(np.int64))])
            sig_counts = mask_csum[self.n_csum[1:]] - mask_csum[self.n_csum[:-1]]
            keep &= sig_counts >= int(min_signals)

        self.indices = np.nonzero(keep)[0].astype(np.int64)

    @property
    def node_dim(self) -> int:
        return int(self.node_attr.shape[1])

    @property
    def edge_dim(self) -> int:
        return int(self.edge_attr.shape[1])

    @property
    def has_v4_arrays(self) -> bool:
        return (
            self.sym_weight_arr is not None
            and self.pair_pool_idx is not None
            and self.perm_bucket is not None
            and self.perm_unit is not None
        )

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, pos: int) -> dict:
        idx = int(self.indices[pos])
        n0, n1 = int(self.n_csum[idx]), int(self.n_csum[idx + 1])
        e0, e1 = int(self.e_csum[idx]), int(self.e_csum[idx + 1])
        n = n1 - n0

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

        if self.use_sym_weight and self.sym_weight_arr is not None:
            mask_np = np.ascontiguousarray(self.sym_weight_arr[n0:n1], dtype=np.float32)
        else:
            mask_np = np.ascontiguousarray(self.mask[n0:n1], dtype=np.float32)
        mask = torch.from_numpy(mask_np).float().unsqueeze(-1)

        if self.include_me_pairs or self.ch2_partner_ch2only is None:
            ch2_partner = torch.from_numpy(np.ascontiguousarray(self.ch2_partner[n0:n1])).long()
        else:
            ch2_partner = torch.from_numpy(np.ascontiguousarray(self.ch2_partner_ch2only[n0:n1])).long()

        if self.include_me_pairs and self.pair_pool_idx is not None:
            pair_pool_idx = torch.from_numpy(np.ascontiguousarray(self.pair_pool_idx[n0:n1])).long()
        else:
            pair_pool_idx = torch.arange(n, dtype=torch.long).unsqueeze(1).repeat(1, 3)

        if self.return_perm_buckets and self.perm_bucket is not None and self.perm_unit is not None:
            perm_bucket = torch.from_numpy(np.ascontiguousarray(self.perm_bucket[n0:n1])).long()
            perm_unit = torch.from_numpy(np.ascontiguousarray(self.perm_unit[n0:n1])).long()
        else:
            perm_bucket = torch.zeros(n, dtype=torch.long)
            perm_unit = torch.full((n,), -1, dtype=torch.long)

        return {
            "node_attr": node_attr,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "shift": shift,
            "mask": mask,
            "ch2_partner": ch2_partner,
            "pair_pool_idx": pair_pool_idx,
            "perm_bucket": perm_bucket,
            "perm_unit": perm_unit,
            "mol_idx": idx,
            "n_nodes": n,
        }


def load_3way_datasets(
    npz_path: str,
    min_signals: int = 5,
    sym_weight: bool = True,
    include_me_pairs: bool = True,
    return_perm_buckets: bool = True,
):
    """
    Load `.npz` once into memory and return `(ds_train, ds_val, ds_test, meta)` sharing
    the underlying read-only NumPy buffers (zero duplication, fast startup).
    """
    raw = np.load(npz_path, allow_pickle=False)
    arrays = {k: raw[k] for k in raw.files}
    kwargs = dict(
        min_signals=min_signals,
        loaded_arrays=arrays,
        sym_weight=sym_weight,
        include_me_pairs=include_me_pairs,
        return_perm_buckets=return_perm_buckets,
    )
    ds_train = SparseGraphDataset(npz_path, split="train", **kwargs)
    ds_val = SparseGraphDataset(npz_path, split="val", **kwargs)
    ds_test = SparseGraphDataset(npz_path, split="test", **kwargs)
    return ds_train, ds_val, ds_test, ds_train.meta
