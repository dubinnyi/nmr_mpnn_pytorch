"""
Clean, zero-crash, strictly O(N) sparse graph converter for NMRShiftDB2 -> PyTorch/NumPy.

Key design decisions (audited across all 58,187 records of nmrshiftdb2withsignals.sd):
  1. Zero index-out-of-range crashes: all categorical encodings use safe catch-all
     "OTHER" buckets instead of `.index(...)` on fixed Python lists.
  2. Strict data hygiene:
       - Excludes RDKit parse failures, sanitization failures (pentavalent C / invalid B),
         multi-fragment salts/mixtures, radicals, and UNSPECIFIED/hapticity metal bonds.
       - Element presets: 'organic' = {H, C, N, O, F, P, S, Cl} (default, matching
         NMRshiftdb2-GNN-L1Cm and covering 100% of natural proteins/peptides) or
         'extended' = {H, C, N, O, F, P, S, Cl, Br, I, B, Si, Se}.
       - Drops entire corrupted spectra where ANY 13C peak points to an OOB or non-C
         atom (213 spectra in NMRShiftDB2) or ANY 1H peak points to an OOB atom or a
         heavy atom with 0 attached hydrogens (14 spectra).
       - Applies physical shift bounds (13C: [-20, 260] ppm, 1H: [-5, 25] ppm) and
         CH3/CH2 proton hygiene (dropping conflicting CH3, sorting 2-peak CH2 pairs,
         recording `ch2_partner` for permutation-invariant loss).
       - Deduplicates identical (canonical connectivity SMILES, sorted shifts) spectra.
  3. Protein-ready O(N) scalability & 3D stereochemistry:
       - Keeps explicit hydrogens (required for 1H and diastereotopic CH2 / proteins).
       - No MAX_N = 64 hard cap (`--max_n 0` = unlimited by default).
       - Unified sparse edges: covalent bonds + 3D spatial edges within `r_cut` (default
         5.0 A, capped at `max_spatial_neighbors` via scipy.spatial.cKDTree -> O(N log N)
         build, O(N) edges, zero N x N matrices).
       - Computes SE(3)-invariant 3D atomic environment descriptors strictly over sparse
         3D neighbors plus local signed tetrahedral volume (enables distinguishing
         stereospecifically assigned diastereotopic protons in 3D NMR protein structures).
       - Supports stereospecific assignment flags: `ch2_partner[i] == i` disables swapping
         for stereospecifically assigned atoms (e.g. protein HB2/HB3), while unassigned
         small-molecule CH2 pairs get `ch2_partner[h1] = h2`, `ch2_partner[h2] = h1`.
  4. Deterministic 50 / 25 / 25 train / val / test split grouped by canonical
     non-isomeric connectivity SMILES using the exact same MD5 hash + seed=42 as
     NMRshiftdb2-GNN-L1Cm (`exp_50_25_25_v2`), guaranteeing zero leakage across splits
     and exact split parity between projects.
"""

import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdForceFieldHelpers, rdPartialCharges
from scipy.spatial import cKDTree
from tqdm import tqdm

RDLogger.DisableLog("rdApp.*")

# ==============================================================================
# Feature vocabulary & chemical constants (all with explicit OTHER fallback)
# ==============================================================================

ELEMENT_PRESETS = {
    "organic": {1, 6, 7, 8, 9, 15, 16, 17},  # H, C, N, O, F, P, S, Cl
    "extended": {1, 6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14, 34},  # + Br, I, B, Si, Se
}

ATOM_NUM_VOCAB = [1, 6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14, 34]  # + OTHER => 14
CHARGE_VOCAB = [-2, -1, 0, 1, 2]  # + OTHER => 6
DEGREE_VOCAB = [0, 1, 2, 3, 4, 5, 6]  # + OTHER => 8
VALENCE_VOCAB = [1, 2, 3, 4, 5, 6]  # + OTHER => 7
DEFAULT_VALENCE_VOCAB = [1, 2, 3, 4, 5, 6]  # + OTHER => 7
HYB_VOCAB = [
    Chem.HybridizationType.S,
    Chem.HybridizationType.SP,
    Chem.HybridizationType.SP2,
    Chem.HybridizationType.SP3,
    Chem.HybridizationType.SP3D,
    Chem.HybridizationType.SP3D2,
    Chem.HybridizationType.UNSPECIFIED,
]  # + OTHER => 8
NUM_H_VOCAB = [0, 1, 2, 3, 4]  # + OTHER => 6
RING_SIZES = [3, 4, 5, 6, 7, 8]  # 6
CHIRAL_VOCAB = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
    Chem.rdchem.ChiralType.CHI_OTHER,
]  # 4 (+ is_chiral => 5)

# Exact 51 MMFF94 atom types from Williams & Jonas (Chem. Sci. 2023) + OTHER => 52
MMFF94_ATOM_TYPES = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
    15, 16, 17, 18, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
    37, 38, 39, 40, 42, 43, 44, 46, 48, 59, 62, 63, 64, 65, 66, 70, 71, 72, 74, 75, 78,
]
_MMFF_INDEX = {t: idx for idx, t in enumerate(MMFF94_ATOM_TYPES)}

ELECTRONEGATIVITIES = {
    1: 2.20, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98,
    14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16, 34: 2.55, 35: 2.96, 53: 2.66,
}

ENV_3D_ELEMENTS = [1, 6, 7, 8, 9, 15, 16, 17]  # + OTHER => 9

BOND_TYPE_VOCAB = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]  # + SPATIAL/OTHER => 5

RBF_CENTERS = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.6, 4.3, 5.0], dtype=np.float32)
RBF_SIGMA = 0.5

SHIFT_BOUNDS = {
    "13C": (-20.0, 260.0),
    "1H": (-5.0, 25.0),
}
CH3_DIFF_TOL = 1e-4

SPLIT_TO_INT = {"train": 0, "val": 1, "test": 2}


def _onehot_other(val, vocab) -> List[float]:
    vec = [0.0] * (len(vocab) + 1)
    try:
        idx = vocab.index(val)
        vec[idx] = 1.0
    except ValueError:
        vec[-1] = 1.0
    return vec


def assign_split_by_smiles(
    canon_smi: str, train_split: float = 0.50, val_split: float = 0.25, seed: int = 42
) -> str:
    """
    Deterministic 3-way split grouped by canonical non-isomeric connectivity SMILES.
    Matches NMRshiftdb2-GNN-L1Cm/sd_to_pickle.py byte-for-byte.
    """
    h = hashlib.md5(f"{seed}:{canon_smi}".encode("utf-8")).digest()
    frac = int.from_bytes(h[:8], "big") / float(1 << 64)
    if frac < train_split:
        return "train"
    if val_split > 0.0 and frac < (train_split + val_split):
        return "val"
    return "test"


def get_canonical_smiles(mol: Chem.Mol) -> str:
    mol_no_h = Chem.RemoveHs(mol)
    return Chem.MolToSmiles(mol_no_h, isomericSmiles=False, canonical=True)


def parse_spectrum_string(spec_str: str) -> Tuple[Dict[int, List[float]], bool]:
    """
    Parse NMRShiftDB spectrum string '17.6;0.0Q;10|...' into ({atom_idx: [shifts]}, had_parse_error).
    Handles both single indices ('10') and comma-separated multi-atom indices ('10,12').
    """
    shifts_dict: Dict[int, List[float]] = {}
    had_error = False
    if not isinstance(spec_str, str):
        spec_str = str(spec_str)
    for peak in spec_str.split("|"):
        peak = peak.strip()
        if not peak:
            continue
        parts = peak.split(";")
        if len(parts) < 3:
            had_error = True
            continue
        try:
            shift = float(parts[0])
            if not np.isfinite(shift):
                had_error = True
                continue
        except ValueError:
            had_error = True
            continue
        for aid in parts[2].split(","):
            aid = aid.strip()
            if aid.isdigit():
                idx = int(aid)
                shifts_dict.setdefault(idx, []).append(shift)
            else:
                had_error = True
    return shifts_dict, had_error


def is_valid_3d_conformer(mol_h: Chem.Mol) -> bool:
    """Verify physically valid, non-flat 3D conformer in O(N) time."""
    if mol_h.GetNumConformers() == 0:
        return False
    pos = mol_h.GetConformer(0).GetPositions()
    n_atoms = mol_h.GetNumAtoms()
    if pos.shape != (n_atoms, 3) or not np.isfinite(pos).all():
        return False
    if n_atoms > 1 and int(np.sum(np.linalg.norm(pos, axis=1) < 1e-6)) > 1:
        return False
    for b in mol_h.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        d = float(np.linalg.norm(pos[i] - pos[j]))
        if d < 0.5 or d > 3.0:
            return False
    has_sp3 = any(
        a.GetHybridization() == Chem.rdchem.HybridizationType.SP3
        for a in mol_h.GetAtoms()
        if a.GetAtomicNum() > 1
    )
    if has_sp3 and float(np.std(pos[:, 2])) < 1e-3:
        return False
    return True


def prepare_mol_with_hs(
    mol: Chem.Mol,
    gen_3d: bool = False,
    gen_3d_max_atoms: int = 80,
    seed: int = 42,
    stats: Optional[collections.Counter] = None,
) -> Tuple[Chem.Mol, bool]:
    """
    Add explicit hydrogens (preserving original atom indices 0..N_orig-1 and 3D coordinates).
    Returns (mol_h, has_valid_3d). If `gen_3d=True` and 3D is missing/broken and atom count
    <= `gen_3d_max_atoms`, attempts fast ETKDGv3 + MMFF/UFF embedding; larger 2D-only
    macrocycles gracefully keep 2D + 2-hop topology without stalling.
    """
    has_conf = mol.GetNumConformers() > 0
    mol_h = Chem.AddHs(mol, addCoords=has_conf)

    if is_valid_3d_conformer(mol_h):
        if stats is not None:
            stats["geom_valid_3d_as_is"] += 1
        return mol_h, True

    if gen_3d and mol_h.GetNumAtoms() <= int(gen_3d_max_atoms):
        mol_rep = Chem.Mol(mol_h)
        mol_rep.RemoveAllConformers()
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed)
        params.maxIterations = 50
        res = AllChem.EmbedMolecule(mol_rep, params)
        if res != 0:
            params.useRandomCoords = True
            params.maxIterations = 50
            res = AllChem.EmbedMolecule(mol_rep, params)
        if res == 0:
            try:
                if AllChem.MMFFHasAllMoleculeParams(mol_rep):
                    AllChem.MMFFOptimizeMolecule(mol_rep, maxIters=100)
                else:
                    AllChem.UFFOptimizeMolecule(mol_rep, maxIters=100)
            except Exception:
                pass
            if is_valid_3d_conformer(mol_rep):
                if stats is not None:
                    stats["geom_repaired_etkdg"] += 1
                return mol_rep, True
        if stats is not None:
            stats["geom_etkdg_failed_fallback_2d"] += 1
    else:
        if stats is not None:
            stats["geom_2d_only"] += 1

    return mol_h, False


def clean_13c_spectrum(
    mol_h: Chem.Mol,
    n_orig_atoms: int,
    raw_shifts: Dict[int, List[float]],
    stats: collections.Counter,
    shift_bounds: Tuple[float, float] = SHIFT_BOUNDS["13C"],
) -> Optional[Dict[int, float]]:
    """
    Validate and clean 13C shifts.
    Drops the ENTIRE spectrum if ANY atom index is out-of-bounds or points to a non-carbon
    atom (catching 1-based / tautomer-renumbered corruptions in NMRShiftDB2).
    """
    lo, hi = shift_bounds
    for idx in raw_shifts.keys():
        if idx < 0 or idx >= n_orig_atoms:
            stats["13c_spec_dropped_idx_oob"] += 1
            return None
        if mol_h.GetAtomWithIdx(idx).GetAtomicNum() != 6:
            stats["13c_spec_dropped_non_carbon_idx"] += 1
            return None

    final_13c: Dict[int, float] = {}
    for idx, vals in raw_shifts.items():
        clean_vals = [float(v) for v in vals if lo <= float(v) <= hi]
        n_oob = len(vals) - len(clean_vals)
        if n_oob > 0:
            stats["13c_oob_peaks_dropped"] += n_oob
        if clean_vals:
            final_13c[idx] = float(np.mean(clean_vals))
    return final_13c


def clean_1h_spectrum(
    mol_h: Chem.Mol,
    n_orig_atoms: int,
    raw_shifts: Dict[int, List[float]],
    stats: collections.Counter,
    shift_bounds: Tuple[float, float] = SHIFT_BOUNDS["1H"],
) -> Optional[Dict[int, float]]:
    """
    Validate and clean 1H shifts with CH3/CH2 hygiene.
    Drops the ENTIRE spectrum if ANY index is out-of-bounds or points to a heavy atom
    with zero attached hydrogens (corrupted atom numbering).
    """
    lo, hi = shift_bounds
    for idx in raw_shifts.keys():
        if idx < 0 or idx >= n_orig_atoms:
            stats["1h_spec_dropped_idx_oob"] += 1
            return None
        a = mol_h.GetAtomWithIdx(idx)
        if a.GetAtomicNum() != 1:
            has_h = any(nb.GetAtomicNum() == 1 for nb in a.GetNeighbors())
            if not has_h:
                stats["1h_spec_dropped_no_h_target"] += 1
                return None

    final_1h: Dict[int, float] = {}
    for atom in mol_h.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        h_idxs = sorted(nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 1)
        if not h_idxs:
            continue

        heavy_idx = atom.GetIdx()
        collected: List[float] = []
        for h_idx in h_idxs:
            if h_idx in raw_shifts:
                for v in raw_shifts[h_idx]:
                    fv = float(v)
                    if lo <= fv <= hi:
                        collected.append(fv)
                    else:
                        stats["1h_oob_peaks_dropped"] += 1
        if heavy_idx in raw_shifts:
            for v in raw_shifts[heavy_idx]:
                fv = float(v)
                if lo <= fv <= hi:
                    collected.append(fv)
                else:
                    stats["1h_oob_peaks_dropped"] += 1

        if not collected:
            continue

        is_carbon = atom.GetAtomicNum() == 6
        n_h = len(h_idxs)
        spread = max(collected) - min(collected)

        if is_carbon and n_h == 3:
            if len(collected) > 1 and spread > CH3_DIFF_TOL:
                stats["ch3_groups_dropped_conflicting"] += 1
                continue
            val = float(np.mean(collected))
            for h_idx in h_idxs:
                final_1h[h_idx] = val
            stats["ch3_groups_kept"] += 1

        elif is_carbon and n_h == 2:
            if spread <= CH3_DIFF_TOL:
                val = float(np.mean(collected))
                final_1h[h_idxs[0]] = val
                final_1h[h_idxs[1]] = val
                if len(collected) == 1:
                    stats["ch2_groups_filled_partner"] += 1
                else:
                    stats["ch2_groups_equal"] += 1
            elif len(collected) == 2:
                s_low, s_high = sorted(collected)
                final_1h[h_idxs[0]] = s_low
                final_1h[h_idxs[1]] = s_high
                stats["ch2_groups_split_sorted"] += 1
            else:
                stats["ch2_groups_dropped_conflicting"] += 1
                continue

        elif n_h == 1:
            if spread <= CH3_DIFF_TOL:
                final_1h[h_idxs[0]] = float(np.mean(collected))
            else:
                stats["single_h_dropped_conflicting"] += 1
                continue

        else:
            if spread <= CH3_DIFF_TOL:
                val = float(np.mean(collected))
                for h_idx in h_idxs:
                    final_1h[h_idx] = val
            elif n_h == 2 and len(collected) == 2:
                s_low, s_high = sorted(collected)
                final_1h[h_idxs[0]] = s_low
                final_1h[h_idxs[1]] = s_high
            else:
                stats["hetero_multi_h_dropped_conflicting"] += 1
                continue

    return final_1h


def shift_signature(canon_smi: str, shift_dict: Dict[int, float]) -> Tuple[str, Tuple[float, ...]]:
    vals = tuple(sorted(round(float(v), 3) for v in shift_dict.values()))
    return (canon_smi, vals)


PERM_BUCKETS_1H = [
    "CH3_Ac",
    "CH3_O",
    "CH3_N",
    "CH3_C",
    "CH2_ring",
    "CH2_acyc",
    "CH_arom",
    "CH_sp2",
    "CH_sp3_ring",
    "CH_sp3_acyc",
]

PERM_BUCKETS_13C = [
    "C_CH3_Ac",
    "C_CH3_O",
    "C_CH3_N",
    "C_CH3_C",
    "C_arom_CH",
    "C_arom_quat",
    "C=O",
    "C_sp2_CH",
    "C_sp2_other",
    "C_CH2_ring",
    "C_CH2_acyc",
    "C_CH_ring",
    "C_CH_acyc",
    "C_quat_sp3",
]


def get_perm_bucket_names(nucleus: str) -> List[str]:
    """Return ordered list of automatic Tier-2 chemical bucket names (1-indexed via names[bid - 1])."""
    return list(PERM_BUCKETS_1H) if str(nucleus) == "1H" else list(PERM_BUCKETS_13C)


def get_diastereo_pair_info(
    mol_h: Chem.Mol,
    include_me_pairs: bool = True,
    stereospecific: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Tier-1 topological diastereotopic pair involution and 3H pooling indices
    (exact O(N) port of GNN v4 `atom_features.get_diastereo_pair_info`):
      1) `partner` of shape `(N,)` int32:
         - For every CH2 carbon (Z==6, 2 explicit Hs h1 < h2): partner[h1]=h2, partner[h2]=h1.
         - When `include_me_pairs=True`, for every parent heavy atom P bonded to exactly 2
           topologically equivalent methyl carbons (c1 < c2, identical CanonicalRankAtoms with
           chirality, each carbon having 3 explicit Hs and 1 heavy neighbor P) — covering
           i-Pr (-CHMe2), cyclic/acyclic gem-diMe (-CMe2-, =CMe2), and hindered -NMe2:
               partner[c1] = c2, partner[c2] = c1         (13C diastereotopic methyl pair)
               partner[hs1[r]] = hs2[r] for r=0,1,2       (1H diastereotopic methyl pair)
         - For stereospecific structures (e.g. 3D NMR proteins, `stereospecific=True`):
               partner[i] = i everywhere (no swapping).
      2) `pair_pool_idx` of shape `(N, 3)` int32:
         - For the 3 Hs `[ha, hb, hc]` (sorted ascending) of any Tier-1 diastereotopic methyl:
               pair_pool_idx[h] = [ha, hb, hc]
           so `ProbabilisticResNetHead` pools all 3 rotating methyl protons in lockstep.
         - For all other atoms: pair_pool_idx[i] = [i, i, i] (exact identity).
    """
    n_atoms = mol_h.GetNumAtoms()
    partner = np.arange(n_atoms, dtype=np.int32)
    pair_pool_idx = np.repeat(np.arange(n_atoms, dtype=np.int32)[:, None], 3, axis=1)
    if stereospecific:
        return partner, pair_pool_idx

    # 1. CH2 proton pairs (1H)
    for atom in mol_h.GetAtoms():
        if atom.GetAtomicNum() != 6:
            continue
        h_idxs = sorted(nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 1)
        if len(h_idxs) == 2:
            h1, h2 = h_idxs[0], h_idxs[1]
            partner[h1] = h2
            partner[h2] = h1

    # 2. Diastereotopic methyl pairs on a common parent heavy atom (13C & 1H)
    if include_me_pairs:
        try:
            ranks = list(Chem.CanonicalRankAtoms(mol_h, breakTies=False, includeChirality=True))
        except Exception:
            ranks = list(range(n_atoms))

        for parent in mol_h.GetAtoms():
            if parent.GetAtomicNum() == 1:
                continue
            me_by_rank: Dict[int, List[Tuple[int, List[int]]]] = {}
            for nb in parent.GetNeighbors():
                if nb.GetAtomicNum() != 6:
                    continue
                nb_neighbors = list(nb.GetNeighbors())
                hs = sorted(x.GetIdx() for x in nb_neighbors if x.GetAtomicNum() == 1)
                heavy_nbs = [x.GetIdx() for x in nb_neighbors if x.GetAtomicNum() != 1]
                if len(hs) == 3 and len(heavy_nbs) == 1:
                    c_idx = nb.GetIdx()
                    rk = ranks[c_idx] if c_idx < len(ranks) else c_idx
                    me_by_rank.setdefault(rk, []).append((c_idx, hs))

            for grp in me_by_rank.values():
                if len(grp) != 2:
                    continue
                grp.sort(key=lambda t: t[0])
                (c1, hs1), (c2, hs2) = grp[0], grp[1]
                if partner[c1] == c1 and partner[c2] == c2:
                    partner[c1] = c2
                    partner[c2] = c1
                if all(partner[h] == h for h in hs1 + hs2):
                    for ha, hb in zip(hs1, hs2):
                        partner[ha] = hb
                        partner[hb] = ha
                    for h in hs1:
                        pair_pool_idx[h] = hs1
                    for h in hs2:
                        pair_pool_idx[h] = hs2

    return partner, pair_pool_idx


def get_ch2_partner_indices(
    mol_h: Chem.Mol, stereospecific: bool = False, include_me_pairs: bool = False
) -> np.ndarray:
    """Backward-compatible helper returning only the local Tier-1 involution array `(N,)` int32."""
    partner, _ = get_diastereo_pair_info(
        mol_h, include_me_pairs=include_me_pairs, stereospecific=stereospecific
    )
    return partner


def get_symmetry_signal_weights(
    mol_h: Chem.Mol, shift_dict: Dict[int, float], tol: float = 1e-3
) -> np.ndarray:
    """
    Compute per-atom 1/n symmetry-equivalence signal weights of shape `(N,)` float32
    (exact O(N log N) port of GNN v4 `atom_features.get_symmetry_signal_weights`):
      - Partition observed atoms by RDKit topological symmetry class
        `Chem.CanonicalRankAtoms(mol_h, breakTies=False, includeChirality=True)`;
      - Cluster observed shifts within `tol` (1e-3 ppm) inside each symmetry class so
        equivalent atoms (CH3: 1/3, t-Bu: 1/9, symmetric Ph ortho: 1/2, equal CH2: 1/2)
        total weight 1.0 per unique experimental NMR signal while diastereotopic signals
        with distinct shifts keep weight 1.0 each;
      - Unobserved atoms get weight 0.0.
    """
    n_atoms = mol_h.GetNumAtoms()
    weights = np.zeros(n_atoms, dtype=np.float32)
    if not shift_dict:
        return weights

    try:
        ranks = list(Chem.CanonicalRankAtoms(mol_h, breakTies=False, includeChirality=True))
    except Exception:
        ranks = list(range(n_atoms))

    by_rank: Dict[int, List[Tuple[int, float]]] = {}
    for k, v in shift_dict.items():
        a_idx = int(k)
        if 0 <= a_idx < n_atoms:
            rk = ranks[a_idx] if a_idx < len(ranks) else a_idx
            by_rank.setdefault(rk, []).append((a_idx, float(v)))

    tol_f = float(tol)
    for items in by_rank.values():
        if len(items) == 1:
            weights[items[0][0]] = 1.0
            continue
        items.sort(key=lambda t: t[1])
        clusters = [[items[0]]]
        for a_idx, val in items[1:]:
            if (val - clusters[-1][-1][1]) <= tol_f:
                clusters[-1].append((a_idx, val))
            else:
                clusters.append([(a_idx, val)])
        for cl in clusters:
            inv_n = np.float32(1.0 / float(len(cl)))
            for a_idx, _ in cl:
                weights[a_idx] = inv_n
    return weights


def _is_carbonyl_carbon(atom: Chem.Atom) -> bool:
    if atom.GetAtomicNum() != 6:
        return False
    for b in atom.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(atom).GetAtomicNum() == 8:
            return True
    return False


def _methyl_parent_bucket_offset(methyl_carbon: Chem.Atom) -> int:
    """Classify a CH3 carbon by its single heavy neighbor: 0=Ac(C=O), 1=O, 2=N, 3=C/S/P/other."""
    heavy_nbs = [nb for nb in methyl_carbon.GetNeighbors() if nb.GetAtomicNum() != 1]
    if len(heavy_nbs) != 1:
        return 3
    gp = heavy_nbs[0]
    if _is_carbonyl_carbon(gp):
        return 0
    z = gp.GetAtomicNum()
    if z == 8:
        return 1
    if z == 7:
        return 2
    return 3


def classify_perm_bucket(mol_h: Chem.Mol, atom_idx: int, nucleus: str) -> int:
    """
    Return 1-based automatic Tier-2 chemical bucket ID for `atom_idx`, or 0 if ineligible
    (wrong element or exchangeable OH/NH/SH proton). Exact parity with GNN v4.
    """
    a = mol_h.GetAtomWithIdx(int(atom_idx))
    if str(nucleus) == "1H":
        if a.GetAtomicNum() != 1:
            return 0
        nbs = list(a.GetNeighbors())
        if not nbs:
            return 0
        p = nbs[0]
        if p.GetAtomicNum() != 6:
            return 0  # exclude exchangeable OH/NH/SH
        nh = sum(1 for nb in p.GetNeighbors() if nb.GetAtomicNum() == 1)
        if nh == 3:
            return 1 + _methyl_parent_bucket_offset(p)
        if nh == 2:
            return 5 if p.IsInRing() else 6
        if nh == 1:
            if p.GetIsAromatic():
                return 7
            if p.GetHybridization() == Chem.rdchem.HybridizationType.SP2:
                return 8
            return 9 if p.IsInRing() else 10
        return 0
    else:
        if a.GetAtomicNum() != 6:
            return 0
        nh = sum(1 for nb in a.GetNeighbors() if nb.GetAtomicNum() == 1)
        hyb = a.GetHybridization()
        if a.GetIsAromatic():
            return 5 if nh == 1 else 6
        if _is_carbonyl_carbon(a):
            return 7
        if hyb == Chem.rdchem.HybridizationType.SP2:
            return 8 if nh == 1 else 9
        if hyb == Chem.rdchem.HybridizationType.SP:
            return 9
        if nh == 3:
            return 1 + _methyl_parent_bucket_offset(a)
        if nh == 2:
            return 10 if a.IsInRing() else 11
        if nh == 1:
            return 12 if a.IsInRing() else 13
        return 14


def get_perm_bucket_and_unit_ids(
    mol_h: Chem.Mol,
    shift_dict: Dict[int, float],
    nucleus: str,
    tier1_partner: Optional[np.ndarray] = None,
    tol: float = 1e-3,
    stereospecific: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Precompute per-atom Tier-2 chemical bucket IDs (`perm_bucket`, `(N,)` int16) and
    atomic signal-unit IDs (`perm_unit`, `(N,)` int32) in strictly O(N log N) time
    (exact parity with GNN v4 `atom_features.get_perm_bucket_and_unit_ids`).
    """
    n_atoms = mol_h.GetNumAtoms()
    perm_bucket = np.zeros(n_atoms, dtype=np.int16)
    perm_unit = np.full(n_atoms, -1, dtype=np.int32)
    if stereospecific or not shift_dict:
        return perm_bucket, perm_unit

    val_dict = {int(k): float(v) for k, v in shift_dict.items() if 0 <= int(k) < n_atoms}
    if not val_dict:
        return perm_bucket, perm_unit

    try:
        ranks = list(Chem.CanonicalRankAtoms(mol_h, breakTies=False, includeChirality=True))
    except Exception:
        ranks = list(range(n_atoms))

    is_1h = str(nucleus) == "1H"
    tol_f = float(tol)

    # Exclude Tier-1 diastereotopic methyl atoms so Tier 2 never interferes with Tier 1
    tier1_me_atoms = set()
    if tier1_partner is not None:
        for i in range(n_atoms):
            if int(tier1_partner[i]) != i:
                a = mol_h.GetAtomWithIdx(i)
                if a.GetAtomicNum() == 6:
                    tier1_me_atoms.add(i)
                elif a.GetAtomicNum() == 1:
                    nbs = list(a.GetNeighbors())
                    if nbs and nbs[0].GetAtomicNum() == 6:
                        nh_p = sum(1 for nb in nbs[0].GetNeighbors() if nb.GetAtomicNum() == 1)
                        if nh_p == 3:
                            tier1_me_atoms.add(i)

    next_uid = 0
    handled_atoms = set()

    # Group 1H CH2 protons per parent carbon (and symmetry-equivalent CH2 carbons with matching shift pair)
    if is_1h:
        ch2_groups: Dict[Tuple[int, int, int], List[Tuple[Tuple[float, ...], List[int]]]] = {}
        for c in mol_h.GetAtoms():
            if c.GetAtomicNum() != 6:
                continue
            hs = sorted(nb.GetIdx() for nb in c.GetNeighbors() if nb.GetAtomicNum() == 1)
            if len(hs) != 2:
                continue
            obs_hs = [h for h in hs if h in val_dict and h not in tier1_me_atoms]
            if not obs_hs:
                continue
            bid = 5 if c.IsInRing() else 6
            c_idx = c.GetIdx()
            c_rk = ranks[c_idx] if c_idx < len(ranks) else c_idx
            sh_tup = tuple(sorted(val_dict[h] for h in obs_hs))
            ch2_groups.setdefault((bid, c_rk, len(obs_hs)), []).append((sh_tup, obs_hs))
            for h in obs_hs:
                handled_atoms.add(h)

        for (bid, _c_rk, _n_obs), entries in ch2_groups.items():
            clusters = []
            for sh_tup, obs_hs in entries:
                placed = False
                for cl in clusters:
                    ref_sh = cl[0][0]
                    if all(abs(a - b) <= tol_f for a, b in zip(sh_tup, ref_sh)):
                        cl.append((sh_tup, obs_hs))
                        placed = True
                        break
                if not placed:
                    clusters.append([(sh_tup, obs_hs)])
            for cl in clusters:
                uid = next_uid
                next_uid += 1
                for _sh, obs_hs in cl:
                    for h in obs_hs:
                        perm_bucket[h] = bid
                        perm_unit[h] = uid

    # Remaining observed atoms: cluster by (bucket, sym_rank) and shift within tol
    by_b_rk: Dict[Tuple[int, int], List[Tuple[int, float]]] = {}
    for a_idx, val in val_dict.items():
        if a_idx in handled_atoms or a_idx in tier1_me_atoms or a_idx >= n_atoms:
            continue
        bid = classify_perm_bucket(mol_h, a_idx, nucleus)
        if bid <= 0:
            continue
        rk = ranks[a_idx] if a_idx < len(ranks) else a_idx
        by_b_rk.setdefault((bid, rk), []).append((a_idx, val))

    for (bid, _rk), items in by_b_rk.items():
        items.sort(key=lambda t: (t[1], t[0]))
        clusters = [[items[0]]]
        for a_idx, val in items[1:]:
            if (val - clusters[-1][-1][1]) <= tol_f:
                clusters[-1].append((a_idx, val))
            else:
                clusters.append([(a_idx, val)])
        for cl in clusters:
            uid = next_uid
            next_uid += 1
            for a_idx, _ in cl:
                perm_bucket[a_idx] = bid
                perm_unit[a_idx] = uid

    return perm_bucket, perm_unit


def _compute_signed_tetrahedral_volumes(mol_h: Chem.Mol, pos: Optional[np.ndarray]) -> np.ndarray:
    """
    Compute SE(3)-invariant (rotation/translation invariant, reflection-antisymmetric)
    local signed tetrahedral volume for every degree-4 atom and propagate prochiral
    signed orientation to attached hydrogens. Strictly O(N).
    Enables distinguishing stereospecifically assigned diastereotopic protons (e.g.
    protein HB2/HB3) from 3D coordinates alone.
    """
    n_atoms = mol_h.GetNumAtoms()
    out = np.zeros(n_atoms, dtype=np.float32)
    if pos is None:
        return out

    # Order neighbors deterministically by (atomic_num, degree, is_in_ring, canonical_idx)
    # Using topological invariants ensures rotational invariance; ties break only on chiral H pairs
    for atom in mol_h.GetAtoms():
        idx = atom.GetIdx()
        nbs = list(atom.GetNeighbors())
        if len(nbs) != 4:
            continue
        # Sort heavy neighbors before H, by (atomic_num, degree, total_valence, in_ring)
        nbs_sorted = sorted(
            nbs,
            key=lambda a: (
                -a.GetAtomicNum(),
                -a.GetDegree(),
                -a.GetTotalValence(),
                -int(a.IsInRing()),
                a.GetIdx(),
            ),
        )
        p0 = pos[idx]
        v1 = pos[nbs_sorted[0].GetIdx()] - p0
        v2 = pos[nbs_sorted[1].GetIdx()] - p0
        v3 = pos[nbs_sorted[2].GetIdx()] - p0
        v4 = pos[nbs_sorted[3].GetIdx()] - p0
        # Normalized signed volume of tetrahedron formed by first 3 vs 4th neighbor
        n1 = np.linalg.norm(v1) + 1e-8
        n2 = np.linalg.norm(v2) + 1e-8
        n3 = np.linalg.norm(v3) + 1e-8
        vol = float(np.dot(np.cross(v1 / n1, v2 / n2), v3 / n3))
        out[idx] = np.clip(vol, -1.0, 1.0)

        # For CH2 carbons (2 heavy + 2 H): assign opposite signed orientation to each H
        # relative to the ordered heavy-atom frame (v_heavy1 x v_heavy2) . v_H
        if atom.GetAtomicNum() == 6:
            h_nbs = [nb for nb in nbs if nb.GetAtomicNum() == 1]
            c_nbs = [nb for nb in nbs if nb.GetAtomicNum() != 1]
            if len(h_nbs) == 2 and len(c_nbs) == 2:
                c_nbs.sort(key=lambda a: (-a.GetAtomicNum(), -a.GetDegree(), -a.GetTotalValence(), a.GetIdx()))
                u1 = pos[c_nbs[0].GetIdx()] - p0
                u2 = pos[c_nbs[1].GetIdx()] - p0
                cross = np.cross(u1, u2)
                cnorm = float(np.linalg.norm(cross)) + 1e-8
                for h_nb in h_nbs:
                    uh = pos[h_nb.GetIdx()] - p0
                    proj = float(np.dot(cross, uh) / (cnorm * (float(np.linalg.norm(uh)) + 1e-8)))
                    out[h_nb.GetIdx()] = np.clip(proj, -1.0, 1.0)
    return out


def _compute_local_topo_distances(mol_h: Chem.Mol, max_hops: int = 3) -> Dict[Tuple[int, int], int]:
    """
    Compute exact shortest topological distances up to `max_hops` (1, 2, 3) for every atom
    via bounded local BFS. Because molecular degree <= 6, each atom visits at most ~50
    neighbors -> strictly O(N) time and memory even on 10,000-atom proteins!
    """
    n_atoms = mol_h.GetNumAtoms()
    adj: List[List[int]] = [[] for _ in range(n_atoms)]
    for b in mol_h.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[i].append(j)
        adj[j].append(i)

    dists: Dict[Tuple[int, int], int] = {}
    for src in range(n_atoms):
        visited = {src: 0}
        frontier = [src]
        for hop in range(1, max_hops + 1):
            next_frontier = []
            for u in frontier:
                for v in adj[u]:
                    if v not in visited:
                        visited[v] = hop
                        dists[(src, v)] = hop
                        if hop < max_hops:
                            next_frontier.append(v)
            frontier = next_frontier
            if not frontier:
                break
    return dists


def featurize_mol_sparse(
    mol_h: Chem.Mol,
    has_3d: bool = False,
    r_cut: float = 5.0,
    max_spatial_neighbors: int = 32,
    include_2hop_when_2d: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Featurize an RDKit molecule with explicit hydrogens into strictly O(N) sparse graph arrays:
      - node_attr:  (N, F_node) float32
      - src:        (E,) int32
      - dst:        (E,) int32
      - edge_attr:  (E, F_edge) float32

    NEVER constructs any N x N matrix! Uses scipy.spatial.cKDTree for 3D radius queries
    so both time and memory scale linearly O(N) for small molecules AND large proteins.
    """
    pt = Chem.GetPeriodicTable()
    mol = Chem.Mol(mol_h)
    n_atoms = mol.GetNumAtoms()

    pos: Optional[np.ndarray] = None
    if has_3d and mol.GetNumConformers() > 0:
        p = np.asarray(mol.GetConformer(0).GetPositions(), dtype=np.float32)
        if p.shape == (n_atoms, 3) and np.isfinite(p).all():
            pos = p
        else:
            has_3d = False
    else:
        has_3d = False

    if has_3d:
        try:
            Chem.rdmolops.AssignStereochemistryFrom3D(mol, confId=0)
        except Exception:
            pass

    try:
        rdPartialCharges.ComputeGasteigerCharges(mol)
    except Exception:
        pass

    mmff_p = None
    try:
        mmff_p = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol)
    except Exception:
        mmff_p = None

    # Ring info (same-ring check in O(ring_size) via atom-to-rings sets)
    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    atom_ring_ids: List[set] = [set() for _ in range(n_atoms)]
    for r_id, ring in enumerate(atom_rings):
        for a_idx in ring:
            atom_ring_ids[a_idx].add(r_id)

    # CH2 permutation-symmetric context features (O(N))
    has_chiral_center = any(
        a.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms()
    )
    try:
        canon_ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    except Exception:
        canon_ranks = list(range(n_atoms))

    ch2_ctx = np.zeros((n_atoms, 3), dtype=np.float32)
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 6:
            continue
        nbs = list(atom.GetNeighbors())
        h_idxs = [nb.GetIdx() for nb in nbs if nb.GetAtomicNum() == 1]
        if len(h_idxs) != 2:
            continue
        heavy_idxs = [nb.GetIdx() for nb in nbs if nb.GetAtomicNum() != 1]
        in_ring = 1.0 if atom.IsInRing() else 0.0
        chiral_flag = 1.0 if has_chiral_center else 0.0
        asym_flag = (
            1.0
            if (len(heavy_idxs) == 2 and canon_ranks[heavy_idxs[0]] != canon_ranks[heavy_idxs[1]])
            else 0.0
        )
        for hi in h_idxs:
            ch2_ctx[hi] = (in_ring, chiral_flag, asym_flag)

    # Signed tetrahedral volume (O(N))
    tet_vol = _compute_signed_tetrahedral_volumes(mol, pos)

    # Build covalent edge map & bounded 3-hop topological distances (strictly O(N))
    bond_map: Dict[Tuple[int, int], Chem.Bond] = {}
    bonded_pairs = set()
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bond_map[(u, v)] = b
        bond_map[(v, u)] = b
        bonded_pairs.add((u, v))
        bonded_pairs.add((v, u))

    topo_dists = _compute_local_topo_distances(mol, max_hops=3)

    # Sparse 3D spatial neighbor search via cKDTree (strictly O(N log N), O(N) edges!)
    atomic_nums = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int32)
    is_aromatic = np.array([1.0 if a.GetIsAromatic() else 0.0 for a in mol.GetAtoms()], dtype=np.float32)
    is_hetero = np.array([1.0 if z not in (1, 6) else 0.0 for z in atomic_nums], dtype=np.float32)
    env_elem_idx = {z: idx for idx, z in enumerate(ENV_3D_ELEMENTS)}

    env_3d = np.zeros((n_atoms, len(ENV_3D_ELEMENTS) + 4), dtype=np.float32)
    spatial_edges: List[Tuple[int, int, float]] = []

    if has_3d and pos is not None and n_atoms > 1:
        tree = cKDTree(pos)
        k_query = min(n_atoms, max_spatial_neighbors + 1)
        dists_knn, idxs_knn = tree.query(pos, k=k_query, distance_upper_bound=float(r_cut))
        if k_query == 1:
            dists_knn = dists_knn[:, None]
            idxs_knn = idxs_knn[:, None]

        for i in range(n_atoms):
            min_nb_heavy = np.inf
            for col in range(k_query):
                d = float(dists_knn[i, col])
                j = int(idxs_knn[i, col])
                if j >= n_atoms or not np.isfinite(d) or j == i or d <= 0.1 or d > r_cut:
                    continue
                safe_d = max(d, 0.5)
                inv_r3 = min(1.0 / (safe_d ** 3), 1.0)
                e_idx = env_elem_idx.get(int(atomic_nums[j]), len(ENV_3D_ELEMENTS))
                env_3d[i, e_idx] += inv_r3
                env_3d[i, len(ENV_3D_ELEMENTS) + 1] += inv_r3 * is_aromatic[j]
                env_3d[i, len(ENV_3D_ELEMENTS) + 2] += inv_r3 * is_hetero[j]
                if atomic_nums[j] > 1 and (i, j) not in bonded_pairs:
                    if d < min_nb_heavy:
                        min_nb_heavy = d
                spatial_edges.append((i, j, d))
            if np.isfinite(min_nb_heavy):
                env_3d[i, len(ENV_3D_ELEMENTS) + 3] = min(1.0 / max(min_nb_heavy, 0.5), 2.0)

    # Assemble node feature matrix (N, F_node) — strictly O(N)
    node_feats: List[List[float]] = []
    for i in range(n_atoms):
        a = mol.GetAtomWithIdx(i)
        z = int(atomic_nums[i])
        n_h_nb = sum(1 for nb in a.GetNeighbors() if nb.GetAtomicNum() == 1)
        is_conj = any(b.GetIsConjugated() for b in a.GetBonds())
        is_donor = 1.0 if (z in (7, 8, 16) and n_h_nb > 0) else 0.0
        is_acceptor = 1.0 if (z in (7, 8, 9, 16) and a.GetFormalCharge() <= 0) else 0.0

        try:
            gc = float(a.GetProp("_GasteigerCharge"))
            if not np.isfinite(gc):
                gc = 0.0
            gc = float(np.clip(gc, -2.0, 2.0))
        except Exception:
            gc = 0.0

        ct = a.GetChiralTag()
        chiral_oh = [1.0 if ct == c else 0.0 for c in CHIRAL_VOCAB]
        chiral_oh.append(1.0 if ct != Chem.rdchem.ChiralType.CHI_UNSPECIFIED else 0.0)

        mmff_oh = [0.0] * (len(MMFF94_ATOM_TYPES) + 1)
        if mmff_p is not None:
            mt = mmff_p.GetMMFFAtomType(i)
            mmff_oh[_MMFF_INDEX.get(mt, len(MMFF94_ATOM_TYPES))] = 1.0
        else:
            mmff_oh[-1] = 1.0

        feat: List[float] = []
        feat.extend(_onehot_other(z, ATOM_NUM_VOCAB))                         # 14
        feat.extend(_onehot_other(a.GetFormalCharge(), CHARGE_VOCAB))         # 6
        feat.extend(_onehot_other(a.GetDegree(), DEGREE_VOCAB))               # 8
        feat.append(float(a.GetTotalValence()) / 6.0)                         # 1
        feat.extend(_onehot_other(a.GetTotalValence(), VALENCE_VOCAB))        # 7
        feat.extend(_onehot_other(pt.GetDefaultValence(z), DEFAULT_VALENCE_VOCAB))  # 7
        feat.extend(_onehot_other(a.GetHybridization(), HYB_VOCAB))           # 8
        feat.extend(_onehot_other(n_h_nb, NUM_H_VOCAB))                       # 6
        feat.extend([
            gc,
            ELECTRONEGATIVITIES.get(z, 2.5) / 4.0,
            float(pt.GetRcovalent(z)) / 2.0,
            float(pt.GetRvdw(z)) / 2.5,
            1.0 if a.GetIsAromatic() else 0.0,
            1.0 if a.IsInRing() else 0.0,
            1.0 if is_conj else 0.0,
            is_donor,
            is_acceptor,
        ])                                                                    # 9
        feat.extend(1.0 if a.IsInRingSize(rs) else 0.0 for rs in RING_SIZES)  # 6
        feat.extend(chiral_oh)                                                # 5
        feat.append(float(tet_vol[i]))                                        # 1
        feat.extend(mmff_oh)                                                  # 52
        feat.extend(ch2_ctx[i].tolist())                                      # 3
        feat.extend(env_3d[i].tolist())                                       # 12
        feat.append(1.0 if has_3d else 0.0)                                   # 1
        node_feats.append(feat)

    node_attr = np.asarray(node_feats, dtype=np.float32)  # Total = 146 dims

    # Build unified undirected sparse edge set: covalent + 3D spatial (or 2-hop if 2D-only)
    edge_pairs_dist: Dict[Tuple[int, int], float] = {}

    # 1. Always add all covalent bonds (both directions)
    for (u, v) in bonded_pairs:
        if has_3d and pos is not None:
            d = float(np.linalg.norm(pos[u] - pos[v]))
        else:
            d = -1.0
        edge_pairs_dist[(u, v)] = d

    # 2. Add 3D spatial edges (symmetrized so graph stays undirected)
    if has_3d and spatial_edges:
        for u, v, d in spatial_edges:
            if (u, v) not in edge_pairs_dist:
                edge_pairs_dist[(u, v)] = d
            if (v, u) not in edge_pairs_dist:
                edge_pairs_dist[(v, u)] = d
    elif include_2hop_when_2d:
        # In 2D-only mode, adding 2-hop covalent edges preserves angular / geminal context
        # in O(N) (each atom has <= ~12 2-hop neighbors)
        for (u, v), hop in topo_dists.items():
            if hop == 2 and (u, v) not in edge_pairs_dist:
                edge_pairs_dist[(u, v)] = -1.0

    n_edges = len(edge_pairs_dist)
    src = np.empty(n_edges, dtype=np.int32)
    dst = np.empty(n_edges, dtype=np.int32)
    dists_arr = np.empty(n_edges, dtype=np.float32)
    is_cov_arr = np.zeros(n_edges, dtype=bool)
    edge_attr = np.zeros((n_edges, 27), dtype=np.float32)

    bt_to_idx = {bt: idx for idx, bt in enumerate(BOND_TYPE_VOCAB)}
    stereo_z = (Chem.rdchem.BondStereo.STEREOZ, Chem.rdchem.BondStereo.STEREOCIS)
    stereo_e = (Chem.rdchem.BondStereo.STEREOE, Chem.rdchem.BondStereo.STEREOTRANS)

    for e_i, ((u, v), d) in enumerate(edge_pairs_dist.items()):
        src[e_i] = u
        dst[e_i] = v
        dists_arr[e_i] = d

        b = bond_map.get((u, v), None)
        if b is not None:
            is_cov_arr[e_i] = True
            edge_attr[e_i, 0] = 1.0  # is_covalent
            edge_attr[e_i, 1 + bt_to_idx.get(b.GetBondType(), 4)] = 1.0  # [1..5]

            st = b.GetStereo()
            if st in stereo_z:
                edge_attr[e_i, 6] = 1.0
            elif st in stereo_e:
                edge_attr[e_i, 7] = 1.0
            else:
                edge_attr[e_i, 8] = 1.0

            if b.GetIsConjugated():
                edge_attr[e_i, 9] = 1.0
            if b.IsInRing():
                edge_attr[e_i, 10] = 1.0
        else:
            edge_attr[e_i, 5] = 1.0  # non-covalent / spatial bond bucket
            edge_attr[e_i, 8] = 1.0  # stereo NONE

        if atom_ring_ids[u] and atom_ring_ids[v] and not atom_ring_ids[u].isdisjoint(atom_ring_ids[v]):
            edge_attr[e_i, 11] = 1.0

        hop = topo_dists.get((u, v), 4)
        edge_attr[e_i, 12 + (hop if hop < 4 else 4) - 1] = 1.0

    # Vectorized continuous 3D edge features [16..26]
    valid_d = dists_arr > 0.0
    if np.any(valid_d):
        dv = dists_arr[valid_d]
        edge_attr[valid_d, 16] = 1.0
        cut = np.where(dv < r_cut, 0.5 * (np.cos(np.pi * dv / r_cut) + 1.0), 0.0).astype(np.float32)
        inv_two_sig2 = np.float32(0.5 / (RBF_SIGMA ** 2))
        diff = dv[:, None] - RBF_CENTERS[None, :]
        edge_attr[valid_d, 17:25] = np.exp(-inv_two_sig2 * (diff * diff)) * cut[:, None]
        safe_d = np.maximum(dv, 0.5)
        inv_r3 = np.minimum(1.0 / (safe_d ** 3), 1.0)
        cov_v = is_cov_arr[valid_d]
        edge_attr[valid_d, 25] = np.where(cov_v, inv_r3, inv_r3 * cut)
        edge_attr[valid_d, 26] = np.minimum(dv / r_cut, 1.5)

    return node_attr, src, dst, edge_attr


def _featurize_worker(task):
    """Multiprocessing worker: prepare 3D/H + O(N) sparse featurization + v4 symmetry/Tier-1/Tier-2 metadata."""
    mol_bytes, pending_13c, pending_1h, gen_3d, r_cut, max_spatial_neighbors, seed = task
    mol = Chem.Mol(mol_bytes)
    local_stats: collections.Counter = collections.Counter()
    mol_h, has_3d = prepare_mol_with_hs(mol, gen_3d=gen_3d, seed=seed, stats=local_stats)
    node_attr, src, dst, edge_attr = featurize_mol_sparse(
        mol_h,
        has_3d=has_3d,
        r_cut=r_cut,
        max_spatial_neighbors=max_spatial_neighbors,
    )
    ch2_partner, pair_pool_idx = get_diastereo_pair_info(
        mol_h, include_me_pairs=True, stereospecific=False
    )
    ch2_partner_ch2only, _ = get_diastereo_pair_info(
        mol_h, include_me_pairs=False, stereospecific=False
    )

    spec_meta_13c = []
    for _ck, cleaned in pending_13c:
        sw = get_symmetry_signal_weights(mol_h, cleaned, tol=1e-3)
        pb, pu = get_perm_bucket_and_unit_ids(
            mol_h, cleaned, "13C", tier1_partner=ch2_partner, tol=1e-3
        )
        spec_meta_13c.append((sw, pb, pu))

    spec_meta_1h = []
    for _hk, cleaned in pending_1h:
        sw = get_symmetry_signal_weights(mol_h, cleaned, tol=1e-3)
        pb, pu = get_perm_bucket_and_unit_ids(
            mol_h, cleaned, "1H", tier1_partner=ch2_partner, tol=1e-3
        )
        spec_meta_1h.append((sw, pb, pu))

    return (
        node_attr, src, dst, edge_attr,
        ch2_partner, ch2_partner_ch2only, pair_pool_idx,
        spec_meta_13c, spec_meta_1h,
        has_3d, dict(local_stats),
    )


def _stream_sdf_source(
    sdf_path: str,
    source_tag: str,
    allowed_atomic_nums: set,
    max_n: int,
    min_signals: int,
    all_spectra: bool,
    gen_3d: bool,
    r_cut: float,
    max_spatial_neighbors: int,
    seed: int,
    stats: collections.Counter,
    seen_sig_13c: set,
    seen_sig_1h: set,
    records_13c: List[dict],
    records_1h: List[dict],
    audit_samples: Dict[str, List[dict]],
    workers: int = 16,
):
    def _log_sample(cat: str, rec_idx: int, mol_id: str, detail: str):
        if len(audit_samples[cat]) < 10:
            audit_samples[cat].append({"rec": rec_idx, "id": mol_id, "detail": detail})

    print(f"Streaming & filtering {sdf_path} (source={source_tag})...")
    suppl = Chem.ForwardSDMolSupplier(sdf_path, removeHs=False, sanitize=False)
    pending_jobs = []

    for rec_idx, raw_mol in enumerate(tqdm(suppl, desc=f"scan:{source_tag}")):
        stats[f"{source_tag}_total_records"] += 1
        if raw_mol is None:
            stats["drop_rdkit_parse_none"] += 1
            continue

        props = raw_mol.GetPropsAsDict()
        mol_id = str(props.get("nmrshiftdb2 ID", rec_idx))
        c_keys = sorted(k for k in props if k.startswith("Spectrum 13C"))
        h_keys = sorted(k for k in props if k.startswith("Spectrum 1H"))
        if not c_keys and not h_keys:
            stats["skip_no_13c_or_1h"] += 1
            continue

        if not all_spectra:
            c_keys = c_keys[:1]
            h_keys = h_keys[:1]

        mol = Chem.Mol(raw_mol)
        try:
            Chem.SanitizeMol(mol)
        except Exception as e:
            stats["drop_sanitize_fail"] += 1
            _log_sample("drop_sanitize_fail", rec_idx, mol_id, str(e).splitlines()[0][:100])
            continue

        if len(Chem.GetMolFrags(mol)) != 1:
            stats["drop_multi_fragment"] += 1
            _log_sample("drop_multi_fragment", rec_idx, mol_id, Chem.MolToSmiles(Chem.RemoveHs(mol))[:80])
            continue

        if any(a.GetNumRadicalElectrons() != 0 for a in mol.GetAtoms()):
            stats["drop_radical"] += 1
            _log_sample("drop_radical", rec_idx, mol_id, Chem.MolToSmiles(Chem.RemoveHs(mol))[:80])
            continue

        if any(b.GetBondType() not in BOND_TYPE_VOCAB for b in mol.GetBonds()):
            stats["drop_unspecified_or_dative_bond"] += 1
            _log_sample("drop_unspecified_or_dative_bond", rec_idx, mol_id, Chem.MolToSmiles(Chem.RemoveHs(mol))[:80])
            continue

        if allowed_atomic_nums is not None:
            bad_elems = sorted({a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() not in allowed_atomic_nums})
            if bad_elems:
                stats["drop_disallowed_element"] += 1
                for el in bad_elems:
                    stats[f"drop_elem_{el}"] += 1
                _log_sample("drop_disallowed_element", rec_idx, mol_id, f"elems={bad_elems}")
                continue

        n_orig_atoms = mol.GetNumAtoms()
        if max_n > 0:
            est_tot = n_orig_atoms + sum(a.GetTotalNumHs(includeNeighbors=False) for a in mol.GetAtoms())
            if est_tot > max_n:
                stats["drop_too_large"] += 1
                continue

        canon_smi = get_canonical_smiles(mol)

        mol_h_topo = Chem.AddHs(mol, addCoords=False)
        if max_n > 0 and mol_h_topo.GetNumAtoms() > max_n:
            stats["drop_too_large"] += 1
            continue

        pending_13c = []
        for ck in c_keys:
            raw_s, had_err = parse_spectrum_string(props[ck])
            if had_err:
                stats["13c_spec_parse_error"] += 1
            cleaned = clean_13c_spectrum(mol_h_topo, n_orig_atoms, raw_s, stats)
            if cleaned is None or len(cleaned) < min_signals:
                if cleaned is not None and len(cleaned) < min_signals:
                    stats["13c_spec_too_few_signals"] += 1
                continue
            sig = shift_signature(canon_smi, cleaned)
            if sig in seen_sig_13c:
                stats["13c_exact_dups_skipped"] += 1
                continue
            seen_sig_13c.add(sig)
            pending_13c.append((ck, cleaned))

        pending_1h = []
        for hk in h_keys:
            raw_s, had_err = parse_spectrum_string(props[hk])
            if had_err:
                stats["1h_spec_parse_error"] += 1
            cleaned = clean_1h_spectrum(mol_h_topo, n_orig_atoms, raw_s, stats)
            if cleaned is None or len(cleaned) < min_signals:
                if cleaned is not None and len(cleaned) < min_signals:
                    stats["1h_spec_too_few_signals"] += 1
                continue
            sig = shift_signature(canon_smi, cleaned)
            if sig in seen_sig_1h:
                stats["1h_exact_dups_skipped"] += 1
                continue
            seen_sig_1h.add(sig)
            pending_1h.append((hk, cleaned))

        if not pending_13c and not pending_1h:
            continue

        pending_jobs.append((
            mol.ToBinary(),
            canon_smi,
            mol_id,
            pending_13c,
            pending_1h,
        ))

    if not pending_jobs:
        return

    worker_args = [
        (job[0], job[3], job[4], gen_3d, r_cut, max_spatial_neighbors, seed)
        for job in pending_jobs
    ]
    n_workers = max(1, min(int(workers), len(worker_args)))
    print(f"Featurizing {len(worker_args)} molecules from {source_tag} using {n_workers} workers...")

    def _collect(job_meta, res):
        _, canon_smi, mol_id, pending_13c, pending_1h = job_meta
        (
            node_attr, src, dst, edge_attr,
            ch2_partner, ch2_partner_ch2only, pair_pool_idx,
            spec_meta_13c, spec_meta_1h,
            has_3d, local_stats,
        ) = res
        stats.update(local_stats)
        n_nodes = node_attr.shape[0]

        for (ck, cleaned), (sw, pb, pu) in zip(pending_13c, spec_meta_13c):
            shift = np.zeros(n_nodes, dtype=np.float32)
            mask = np.zeros(n_nodes, dtype=bool)
            for a_idx, val in cleaned.items():
                shift[a_idx] = val
                mask[a_idx] = True
            records_13c.append({
                "node_attr": node_attr,
                "src": src,
                "dst": dst,
                "edge_attr": edge_attr,
                "shift": shift,
                "mask": mask,
                "sym_weight": sw,
                "ch2_partner": ch2_partner,
                "ch2_partner_ch2only": ch2_partner_ch2only,
                "pair_pool_idx": pair_pool_idx,
                "perm_bucket": pb,
                "perm_unit": pu,
                "canon_smi": canon_smi,
                "mol_id": f"{mol_id}:{ck}",
                "has_3d": has_3d,
                "source": source_tag,
            })
            stats[f"13c_kept_{source_tag}"] += 1

        for (hk, cleaned), (sw, pb, pu) in zip(pending_1h, spec_meta_1h):
            shift = np.zeros(n_nodes, dtype=np.float32)
            mask = np.zeros(n_nodes, dtype=bool)
            for a_idx, val in cleaned.items():
                shift[a_idx] = val
                mask[a_idx] = True
            records_1h.append({
                "node_attr": node_attr,
                "src": src,
                "dst": dst,
                "edge_attr": edge_attr,
                "shift": shift,
                "mask": mask,
                "sym_weight": sw,
                "ch2_partner": ch2_partner,
                "ch2_partner_ch2only": ch2_partner_ch2only,
                "pair_pool_idx": pair_pool_idx,
                "perm_bucket": pb,
                "perm_unit": pu,
                "canon_smi": canon_smi,
                "mol_id": f"{mol_id}:{hk}",
                "has_3d": has_3d,
                "source": source_tag,
            })
            stats[f"1h_kept_{source_tag}"] += 1

    if n_workers == 1:
        for job, w_arg in tqdm(zip(pending_jobs, worker_args), total=len(pending_jobs), desc=f"feat:{source_tag}"):
            _collect(job, _featurize_worker(w_arg))
    else:
        with mp.Pool(processes=n_workers) as pool:
            for job, res in tqdm(
                zip(pending_jobs, pool.imap(_featurize_worker, worker_args, chunksize=4)),
                total=len(pending_jobs),
                desc=f"feat:{source_tag}",
            ):
                _collect(job, res)


def save_sparse_dataset(
    records: List[dict],
    out_path: str,
    nucleus: str,
    train_split: float,
    val_split: float,
    seed: int,
    extra_meta: dict,
):
    """Pack sparse graphs into flat CSR-indexed arrays and save compressed .npz."""
    if not records:
        print(f"[{nucleus}] No records to save!")
        return {}

    n_mols = len(records)
    splits = np.empty(n_mols, dtype=np.int8)
    split_smis = {"train": set(), "val": set(), "test": set()}
    split_counts = collections.Counter()
    split_3d = collections.Counter()

    for i, rec in enumerate(records):
        sp = assign_split_by_smiles(rec["canon_smi"], train_split=train_split, val_split=val_split, seed=seed)
        splits[i] = SPLIT_TO_INT[sp]
        split_smis[sp].add(rec["canon_smi"])
        split_counts[sp] += 1
        if rec["has_3d"]:
            split_3d[sp] += 1

    assert len(split_smis["train"] & split_smis["val"]) == 0, "FATAL: train/val SMILES leak"
    assert len(split_smis["train"] & split_smis["test"]) == 0, "FATAL: train/test SMILES leak"
    assert len(split_smis["val"] & split_smis["test"]) == 0, "FATAL: val/test SMILES leak"

    n_node = np.array([r["node_attr"].shape[0] for r in records], dtype=np.int32)
    n_edge = np.array([r["src"].shape[0] for r in records], dtype=np.int32)
    has_3d = np.array([r["has_3d"] for r in records], dtype=bool)
    smi = np.array([r["canon_smi"] for r in records], dtype=object)
    mol_id = np.array([r["mol_id"] for r in records], dtype=object)
    source = np.array([r["source"] for r in records], dtype=object)

    node_attr = np.concatenate([r["node_attr"] for r in records], axis=0).astype(np.float32)
    edge_attr = np.concatenate([r["edge_attr"] for r in records], axis=0).astype(np.float32)
    src = np.concatenate([r["src"] for r in records], axis=0).astype(np.int32)
    dst = np.concatenate([r["dst"] for r in records], axis=0).astype(np.int32)
    shift = np.concatenate([r["shift"] for r in records], axis=0).astype(np.float32)
    mask = np.concatenate([r["mask"] for r in records], axis=0).astype(bool)
    sym_weight = np.concatenate([r["sym_weight"] for r in records], axis=0).astype(np.float32)
    ch2_partner = np.concatenate([r["ch2_partner"] for r in records], axis=0).astype(np.int32)
    ch2_partner_ch2only = np.concatenate([r["ch2_partner_ch2only"] for r in records], axis=0).astype(np.int32)
    pair_pool_idx = np.concatenate([r["pair_pool_idx"] for r in records], axis=0).astype(np.int32)
    perm_bucket = np.concatenate([r["perm_bucket"] for r in records], axis=0).astype(np.int16)
    perm_unit = np.concatenate([r["perm_unit"] for r in records], axis=0).astype(np.int32)

    # Diagnostic summary for v4 symmetry weighting, Tier-1 pairs, and Tier-2 buckets
    n_labeled = int(mask.sum())
    eff_signals = float(sym_weight.sum())
    n_t2_atoms = int((perm_bucket > 0).sum())
    # Count Tier-1 paired labeled atoms (comparing against local atom index per molecule)
    local_idx = np.concatenate([np.arange(int(nn), dtype=np.int32) for nn in n_node])
    n_t1_all_labeled = int(((ch2_partner != local_idx) & mask).sum())
    n_t1_ch2only_labeled = int(((ch2_partner_ch2only != local_idx) & mask).sum())

    summary = {
        "nucleus": nucleus,
        "v4_features": True,
        "n_mols": int(n_mols),
        "n_nodes_total": int(node_attr.shape[0]),
        "n_edges_total": int(edge_attr.shape[0]),
        "n_labeled_atoms": n_labeled,
        "n_effective_sym_signals": round(eff_signals, 2),
        "n_tier1_paired_labeled_atoms": n_t1_all_labeled,
        "n_tier1_me_pair_labeled_atoms": n_t1_all_labeled - n_t1_ch2only_labeled,
        "n_tier2_eligible_atoms": n_t2_atoms,
        "node_dim": int(node_attr.shape[1]),
        "edge_dim": int(edge_attr.shape[1]),
        "max_atoms_in_dataset": int(n_node.max()),
        "mean_atoms_per_mol": float(n_node.mean()),
        "mean_edges_per_atom": float(edge_attr.shape[0] / max(node_attr.shape[0], 1)),
        "frac_3d": float(has_3d.mean()),
        "split_mols": {k: int(split_counts[k]) for k in ("train", "val", "test")},
        "split_unique_smiles": {k: len(split_smis[k]) for k in ("train", "val", "test")},
        "split_3d_mols": {k: int(split_3d[k]) for k in ("train", "val", "test")},
        "train_split": float(train_split),
        "val_split": float(val_split),
        "test_split": float(round(1.0 - train_split - val_split, 6)),
        "seed": int(seed),
    }
    summary.update(extra_meta)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez_compressed(
        out_path,
        n_node=n_node,
        n_edge=n_edge,
        node_attr=node_attr,
        edge_attr=edge_attr,
        src=src,
        dst=dst,
        shift=shift,
        mask=mask,
        sym_weight=sym_weight,
        ch2_partner=ch2_partner,
        ch2_partner_ch2only=ch2_partner_ch2only,
        pair_pool_idx=pair_pool_idx,
        perm_bucket=perm_bucket,
        perm_unit=perm_unit,
        split=splits,
        has_3d=has_3d,
        smi=smi.astype(str),
        mol_id=mol_id.astype(str),
        source=source.astype(str),
        meta_json=np.array(json.dumps(summary)),
    )
    print(
        f"[{nucleus}] Saved {out_path} | mols={n_mols} "
        f"(train={split_counts['train']}, val={split_counts['val']}, test={split_counts['test']}) | "
        f"unique_smi=({len(split_smis['train'])}, {len(split_smis['val'])}, {len(split_smis['test'])}) | "
        f"labeled_atoms={n_labeled} (eff_sym_signals={eff_signals:.1f}, "
        f"tier1_paired={n_t1_all_labeled}, tier1_me={n_t1_all_labeled - n_t1_ch2only_labeled}, "
        f"tier2_atoms={n_t2_atoms}) | "
        f"node_dim={node_attr.shape[1]}, edge_dim={edge_attr.shape[1]} | "
        f"max_N={int(n_node.max())}, avg_deg={edge_attr.shape[0]/node_attr.shape[0]:.1f} | 3D={100*has_3d.mean():.1f}%"
    )
    return summary


SDF_URLS = {
    "nmrshiftdb2withsignals_3d.sd": "https://sourceforge.net/projects/nmrshiftdb2/files/data/nmrshiftdb2withsignals_3d.sd/download",
    "nmrshiftdb2withsignals.sd": "https://sourceforge.net/projects/nmrshiftdb2/files/data/nmrshiftdb2withsignals.sd/download",
}
SDF_MIN_BYTES = {
    "nmrshiftdb2withsignals_3d.sd": 75_000_000,   # ~89.6 MB full 3D SDF
    "nmrshiftdb2withsignals.sd": 140_000_000,     # ~151.2 MB full 2D SDF
}


def ensure_sdf_downloaded(
    filepath: str,
    url: Optional[str] = None,
    min_bytes: Optional[int] = None,
) -> str:
    """
    Ensure `filepath` exists locally and is complete. If missing or truncated,
    invoke `data/download_nmrshiftdb2.sh` (for standard NMRShiftDB2 SDF names)
    or fall back to wget/curl/urllib from SourceForge, verifying minimum size.
    """
    fname = os.path.basename(filepath)
    if min_bytes is None:
        min_bytes = SDF_MIN_BYTES.get(fname, 1_000_000)

    if os.path.exists(filepath) and os.path.getsize(filepath) >= min_bytes:
        return filepath

    target_dir = os.path.dirname(os.path.abspath(filepath))
    os.makedirs(target_dir, exist_ok=True)

    # Prefer the repository shell downloader script when present
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dl_script = os.path.join(script_dir, "download_nmrshiftdb2.sh")
    mode_map = {
        "nmrshiftdb2withsignals_3d.sd": "3d",
        "nmrshiftdb2withsignals.sd": "2d",
    }
    if url is None and fname in mode_map and os.path.exists(dl_script) and shutil.which("bash"):
        subprocess.run(["bash", dl_script, mode_map[fname], target_dir], check=True)
        if os.path.exists(filepath) and os.path.getsize(filepath) >= min_bytes:
            return filepath

    if url is None:
        url = SDF_URLS.get(fname)
    if not url:
        raise FileNotFoundError(f"SDF file not found and no download URL configured: {filepath}")

    tmp_path = filepath + ".part"
    print(f"Downloading {filepath} from {url} ...", flush=True)
    if shutil.which("wget"):
        subprocess.run(["wget", "-c", "--tries=5", "-O", tmp_path, url], check=True)
    elif shutil.which("curl"):
        subprocess.run(["curl", "-fL", "-C", "-", "--retry", "5", "-o", tmp_path, url], check=True)
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "Wget/1.21.4", "Accept": "*/*"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            total = resp.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else None
            with open(tmp_path, "wb") as out_f, tqdm(
                total=total_bytes, unit="B", unit_scale=True, desc=fname
            ) as pbar:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    pbar.update(len(chunk))
            if total_bytes is not None and os.path.getsize(tmp_path) != total_bytes:
                raise RuntimeError(
                    f"Incomplete download: got {os.path.getsize(tmp_path)} of {total_bytes} bytes"
                )

    if os.path.getsize(tmp_path) < min_bytes:
        raise RuntimeError(
            f"Downloaded file looks truncated ({os.path.getsize(tmp_path)} < {min_bytes} bytes): {tmp_path}"
        )
    os.replace(tmp_path, filepath)
    print(f"-> Downloaded: {filepath} ({os.path.getsize(filepath) / (1024 ** 2):.1f} MB)", flush=True)
    return filepath


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_sdf_2d = os.path.join(script_dir, "nmrshiftdb2withsignals.sd")
    default_sdf_3d = os.path.join(script_dir, "nmrshiftdb2withsignals_3d.sd")

    parser = argparse.ArgumentParser(
        description="Download (if missing) NMRShiftDB2 SDF(s) and convert to O(N) sparse 50/25/25 PyTorch/NumPy datasets."
    )
    parser.add_argument(
        "--sdf_2d",
        type=str,
        default=default_sdf_2d,
        help="Path to 2D nmrshiftdb2withsignals.sd (auto-downloaded if missing)",
    )
    parser.add_argument(
        "--sdf_3d",
        type=str,
        default=default_sdf_3d,
        help="Path to 3D nmrshiftdb2withsignals_3d.sd (auto-downloaded if missing)",
    )
    parser.add_argument("--no_download", action="store_true", help="Do not auto-download missing SDF files")
    parser.add_argument("--no_3d_sdf", action="store_true", help="Do not download or use 3D SDF source")
    parser.add_argument("--gen_3d", action="store_true", help="Generate 3D conformers via ETKDGv3 for 2D-only molecules")
    parser.add_argument(
        "--elements",
        type=str,
        choices=["organic", "extended", "all"],
        default="organic",
        help="Allowed elements: organic (H,C,N,O,F,P,S,Cl; matches GNN-L1Cm & proteins), extended (+Br,I,B,Si,Se), or all",
    )
    parser.add_argument("--max_n", type=int, default=0, help="Max atoms incl. H (0 = unlimited for protein scalability)")
    parser.add_argument("--min_signals", type=int, default=5, help="Min labeled NMR signals per spectrum (default: 5)")
    parser.add_argument("--r_cut", type=float, default=5.0, help="3D spatial cutoff radius in Angstroms (default: 5.0)")
    parser.add_argument("--max_spatial_neighbors", type=int, default=32, help="Max 3D neighbors per atom (O(N) bound)")
    parser.add_argument("--first_spectrum_only", action="store_true", help="Keep only first spectrum per SDF record")
    parser.add_argument("--train_split", type=float, default=0.50, help="Train fraction (default: 0.50)")
    parser.add_argument("--val_split", type=float, default=0.25, help="Val fraction (default: 0.25; remainder=test)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic SMILES hash split seed (default: 42)")
    parser.add_argument("--workers", type=int, default=16, help="Multiprocessing worker count (default: 16)")
    parser.add_argument("--out_dir", type=str, default=script_dir, help="Output directory for .npz datasets")
    parser.add_argument("--tag", type=str, default="50_25_25", help="Output filename tag (default: 50_25_25)")
    args = parser.parse_args()

    t0 = time.time()
    allowed_elems = ELEMENT_PRESETS.get(args.elements, None)

    stats: collections.Counter = collections.Counter()
    audit_samples: Dict[str, List[dict]] = collections.defaultdict(list)
    seen_sig_13c, seen_sig_1h = set(), set()
    records_13c: List[dict] = []
    records_1h: List[dict] = []

    if (not args.no_3d_sdf) and args.sdf_3d:
        if not args.no_download:
            ensure_sdf_downloaded(args.sdf_3d)
        if os.path.exists(args.sdf_3d):
            _stream_sdf_source(
                sdf_path=args.sdf_3d,
                source_tag="sdf3d",
                allowed_atomic_nums=allowed_elems,
                max_n=args.max_n,
                min_signals=args.min_signals,
                all_spectra=not args.first_spectrum_only,
                gen_3d=args.gen_3d,
                r_cut=args.r_cut,
                max_spatial_neighbors=args.max_spatial_neighbors,
                seed=args.seed,
                stats=stats,
                seen_sig_13c=seen_sig_13c,
                seen_sig_1h=seen_sig_1h,
                records_13c=records_13c,
                records_1h=records_1h,
                audit_samples=audit_samples,
                workers=args.workers,
            )

    if args.sdf_2d:
        if not args.no_download:
            ensure_sdf_downloaded(args.sdf_2d)
        if os.path.exists(args.sdf_2d):
            _stream_sdf_source(
                sdf_path=args.sdf_2d,
                source_tag="sdf2d",
                allowed_atomic_nums=allowed_elems,
                max_n=args.max_n,
                min_signals=args.min_signals,
                all_spectra=not args.first_spectrum_only,
                gen_3d=args.gen_3d,
                r_cut=args.r_cut,
                max_spatial_neighbors=args.max_spatial_neighbors,
                seed=args.seed,
                stats=stats,
                seen_sig_13c=seen_sig_13c,
                seen_sig_1h=seen_sig_1h,
                records_13c=records_13c,
                records_1h=records_1h,
                audit_samples=audit_samples,
                workers=args.workers,
            )

    extra_meta = {
        "elements_preset": args.elements,
        "max_n_limit": args.max_n,
        "min_signals": args.min_signals,
        "r_cut": args.r_cut,
        "max_spatial_neighbors": args.max_spatial_neighbors,
        "gen_3d": args.gen_3d,
    }

    sum_13c = save_sparse_dataset(
        records_13c,
        os.path.join(args.out_dir, f"dataset_13C_{args.tag}.npz"),
        "13C",
        args.train_split,
        args.val_split,
        args.seed,
        extra_meta,
    )
    sum_1h = save_sparse_dataset(
        records_1h,
        os.path.join(args.out_dir, f"dataset_1H_{args.tag}.npz"),
        "1H",
        args.train_split,
        args.val_split,
        args.seed,
        extra_meta,
    )

    report = {
        "elapsed_sec": round(time.time() - t0, 2),
        "args": vars(args),
        "stats": dict(sorted(stats.items())),
        "summary_13C": sum_13c,
        "summary_1H": sum_1h,
        "audit_samples": dict(audit_samples),
    }
    report_path = os.path.join(args.out_dir, f"conversion_report_{args.tag}.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nConversion complete in {time.time() - t0:.1f}s. Full audit report saved to: {report_path}")


if __name__ == "__main__":
    main()
