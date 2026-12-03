# SparseNMRMPNN — Strictly *O(N)* Probabilistic NMR Chemical Shift Prediction & Database Consistency Auditing

This repository is an extensive research re-engineering of the upstream [`nmr_mpnn_pytorch`](https://github.com/seokhokang/nmr_mpnn_pytorch) fork (originally implementing Kwon et al., *J. Chem. Inf. Model.* 2020; see the original upstream README preserved verbatim at the bottom of this document).

The project has been rebuilt around **`SparseNMRMPNN`**: a **pure-PyTorch, strictly *O(|V| + |E|) = O(N)* sparse Edge-Gated Residual GRU-MPNN** for ¹H and ¹³C NMR chemical shift prediction, calibrated heteroscedastic uncertainty estimation, assignment-ambiguity modeling, and full-database statistical consistency auditing on NMRShiftDB2. It eliminates DGL/PyG dependencies, dense *N × N* pairwise matrices, and fixed atom-count ceilings — enabling linear scaling to large macrocycles and 500+ residue / 8,000+ atom folded 3D NMR protein structures on a single 8 GB GPU.

---

## Table of Contents

- [Key Capabilities & Architectural Highlights](#key-capabilities--architectural-highlights)
- [Model Architecture (`SparseNMRMPNN`)](#model-architecture-sparsenmrmpnn)
- [Data Pipeline & *O(N)* 3D+2D Featurization](#data-pipeline--on-3d2d-featurization)
- [Loss Functions, Symmetry/Permutation Handling & Training Protocol](#loss-functions-symmetrypermutation-handling--training-protocol)
- [Database Statistical Consistency Auditing & Round-2 Clean Pipeline](#database-statistical-consistency-auditing--round-2-clean-pipeline)
- [Key Benchmark & Audit Results](#key-benchmark--audit-results)
- [Repository Layout](#repository-layout)
- [Installation](#installation)
- [Quick Start & End-to-End Usage](#quick-start--end-to-end-usage)
- [Original Upstream README](#original-upstream-readme)

---

## Key Capabilities & Architectural Highlights

- **Pure-PyTorch Sparse *O(N)* Message Passing (No DGL/PyG, Zero Padding):** Disjoint-union sparse CSR batching via `index_add_` (`util.py`, `dataset.py`, `model.py`) with automatic gradient checkpointing for large graphs (`auto_checkpoint_edges = 32768`, or `--grad_checkpoint`).
- **Protein-Ready Unlimited Atom Count & 3D Geometry:** Supports unlimited atom counts (`--max_n 0`), retains explicit hydrogens, builds *O(N log N)* 3D radius graphs (`r_cut = 5.0 Å`, max 32 spatial neighbors via `scipy.spatial.cKDTree`), computes SE(3)-invariant 3D environment descriptors and local signed tetrahedral volumes, and supports `stereospecific=True` mode (setting `ch2_partner[i] == i` for stereospecifically assigned protein protons such as HB2/HB3).
- **Heteroscedastic β-Student-*t*-NLL & Uncertainty Decomposition:** Variance-matched Student-*t* β-NLL (`--loss beta_t_nll`, default `ν = 3.0`, `β = 0.5`; Gaussian `--loss beta_nll` also supported) with a 5-head deterministic bootstrap ensemble (`mixture_n = 5`, `mixture_num_obs_per = 4`) running in forced FP32 and decomposing predictive variance via the Law of Total Variance:

  $$
  \sigma_{\text{total}}^2 = \underbrace{\frac{1}{K}\sum_{k=1}^K \sigma_k^2}_{\text{aleatoric}} + \underbrace{\frac{1}{K}\sum_{k=1}^K (\mu_k - \bar{\mu})^2}_{\text{epistemic}}
  $$
- **Two-Stage Per-Molecule Referencing Calibration (`warmup` → `molcalib`):** Stage 1 (`warmup`) learns uncalibrated shifts and variances; Stage 2 (`molcalib`) fine-tunes with variance-weighted per-molecule chemical-shift referencing offsets $C_m$ regularized by `L2Cm` (default) or `L1Cm`.
- **Symmetry & Assignment-Ambiguity Handling:**
  1. **1/*n* Symmetry-Equivalence Signal Weighting (`sym_weight`):** Chemically equivalent atoms sharing a single NMR signal (e.g., CH₃ = 1/3 each, *t*-Bu = 1/9 each, symmetric phenyls = 1/2 each) sum to total weight `1.0` across loss, $C_m$, metrics, and weighted Student-*t* ECDF fits.
  2. **Tier-1 Diastereotopic Pair Head & Permutation-Invariant Loss:** Permutation-invariant $(\bar{\mu}, \Delta \ge 0)$ readout and hard minimum-NLL alignment for both unassigned CH₂ protons (¹H) and diastereotopic methyl pairs (`i-Pr`, `gem-diMe`, `-NMe2`) on both ¹H (with 3H lockstep pooling via `pair_pool_idx`) and ¹³C.
  3. **Tier-2 Cycle-Decomposed Permutation-Mixture EM (`CyclePermutationMixture`, Variant B):** Sparse CSR Hungarian matching (`scipy.optimize.linear_sum_assignment`) over chemically homogeneous buckets (10 ¹H buckets / 14 ¹³C buckets), exact combinatorial Bayesian cycle thresholds, bounded EMA EM swap priors $\varepsilon_c \in [0.01, 0.35]$, warmup auto-gating, stage handoff into `molcalib`, strict-identity Val/Test evaluation, and 3-panel swap diagnostic reports.
- **Student-*t* ECDF Overfitting Guard & Early Stopping:** Monitors relative Student-*t* degrees-of-freedom divergence (`rel_d_nu_cal = (tr_nu_cal - te_nu_cal) / te_nu_cal`) and minimum validation tail index (`min_te_nu = 1.5`) alongside exact unweighted validation loss (`beta = 0.0`), with base-training guard and best-checkpoint restoration.
- **Automatic NMRShiftDB2 Download & Dataset Preparation:** Launching `run_code.py` automatically downloads missing 2D/3D NMRShiftDB2 SDF archives via [`data/download_nmrshiftdb2.sh`](data/download_nmrshiftdb2.sh) and converts them into sparse CSR `.npz` datasets if not already present.
- **Full-Database Statistical Quality Control & Round-2 Clean Pipeline:** Analytical Val-calibrated Student-*t* NLL consistency test with leverage-adjusted Studentized residuals, intra-molecular correlation (`ICC(1)`) and cross-nucleus correlation (`ρ_HC`), Benjamini-Hochberg FDR, Holm-Bonferroni FWER, within-molecule Šidák per-atom maximum outlier tests, Train in-sample bias diagnostics, and Round-2 dataset cleaning + full-database return evaluation across all 33,388 unique NMRShiftDB2 molecules (46,623 spectra).

---

## Model Architecture (`SparseNMRMPNN`)

Implemented in [`model.py`](model.py), `SparseNMRMPNN` is an 8-layer sparse message-passing network (`layer_n = 8`, `node_dim = 256`, `edge_dim = 64`, `mixture_n = 5`, `resnet_d = 128`, `resnet_depth = 3`) with **17,698,675 parameters (17.70M)** when the Tier-1 pair head is enabled (~17.53M without the Tier-1 pair head):

| Component | Specification | Complexity |
|---|---|---|
| Input normalization & encoders | `BatchNorm1d(146)` → 2-layer SiLU+LN node encoder (`146 → 256`); 2-layer SiLU+LN edge encoder (`27 → 64`) | *O(N + E)* |
| 8 × `EdgeGatedMPNNLayer` | Factorized continuous edge-conditioned filter `(scale, shift)` + sigmoid edge gate, additive `index_add_` sum aggregation, `LayerNorm` + `GRUCell(256, 256)`, Pre-LN residual `SwiGLUFFN(256, 1664)`, residual edge-state update (`edge_dim = 64`) | *O(N + E)* |
| Multi-shell Jumping Knowledge | Concatenates `[h_0, h_1, ..., h_8]` (`2304 → 256`, LN + SiLU) so readout heads see α, β, γ, and long-range shells distinctly | *O(N)* |
| 5 × `ProbabilisticResNetHead` | Forced FP32; 3 Pre-LN residual blocks (`hidden_dim = 128`); mean head `μ` + softplus-bounded variance head `σ² ∈ [min_var, max_var]`; optional Tier-1 permutation-invariant pair head predicting $(\bar{\mu}, \Delta \ge 0)$ with 3H lockstep methyl pooling | *O(N)* |
| Mixed Precision & Memory | AMP `bfloat16` (or `float16` with `GradScaler`) in backbone, forced `float32` in probabilistic heads and loss, automatic gradient checkpointing when `|E| >= 32,768` | *O(N)* VRAM |

---

## Data Pipeline & *O(N)* 3D+2D Featurization

[`data/nmrshiftdb2.py`](data/nmrshiftdb2.py) downloads (if missing, via [`data/download_nmrshiftdb2.sh`](data/download_nmrshiftdb2.sh)) and converts raw NMRShiftDB2 SDF files (`data/nmrshiftdb2withsignals.sd` and `data/nmrshiftdb2withsignals_3d.sd`) into compressed zero-padding sparse CSR `.npz` archives (`dataset_13C_50_25_25.npz`, `dataset_1H_50_25_25.npz`) plus a full JSON audit log (`data/conversion_report_50_25_25.json`).

### Data Hygiene & Split Protocol
- **Zero-crash categorical encoding:** All vocabularies use explicit `OTHER` fallback buckets.
- **Molecular filters:** Excludes RDKit parse/sanitization failures (e.g., pentavalent C), multi-fragment salts/mixtures, radicals, and unspecified/dative metal bonds. Default element preset `--elements organic` (`{H, C, N, O, F, P, S, Cl}`, covering natural proteins/peptides); `--elements extended` adds `{Br, I, B, Si, Se}`.
- **Strict spectrum integrity:** Drops an entire spectrum if *any* ¹³C peak maps to an out-of-bounds or non-carbon atom (398 spectra dropped) or *any* ¹H peak maps to an OOB atom or a heavy atom with 0 attached hydrogens (7 spectra dropped). Applies physical shift bounds (`¹³C ∈ [-20, 260]` ppm, `¹H ∈ [-5, 25]` ppm), CH₃/CH₂ proton conflict checks, minimum signal threshold (`--min_signals 5`), and exact deduplication on `(canonical connectivity SMILES, sorted shifts)`.
- **3D geometry repair:** Uses valid 3D conformers from the 3D SDF as-is (32,208 records) and repairs missing/flat 2D geometries up to 80 atoms via `ETKDGv3` + MMFF94/UFF (`--gen_3d`, 2,230 repaired), yielding **99.6% 3D coverage**.
- **Leak-free 50 / 25 / 25 split:** Grouped by canonical non-isomeric connectivity SMILES using deterministic MD5 hashing (`seed = 42`), guaranteeing zero cross-split SMILES overlap.

### Sparse 50/25/25 Dataset Summary (`data/conversion_report_50_25_25.json`)

| Nucleus | Spectra (Train / Val / Test) | Unique SMILES (Tr / Va / Te) | Total Nodes / Edges | Labeled Atoms | Eff. 1/*n* Signals | Tier-1 Paired (Methyl Pairs) | Tier-2 Eligible Atoms | Max Atoms | 3D % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **¹³C** | 33,098 (16,503 / 8,154 / 8,441) | 12,838 / 6,393 / 6,569 | 1,067,996 / 21,273,870 | 402,784 | 362,834.0 | 12,358 (12,358) | 390,426 | 354 | 99.59% |
| **¹H** | 13,525 (6,735 / 3,354 / 3,436) | 6,351 / 3,156 / 3,199 | 554,844 / 12,080,536 | 183,123 | 109,480.0 | 63,431 (12,651) | 163,958 | 302 | 99.63% |

### Sparse Feature Layout (146-dim Nodes, 27-dim Edges)
- **Node features (146 dims):** Atomic number one-hot (14), formal charge (6), degree (8), normalized valence (1), explicit valence (7), default valence (7), hybridization (8), attached H count (6), scalar physicochemical/electronic flags — Gasteiger charge, electronegativity, covalent & vdW radii, aromatic, in-ring, conjugated, HBD, HBA (9), ring-size membership 3–8 (6), chirality tag + `is_chiral` (5), signed tetrahedral volume / CH₂ frame orientation (1), 51 MMFF94 atom types + `OTHER` (52), permutation-symmetric CH₂ context (3), SE(3)-invariant 3D $1/r^3$ neighbor density per element + aromatic/heteroatom density + inverse min non-bonded heavy distance (12), and `has_3d` flag (1).
- **Edge features (27 dims):** `is_covalent` (1), bond type incl. `SPATIAL/OTHER` (5), bond stereo Z/E/None (3), conjugated (1), in-ring (1), same-ring (1), shortest topological distance 1/2/3/≥4 hops via bounded local BFS (4), `has_3d_distance` (1), 8 cosine-enveloped Gaussian RBFs at `[1.0, 1.5, 2.0, 2.5, 3.0, 3.6, 4.3, 5.0]` Å with `σ = 0.5 Å` (8), $1/r^3$ dipolar/through-space decay (1), and normalized distance $\min(r / r_{\text{cut}}, 1.5)$ (1).

---

## Loss Functions, Symmetry/Permutation Handling & Training Protocol

Implemented across [`losses.py`](losses.py), [`metrics.py`](metrics.py), and [`run_code.py`](run_code.py):

1. **Variance-Matched β-Student-*t*-NLL (`BetaStudentTNLLLoss` / `BetaStudentTNLLCalibrationLoss`):**
   Predicts physical variance $v = \sigma^2 = \frac{\nu}{\nu - 2} s^2$ (for $\nu > 2$, default `ν = 3.0`), minimizing the β-weighted negative log-likelihood $\text{sg}[v^\beta] \cdot \mathcal{L}_t(y \mid \mu, v, \nu)$ (`β = 0.5`, Seitzer et al., ICLR 2022) while validating strictly on unweighted exact NLL (`β = 0.0`).
2. **Per-Molecule Calibration Offset ($C_m$, `molcalib` stage):**
   Computes the symmetry- and inverse-variance-weighted per-molecule shift offset

   $$
   C_m = \frac{\sum_{i \in m} w_i^{\text{sym}} \sigma_i^{-2} (y_i - \mu_i)}{\sum_{i \in m} w_i^{\text{sym}} \sigma_i^{-2}}
   $$

   with `L2Cm` penalty $\lambda C_m^2$ (default: `λ = 0.2` for ¹³C, `λ = 5.0` for ¹H) or `L1Cm` penalty $\lambda |C_m|$ (`λ = 0.1` for ¹³C, `λ = 1.0` for ¹H).
3. **Tier-1 Diastereotopic Pair Modeling (`align_ch2_targets_sparse`, `ProbabilisticResNetHead`):**
   - Covers CH₂ proton pairs (¹H) and topologically equivalent geminal/diastereotopic methyl pairs (`i-Pr`, `gem-diMe`, `-NMe2` on both ¹H and ¹³C).
   - Predicts canonical split slots $\mu_{\pm} = \bar{\mu} \pm \frac{1}{2}\Delta$ ($\Delta \ge 0$) with 3H lockstep pooling for rotating methyls, and aligns targets via *O(N)* alternating minimization with $C_m$.
4. **Tier-2 Cycle-Decomposed Permutation-Mixture EM (`CyclePermutationMixture`, Variant B):**
   - Groups non-Tier-1-methyl atoms into chemically homogeneous buckets (**10 ¹H buckets**: `CH3_Ac`, `CH3_O`, `CH3_N`, `CH3_C`, `CH2_ring`, `CH2_acyc`, `CH_arom`, `CH_sp2`, `CH_sp3_ring`, `CH_sp3_acyc`; **14 ¹³C buckets**: `C_CH3_Ac`, `C_CH3_O`, `C_CH3_N`, `C_CH3_C`, `C_arom_CH`, `C_arom_quat`, `C=O`, `C_sp2_CH`, `C_sp2_other`, `C_CH2_ring`, `C_CH2_acyc`, `C_CH_ring`, `C_CH_acyc`, `C_quat_sp3`).
   - Solves exact optimal assignment per subgroup `(bucket, unit_size, sym_weight)` via Hungarian `linear_sum_assignment`, decomposes permutations into disjoint cycles $C_j$ of length $L$, computes exact combinatorial Bayesian thresholds

     $$
     \tau(C_j) = (L - 1)\ln\frac{1 - \varepsilon_c}{\varepsilon_c} + \ln\frac{k!}{(k - L)!\,L}, \qquad p_{\text{swap}}(C_j) = \sigma\big(\Delta\mathcal{L}(C_j) - \tau(C_j)\big)
     $$

     and applies the stop-gradient EM mixture loss $(1 - \text{sg}[p_{\text{swap}}]) w_{\text{id}} \mathcal{L}(y_{\text{id}}) + \text{sg}[p_{\text{swap}}] w_{\text{perm}} \mathcal{L}(y_{\text{perm}})$.
   - Auto-activates during `warmup` once `epoch >= 8` and `val_sc_cal <= 1.25`, adapts per-bucket priors $\varepsilon_c \in [0.01, 0.35]$ via EMA (`α = 0.20`), transfers learned $\varepsilon_c$ into `molcalib` from epoch 0, and always keeps Val/Test evaluation strictly identity-ordered.
5. **Student-*t* ECDF Early Stopping (`EarlyStopping` in `metrics.py`):**
   - Fits free-bounds Student-*t* `(ν, loc, scale, cdf_lo, cdf_hi)` to Train and Val calibrated z-scores every evaluation epoch.
   - Stops if validation loss stagnates (`patience = 15`) or if `rel_d_nu_cal` exceeds its threshold (`0.18` in `warmup`, `0.25` in `molcalib`) or `te_nu_cal < 1.5` for `df_patience = 3` consecutive checks, locking and restoring the best non-overfitting checkpoint.
   - Outputs per-stage `.best.state`, `.json`, `.summary.json`, `_metrics.csv`, `.best_preds_{train,val,test}.csv`, `_perm_history.csv`, `.best_perm_summary.csv`, Z-score/calibration plots (`.zscore.*.png`, `.stats.*.png`), and 3-panel Tier-2 swap reports (`.perm.*.png`).

---

## Database Statistical Consistency Auditing & Round-2 Clean Pipeline

Beyond prediction, the repository implements a complete statistical framework for detecting misassigned, corrupted, or solvent/tautomer-inconsistent records across all **33,388 unique NMRShiftDB2 molecules (46,623 spectra)**, including **2,339 large molecules (`N > 64` atoms)**:

1. **Analytical ICC-Adjusted Student-*t* NLL Consistency Test (`nmr_consistency_test.py`):**
   - Computes leverage-adjusted Studentized residuals $z_{\text{stud}, i} = (y_i - \mu_i - C_m) / (\sigma_i \sqrt{\max(1 - h_i, 10^{-6})})$ where $h_i = w_i / \sum_{j \in m} w_j$.
   - Calibrates the Student-*t* null strictly on `Val` (keeping `Test` untouched), estimates one-way ANOVA intra-molecular correlation (`ICC(1)`: $\rho_{\text{1H}} = 0.268$, $\rho_{\text{13C}} = 0.177$) and cross-nucleus correlation ($\rho_{\text{HC}} = 0.241$) on trimmed `Val` molecules (`max |z_stud| <= 10`), and computes analytical Gamma moment-matching p-values (`p_icc_tot`, `p_iid_tot`, `p_fisher`) validated against exact Gil-Pelaez characteristic-function inversion (`max |Δp| ≤ 0.0027`) and 100k Monte Carlo simulations (`>99.94%` agreement at `α = 0.05`).
2. **Multiple Testing (BH-FDR / Holm), Per-Atom Šidák Max Tests & Train-Bias Audit (`nmr_fdr_and_atom_tests.py`):**
   - Calibrates a tail-accurate `MLE(|z| <= 10)` Student-*t* null on `Val` (`¹H: ν = 2.888, scale = 0.6328`; `¹³C: ν = 2.964, scale = 0.7019`), yielding unbiased held-out `Test` calibration (`p_icc < 0.05` rate = **5.21%**, median `p_icc = 0.495`).
   - Evaluates Benjamini-Hochberg FDR (`q = 0.05, 0.10, 0.20`), Holm-Bonferroni FWER, within-molecule exact Šidák (`p_max_sidak = 1 - (1 - min_i p_i)^n`) and Bonferroni atom-max tests, and global atom-level BH-FDR separately across `1H_only`, `13C_only`, `BOTH`, and `TOTAL` for `Test`, `Val`, `Val+Test` (OOS), `Train`, and `ALL`.
   - Explicitly quantifies Train in-sample optimism bias (**2.33× higher** `p_icc < 0.05` flag rate on OOS `Val+Test` vs. `Train`).
3. **Round-2 Clean Retraining & Full-Database Return Audit (`prepare_round2_clean_datasets.py`, `evaluate_round2_on_full.py`):**
   - Masks suspect entries via the combined `MLE(|z| <= 10)` rule `(p_icc < 0.05) OR (p_max_sidak < 0.005)` (1,259 / 33,388 unique molecules = **3.77%**; 624 / 13,525 ¹H spectra; 1,442 / 33,098 ¹³C spectra) while preserving exact CSR structure, 50/25/25 splits, symmetry/Tier-1/Tier-2 arrays, and `orig_mol_idx` provenance.
   - Retrains Round-2 `SparseNMRMPNN` on the cleaned `.npz` datasets, returns the trained models to the **full unmasked 50/25/25 test sets**, and quantifies Round-1 → Round-2 mask stability.

---

## Key Benchmark & Audit Results

All metrics below are directly reproduced from the committed JSON reports in [`consistency_analysis/`](consistency_analysis/) and [`round2_clean/`](round2_clean/).

### 1. Held-Out Test Performance (`SparseNMRMPNN`)

| Nucleus | Evaluation Split | Test Spectra (`M`) | `MAE_raw` (ppm) | `MAE_cal` (ppm) | `RMSE_cal` (ppm) | `NLL_t` (cal) | Cov68 / Cov95 (cal) | Spearman (cal) | Training Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **¹H** | Round 1 (Full Test, all *N*) | 3,436 | 0.1987 | **0.1774** | 0.3941 | -0.3990 | 79.8% / 94.4% | 0.5870 | 34.2 min |
| **¹H** | Round 1 (Large molecules, `N > 64`) | 461 | 0.1850 | **0.1712** | 0.3183 | -0.3492 | 79.2% / 94.6% | 0.5683 | — |
| **¹H** | Round 2 (Clean Test) | 3,225 | 0.1756 | 0.1545 | 0.3420 | -0.5269 | 75.1% / 93.1% | 0.6026 | — |
| **¹H** | Round 2 (Returned to **Full Unmasked Test**) | 3,436 | **0.1941** | **0.1728** | 0.3992 | **-0.4023** | 72.8% / 91.0% | 0.5884 | — |
| **¹³C** | Round 1 (Full Test, all *N*) | 8,441 | 1.4169 | **1.3254** | 2.5069 | 1.7574 | 76.6% / 93.8% | 0.5309 | 67.7 min |
| **¹³C** | Round 1 (Large molecules, `N > 64`) | 449 | 1.5032 | **1.4284** | 2.4395 | 1.8548 | 76.2% / 93.3% | 0.5212 | — |
| **¹³C** | Round 2 (Clean Test) | 7,960 | 1.2656 | 1.1740 | 2.0394 | 1.6703 | 72.0% / 92.2% | 0.5347 | — |
| **¹³C** | Round 2 (Returned to **Full Unmasked Test**) | 8,441 | **1.3753** | **1.2832** | **2.4888** | 1.7687 | 70.2% / 90.5% | 0.5257 | — |

> **Round-2 Takeaway:** Retraining on statistically cleaned data improves **full unmasked test** `MAE_cal` from `0.1774 → 0.1728 ppm` (¹H) and `1.3254 → 1.2832 ppm` (¹³C), while preserving strong performance on large molecules (`N > 64`).

### 2. Full-Database Statistical Consistency Audit (33,388 Unique Molecules / 46,623 Spectra)

- **ECDF-Null Consistency Test (`nmr_consistency_test.py`):** Flags 991 / 33,388 unique molecules (2.97%) at `p_icc < 0.05`, including 38 / 2,339 large molecules (`N > 64`).
- **MLE-Null FDR & Atom-Max Audit (`nmr_fdr_and_atom_tests.py`):** On unbiased out-of-sample `Val+Test` (16,747 unique molecules), `p_icc < 0.05` flags 875 molecules (5.22%, median `p = 0.493`), with **17 molecules surviving BH-FDR `q < 0.05`** (6 surviving Holm/Bonferroni FWER `p < 0.05`).
- **Round-1 → Round-2 Mask Stability (`round2_clean/round2_evaluation_summary.json`):** Among the 1,259 Round-1 flagged molecules (`(p_icc < 0.05) OR (p_max_sidak < 0.005)`), **78.6%** remain flagged under the Round-2 full-null (`Jaccard = 0.598`, 990 persistent / 269 recovered) and **88.7%** remain flagged under the tighter Round-2 clean-null (1,117 persistent / 142 recovered).

---

## Repository Layout

### Core Source Files
| File | Description |
|---|---|
| [`data/download_nmrshiftdb2.sh`](data/download_nmrshiftdb2.sh) | Portable bash downloader for `nmrshiftdb2withsignals.sd` (2D) and `nmrshiftdb2withsignals_3d.sd` (3D) from SourceForge with resume and size verification (auto-invoked at pipeline startup when data is missing). |
| [`data/nmrshiftdb2.py`](data/nmrshiftdb2.py) | Zero-crash *O(N)* NMRShiftDB2 SDF → sparse CSR `.npz` converter (auto-downloads missing SDFs, 146-dim node / 27-dim edge features, 3D cKDTree edges, ETKDGv3 repair, 50/25/25 MD5 SMILES split, 1/*n* `sym_weight`, Tier-1 CH₂/methyl pairs, Tier-2 chemical buckets). |
| [`dataset.py`](dataset.py) | `SparseGraphDataset` and `load_3way_datasets()` zero-padding sparse CSR PyTorch dataset with shared read-only NumPy buffers. |
| [`util.py`](util.py) | Pure-PyTorch disjoint-union sparse graph collation (`collate_sparse_graphs`), device transfer, and non-finite weight guard. |
| [`model.py`](model.py) | `SparseNMRMPNN`, `EdgeGatedMPNNLayer`, `SwiGLUFFN`, and `ProbabilisticResNetHead` (with Tier-1 CH₂/methyl pair splitting + 3H lockstep pooling and Law of Total Variance decomposition). |
| [`losses.py`](losses.py) | Sparse `BetaNLLLoss`, `BetaNLLCalibrationLoss`, `BetaStudentTNLLLoss`, `BetaStudentTNLLCalibrationLoss`, Tier-1 alignment, and Tier-2 `CyclePermutationMixture` (Variant B sparse CSR Hungarian EM solver). |
| [`metrics.py`](metrics.py) | Symmetry-weighted and atom-level error/NLL/calibration metrics, Kwon et al. uncertainty rejection curves, free-bounds Student-*t* ECDF fitting, `EarlyStopping`, Z-score/sigma plots, and 3-panel Tier-2 swap reports. |
| [`run_code.py`](run_code.py) | End-to-end `warmup` / `molcalib` / `auto` training and held-out test evaluation CLI (automatically downloads NMRShiftDB2 and builds `.npz` datasets if absent). |
| [`benchmark_scaling.py`](benchmark_scaling.py) | Empirical *O(N)* timing and peak VRAM benchmark on folded protein-density 3D graphs from `N = 64` to `8,192` atoms. |
| [`nmr_consistency_test.py`](nmr_consistency_test.py) | Full-database analytical ICC-adjusted Student-*t* NLL consistency test, Gil-Pelaez & MC verification, and group p-value histograms. |
| [`nmr_fdr_and_atom_tests.py`](nmr_fdr_and_atom_tests.py) | Tail-accurate `MLE(|z| <= 10)` null calibration, BH-FDR, Holm-Bonferroni, within-molecule Šidák atom-max tests, and Train-bias audit. |
| [`prepare_round2_clean_datasets.py`](prepare_round2_clean_datasets.py) | Builds Round-2 cleaned sparse CSR `.npz` datasets preserving splits, symmetry/Tier-1/Tier-2 arrays, and `orig_mol_idx` provenance. |
| [`evaluate_round2_on_full.py`](evaluate_round2_on_full.py) | Evaluates Round-2 checkpoints back on full unmasked datasets, audits R1→R2 mask stability, and generates summary plots/CSVs. |
| [`environment.yml`](environment.yml) | Conda environment specification (Python 3.10, PyTorch + CUDA, RDKit, SciPy, NumPy, pandas, scikit-learn, matplotlib, tqdm — no DGL). |

### Tracked Analysis & Audit Reports
- [`data/conversion_report_50_25_25.json`](data/conversion_report_50_25_25.json) — Complete conversion & hygiene audit across all NMRShiftDB2 SDF records.
- [`consistency_analysis/`](consistency_analysis/) — `consistency_summary.json`, `mpnn_molecules_all.csv`, `mpnn_spectra_{1H,13C}.csv`, `p_value_histograms_by_group.png`, `p_value_calibration_and_comparison.png`, plus `fdr_and_atom_tests/` (`fdr_atom_summary.json`, `flagged_candidates_summary.csv`, `molecules_fdr_and_atommax.csv`, `spectra_{1H,13C}_fdr_and_atommax.csv`, `fdr_and_atommax_histograms.png`, `train_bias_and_bh_fdr_curves.png`).
- [`round2_clean/`](round2_clean/) — `round2_mask_report.json`, `round2_evaluation_summary.json`, `round1_vs_round2_summary.png`, and Round-1/Round-2 clean-null & full-null molecule/spectrum CSV tables.

*(Large binary `.sd` / `.npz` datasets, trained model weights `checkpoints_*/`, training plots `plots_*/`, and raw prediction CSVs `*.best_preds_*.csv` are excluded via `.gitignore`.)*

---

## Installation

DGL is **not required**. Create the Conda environment from [`environment.yml`](environment.yml):

```bash
conda env create -f environment.yml
conda activate nmr_mpnn
```

For CPU-only systems, remove or comment out `pytorch-cuda` in `environment.yml` before creating the environment.

---

## Quick Start & End-to-End Usage

### 1. Automatic Download & Dataset Preparation
When starting `run_code.py`, if `data/dataset_{13C,1H}_50_25_25.npz` is missing, the pipeline **automatically** runs `data/download_nmrshiftdb2.sh` (to fetch `nmrshiftdb2withsignals.sd` and `nmrshiftdb2withsignals_3d.sd` into `data/`) and builds the 50/25/25 sparse `.npz` datasets via `data/nmrshiftdb2.py --gen_3d`.

You can also invoke download or conversion manually at any time:

```bash
# Optional standalone download of 2D + 3D NMRShiftDB2 SDF files into data/
bash data/download_nmrshiftdb2.sh

# Optional standalone conversion (auto-downloads missing SDFs unless --no_download is passed)
python3 data/nmrshiftdb2.py \
    --gen_3d --elements organic --max_n 0 --min_signals 5 \
    --r_cut 5.0 --max_spatial_neighbors 32 --workers 24 --tag 50_25_25
```

This creates `data/dataset_13C_50_25_25.npz`, `data/dataset_1H_50_25_25.npz`, and `data/conversion_report_50_25_25.json`.

### 2. Train & Evaluate `SparseNMRMPNN`
Run the full two-stage pipeline (`warmup` → `molcalib`) with default β-Student-*t*-NLL (`ν = 3.0`, `β = 0.5`), `L2Cm`, 1/*n* symmetry weighting, Tier-1 CH₂ + diastereotopic methyl pairs, and Tier-2 cycle permutation-mixture EM:

```bash
# Quick 2-batch / 2-epoch end-to-end verification (cleans up temp files)
python3 run_code.py --nucleus 13C --protocol auto --smoke_test

# Full 13C training (warmup -> molcalib)
python3 run_code.py --nucleus 13C --protocol auto --tag v4 \
    --ckpt_dir checkpoints_13C_v4 --plots_dir plots_13C_v4

# Full 1H training (warmup -> molcalib)
python3 run_code.py --nucleus 1H --protocol auto --tag v4 \
    --ckpt_dir checkpoints_1H_v4 --plots_dir plots_1H_v4
```

Key CLI options in `run_code.py`:
- **Objective & Calibration:** `--loss {beta_t_nll,beta_nll}`, `--student_nu 3.0`, `--beta 0.5`, `--L2Cm` (default) / `--L1Cm`, `--lambda_penalty`, `--protocol {warmup,molcalib,auto}`, `--weights <path.best.state>`.
- **Symmetry & Permutation Controls:** `--no_sym_weight`, `--no_ch2_perm`, `--no_ch2_pair_head`, `--no_me_pairs`, `--no_tier2_perm`, `--tier2_init_eps 0.05`, `--tier2_min_eps 0.01`, `--tier2_max_eps 0.35`, `--tier2_no_em`, `--tier2_warmup_min_epoch 8`, `--tier2_warmup_max_scale 1.25`.
- **Architecture, Data & Early Stopping:** `--node_dim 256`, `--edge_dim 64`, `--layer_n 8`, `--ffn_dim 1664`, `--mixture_n 5`, `--mixture_obs 4`, `--grad_checkpoint`, `--no_auto_prepare`, `--patience 15`, `--df_patience 3`, `--min_te_nu 1.5`, `--max_rel_d_nu`.

### 3. Benchmark *O(N)* Protein-Scale Speed & Memory
```bash
python3 benchmark_scaling.py
```
Profiles forward + backward latency and peak GPU VRAM on synthetic globular folded-protein 3D graphs from `N = 64` up to `8,192` atoms.

### 4. Statistical Database Auditing & Round-2 Clean Pipeline
```bash
# 1. Analytical ICC-adjusted Student-t NLL consistency test (33,388 molecules)
python3 nmr_consistency_test.py

# 2. MLE(|z| <= 10) null calibration, BH-FDR, per-atom Sidak max tests & Train-bias audit
python3 nmr_fdr_and_atom_tests.py

# 3. Build Round-2 cleaned datasets: masks (p_icc < 0.05) OR (p_max_sidak < 0.005)
python3 prepare_round2_clean_datasets.py --p-icc-alpha 0.05 --p-max-alpha 0.005

# 4. Retrain Round-2 models on cleaned datasets
python3 run_code.py --nucleus 1H --protocol auto --data data/dataset_1H_50_25_25_r2clean.npz \
    --tag r2clean --ckpt_dir checkpoints_1H_r2 --plots_dir plots_1H_r2
python3 run_code.py --nucleus 13C --protocol auto --data data/dataset_13C_50_25_25_r2clean.npz \
    --tag r2clean --ckpt_dir checkpoints_13C_r2 --plots_dir plots_13C_r2

# 5. Evaluate Round-2 checkpoints back on full unmasked datasets & audit R1 vs R2 mask stability
python3 evaluate_round2_on_full.py
```

---

## Original Upstream README

> Below is the original `README.md` from the upstream repository ([`seokhokang/nmr_mpnn_pytorch`](https://github.com/seokhokang/nmr_mpnn_pytorch)) preserved verbatim for reference and citation.

# nmr_mpnn_pytorch
PyTorch implementation of the model described in the paper [Neural Message Passing for NMR Chemical Shift Prediction](https://doi.org/10.1021/acs.jcim.0c00195)

## Components
- **data/nmrshiftdb2.py** - script for data preprocessing
- **run_code.py** - script for model training/evaluation
- **dataset.py** - data structure & functions
- **model.py** - model architecture & functions
- **util.py**

## Data
- **NMRShiftDB2** - https://nmrshiftdb.nmr.uni-koeln.de/
- The datasets used in the paper can be downloaded from
  - https://nmrshiftdb.nmr.uni-koeln.de/portal/js_pane/P-Help

## Dependencies
- **Python**
- **PyTorch**
- **DGL**
- **RDKit**

## Citation
```
@Article{Kwon2020,
  title={Neural message passing for NMR chemical shift prediction},
  author={Kwon, Youngchun and Lee, Dongseon and Choi, Youn-Suk and Kang, Myeonginn and Kang, Seokho},
  journal={Journal of Chemical Information and Modeling},
  volume={60},
  number={4},
  pages={2024-2030},
  year={2020},
  doi={10.1021/acs.jcim.0c00195}
}
```

