"""
Training & evaluation pipeline for O(N) SparseNMRMPNN with Beta-Student-t-NLL / Beta-NLL.

Implements full parity with GNN v4 (`NMRshiftdb2-GNN-L1Cm`, commits dac2fbef / 8a3d395a /
61e0be03 / exp_50_25_25_v4), while remaining strictly sparse O(N) for protein scalability:
  - Deterministic 50 / 25 / 25 train / val / test split (exact MD5 SMILES hash parity);
  - Two-stage training protocol: `warmup` -> `molcalib` (or `--protocol auto`);
  - Default `--loss beta_t_nll --student_nu 3.0 --beta 0.5` (variance-matched Student-t NLL)
    or `--loss beta_nll` (Gaussian);
  - 1/n symmetry-equivalence signal weighting (`--no_sym_weight` to disable) so chemically
    equivalent atoms sharing one NMR signal (CH3, t-Bu, symmetric phenyl, etc.) carry total
    weight 1.0 instead of n;
  - Tier-1 sparse permutation-invariant `(mu_bar, Delta >= 0)` pair readout + PIL for BOTH
    diastereotopic CH2 protons AND diastereotopic methyl pairs (`i-Pr`, `gem-diMe`, `-NMe2`)
    on both 1H (with 3H pooling) and 13C (automatically leaving stereospecific protein atoms
    `ch2_partner[i] == i` untouched);
  - Tier-2 Variant B cycle-decomposed permutation-mixture EM (`CyclePermutationMixture`)
    over chemically plausible intra-molecular buckets with bounded EMA EM priors
    `eps_c in [0.01, 0.35]`, warmup auto-gate (`ep >= 8 & val_sc_cal <= 1.25`), stage
    handoff into `molcalib`, strict-identity Val/Test evaluation, and 3-panel swap reports;
  - Exact unweighted NLL (`beta=0.0`, strict identity) validation + calibrated z-score
    (`rel_d_nu_cal`, `min_te_nu=1.5`, `df_patience=3`, `patience=15`, base-guard) Student-t
    EarlyStopping;
  - AMP `bfloat16` backbone + forced `float32` probabilistic heads/loss + NaN rollback;
  - Final held-out test set evaluation with full error, uncertainty decomposition,
    coverage, Spearman correlation, rejection curves, CSVs, Z-score/Sigma & Tier-2 plots.
"""

import argparse
import copy
import json
import os
import re
import subprocess
import sys
import time
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataset import load_3way_datasets
from losses import (
    BetaNLLCalibrationLoss,
    BetaNLLLoss,
    BetaStudentTNLLCalibrationLoss,
    BetaStudentTNLLLoss,
    CyclePermutationMixture,
    get_perm_bucket_names,
)
from metrics import (
    EarlyStopping,
    compute_and_append_epoch_metrics,
    compute_split_metrics,
    evaluate_and_plot_tier2_swaps_df,
    save_zscore_and_stats_plots,
)
from model import SparseNMRMPNN
from util import collate_sparse_graphs, has_nonfinite_parameters, move_batch_to_device


def run_epoch(
    net: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    criterion: Optional[torch.nn.Module],
    dl: DataLoader,
    device: torch.device,
    pred_only: bool = False,
    return_df: bool = False,
    nucleus: str = "13C",
    desc: str = "train",
    progress_bar: bool = True,
    scaler: Optional[torch.amp.GradScaler] = None,
    max_grad_norm: float = 10.0,
):
    t0 = time.time()
    use_cuda = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_cuda and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    running_loss = 0.0
    running_nll = 0.0
    running_penalty = 0.0
    total_points = 0.0
    skipped_batches = 0

    df_chunks = []
    mol_offset = 0

    iterator = tqdm(dl, desc=desc, leave=False) if progress_bar else dl
    for batch in iterator:
        batch_dev = move_batch_to_device(batch, device)
        if not pred_only and optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_cuda, dtype=amp_dtype):
            pred = net(
                batch_dev["node_attr"],
                batch_dev["edge_index"],
                batch_dev["edge_attr"],
                batch_dev["batch_idx"],
                mol_idx=batch_dev["mol_idx"],
                ch2_partner=batch_dev["ch2_partner"],
                pair_pool_idx=batch_dev.get("pair_pool_idx", None),
            )

            loss = nll = penalty = None
            if criterion is not None:
                use_t2 = getattr(criterion, "tier2_perm", None) is not None
                loss, nll, penalty = criterion(
                    pred,
                    batch_dev["shift"],
                    batch_dev["mask"],
                    batch_idx=batch_dev["batch_idx"],
                    num_graphs=batch_dev["num_graphs"],
                    ch2_partner=batch_dev["ch2_partner"]
                    if getattr(criterion, "ch2_perm_invariant", False)
                    else None,
                    perm_bucket=batch_dev.get("perm_bucket", None) if use_t2 else None,
                    perm_unit=batch_dev.get("perm_unit", None) if use_t2 else None,
                    n_nodes=batch_dev.get("n_nodes", None) if use_t2 else None,
                )

        if return_df:
            mask_vals = batch["mask"].squeeze(-1).numpy()
            mask_flat = mask_vals > 0.0
            if np.any(mask_flat):
                batch_idx_np = batch["batch_idx"].numpy()
                n_nodes_np = batch["n_nodes"].numpy()
                node_starts = np.concatenate([[0], np.cumsum(n_nodes_np[:-1])])
                local_partner = batch["ch2_partner"].numpy() - node_starts[batch_idx_np]

                cols = {
                    "pred_mu": pred["mu"].squeeze(-1).float().detach().cpu().numpy()[mask_flat],
                    "pred_std": pred["std"].squeeze(-1).float().detach().cpu().numpy()[mask_flat],
                    "pred_std_alea": pred["std_alea"].squeeze(-1).float().detach().cpu().numpy()[mask_flat],
                    "pred_std_epi": pred["std_epi"].squeeze(-1).float().detach().cpu().numpy()[mask_flat],
                    "value": batch["shift"].squeeze(-1).numpy()[mask_flat],
                    "sym_weight": mask_vals[mask_flat].astype(np.float64),
                    "m_pos": (batch_idx_np + mol_offset)[mask_flat],
                    "mol_idx": batch["mol_idx"].numpy()[batch_idx_np][mask_flat],
                    "atom_idx": batch["atom_idx"].numpy()[mask_flat],
                    "ch2_partner": local_partner[mask_flat],
                    "nuc": nucleus,
                    "nuc_i": 0,
                }
                if "perm_bucket" in batch:
                    cols["perm_bucket"] = batch["perm_bucket"].numpy()[mask_flat]
                if "perm_unit" in batch:
                    cols["perm_unit"] = batch["perm_unit"].numpy()[mask_flat]
                df_chunks.append(pd.DataFrame(cols))
            mol_offset += int(batch["num_graphs"])

        obs_points = float(batch["mask"].sum().item())
        if criterion is not None and loss is not None:
            if not torch.isfinite(loss):
                skipped_batches += 1
                if not pred_only and optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                continue

            if not pred_only and optimizer is not None:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    if max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
                    optimizer.step()

            running_loss += float(loss.item()) * obs_points
            running_nll += float(nll.item()) * obs_points
            running_penalty += float(penalty.item()) * obs_points
            total_points += obs_points
        else:
            total_points += obs_points

    out = {
        "running_loss": running_loss,
        "running_nll": running_nll,
        "running_penalty": running_penalty,
        "total_points": total_points,
        "skipped_batches": skipped_batches,
        "time": time.time() - t0,
    }
    if return_df:
        out["pred_df"] = (
            pd.concat(df_chunks, ignore_index=True)
            if df_chunks
            else pd.DataFrame(
                columns=[
                    "pred_mu", "pred_std", "pred_std_alea", "pred_std_epi",
                    "value", "sym_weight", "m_pos", "mol_idx", "atom_idx",
                    "ch2_partner", "perm_bucket", "perm_unit", "nuc", "nuc_i",
                ]
            )
        )
    return out


def train_stage(
    net: SparseNMRMPNN,
    stage: str,
    dl_train: DataLoader,
    dl_train_eval: DataLoader,
    dl_val_eval: DataLoader,
    dl_test_eval: DataLoader,
    device: torch.device,
    args,
    net_params: dict,
    checkpoint_prefix: str,
    plots_dir: str,
    min_std_ppm: float,
    lambda_penalty: float,
    cm_norm: str,
    sym_weight: bool = True,
    diastereo_me_pairs: bool = True,
    tier2_perm_enabled: bool = True,
    carried_tier2_state: Optional[dict] = None,
):
    t_stage_start = time.time()
    ch2_perm = not args.no_ch2_perm
    eff_student_nu = float(args.student_nu) if args.loss_type == "beta_t_nll" else None

    # Instantiate Tier-2 Cycle-Decomposed Permutation-Mixture manager (Variant B by default).
    # - warmup: starts inactive, auto-gates ON once ep >= warmup_min_epoch & val_sc_cal <= warmup_max_scale.
    # - molcalib: starts ACTIVE from epoch 0, inheriting learned per-bucket eps_c from warmup.
    tier2_perm: Optional[CyclePermutationMixture] = None
    if tier2_perm_enabled:
        t2_warmup_min_ep = 0 if args.smoke_test else int(args.tier2_warmup_min_epoch)
        t2_warmup_max_sc = 1e6 if args.smoke_test else float(args.tier2_warmup_max_scale)
        t2_min_groups = 2 if args.smoke_test else 20
        tier2_perm = CyclePermutationMixture(
            nucleus=args.nucleus,
            bucket_names=get_perm_bucket_names(args.nucleus),
            init_eps=float(args.tier2_init_eps),
            min_eps=float(args.tier2_min_eps),
            max_eps=float(args.tier2_max_eps),
            ema_alpha=0.20,
            min_groups_for_em=t2_min_groups,
            active=(stage == "molcalib"),
            warmup_min_epoch=t2_warmup_min_ep,
            warmup_max_scale=t2_warmup_max_sc,
            em_enabled=(not bool(args.tier2_no_em)),
        )
        if stage == "molcalib" and isinstance(carried_tier2_state, dict):
            tier2_perm.load_eps_dict(carried_tier2_state.get("eps_by_bucket", {}))
            print(
                "  [Tier2 PermMix] Inherited learned eps_by_bucket from previous stage "
                "(active=True from epoch 0 of molcalib).",
                flush=True,
            )

    if stage == "molcalib":
        lr = args.lr if args.lr is not None else 3e-5
        max_epochs = min(args.max_epochs, 300)
        min_epochs = args.min_epochs if args.min_epochs is not None else 5
        default_rel_d_nu = 0.25
        if args.loss_type == "beta_t_nll":
            criterion = BetaStudentTNLLCalibrationLoss(
                nu=eff_student_nu, beta=args.beta, min_var=net_params["min_var"],
                lambda_penalty=lambda_penalty, cm_norm=cm_norm,
                ch2_perm_invariant=ch2_perm, tier2_perm=tier2_perm,
            )
            val_criterion = BetaStudentTNLLCalibrationLoss(
                nu=eff_student_nu, beta=0.0, min_var=net_params["min_var"],
                lambda_penalty=lambda_penalty, cm_norm=cm_norm,
                ch2_perm_invariant=ch2_perm, tier2_perm=None,
            )
        else:
            criterion = BetaNLLCalibrationLoss(
                beta=args.beta, min_var=net_params["min_var"],
                lambda_penalty=lambda_penalty, cm_norm=cm_norm,
                ch2_perm_invariant=ch2_perm, tier2_perm=tier2_perm,
            )
            val_criterion = BetaNLLCalibrationLoss(
                beta=0.0, min_var=net_params["min_var"],
                lambda_penalty=lambda_penalty, cm_norm=cm_norm,
                ch2_perm_invariant=ch2_perm, tier2_perm=None,
            )
    else:
        lr = args.lr if args.lr is not None else 5e-4
        max_epochs = min(args.max_epochs, 300)
        min_epochs = args.min_epochs if args.min_epochs is not None else 10
        default_rel_d_nu = 0.18
        if args.loss_type == "beta_t_nll":
            criterion = BetaStudentTNLLLoss(
                nu=eff_student_nu, beta=args.beta, min_var=net_params["min_var"],
                ch2_perm_invariant=ch2_perm, tier2_perm=tier2_perm,
            )
            val_criterion = BetaStudentTNLLLoss(
                nu=eff_student_nu, beta=0.0, min_var=net_params["min_var"],
                ch2_perm_invariant=ch2_perm, tier2_perm=None,
            )
        else:
            criterion = BetaNLLLoss(
                beta=args.beta, min_var=net_params["min_var"],
                ch2_perm_invariant=ch2_perm, tier2_perm=tier2_perm,
            )
            val_criterion = BetaNLLLoss(
                beta=0.0, min_var=net_params["min_var"],
                ch2_perm_invariant=ch2_perm, tier2_perm=None,
            )

    if args.smoke_test:
        max_epochs = 2
        min_epochs = 0

    max_rel_d_nu = args.max_rel_d_nu if args.max_rel_d_nu is not None else (
        None if args.max_d_nu is not None else default_rel_d_nu
    )

    t1_me_tag = "+MePairs" if diastereo_me_pairs else ""
    tier1_str = (
        f"PAIR(mu,Delta){t1_me_tag}+PIL"
        if net_params["ch2_pair_head"]
        else (f"PIL{t1_me_tag}" if ch2_perm else "OFF")
    )
    sym_w_str = "1/n" if sym_weight else "OFF"
    if tier2_perm is not None:
        t2_mode = (
            f"EM[{tier2_perm.min_eps:.2f},{tier2_perm.max_eps:.2f}]"
            if tier2_perm.em_enabled
            else f"fixed({tier2_perm.init_eps:.2f})"
        )
        t2_gate = (
            "ep0(inherited)"
            if stage == "molcalib"
            else f"gate(ep>={tier2_perm.warmup_min_epoch}&sc<={tier2_perm.warmup_max_scale:g})"
        )
        tier2_str = f"{t2_mode},{t2_gate}"
    else:
        tier2_str = "OFF"

    print("\n" + "=" * 86)
    print(
        f"STAGE: {stage.upper()} | nuc={args.nucleus} | loss={args.loss_type} "
        f"(nu={eff_student_nu}, beta={args.beta}) | sym_w={sym_w_str} | "
        f"tier1={tier1_str} | tier2={tier2_str} | lr={lr} | wd={args.weight_decay} | "
        f"cm_norm={cm_norm} (lambda={lambda_penalty if stage == 'molcalib' else 0.0}) | "
        f"min_ep={min_epochs}, pat={args.patience}, df_pat={args.df_patience}, "
        f"max_rel_d_nu_cal={max_rel_d_nu}, min_te_nu={args.min_te_nu}"
    )
    print("=" * 86, flush=True)

    optimizer = torch.optim.Adam(
        net.parameters(), lr=lr, weight_decay=args.weight_decay, eps=1e-8
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.95)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=(device.type == "cuda" and not use_bf16))

    early_stopping = EarlyStopping(
        patience=args.patience,
        min_delta=1e-4,
        stage=stage,
        max_d_nu=args.max_d_nu,
        max_rel_d_nu=max_rel_d_nu,
        df_patience=args.df_patience,
        min_te_nu=args.min_te_nu,
        min_epochs=min_epochs,
        eval_every=args.eval_every,
    )

    last_good_state = copy.deepcopy(net.state_dict())
    best_tier2_eps = tier2_perm.eps_by_bucket.copy() if tier2_perm is not None else None
    metrics_csv_path = f"{checkpoint_prefix}_metrics.csv"
    perm_history_csv = f"{checkpoint_prefix}_perm_history.csv" if tier2_perm is not None else None
    epochs_run = 0

    for epoch_i in range(max_epochs):
        epochs_run = epoch_i + 1
        if tier2_perm is not None:
            tier2_perm.reset_epoch_stats()

        net.train()
        train_res = run_epoch(
            net, optimizer, criterion, dl_train, device,
            pred_only=False, return_df=False, nucleus=args.nucleus,
            desc=f"ep {epoch_i:03d} train", progress_bar=not args.no_tqdm, scaler=scaler,
        )
        pts = train_res["total_points"]
        tr_loss = train_res["running_loss"] / pts if pts > 0 else float("nan")
        tr_nll = train_res["running_nll"] / pts if pts > 0 else float("nan")
        print(
            f"Epoch {epoch_i:04d} | Train {args.loss_type}: {tr_loss:.4f} | Train NLL: {tr_nll:.4f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.2e} | Time: {train_res['time']:.1f}s",
            flush=True,
        )

        if not np.isfinite(tr_loss) or has_nonfinite_parameters(net):
            rollback = early_stopping.best_state if early_stopping.best_state is not None else last_good_state
            net.load_state_dict(rollback)
            for pg in optimizer.param_groups:
                pg["lr"] = max(pg["lr"] * 0.5, 1e-6)
            print(f"  [WARNING] Non-finite loss/weights at ep {epoch_i}! Rolled back and halved LR.", flush=True)
            continue

        last_good_state = copy.deepcopy(net.state_dict())

        # Tier-2 Variant B bounded EMA EM update at the end of each active training epoch
        if tier2_perm is not None and tier2_perm.active:
            tier2_perm.end_epoch_em_update(epoch_i, history_csv_path=perm_history_csv)

        metrics_row = None
        if epoch_i % args.eval_every == 0:
            net.eval()
            with torch.no_grad():
                val_res = run_epoch(
                    net, None, val_criterion, dl_val_eval, device,
                    pred_only=True, return_df=True, nucleus=args.nucleus,
                    desc=f"ep {epoch_i:03d} val", progress_bar=False,
                )
                tr_eval_res = run_epoch(
                    net, None, None, dl_train_eval, device,
                    pred_only=True, return_df=True, nucleus=args.nucleus,
                    desc=f"ep {epoch_i:03d} tr_eval", progress_bar=False,
                )

            val_pts = val_res["total_points"]
            val_loss = val_res["running_loss"] / val_pts if val_pts > 0 else float("nan")
            metrics_row = compute_and_append_epoch_metrics(
                tr_eval_res["pred_df"],
                val_res["pred_df"],
                epoch_i=epoch_i,
                std_reg=min_std_ppm,
                protocol=stage,
                cm_norm=cm_norm,
                lambda_penalty=lambda_penalty if stage == "molcalib" else 0.0,
                loss_type=args.loss_type,
                beta=args.beta,
                student_nu=eff_student_nu,
                ch2_perm_invariant=ch2_perm,
                metrics_csv_path=metrics_csv_path,
            )

            if (epoch_i % args.plot_every == 0) and not args.smoke_test:
                stage_name = os.path.basename(checkpoint_prefix)
                save_zscore_and_stats_plots(
                    tr_eval_res["pred_df"],
                    val_res["pred_df"],
                    std_reg=min_std_ppm,
                    apply_cm=(stage == "molcalib"),
                    out_z_path=os.path.join(plots_dir, f"{stage_name}.zscore.{epoch_i:08d}.png"),
                    out_stats_path=os.path.join(plots_dir, f"{stage_name}.stats.{epoch_i:08d}.png"),
                    title_label=f"{stage_name}.ep{epoch_i}",
                    ch2_perm_invariant=ch2_perm,
                    student_nu=eff_student_nu,
                )
                if tier2_perm is not None:
                    evaluate_and_plot_tier2_swaps_df(
                        tr_eval_res["pred_df"],
                        val_res["pred_df"],
                        tier2_perm=tier2_perm,
                        out_png_path=os.path.join(plots_dir, f"{stage_name}.perm.{epoch_i:08d}.png"),
                        out_csv_path=f"{checkpoint_prefix}.{epoch_i:08d}_perm_summary.csv",
                        std_reg=min_std_ppm,
                        apply_cm=(stage == "molcalib"),
                        student_nu=eff_student_nu,
                        title_label=f"{stage_name}.ep{epoch_i}",
                        history_csv_path=perm_history_csv,
                    )

            prev_best_epoch = early_stopping.best_epoch
            prev_best_loss = early_stopping.best_loss
            early_stopping(val_loss=val_loss, model=net, epoch_i=epoch_i, metrics_row=metrics_row)
            if tier2_perm is not None and (
                prev_best_loss is None or early_stopping.best_epoch != prev_best_epoch
            ):
                best_tier2_eps = tier2_perm.eps_by_bucket.copy()

        # Tier-2 Warmup Auto-Gate: activate once coarse convergence is reached
        if tier2_perm is not None and (not tier2_perm.active) and metrics_row is not None:
            tier2_perm.maybe_activate_warmup(epoch_i, metrics_row.get("te_sc_cal", np.nan), stage=stage)

        scheduler.step()

        if early_stopping.early_stop:
            print(f"\n--- EARLY STOPPING TRIGGERED at epoch {epoch_i} ---", flush=True)
            print(f"Reason: {early_stopping.stop_reason}", flush=True)
            break

    if early_stopping.best_state is not None:
        print(
            f"Restoring best weights (epoch {early_stopping.best_epoch}, "
            f"{early_stopping.metric_name}={early_stopping.best_loss:.4f}).",
            flush=True,
        )
        net.load_state_dict(early_stopping.best_state)
        if tier2_perm is not None and best_tier2_eps is not None:
            tier2_perm.eps_by_bucket = best_tier2_eps.copy()

    best_state_path = f"{checkpoint_prefix}.best.state"
    os.makedirs(os.path.dirname(os.path.abspath(best_state_path)), exist_ok=True)
    torch.save(net.state_dict(), best_state_path)

    net.eval()
    with torch.no_grad():
        tr_best = run_epoch(
            net, None, None, dl_train_eval, device,
            pred_only=True, return_df=True, nucleus=args.nucleus, progress_bar=False,
        )
        val_best = run_epoch(
            net, None, None, dl_val_eval, device,
            pred_only=True, return_df=True, nucleus=args.nucleus, progress_bar=False,
        )
        te_best = run_epoch(
            net, None, None, dl_test_eval, device,
            pred_only=True, return_df=True, nucleus=args.nucleus, progress_bar=False,
        )

    stage_elapsed = time.time() - t_stage_start
    tier2_state_out = tier2_perm.to_dict() if tier2_perm is not None else None
    final_summary = {
        "stage": stage,
        "loss_type": args.loss_type,
        "student_nu": eff_student_nu,
        "beta": args.beta,
        "sym_weight": sym_weight,
        "diastereo_me_pairs": diastereo_me_pairs,
        "ch2_pair_head": net_params["ch2_pair_head"],
        "tier2_perm_enabled": tier2_perm is not None,
        "tier2_perm_state": tier2_state_out,
        "epochs_run": epochs_run,
        "elapsed_min": round(stage_elapsed / 60.0, 2),
        "best_epoch": early_stopping.best_epoch,
        "best_metric_name": early_stopping.metric_name,
        "best_metric_val": early_stopping.best_loss,
        "stop_reason": early_stopping.stop_reason,
        "train": compute_split_metrics(
            tr_best["pred_df"], min_std_ppm, stage, cm_norm,
            lambda_penalty if stage == "molcalib" else 0.0, ch2_perm, student_nu=eff_student_nu,
        ),
        "val": compute_split_metrics(
            val_best["pred_df"], min_std_ppm, stage, cm_norm,
            lambda_penalty if stage == "molcalib" else 0.0, ch2_perm, student_nu=eff_student_nu,
        ),
        "test": compute_split_metrics(
            te_best["pred_df"], min_std_ppm, stage, cm_norm,
            lambda_penalty if stage == "molcalib" else 0.0, ch2_perm, student_nu=eff_student_nu,
        ),
    }

    stage_name = os.path.basename(checkpoint_prefix)
    if not args.smoke_test:
        tr_best["pred_df"].to_csv(f"{checkpoint_prefix}.best_preds_train.csv", index=False)
        val_best["pred_df"].to_csv(f"{checkpoint_prefix}.best_preds_val.csv", index=False)
        te_best["pred_df"].to_csv(f"{checkpoint_prefix}.best_preds_test.csv", index=False)
        save_zscore_and_stats_plots(
            tr_best["pred_df"],
            te_best["pred_df"],
            std_reg=min_std_ppm,
            apply_cm=(stage == "molcalib"),
            out_z_path=os.path.join(plots_dir, f"{stage_name}.zscore.best.png"),
            out_stats_path=os.path.join(plots_dir, f"{stage_name}.stats.best.png"),
            title_label=f"{stage_name}.best (Test)",
            ch2_perm_invariant=ch2_perm,
            student_nu=eff_student_nu,
        )

    if tier2_perm is not None:
        evaluate_and_plot_tier2_swaps_df(
            tr_best["pred_df"],
            te_best["pred_df"],
            tier2_perm=tier2_perm,
            out_png_path=os.path.join(plots_dir, f"{stage_name}.perm.best.png"),
            out_csv_path=f"{checkpoint_prefix}.best_perm_summary.csv",
            std_reg=min_std_ppm,
            apply_cm=(stage == "molcalib"),
            student_nu=eff_student_nu,
            title_label=f"{stage_name}.best (Test)",
            history_csv_path=perm_history_csv,
        )

    with open(f"{checkpoint_prefix}.summary.json", "w") as f:
        json.dump(final_summary, f, indent=2)

    t_m = final_summary["test"]
    print(
        f"\n[HELD-OUT TEST | {stage.upper()} | {args.nucleus} | {final_summary['elapsed_min']:.1f} min] "
        f"MAE={t_m['mae']:.4f}, MAE_cal={t_m['mae_cal']:.4f} (atom={t_m['mae_cal_atom']:.4f}), "
        f"RMSE_cal={t_m['rmse_cal']:.4f}, "
        f"NLL_g={t_m['nll_cal_gauss']:.4f}, NLL_t={t_m['nll_cal_t']:.4f}, "
        f"sig={t_m['std_mean']:.4f} (alea={t_m['std_alea_mean']:.4f}, epi={t_m['std_epi_mean']:.4f}), "
        f"cov68c={100*t_m['cov68_cal']:.2f}%, cov95c={100*t_m['cov95_cal']:.2f}%, "
        f"spearman_c={t_m['spearman_cal']:.4f}, nu_cal={t_m['nu_cal']:.2f}, "
        f"rej(0/5/20/50%)={t_m['mae_rej00']:.3f}/{t_m['mae_rej05']:.3f}/{t_m['mae_rej20']:.3f}/{t_m['mae_rej50']:.3f}",
        flush=True,
    )
    return best_state_path, final_summary, tier2_state_out


def main():
    parser = argparse.ArgumentParser(description="O(N) SparseNMRMPNN Beta-Student-t-NLL v4 Training Pipeline")
    parser.add_argument("--nucleus", type=str, choices=["13C", "1H"], default="13C")
    parser.add_argument("--data", type=str, default="", help="Path to sparse .npz dataset")
    parser.add_argument("--protocol", type=str, choices=["warmup", "molcalib", "auto"], default="auto")
    parser.add_argument("--loss", "--loss_type", dest="loss_type", type=str, choices=["beta_t_nll", "beta_nll"], default="beta_t_nll")
    parser.add_argument("--student_nu", type=float, default=3.0, help="Student-t df nu > 2.0 (default: 3.0, matches GNN v4)")
    parser.add_argument("--weights", type=str, default="", help="Pretrained checkpoint .state path")
    parser.add_argument("--beta", type=float, default=0.5, help="Beta-NLL exponent in [0, 1] (default: 0.5)")
    parser.add_argument("--node_dim", type=int, default=256, help="Core GNN hidden dimension (default: 256)")
    parser.add_argument("--edge_dim", type=int, default=64, help="Compact edge hidden dimension (default: 64)")
    parser.add_argument("--layer_n", type=int, default=8, help="Number of MPNN layers (default: 8)")
    parser.add_argument("--ffn_dim", type=int, default=1664, help="SwiGLU FFN dim (~17.5M total params)")
    parser.add_argument("--resnet_d", type=int, default=128)
    parser.add_argument("--resnet_depth", type=int, default=3)
    parser.add_argument("--mixture_n", type=int, default=5)
    parser.add_argument("--mixture_obs", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--grad_checkpoint", action="store_true", help="Always enable gradient checkpointing")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--min_signals", type=int, default=5)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--min_error", type=float, default=None)
    parser.add_argument("--init_std", type=float, default=None)
    parser.add_argument("--max_std", type=float, default=None)
    cm_group = parser.add_mutually_exclusive_group()
    cm_group.add_argument("--L1Cm", action="store_true")
    cm_group.add_argument("--L2Cm", action="store_true")
    parser.add_argument("--lambda_penalty", type=float, default=None)
    # GNN v4 symmetry weighting, Tier-1 diastereotopic pairs, and Tier-2 cycle permutation-mixture flags
    parser.add_argument("--no_ch2_perm", action="store_true", help="Disable Tier-1 permutation-invariant loss/alignment")
    parser.add_argument("--no_ch2_pair_head", action="store_true", help="Disable Tier-1 (mu_bar, Delta>=0) pair readout head")
    parser.add_argument("--no_me_pairs", action="store_true", help="Disable Tier-1 diastereotopic methyl pairs (keep CH2 only)")
    parser.add_argument("--no_sym_weight", action="store_true", help="Disable 1/n symmetry-equivalence signal weighting")
    parser.add_argument("--no_tier2_perm", action="store_true", help="Disable Tier-2 cycle-decomposed permutation-mixture EM")
    parser.add_argument("--tier2_init_eps", type=float, default=0.05, help="Initial per-bucket Tier-2 swap prior eps_0 (default: 0.05)")
    parser.add_argument("--tier2_min_eps", type=float, default=0.01, help="Lower EM clamp for Tier-2 eps_c (default: 0.01)")
    parser.add_argument("--tier2_max_eps", type=float, default=0.35, help="Upper EM clamp for Tier-2 eps_c (default: 0.35)")
    parser.add_argument("--tier2_no_em", action="store_true", help="Freeze Tier-2 priors at --tier2_init_eps (disable EMA EM updates)")
    parser.add_argument("--tier2_warmup_min_epoch", type=int, default=8, help="Min warmup epoch before Tier-2 auto-gate (default: 8)")
    parser.add_argument("--tier2_warmup_max_scale", type=float, default=1.25, help="Max val_sc_cal for Tier-2 warmup auto-gate (default: 1.25)")
    parser.add_argument("--max_epochs", type=int, default=300)
    parser.add_argument("--min_epochs", type=int, default=None)
    parser.add_argument("--eval_every", type=int, default=1)
    parser.add_argument("--plot_every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--df_patience", type=int, default=3)
    parser.add_argument("--min_te_nu", type=float, default=1.5)
    parser.add_argument("--max_rel_d_nu", type=float, default=None)
    parser.add_argument("--max_d_nu", type=float, default=None)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=4321)
    parser.add_argument("--tag", type=str, default="", help="Optional run tag inserted into checkpoint filenames (e.g. v4_r2clean)")
    parser.add_argument("--ckpt_dir", type=str, default="", help="Override checkpoints output directory")
    parser.add_argument("--plots_dir", type=str, default="", help="Override plots output directory")
    parser.add_argument("--no_tqdm", action="store_true")
    parser.add_argument(
        "--no_auto_prepare",
        action="store_true",
        help="Disable automatic NMRShiftDB2 SDF download and .npz dataset build when default dataset is missing",
    )
    parser.add_argument("--smoke_test", "--smoke-test", dest="smoke_test", action="store_true", help="2-batch, 2-epoch end-to-end verification")
    args = parser.parse_args()

    if args.protocol == "molcalib" and not args.weights:
        raise ValueError("--protocol molcalib requires --weights <path> (or use --protocol auto).")
    if args.loss_type == "beta_t_nll" and args.student_nu <= 2.0:
        raise ValueError(f"--student_nu must be > 2.0 for variance-matched beta_t_nll, got {args.student_nu}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root_dir = os.path.dirname(os.path.abspath(__file__))
    default_data_path = os.path.join(root_dir, "data", f"dataset_{args.nucleus}_50_25_25.npz")
    data_path = args.data or default_data_path
    if not os.path.exists(data_path):
        is_default_target = os.path.abspath(data_path) == os.path.abspath(default_data_path)
        if is_default_target and not args.no_auto_prepare:
            converter = os.path.join(root_dir, "data", "nmrshiftdb2.py")
            data_dir = os.path.join(root_dir, "data")
            print(
                f"[Auto-Prepare] Dataset not found: {data_path}\n"
                f"  Downloading NMRShiftDB2 (if missing) and building 50/25/25 sparse datasets via {converter} ...",
                flush=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    converter,
                    "--gen_3d",
                    "--min_signals",
                    str(args.min_signals),
                    "--out_dir",
                    data_dir,
                    "--tag",
                    "50_25_25",
                ],
                check=True,
            )
        if not os.path.exists(data_path):
            raise FileNotFoundError(
                f"Dataset not found: {data_path}. Run `python3 data/nmrshiftdb2.py --gen_3d` first."
            )

    ch2_perm = not args.no_ch2_perm
    diastereo_me_pairs = ch2_perm and (not args.no_me_pairs)
    ch2_pair_head = ch2_perm and (not args.no_ch2_pair_head) and (
        (args.nucleus == "1H") or diastereo_me_pairs
    )
    sym_weight = not args.no_sym_weight
    tier2_perm_enabled = not args.no_tier2_perm

    ds_train, ds_val, ds_test, ds_meta = load_3way_datasets(
        data_path,
        min_signals=args.min_signals,
        sym_weight=sym_weight,
        include_me_pairs=diastereo_me_pairs,
        return_perm_buckets=tier2_perm_enabled,
    )
    node_in_dim = ds_train.node_dim
    edge_in_dim = ds_train.edge_dim

    if args.smoke_test:
        print("\n!!! SMOKE TEST MODE (2 batches, 2 epochs) !!!\n")
        n_tr = min(2 * args.batch_size, len(ds_train))
        n_va = min(2 * args.batch_size, len(ds_val))
        n_te = min(2 * args.batch_size, len(ds_test))
        ds_train = Subset(ds_train, range(n_tr))
        ds_val = Subset(ds_val, range(n_va))
        ds_test = Subset(ds_test, range(n_te))

    print(
        f"Loaded {data_path} | nucleus={args.nucleus} | "
        f"Train={len(ds_train)}, Val={len(ds_val)}, Test={len(ds_test)} | "
        f"node_in_dim={node_in_dim}, edge_in_dim={edge_in_dim} | "
        f"sym_weight={sym_weight}, me_pairs={diastereo_me_pairs}, tier2={tier2_perm_enabled} | device={device}",
        flush=True,
    )

    nw = 0 if args.smoke_test else args.num_workers
    pw = nw > 0
    dl_train = DataLoader(
        ds_train, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_sparse_graphs, pin_memory=(device.type == "cuda"),
        num_workers=nw, persistent_workers=pw,
    )
    dl_train_eval = DataLoader(
        ds_train, batch_size=64, shuffle=False,
        collate_fn=collate_sparse_graphs, pin_memory=(device.type == "cuda"),
        num_workers=nw, persistent_workers=pw,
    )
    dl_val_eval = DataLoader(
        ds_val, batch_size=64, shuffle=False,
        collate_fn=collate_sparse_graphs, pin_memory=(device.type == "cuda"),
        num_workers=nw, persistent_workers=pw,
    )
    dl_test_eval = DataLoader(
        ds_test, batch_size=64, shuffle=False,
        collate_fn=collate_sparse_graphs, pin_memory=(device.type == "cuda"),
        num_workers=nw, persistent_workers=pw,
    )

    min_std_ppm = args.min_error if args.min_error is not None else (0.1 if args.nucleus == "13C" else 0.01)
    init_std_ppm = args.init_std if args.init_std is not None else (2.5 if args.nucleus == "13C" else 1.0)
    max_std_ppm = args.max_std if args.max_std is not None else (100.0 if args.nucleus == "13C" else 10.0)
    cm_norm = "L1" if args.L1Cm else "L2"
    if args.lambda_penalty is not None:
        lambda_penalty = float(args.lambda_penalty)
    elif args.nucleus == "13C":
        lambda_penalty = 0.1 if cm_norm == "L1" else 0.2
    else:
        lambda_penalty = 1.0 if cm_norm == "L1" else 5.0

    net_params = {
        "node_in_dim": node_in_dim,
        "edge_in_dim": edge_in_dim,
        "node_dim": args.node_dim,
        "edge_dim": args.edge_dim,
        "layer_n": args.layer_n,
        "ffn_dim": args.ffn_dim,
        "out_dim": 1,
        "dropout": args.dropout,
        "resnet_d": args.resnet_d,
        "resnet_depth": args.resnet_depth,
        "mixture_n": args.mixture_n,
        "mixture_num_obs_per": min(args.mixture_obs, args.mixture_n),
        "min_var": min_std_ppm ** 2,
        "init_var": init_std_ppm ** 2,
        "max_var": max_std_ppm ** 2,
        "ch2_pair_head": ch2_pair_head,
        "grad_checkpoint": args.grad_checkpoint,
    }

    net = SparseNMRMPNN(**net_params).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"Model: SparseNMRMPNN | Parameters: {n_params:,} ({n_params / 1e6:.3f}M) | ch2_pair_head={ch2_pair_head}", flush=True)

    carried_tier2_state = None
    if args.weights:
        sd = torch.load(args.weights, map_location=device, weights_only=True)
        net.load_state_dict(sd, strict=True)
        print(f"Loaded pretrained weights from: {args.weights}", flush=True)
        meta_candidate = re.sub(r"(\.best)?\.state$", ".json", args.weights)
        if os.path.exists(meta_candidate):
            try:
                with open(meta_candidate) as f_m:
                    prev_meta = json.load(f_m)
                if isinstance(prev_meta, dict) and isinstance(prev_meta.get("tier2_perm_state"), dict):
                    carried_tier2_state = prev_meta["tier2_perm_state"]
            except Exception:
                pass

    ckpt_dir = args.ckpt_dir or os.path.join(root_dir, f"checkpoints_{args.nucleus}")
    plots_dir = args.plots_dir or os.path.join(root_dir, f"plots_{args.nucleus}")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    stages = ["warmup", "molcalib"] if args.protocol == "auto" else [args.protocol]
    beta_tag = f"b{str(args.beta).replace('.', 'p')}"
    loss_tag = f"betatnll_nu{args.student_nu:g}".replace(".", "p") if args.loss_type == "beta_t_nll" else "betanll"
    tag_part = f"_{args.tag}" if args.tag else ""
    sym_tag = "_sym" if sym_weight else ""
    perm_tag = "_perm" if tier2_perm_enabled else ""

    for stage in stages:
        stage_name = (
            f"mpnn_{args.nucleus}{tag_part}_{stage}_{loss_tag}_{beta_tag}{sym_tag}{perm_tag}"
            f".{int(time.time() % 1e8):08d}"
        )
        prefix = os.path.join(ckpt_dir, stage_name)
        meta_out = {
            "net_name": "SparseNMRMPNN",
            "net_params": net_params,
            "n_params": n_params,
            "stage": stage,
            "nucleus": args.nucleus,
            "data_path": data_path,
            "data_meta": ds_meta,
            "loss_type": args.loss_type,
            "student_nu": args.student_nu if args.loss_type == "beta_t_nll" else None,
            "beta": args.beta,
            "cm_norm": cm_norm,
            "lambda_penalty": lambda_penalty,
            "ch2_perm_invariant": ch2_perm,
            "ch2_pair_head": ch2_pair_head,
            "diastereo_me_pairs": diastereo_me_pairs,
            "sym_weight": sym_weight,
            "tier2_perm_enabled": tier2_perm_enabled,
            "tier2_perm_state": carried_tier2_state,
            "args": vars(args),
        }
        with open(f"{prefix}.json", "w") as f:
            json.dump(meta_out, f, indent=2)

        _best_path, _summary, stage_tier2_state = train_stage(
            net=net,
            stage=stage,
            dl_train=dl_train,
            dl_train_eval=dl_train_eval,
            dl_val_eval=dl_val_eval,
            dl_test_eval=dl_test_eval,
            device=device,
            args=args,
            net_params=net_params,
            checkpoint_prefix=prefix,
            plots_dir=plots_dir,
            min_std_ppm=min_std_ppm,
            lambda_penalty=lambda_penalty,
            cm_norm=cm_norm,
            sym_weight=sym_weight,
            diastereo_me_pairs=diastereo_me_pairs,
            tier2_perm_enabled=tier2_perm_enabled,
            carried_tier2_state=carried_tier2_state,
        )

        # Persist final learned Tier-2 EM state into stage JSON and hand off to next stage
        if stage_tier2_state is not None:
            carried_tier2_state = stage_tier2_state
            meta_out["tier2_perm_state"] = stage_tier2_state
            with open(f"{prefix}.json", "w") as f:
                json.dump(meta_out, f, indent=2)

        if args.smoke_test:
            for ext in [
                ".json", ".best.state", ".summary.json", "_metrics.csv",
                "_perm_history.csv", ".best_perm_summary.csv",
            ]:
                p = prefix + ext
                if os.path.exists(p):
                    os.remove(p)
            perm_png = os.path.join(plots_dir, f"{stage_name}.perm.best.png")
            if os.path.exists(perm_png):
                os.remove(perm_png)
            print(f"[SMOKE TEST] Cleaned up temporary files for stage '{stage}'.", flush=True)


if __name__ == "__main__":
    main()
