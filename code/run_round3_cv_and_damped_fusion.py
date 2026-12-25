#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Round-3 Internal Robustness & Second-Stage Safeguard Ablation Script (Zero Paid GPU).
Strictly operates on existing Tesla T4 (torch.float16) per-query JSONL logs without
modifying any historical files or previous manuscript versions.

Pre-specified experimental protocol (single run, zero post-hoc parameter tuning):
1. Dataset-stratified 5-fold grouped cross-validation partitioned strictly by unique
   ground-truth document page clusters (1,341 clusters across 2,943 queries:
   500 DocVQA, 271 TAT-DQA, 70 TabFQuAD, 500 ArxivQA), ensuring zero page overlap
   between training folds and validation fold (plus 5-seed repeated 5-fold stability check).
2. Controlled comparison against Original Fixed Z-Score Fusion (Orig-Z, omega=0.45, tau=0):
   - Orig-Z (Frozen): Frozen eta=0.75 (or matched budget B_d), omega=0.45, tau=0, no abstention.
   - Orig-Z (5-Fold CV): (eta, omega) selected strictly inside 4 training folds, tau=0.
   - AllNeg-0 (Parameter-Free Binary Equal-Odds Abstention): When max_{k=1..5} S_VLM,k <= 0
     (all 5 candidates receive 'No' > 'Yes'), abstain and keep Stage-1 Top-1 ordering.
   - AllNeg-CV (5-Fold CV Logit Threshold Abstention): Abstain when max_k S_VLM,k <= theta_max,
     with theta_max in {-0.50, -0.25, 0.00, +0.25, +0.50} selected strictly on training folds.
   - VarDamp-CV (5-Fold CV Regularized / Low-Variance Damped Z-Score Fusion):
     Replace Z(s) = (s - mu)/sigma with Z_tau(s) = (s - mu)/sqrt(sigma^2 + tau^2),
     with tau in {0.25, 0.50, 0.75, 1.00, 1.50, 2.00} selected strictly on training folds.
   - AllNeg0+VarDamp-CV (Combined Safeguard under Frozen Stage-1 Gate):
     Parameter-free max_k S_VLM,k <= 0 abstention + training-fold CV-selected tau.
   - Joint-CV (Orig-Z vs AllNeg0+VarDamp): Full 5-fold inner selection of (eta, omega) vs
     (eta, omega, tau) with AllNeg-0 strictly on training folds.
3. Statistical evaluation via 10,000-resample dataset-stratified page-clustered paired bootstrap
   and Holm-Bonferroni correction across both ColQwen2-2B and ColQwen2.5-3B.
"""

import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(r"d:\论文\journal_v1")
RES_2B = ROOT / "results" / "full_2943"
RES_3B = ROOT / "results" / "full_2943_3b"
OUT_JSON = ROOT / "audit_outputs" / "round3_cv_and_damped_fusion_audit.json"

DATASETS = [
    "docvqa_test_subsampled",
    "tatdqa_test",
    "tabfquad_test_subsampled",
    "arxivqa_test_subsampled",
]
NON_TAT_DATASETS = [
    "docvqa_test_subsampled",
    "tabfquad_test_subsampled",
    "arxivqa_test_subsampled",
]

THETA_GRID = [-0.50, -0.25, 0.00, 0.25, 0.50]
TAU_GRID = [0.25, 0.50, 0.75, 1.00, 1.50, 2.00]
JOINT_ETA_GRID = [0.35, 0.50, 0.65, 0.75, 0.90, 1.00, 1.25]
JOINT_OMEGA_GRID = [0.25, 0.35, 0.45, 0.55]
JOINT_TAU_GRID = [0.00, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00]


def load_backbone_records(backbone_key: str):
    base_dir = RES_2B if backbone_key == "2B" else RES_3B
    prefix = "colqwen2" if backbone_key == "2B" else "colqwen25"
    data = {}
    for ds in DATASETS:
        p = base_dir / f"{prefix}_{ds}_full_per_query_all_scores.jsonl"
        rows = []
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        data[ds] = rows
    return data


def zscore_damped(arr, tau: float = 0.0):
    a = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        return np.zeros_like(a)
    sd = float(np.std(a, ddof=0))
    if sd < 1e-8 and tau < 1e-8:
        return np.zeros_like(a)
    denom = math.sqrt(sd * sd + tau * tau)
    if denom < 1e-8:
        return np.zeros_like(a)
    return (a - float(np.mean(a))) / denom


def predict_top1_doc(rec, triggered: bool, omega: float = 0.45,
                     theta_max=None, tau: float = 0.0, mode: str = "fp"):
    """Return (predicted_top1_doc, abstained_stage2, flipped_from_stage1)."""
    s1_doc = rec["bsli_top1_doc"]
    if not triggered:
        return s1_doc, False, False
    vlm_scores = rec["vlm_fp_scores"] if mode == "fp" else rec["vlm_roi_scores"]
    v_arr = np.asarray(vlm_scores, dtype=np.float64)
    if not np.all(np.isfinite(v_arr)):
        return s1_doc, True, False
    if theta_max is not None and float(np.max(v_arr)) <= theta_max:
        return s1_doc, True, False
    z1 = zscore_damped(rec["top5_bsli_scores"], tau=0.0)
    z2 = zscore_damped(v_arr, tau=tau)
    fused = (1.0 - omega) * z1 + omega * z2
    win_idx = int(np.argmax(fused))
    win_doc = rec["top5_docs"][win_idx]
    return win_doc, False, (win_doc != s1_doc)


def assign_stratified_page_cluster_folds(data_by_ds, n_folds: int = 5, seed: int = 2026):
    """
    Partition unique (dataset, gt_doc) page clusters into n_folds disjoint groups
    within each dataset, balancing query counts across folds after deterministic shuffle.
    Returns fold_of_query[ds][i] in {0, ..., n_folds-1} and cluster_fold_summary.
    """
    rng = np.random.default_rng(seed)
    fold_of_query = {}
    summary = {}
    for ds in DATASETS:
        rows = data_by_ds[ds]
        clusters = defaultdict(list)
        for idx, r in enumerate(rows):
            clusters[r["gt_doc"]].append(idx)
        unique_docs = sorted(clusters.keys())
        perm = rng.permutation(len(unique_docs))
        shuffled_docs = [unique_docs[i] for i in perm]
        # Sort stably by descending cluster size buckets only lightly or greedy balance?
        # Greedy assignment on shuffled clusters balances query volume while keeping
        # cluster membership strictly random and page-disjoint.
        # Sort shuffled clusters by size descending so multi-query pages distribute evenly across folds
        shuffled_docs.sort(key=lambda d: -len(clusters[d]))
        fold_loads = [0] * n_folds
        fold_clusters = [set() for _ in range(n_folds)]
        q_folds = [0] * len(rows)
        for doc_id in shuffled_docs:
            target_f = int(np.argmin(fold_loads))
            fold_clusters[target_f].add(doc_id)
            fold_loads[target_f] += len(clusters[doc_id])
            for q_i in clusters[doc_id]:
                q_folds[q_i] = target_f
        # Verify zero page overlap across folds
        for f1 in range(n_folds):
            for f2 in range(f1 + 1, n_folds):
                assert len(fold_clusters[f1] & fold_clusters[f2]) == 0
        fold_of_query[ds] = q_folds
        summary[ds] = {
            "total_queries": len(rows),
            "total_clusters": len(unique_docs),
            "queries_per_fold": fold_loads,
            "clusters_per_fold": [len(s) for s in fold_clusters],
        }
    return fold_of_query, summary


def get_gate_masks(data_by_ds, gate_name: str, eta: float = 0.75):
    """
    Compute trigger masks per dataset.
    - bsli_margin: margin_12 < eta (induces budget B_d on that dataset/subset)
    - For equal-budget raw_margin and entropy on the full dataset, use exact B_d = sum(margin_12 < eta).
    Note: margin_12 < eta is strictly a per-query threshold (no cross-query leakage!).
    For quantile-matched raw_margin / entropy inside CV folds, to avoid any test-fold quantile
    leakage, threshold cutoffs can also be calibrated on training folds or evaluated at fixed B_d.
    Here, for fixed-gate fusion ablations, trigger masks are fixed Stage-1 masks (depend ONLY
    on Stage-1 embeddings, zero Stage-2 labels!).
    """
    masks = {}
    for ds, rows in data_by_ds.items():
        n = len(rows)
        b_d = sum(1 for r in rows if r["margin_12"] < eta)
        if gate_name == "bsli_margin":
            masks[ds] = [bool(r["margin_12"] < eta) for r in rows]
        elif gate_name == "raw_margin":
            order = np.argsort([r["raw_maxsim_margin_12"] for r in rows])
            trig = set(int(i) for i in order[:b_d])
            masks[ds] = [(i in trig) for i in range(n)]
        elif gate_name == "entropy":
            order = np.argsort([-r["top5_entropy"] for r in rows])
            trig = set(int(i) for i in order[:b_d])
            masks[ds] = [(i in trig) for i in range(n)]
        elif gate_name == "always":
            masks[ds] = [True] * n
        elif gate_name == "never":
            masks[ds] = [False] * n
        else:
            raise ValueError(gate_name)
    return masks


def eval_subset_metrics(data_by_ds, masks_by_ds, fold_of_query, target_folds_set,
                        omega: float = 0.45, theta_max=None, tau: float = 0.0, mode: str = "fp"):
    ds_accs = []
    tot_hits = 0
    tot_q = 0
    for ds in DATASETS:
        rows = data_by_ds[ds]
        ms = masks_by_ds[ds]
        qf = fold_of_query[ds]
        hits = 0
        cnt = 0
        for i, r in enumerate(rows):
            if qf[i] in target_folds_set:
                pred, _, _ = predict_top1_doc(r, ms[i], omega=omega, theta_max=theta_max, tau=tau, mode=mode)
                hits += int(pred == r["gt_doc"])
                cnt += 1
        ds_accs.append(100.0 * hits / cnt if cnt > 0 else 0.0)
        tot_hits += hits
        tot_q += cnt
    macro_r1 = float(np.mean(ds_accs))
    micro_r1 = 100.0 * tot_hits / tot_q if tot_q > 0 else 0.0
    return macro_r1, micro_r1


def summarize_predictions(data_by_ds, masks_by_ds, preds_by_ds):
    """
    preds_by_ds[ds] = list of (pred_doc, abstained_stage2, flipped_from_s1)
    Returns detailed per-dataset, macro, micro, non-TAT-3sets, and discordant stats vs BS-LI0.
    """
    per_ds = {}
    tot_q = 0
    tot_hits = 0
    tot_trig = 0
    tot_abstain = 0
    tot_flips = 0
    tot_fixed = 0
    tot_broken = 0

    nt_q = 0
    nt_hits = 0
    nt_fixed = 0
    nt_broken = 0

    for ds in DATASETS:
        rows = data_by_ds[ds]
        ms = masks_by_ds[ds]
        ps = preds_by_ds[ds]
        n = len(rows)
        hits = 0
        trig = sum(1 for m in ms if m)
        abst = 0
        flips = 0
        fixed = 0
        broken = 0
        for i, r in enumerate(rows):
            pred_doc, is_abs, is_flip = ps[i]
            s1_ok = int(r["bsli_top1_doc"] == r["gt_doc"])
            post_ok = int(pred_doc == r["gt_doc"])
            hits += post_ok
            if ms[i] and is_abs:
                abst += 1
            if ms[i] and is_flip:
                flips += 1
            if post_ok == 1 and s1_ok == 0:
                fixed += 1
            elif post_ok == 0 and s1_ok == 1:
                broken += 1
        per_ds[ds] = {
            "queries": n,
            "hits": hits,
            "r1_pct": round(100.0 * hits / n, 2),
            "r1_raw": 100.0 * hits / n,
            "triggered": trig,
            "abstained_among_triggered": abst,
            "abstain_rate_among_triggered_pct": round(100.0 * abst / trig, 2) if trig > 0 else 0.0,
            "effective_stage2_fusions": trig - abst,
            "top1_flips": flips,
            "flip_rate_among_triggered_pct": round(100.0 * flips / trig, 2) if trig > 0 else 0.0,
            "fixed_vs_bsli": fixed,
            "broken_vs_bsli": broken,
            "net_vs_bsli": fixed - broken,
        }
        tot_q += n
        tot_hits += hits
        tot_trig += trig
        tot_abstain += abst
        tot_flips += flips
        tot_fixed += fixed
        tot_broken += broken
        if ds in NON_TAT_DATASETS:
            nt_q += n
            nt_hits += hits
            nt_fixed += fixed
            nt_broken += broken

    macro_raw = float(np.mean([per_ds[ds]["r1_raw"] for ds in DATASETS]))
    micro_raw = 100.0 * tot_hits / tot_q
    nt_macro_raw = float(np.mean([per_ds[ds]["r1_raw"] for ds in NON_TAT_DATASETS]))
    nt_micro_raw = 100.0 * nt_hits / nt_q

    return {
        "per_dataset": per_ds,
        "macro_r1_pct": round(macro_raw, 2),
        "macro_r1_raw": macro_raw,
        "micro_r1_pct": round(micro_raw, 2),
        "micro_r1_raw": micro_raw,
        "micro_hits": tot_hits,
        "total_triggered": tot_trig,
        "total_abstained_among_triggered": tot_abstain,
        "abstain_share_of_triggered_pct": round(100.0 * tot_abstain / tot_trig, 2) if tot_trig > 0 else 0.0,
        "total_top1_flips": tot_flips,
        "fixed_vs_bsli": tot_fixed,
        "broken_vs_bsli": tot_broken,
        "net_vs_bsli": tot_fixed - tot_broken,
        "non_tatdqa_3sets": {
            "macro_r1_pct": round(nt_macro_raw, 2),
            "micro_r1_pct": round(nt_micro_raw, 2),
            "micro_hits": nt_hits,
            "fixed_vs_bsli": nt_fixed,
            "broken_vs_bsli": nt_broken,
            "net_vs_bsli": nt_fixed - nt_broken,
        },
    }


def stratified_cluster_bootstrap_diff(data_by_ds, corr_A_by_ds, corr_B_by_ds,
                                      datasets_list=DATASETS, n_boot: int = 10000, seed: int = 202608):
    """
    Dataset-stratified page-clustered paired bootstrap for Policy A minus Policy B.
    Resamples C_d unique gt_doc clusters independently within each dataset d.
    """
    rng = np.random.default_rng(seed)
    cluster_diffs = {}
    cluster_sizes = {}
    obs_ds_diff = {}
    obs_q_diff = 0
    tot_q = 0
    tot_clusters = 0
    fixed_ab = 0
    broken_ab = 0

    for ds in datasets_list:
        rows = data_by_ds[ds]
        ca = corr_A_by_ds[ds]
        cb = corr_B_by_ds[ds]
        c_map_diff = defaultdict(float)
        c_map_n = defaultdict(int)
        for i, r in enumerate(rows):
            d_val = float(ca[i] - cb[i])
            c_map_diff[r["gt_doc"]] += d_val
            c_map_n[r["gt_doc"]] += 1
            if ca[i] == 1 and cb[i] == 0:
                fixed_ab += 1
            elif ca[i] == 0 and cb[i] == 1:
                broken_ab += 1
        docs = sorted(c_map_n.keys())
        diffs_arr = np.array([c_map_diff[d] for d in docs], dtype=np.float64)
        sizes_arr = np.array([c_map_n[d] for d in docs], dtype=np.float64)
        cluster_diffs[ds] = diffs_arr
        cluster_sizes[ds] = sizes_arr
        obs_ds_diff[ds] = 100.0 * float(np.sum(diffs_arr)) / float(np.sum(sizes_arr))
        obs_q_diff += int(round(float(np.sum(diffs_arr))))
        tot_q += len(rows)
        tot_clusters += len(docs)

    obs_macro = float(np.mean([obs_ds_diff[ds] for ds in datasets_list]))
    obs_micro = 100.0 * obs_q_diff / tot_q

    boot_ds = {}
    boot_num = np.zeros(n_boot, dtype=np.float64)
    boot_den = np.zeros(n_boot, dtype=np.float64)

    for ds in datasets_list:
        d_arr = cluster_diffs[ds]
        s_arr = cluster_sizes[ds]
        c_len = len(d_arr)
        idx = rng.integers(0, c_len, size=(n_boot, c_len))
        sum_d = np.sum(d_arr[idx], axis=1)
        sum_s = np.sum(s_arr[idx], axis=1)
        boot_ds[ds] = 100.0 * sum_d / sum_s
        boot_num += sum_d
        boot_den += sum_s

    boot_macro = np.mean(np.stack([boot_ds[ds] for ds in datasets_list], axis=0), axis=0)
    boot_micro = 100.0 * boot_num / boot_den

    def stat_pack(obs_val, boot_arr, extra=None):
        se = float(np.std(boot_arr, ddof=1))
        ci = [round(float(np.percentile(boot_arr, 2.5)), 2),
              round(float(np.percentile(boot_arr, 97.5)), 2)]
        p_z = 1.0 if se < 1e-12 else float(math.erfc(abs(obs_val) / (math.sqrt(2.0) * se)))
        out = {
            "diff_pp": round(obs_val, 2),
            "diff_pp_raw": round(obs_val, 5),
            "se_cluster_pp": round(se, 3),
            "ci95_pp": ci,
            "p_cluster_z": round(p_z, 4),
            "p_cluster_z_raw": p_z,
        }
        if extra:
            out.update(extra)
        return out

    per_ds_pack = {
        ds: stat_pack(obs_ds_diff[ds], boot_ds[ds], {
            "diff_queries": int(round(float(np.sum(cluster_diffs[ds])))),
        })
        for ds in datasets_list
    }

    return {
        "stratified_macro": stat_pack(obs_macro, boot_macro, {
            "num_datasets": len(datasets_list),
            "num_queries": tot_q,
            "num_page_clusters": tot_clusters,
        }),
        "stratified_micro": stat_pack(obs_micro, boot_micro, {
            "diff_queries": obs_q_diff,
            "num_datasets": len(datasets_list),
            "num_queries": tot_q,
            "num_page_clusters": tot_clusters,
        }),
        "discordant_A_vs_B": {
            "A_wins": fixed_ab,
            "B_wins": broken_ab,
            "net_queries": fixed_ab - broken_ab,
        },
        "per_dataset": per_ds_pack,
    }


def holm_adjust(p_dict: dict):
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for rank_idx, (k, p_val) in enumerate(items):
        scaled = min(1.0, p_val * (m - rank_idx))
        running_max = max(running_max, scaled)
        adj[k] = round(running_max, 4)
    return {
        "raw_p": {k: round(v, 4) for k, v in p_dict.items()},
        "holm_p": adj,
    }


def run_for_backbone(bk: str):
    data = load_backbone_records(bk)
    fold_of_query, fold_summary = assign_stratified_page_cluster_folds(data, n_folds=5, seed=2026)

    # Zero-call baselines correctness vectors
    corr_bsli0 = {ds: [int(r["bsli_top1_doc"] == r["gt_doc"]) for r in data[ds]] for ds in DATASETS}
    corr_maxsim0 = {ds: [int(r["base_top1_doc"] == r["gt_doc"]) for r in data[ds]] for ds in DATASETS}

    # Diagnostic statistics of Stage-2 VLM full-page log-odds across datasets (descriptive)
    logit_diagnostics = {}
    for ds in DATASETS:
        rows = data[ds]
        trig_rows = [r for r in rows if r["margin_12"] < 0.75]
        for sub_name, sub in [("all_queries", rows), ("triggered_eta075", trig_rows)]:
            all_neg = sum(1 for r in sub if max(r["vlm_fp_scores"]) <= 0.0)
            sds = [float(np.std(r["vlm_fp_scores"], ddof=0)) for r in sub]
            maxs = [float(max(r["vlm_fp_scores"])) for r in sub]
            logit_diagnostics.setdefault(ds, {})[sub_name] = {
                "count": len(sub),
                "all_negative_count": all_neg,
                "all_negative_pct": round(100.0 * all_neg / len(sub), 2) if sub else 0.0,
                "mean_sd_logits": round(float(np.mean(sds)), 3) if sds else 0.0,
                "median_sd_logits": round(float(np.median(sds)), 3) if sds else 0.0,
                "low_sd_lt_050_pct": round(100.0 * sum(1 for s in sds if s < 0.50) / len(sds), 2) if sds else 0.0,
                "mean_max_logit": round(float(np.mean(maxs)), 3) if maxs else 0.0,
            }

    # Part A: Fixed Stage-1 Gate (BS-LI Margin eta=0.75, Raw Margin B_d, Top-5 Entropy B_d, plus Always 100%)
    # Compare 5 second-stage fusion schemes:
    #   1) orig_z: omega=0.45, theta_max=None, tau=0.0
    #   2) allneg_0: omega=0.45, theta_max=0.0, tau=0.0 (parameter-free)
    #   3) allneg_cv: omega=0.45, theta_max selected by 5-fold page-cluster CV on THETA_GRID, tau=0.0
    #   4) vardamp_cv: omega=0.45, theta_max=None, tau selected by 5-fold page-cluster CV on TAU_GRID
    #   5) allneg0_vardamp_cv: omega=0.45, theta_max=0.0, tau selected by 5-fold page-cluster CV on TAU_GRID
    gate_results = {}
    all_folds = {0, 1, 2, 3, 4}

    for gate_name in ["bsli_margin", "raw_margin", "entropy", "always"]:
        masks = get_gate_masks(data, gate_name, eta=0.75)
        schemes_preds = {
            "orig_z": {ds: [None] * len(data[ds]) for ds in DATASETS},
            "allneg_0": {ds: [None] * len(data[ds]) for ds in DATASETS},
            "allneg_cv": {ds: [None] * len(data[ds]) for ds in DATASETS},
            "vardamp_cv": {ds: [None] * len(data[ds]) for ds in DATASETS},
            "allneg0_vardamp_cv": {ds: [None] * len(data[ds]) for ds in DATASETS},
        }
        cv_selected_params = {
            "allneg_cv_theta": [],
            "vardamp_cv_tau": [],
            "allneg0_vardamp_cv_tau": [],
            "vardamp_cv_tau_by_balanced_obj": [],
            "allneg0_vardamp_cv_tau_by_balanced_obj": [],
        }

        # Deterministic schemes without CV parameters
        for ds in DATASETS:
            for i, r in enumerate(data[ds]):
                schemes_preds["orig_z"][ds][i] = predict_top1_doc(r, masks[ds][i], omega=0.45, theta_max=None, tau=0.0)
                schemes_preds["allneg_0"][ds][i] = predict_top1_doc(r, masks[ds][i], omega=0.45, theta_max=0.0, tau=0.0)

        # 5-fold page-clustered CV schemes (strictly selected on 4 training folds!)
        for test_f in range(5):
            train_folds = all_folds - {test_f}

            # 1) Select theta_max in THETA_GRID (primary: train Macro R@1; tie-break: train Micro R@1, then |theta|)
            best_theta = None
            best_theta_key = None
            for th in THETA_GRID:
                tr_mac, tr_mic = eval_subset_metrics(data, masks, fold_of_query, train_folds,
                                                     omega=0.45, theta_max=th, tau=0.0)
                key = (round(tr_mac, 6), round(tr_mic, 6), -abs(th))
                if best_theta_key is None or key > best_theta_key:
                    best_theta_key = key
                    best_theta = th
            cv_selected_params["allneg_cv_theta"].append(best_theta)

            # 2) Select tau in TAU_GRID without allneg
            best_tau = None
            best_tau_key = None
            best_tau_bal = None
            best_tau_bal_key = None
            for tau in TAU_GRID:
                tr_mac, tr_mic = eval_subset_metrics(data, masks, fold_of_query, train_folds,
                                                     omega=0.45, theta_max=None, tau=tau)
                key = (round(tr_mac, 6), round(tr_mic, 6), tau)
                if best_tau_key is None or key > best_tau_key:
                    best_tau_key = key
                    best_tau = tau
                bal_key = (round(0.5 * (tr_mac + tr_mic), 6), round(tr_mac, 6), tau)
                if best_tau_bal_key is None or bal_key > best_tau_bal_key:
                    best_tau_bal_key = bal_key
                    best_tau_bal = tau
            cv_selected_params["vardamp_cv_tau"].append(best_tau)
            cv_selected_params["vardamp_cv_tau_by_balanced_obj"].append(best_tau_bal)

            # 3) Select tau in TAU_GRID combined with parameter-free theta_max = 0.0
            best_ctau = None
            best_ctau_key = None
            best_ctau_bal = None
            best_ctau_bal_key = None
            for tau in TAU_GRID:
                tr_mac, tr_mic = eval_subset_metrics(data, masks, fold_of_query, train_folds,
                                                     omega=0.45, theta_max=0.0, tau=tau)
                key = (round(tr_mac, 6), round(tr_mic, 6), tau)
                if best_ctau_key is None or key > best_ctau_key:
                    best_ctau_key = key
                    best_ctau = tau
                bal_key = (round(0.5 * (tr_mac + tr_mic), 6), round(tr_mac, 6), tau)
                if best_ctau_bal_key is None or bal_key > best_ctau_bal_key:
                    best_ctau_bal_key = bal_key
                    best_ctau_bal = tau
            cv_selected_params["allneg0_vardamp_cv_tau"].append(best_ctau)
            cv_selected_params["allneg0_vardamp_cv_tau_by_balanced_obj"].append(best_ctau_bal)

            # Evaluate strictly out-of-fold on test_f
            for ds in DATASETS:
                qf = fold_of_query[ds]
                for i, r in enumerate(data[ds]):
                    if qf[i] == test_f:
                        schemes_preds["allneg_cv"][ds][i] = predict_top1_doc(
                            r, masks[ds][i], omega=0.45, theta_max=best_theta, tau=0.0
                        )
                        schemes_preds["vardamp_cv"][ds][i] = predict_top1_doc(
                            r, masks[ds][i], omega=0.45, theta_max=None, tau=best_tau
                        )
                        schemes_preds["allneg0_vardamp_cv"][ds][i] = predict_top1_doc(
                            r, masks[ds][i], omega=0.45, theta_max=0.0, tau=best_ctau
                        )

        summaries = {}
        corrs = {}
        for s_name, pred_map in schemes_preds.items():
            summaries[s_name] = summarize_predictions(data, masks, pred_map)
            corrs[s_name] = {ds: [int(pred_map[ds][i][0] == data[ds][i]["gt_doc"])
                                  for i in range(len(data[ds]))] for ds in DATASETS}

        # Paired cluster bootstrap comparisons:
        # (a) Each safeguard scheme vs. Orig-Z (4 sets and 3 Non-TAT sets)
        # (b) Each scheme vs. BS-LI (0%) and Coarse MaxSim (0%)
        paired_vs_orig_z = {}
        paired_vs_bsli0 = {}
        paired_vs_maxsim0 = {}
        paired_non_tat_vs_orig_z = {}
        paired_non_tat_vs_bsli0 = {}

        for s_name in ["orig_z", "allneg_0", "allneg_cv", "vardamp_cv", "allneg0_vardamp_cv"]:
            if s_name != "orig_z":
                paired_vs_orig_z[s_name] = stratified_cluster_bootstrap_diff(
                    data, corrs[s_name], corrs["orig_z"], DATASETS, seed=202610
                )
                paired_non_tat_vs_orig_z[s_name] = stratified_cluster_bootstrap_diff(
                    data, corrs[s_name], corrs["orig_z"], NON_TAT_DATASETS, seed=202611
                )
            paired_vs_bsli0[s_name] = stratified_cluster_bootstrap_diff(
                data, corrs[s_name], corr_bsli0, DATASETS, seed=202612
            )
            paired_vs_maxsim0[s_name] = stratified_cluster_bootstrap_diff(
                data, corrs[s_name], corr_maxsim0, DATASETS, seed=202613
            )
            paired_non_tat_vs_bsli0[s_name] = stratified_cluster_bootstrap_diff(
                data, corrs[s_name], corr_bsli0, NON_TAT_DATASETS, seed=202614
            )

        gate_results[gate_name] = {
            "cv_selected_params_per_fold": cv_selected_params,
            "scheme_summaries": summaries,
            "paired_vs_orig_z_all4": paired_vs_orig_z,
            "paired_vs_orig_z_non_tat3": paired_non_tat_vs_orig_z,
            "paired_vs_bsli0_all4": paired_vs_bsli0,
            "paired_vs_maxsim0_all4": paired_vs_maxsim0,
            "paired_vs_bsli0_non_tat3": paired_non_tat_vs_bsli0,
        }

    # Part B: Full Joint 5-Fold Page-Clustered Cross-Validation over (eta, omega) [Orig-Z]
    # and (eta, omega, tau) [AllNeg0 + VarDamp] to audit internal robustness of threshold & fusion weight!
    joint_cv_results = {}
    for objective_name in ["train_macro", "train_balanced_mac_mic"]:
        oof_orig_preds = {ds: [None] * len(data[ds]) for ds in DATASETS}
        oof_orig_masks = {ds: [False] * len(data[ds]) for ds in DATASETS}
        oof_safe_preds = {ds: [None] * len(data[ds]) for ds in DATASETS}
        oof_safe_masks = {ds: [False] * len(data[ds]) for ds in DATASETS}
        fold_choices_orig = []
        fold_choices_safe = []

        # Precompute masks for each eta in JOINT_ETA_GRID
        eta_masks_cache = {eta: get_gate_masks(data, "bsli_margin", eta=eta) for eta in JOINT_ETA_GRID}

        for test_f in range(5):
            train_folds = all_folds - {test_f}

            # 1) Joint CV for Orig-Z: (eta, omega), tau=0, theta_max=None
            best_orig_cfg = None
            best_orig_score = None
            for eta in JOINT_ETA_GRID:
                ms = eta_masks_cache[eta]
                for om in JOINT_OMEGA_GRID:
                    tr_mac, tr_mic = eval_subset_metrics(data, ms, fold_of_query, train_folds,
                                                         omega=om, theta_max=None, tau=0.0)
                    prim = tr_mac if objective_name == "train_macro" else 0.5 * (tr_mac + tr_mic)
                    sc = (round(prim, 6), round(tr_mic, 6), -eta)
                    if best_orig_score is None or sc > best_orig_score:
                        best_orig_score = sc
                        best_orig_cfg = (eta, om, round(tr_mac, 2), round(tr_mic, 2))
            fold_choices_orig.append({
                "test_fold": test_f,
                "selected_eta": best_orig_cfg[0],
                "selected_omega": best_orig_cfg[1],
                "train_macro_r1": best_orig_cfg[2],
                "train_micro_r1": best_orig_cfg[3],
            })

            # 2) Joint CV for Safeguarded Fusion: (eta, omega, tau) with AllNeg-0 (theta_max=0.0)
            best_safe_cfg = None
            best_safe_score = None
            for eta in JOINT_ETA_GRID:
                ms = eta_masks_cache[eta]
                for om in JOINT_OMEGA_GRID:
                    for tau in JOINT_TAU_GRID:
                        tr_mac, tr_mic = eval_subset_metrics(data, ms, fold_of_query, train_folds,
                                                             omega=om, theta_max=0.0, tau=tau)
                        prim = tr_mac if objective_name == "train_macro" else 0.5 * (tr_mac + tr_mic)
                        sc = (round(prim, 6), round(tr_mic, 6), -eta, tau)
                        if best_safe_score is None or sc > best_safe_score:
                            best_safe_score = sc
                            best_safe_cfg = (eta, om, tau, round(tr_mac, 2), round(tr_mic, 2))
            fold_choices_safe.append({
                "test_fold": test_f,
                "selected_eta": best_safe_cfg[0],
                "selected_omega": best_safe_cfg[1],
                "selected_tau": best_safe_cfg[2],
                "train_macro_r1": best_safe_cfg[3],
                "train_micro_r1": best_safe_cfg[4],
            })

            # Apply out-of-fold on test_f
            ms_o = eta_masks_cache[best_orig_cfg[0]]
            ms_s = eta_masks_cache[best_safe_cfg[0]]
            for ds in DATASETS:
                qf = fold_of_query[ds]
                for i, r in enumerate(data[ds]):
                    if qf[i] == test_f:
                        oof_orig_masks[ds][i] = ms_o[ds][i]
                        oof_orig_preds[ds][i] = predict_top1_doc(
                            r, ms_o[ds][i], omega=best_orig_cfg[1], theta_max=None, tau=0.0
                        )
                        oof_safe_masks[ds][i] = ms_s[ds][i]
                        oof_safe_preds[ds][i] = predict_top1_doc(
                            r, ms_s[ds][i], omega=best_safe_cfg[1], theta_max=0.0, tau=best_safe_cfg[2]
                        )

        sum_oof_orig = summarize_predictions(data, oof_orig_masks, oof_orig_preds)
        sum_oof_safe = summarize_predictions(data, oof_safe_masks, oof_safe_preds)
        corr_oof_orig = {ds: [int(oof_orig_preds[ds][i][0] == data[ds][i]["gt_doc"]) for i in range(len(data[ds]))] for ds in DATASETS}
        corr_oof_safe = {ds: [int(oof_safe_preds[ds][i][0] == data[ds][i]["gt_doc"]) for i in range(len(data[ds]))] for ds in DATASETS}
        frozen_orig_corr = {
            ds: [int(predict_top1_doc(data[ds][i], data[ds][i]["margin_12"] < 0.75, omega=0.45, theta_max=None, tau=0.0)[0] == data[ds][i]["gt_doc"])
                 for i in range(len(data[ds]))]
            for ds in DATASETS
        }

        joint_cv_results[objective_name] = {
            "fold_choices_orig_z": fold_choices_orig,
            "fold_choices_allneg0_vardamp": fold_choices_safe,
            "oof_orig_z_summary": sum_oof_orig,
            "oof_allneg0_vardamp_summary": sum_oof_safe,
            "oof_orig_z_vs_frozen_orig_z": stratified_cluster_bootstrap_diff(data, corr_oof_orig, frozen_orig_corr, DATASETS, seed=202620),
            "oof_orig_z_vs_bsli0": stratified_cluster_bootstrap_diff(data, corr_oof_orig, corr_bsli0, DATASETS, seed=202621),
            "oof_safe_vs_oof_orig_z": stratified_cluster_bootstrap_diff(data, corr_oof_safe, corr_oof_orig, DATASETS, seed=202622),
            "oof_safe_vs_bsli0": stratified_cluster_bootstrap_diff(data, corr_oof_safe, corr_bsli0, DATASETS, seed=202623),
            "oof_safe_vs_maxsim0": stratified_cluster_bootstrap_diff(data, corr_oof_safe, corr_maxsim0, DATASETS, seed=202624),
        }

    # Part C: 5-seed repeated 5-fold CV stability check (seeds 2026..2030) for BS-LI Margin AllNeg0+VarDamp-CV and Joint-CV
    repeated_seeds_check = []
    masks_bsli075 = get_gate_masks(data, "bsli_margin", eta=0.75)
    for rep_seed in [2026, 2027, 2028, 2029, 2030]:
        fq_rep, _ = assign_stratified_page_cluster_folds(data, n_folds=5, seed=rep_seed)
        rep_preds = {ds: [None] * len(data[ds]) for ds in DATASETS}
        taus = []
        for tf in range(5):
            tr_f = all_folds - {tf}
            bt, bkey = None, None
            for tau in TAU_GRID:
                tm, tmic = eval_subset_metrics(data, masks_bsli075, fq_rep, tr_f, omega=0.45, theta_max=0.0, tau=tau)
                k = (round(tm, 6), round(tmic, 6), tau)
                if bkey is None or k > bkey:
                    bkey, bt = k, tau
            taus.append(bt)
            for ds in DATASETS:
                for i, r in enumerate(data[ds]):
                    if fq_rep[ds][i] == tf:
                        rep_preds[ds][i] = predict_top1_doc(r, masks_bsli075[ds][i], omega=0.45, theta_max=0.0, tau=bt)
        s_rep = summarize_predictions(data, masks_bsli075, rep_preds)
        repeated_seeds_check.append({
            "seed": rep_seed,
            "selected_taus": taus,
            "macro_r1_pct": s_rep["macro_r1_pct"],
            "micro_r1_pct": s_rep["micro_r1_pct"],
            "micro_hits": s_rep["micro_hits"],
            "tatdqa_r1_pct": s_rep["per_dataset"]["tatdqa_test"]["r1_pct"],
            "tatdqa_net_vs_bsli": s_rep["per_dataset"]["tatdqa_test"]["net_vs_bsli"],
        })

    # Part D: Fine 1% budget curves (0%..100%) comparing Orig-Z vs AllNeg-0 vs AllNeg0+VarDamp(tau=0.75 fixed & CV-median)
    # Using BS-LI Margin ordering so Figure 3 / new safeguard curve plot can compare directly!
    tau_median_cv = float(np.median(gate_results["bsli_margin"]["cv_selected_params_per_fold"]["allneg0_vardamp_cv_tau"]))
    budget_curves_comparison = []
    bsli_orders = {ds: np.argsort([r["margin_12"] for r in data[ds]]) for ds in DATASETS}
    for pct in range(0, 101):
        m_pct = {}
        for ds in DATASETS:
            n = len(data[ds])
            b = int(round(n * pct / 100.0))
            trig_set = set(int(i) for i in bsli_orders[ds][:b])
            m_pct[ds] = [(i in trig_set) for i in range(n)]
        row_pt = {"nominal_budget_pct": pct}
        for tag, th, tv in [
            ("orig_z", None, 0.0),
            ("allneg_0", 0.0, 0.0),
            ("vardamp_tau_med", None, tau_median_cv),
            ("allneg0_vardamp_tau_med", 0.0, tau_median_cv),
        ]:
            pm = {
                ds: [predict_top1_doc(data[ds][i], m_pct[ds][i], omega=0.45, theta_max=th, tau=tv)
                     for i in range(len(data[ds]))]
                for ds in DATASETS
            }
            sm = summarize_predictions(data, m_pct, pm)
            row_pt[tag] = {
                "macro_r1": sm["macro_r1_pct"],
                "micro_r1": sm["micro_r1_pct"],
                "tatdqa_r1": sm["per_dataset"]["tatdqa_test"]["r1_pct"],
                "non_tat3_micro_r1": sm["non_tatdqa_3sets"]["micro_r1_pct"],
            }
        budget_curves_comparison.append(row_pt)

    return {
        "fold_partition_summary": fold_summary,
        "logit_diagnostics": logit_diagnostics,
        "fixed_gate_fusion_ablations": gate_results,
        "joint_5fold_cv_eta_omega_tau": joint_cv_results,
        "repeated_5seed_cv_stability": repeated_seeds_check,
        "median_cv_tau_for_bsli_allneg0_vardamp": tau_median_cv,
        "bsli_margin_1pct_curve_safeguard_comparison": budget_curves_comparison,
    }


def main():
    res_2b = run_for_backbone("2B")
    res_3b = run_for_backbone("3B")

    # Cross-backbone Holm-Bonferroni families (m=6: 3 selective gates x 2 backbones)
    holm_families = {}
    for scheme in ["allneg_0", "allneg_cv", "vardamp_cv", "allneg0_vardamp_cv"]:
        p_vs_orig_mac = {}
        p_vs_orig_mic = {}
        p_vs_bsli0_mac = {}
        p_vs_bsli0_mic = {}
        p_vs_maxsim0_mac = {}
        p_vs_maxsim0_mic = {}
        for bk, res in [("2B", res_2b), ("3B", res_3b)]:
            for g in ["bsli_margin", "raw_margin", "entropy"]:
                k = f"{bk}::{g}"
                po = res["fixed_gate_fusion_ablations"][g]["paired_vs_orig_z_all4"][scheme]
                pb = res["fixed_gate_fusion_ablations"][g]["paired_vs_bsli0_all4"][scheme]
                pm = res["fixed_gate_fusion_ablations"][g]["paired_vs_maxsim0_all4"][scheme]
                p_vs_orig_mac[k] = po["stratified_macro"]["p_cluster_z_raw"]
                p_vs_orig_mic[k] = po["stratified_micro"]["p_cluster_z_raw"]
                p_vs_bsli0_mac[k] = pb["stratified_macro"]["p_cluster_z_raw"]
                p_vs_bsli0_mic[k] = pb["stratified_micro"]["p_cluster_z_raw"]
                p_vs_maxsim0_mac[k] = pm["stratified_macro"]["p_cluster_z_raw"]
                p_vs_maxsim0_mic[k] = pm["stratified_micro"]["p_cluster_z_raw"]
        holm_families[scheme] = {
            "vs_orig_z_macro_m6": holm_adjust(p_vs_orig_mac),
            "vs_orig_z_micro_m6": holm_adjust(p_vs_orig_mic),
            "vs_bsli0_macro_m6": holm_adjust(p_vs_bsli0_mac),
            "vs_bsli0_micro_m6": holm_adjust(p_vs_bsli0_mic),
            "vs_maxsim0_macro_m6": holm_adjust(p_vs_maxsim0_mac),
            "vs_maxsim0_micro_m6": holm_adjust(p_vs_maxsim0_mic),
        }

    out = {
        "protocol_note": (
            "Internal robustness and second-stage safeguard ablation via 5-fold dataset-stratified "
            "page-clustered cross-validation over pre-scored Tesla T4 (torch.float16) JSONL logs. "
            "No independent untouched external test split exists; all hyperparameter selections "
            "(theta_max, tau, and joint eta/omega/tau) are strictly performed inside the 4 training "
            "page-cluster folds and evaluated out-of-fold on the held-out 5th page-cluster fold."
        ),
        "ColQwen2-2B": res_2b,
        "ColQwen2.5-3B": res_3b,
        "holm_families_m6": holm_families,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Round-3 audit output to: {OUT_JSON}")


if __name__ == "__main__":
    main()
