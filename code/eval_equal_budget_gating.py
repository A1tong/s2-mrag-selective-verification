# -*- coding: utf-8 -*-
r"""
决定论文主线的核心对照实验脚本：同预算门控对照 + 局部图公平像素对照 + 分阶段独立计时
位置：d:\论文\journal_v1\eval_equal_budget_gating.py（完全不修改上级目录任何原始文件）

核心特性：
  1. 一次 GPU 推理落盘全量逐题分数（7 位小数精度 + 逐题实时 flush + 断点续跑 --resume），离线零成本精确评测 6 种门控策略：
     [0] never_verify        : 从不调用校验器（0% 调用，即 Stage-1 BS-LI 预筛）
     [1] bsli_margin_gate    : 按 BS-LI 前两名标准化分差 Δ_{1,2} < η 触发（数据集 d 触发 B_d 题）
     [2] equal_budget_random : 分数据集严格同预算抽取 B_d 题（固定 100 个随机种子 seeds=0..99）
     [3] raw_maxsim_gate     : 同预算 B_d 下的原始 MaxSim 前两名分差门控
     [4] top5_entropy_gate   : 同预算 B_d 下的 Top-5 概率熵门控
     [5] always_verify       : 100% 全量调用校验器（检验高分差样本是否存在过度校验退化）
  2. 同时计算 Recall@1、NDCG@5、Recall@5、纠错/改错/净增题数、双侧精确 McNemar p 值、按真实页面聚类的配对 Bootstrap 95% CI。
  3. 严格隔离小样本冒烟缓存 (*_sub{N}_cache.pt) 与全量缓存 (*_full_cache.pt)，并在加载缓存时强制核验页数与题数，杜绝缓存串用。
  4. 自动对照原始实验结果（table1_main_retrieval.csv / table3_ablation.csv）核验基线复现一致性，并同时输出四库合并 (2,943 题) 与零调参留出集汇总。
"""

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if not os.path.exists("/content"):
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
from PIL import Image

from src.s2_mrag_journal import (
    build_2d_spatial_evidence_map,
    compute_bsli_prefilter,
    compute_ir_metrics_exact,
    extract_roi_aspect_preserving,
    sample_matched_area_random_roi,
    zscore_1d,
)

DEFAULT_DATASETS = [
    "vidore/docvqa_test_subsampled",
    "vidore/tatdqa_test",
    "vidore/tabfquad_test_subsampled",
    "vidore/arxivqa_test_subsampled",
]

# 原始实验结果表 (d:\论文\results\table1_main_retrieval.csv & table3_ablation.csv) 精确对照基准
ORIGINAL_COLQWEN2_2B_REFERENCE = {
    "docvqa_test_subsampled": {
        "num_queries": 500,
        "maxsim_r1": 47.40,
        "maxsim_ndcg5": 55.37,
        "bsli_r1": 47.60,
        "bsli_ndcg5": 55.47,
        "gated_fp_r1": 49.20,
        "gated_fp_ndcg5": 56.14,
        "gated_old_roi_r1": 49.20,
        "gated_old_roi_ndcg5": 56.26,
        "gate_rate_pct": 40.4,
    },
    "tatdqa_test": {
        "num_queries": 1663,
        "maxsim_r1": 69.93,
        "maxsim_ndcg5": 81.30,
        "bsli_r1": 69.81,
        "bsli_ndcg5": 81.26,
        "gated_fp_r1": 69.51,
        "gated_fp_ndcg5": 81.14,
        "gated_old_roi_r1": 69.45,
        "gated_old_roi_ndcg5": 81.09,
        "gate_rate_pct": 31.7,
    },
    "tabfquad_test_subsampled": {
        "num_queries": 280,
        "maxsim_r1": 85.36,
        "maxsim_ndcg5": 89.84,
        "bsli_r1": 86.07,
        "bsli_ndcg5": 90.36,
        "gated_fp_r1": 87.50,
        "gated_fp_ndcg5": 91.23,
        "gated_old_roi_r1": 87.50,
        "gated_old_roi_ndcg5": 91.23,
        "gate_rate_pct": 13.9,
    },
    "arxivqa_test_subsampled": {
        "num_queries": 500,
        "maxsim_r1": 81.60,
        "maxsim_ndcg5": 87.50,
        "bsli_r1": 81.80,
        "bsli_ndcg5": 87.52,
        "gated_fp_r1": 82.60,
        "gated_fp_ndcg5": 87.85,
        "gated_old_roi_r1": 82.80,
        "gated_old_roi_ndcg5": 87.95,
        "gate_rate_pct": 17.4,
    },
}

ORIGINAL_COLQWEN25_3B_REFERENCE = {
    "docvqa_test_subsampled": {
        "num_queries": 500,
        "maxsim_r1": 48.40,
        "maxsim_ndcg5": 56.70,
        "gated_old_roi_r1": 48.80,
        "gated_old_roi_ndcg5": 56.98,
        "gate_rate_pct": 37.6,
    },
    "tatdqa_test": {
        "num_queries": 1663,
        "maxsim_r1": 69.39,
        "maxsim_ndcg5": 80.73,
        "gated_old_roi_r1": 69.51,
        "gated_old_roi_ndcg5": 80.73,
        "gate_rate_pct": 35.7,
    },
    "tabfquad_test_subsampled": {
        "num_queries": 280,
        "maxsim_r1": 81.79,
        "maxsim_ndcg5": 88.51,
        "gated_old_roi_r1": 86.43,
        "gated_old_roi_ndcg5": 91.09,
        "gate_rate_pct": 12.5,
    },
    "arxivqa_test_subsampled": {
        "num_queries": 500,
        "maxsim_r1": 85.00,
        "maxsim_ndcg5": 88.70,
        "gated_old_roi_r1": 84.80,
        "gated_old_roi_ndcg5": 88.38,
        "gate_rate_pct": 13.8,
    },
}


def cuda_sync_if_needed(torch_mod: Any, device: str) -> None:
    if torch_mod is not None and device.startswith("cuda") and torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize()


def mcnemar_exact_two_sided(fixed_count: int, broken_count: int) -> float:
    """双侧精确二项 McNemar 检验 p 值"""
    n = fixed_count + broken_count
    if n == 0:
        return 1.0
    k_min = min(fixed_count, broken_count)
    tail = sum(math.comb(n, k) * (0.5 ** n) for k in range(k_min + 1))
    return min(1.0, 2.0 * tail)


def _cluster_key(rec: Dict[str, Any]) -> str:
    ds_prefix = str(rec.get("dataset", "ds"))
    return f"{ds_prefix}::{int(rec['gt_doc'])}"


def page_clustered_bootstrap_ci(
    records: List[Dict[str, Any]],
    post_correct_flags: List[bool],
    pre_key: str = "bsli_top1_doc",
    n_boot: int = 1000,
    seed: int = 2026,
) -> List[float]:
    """
    按 (dataset, gt_doc) 真实文档页整群抽样的配对 Bootstrap 95% 置信区间（单位：Recall@1 百分点变化 ΔR@1 pp）。
    """
    clusters: Dict[str, List[int]] = {}
    for idx, r in enumerate(records):
        clusters.setdefault(_cluster_key(r), []).append(idx)
    cluster_keys = sorted(clusters.keys())
    n_clusters = len(cluster_keys)
    if n_clusters <= 1:
        return [0.0, 0.0]

    pre_ok = np.array([1.0 if r[pre_key] == r["gt_doc"] else 0.0 for r in records], dtype=np.float64)
    post_ok = np.array([1.0 if flag else 0.0 for flag in post_correct_flags], dtype=np.float64)
    diffs = (post_ok - pre_ok) * 100.0

    cluster_sums = np.array([diffs[clusters[k]].sum() for k in cluster_keys], dtype=np.float64)
    cluster_counts = np.array([len(clusters[k]) for k in cluster_keys], dtype=np.float64)

    rng = np.random.default_rng(seed)
    boot_deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled = rng.integers(0, n_clusters, size=n_clusters)
        boot_deltas[b] = cluster_sums[sampled].sum() / max(cluster_counts[sampled].sum(), 1.0)

    return [
        round(float(np.percentile(boot_deltas, 2.5)), 2),
        round(float(np.percentile(boot_deltas, 97.5)), 2),
    ]


def _ndcg5_from_ordered_top5(ordered_top5: List[int], gt_doc: int) -> float:
    if gt_doc in ordered_top5:
        rank_1based = ordered_top5.index(gt_doc) + 1
        return 1.0 / math.log2(rank_1based + 1)
    return 0.0


def evaluate_gating_policies_from_records(
    records: List[Dict[str, Any]],
    eta: float = 0.75,
    omega: float = 0.45,
    score_field: str = "vlm_fp_scores",
    num_random_seeds: int = 100,
    fixed_budget_queries: Optional[int] = None,
) -> Dict[str, Any]:
    """
    对单一数据集（或一个指定子集）严格对比相同调用预算 B_d 下的六种门控策略。
    """
    n_q = len(records)
    base_top1_hits = sum(1 for r in records if r["base_top1_doc"] == r["gt_doc"])
    bsli_top1_hits = sum(1 for r in records if r["bsli_top1_doc"] == r["gt_doc"])

    verified_orders: List[List[int]] = []
    pre_ndcg5 = np.zeros(n_q, dtype=np.float64)
    post_ndcg5 = np.zeros(n_q, dtype=np.float64)
    hits_r5_total = 0

    for i, r in enumerate(records):
        top5_docs = [int(d) for d in r["top5_docs"]]
        gt = int(r["gt_doc"])
        if gt in top5_docs:
            hits_r5_total += 1
        pre_ndcg5[i] = _ndcg5_from_ordered_top5(top5_docs, gt)

        st1 = np.array(r["top5_bsli_scores"], dtype=np.float32)
        vsc = np.array(r[score_field], dtype=np.float32)
        comb = (1.0 - omega) * zscore_1d(st1) + omega * zscore_1d(vsc)
        ord2 = np.argsort(-comb)
        v_top5 = [top5_docs[int(p)] for p in ord2]
        verified_orders.append(v_top5)
        post_ndcg5[i] = _ndcg5_from_ordered_top5(v_top5, gt)

    def summarize_mask(trigger_mask: np.ndarray, compute_ci: bool = True) -> Dict[str, Any]:
        hits = 0
        fixed = 0
        broken = 0
        both_ok = 0
        both_bad = 0
        ndcg_sum = 0.0
        post_flags: List[bool] = []
        for i in range(n_q):
            gt = int(records[i]["gt_doc"])
            pre_ok = int(records[i]["bsli_top1_doc"]) == gt
            final_doc = verified_orders[i][0] if trigger_mask[i] else int(records[i]["bsli_top1_doc"])
            post_ok = final_doc == gt
            post_flags.append(post_ok)
            ndcg_sum += post_ndcg5[i] if trigger_mask[i] else pre_ndcg5[i]
            if post_ok:
                hits += 1
            if (not pre_ok) and post_ok:
                fixed += 1
            elif pre_ok and (not post_ok):
                broken += 1
            elif pre_ok and post_ok:
                both_ok += 1
            else:
                both_bad += 1
        trig_n = int(trigger_mask.sum())
        out = {
            "triggered_queries": trig_n,
            "trigger_rate_pct": round((trig_n / max(n_q, 1)) * 100.0, 2),
            "hits_r1": hits,
            "recall_at_1_pct": round((hits / max(n_q, 1)) * 100.0, 2),
            "ndcg_at_5_pct": round((ndcg_sum / max(n_q, 1)) * 100.0, 2),
            "recall_at_5_pct": round((hits_r5_total / max(n_q, 1)) * 100.0, 2),
            "fixed_vs_bsli": fixed,
            "broken_vs_bsli": broken,
            "net_gain_queries_vs_bsli": fixed - broken,
            "net_gain_queries_vs_maxsim": hits - base_top1_hits,
            "both_ok": both_ok,
            "both_bad": both_bad,
            "mcnemar_p_vs_bsli": round(mcnemar_exact_two_sided(fixed, broken), 4),
        }
        if compute_ci:
            out["clustered_bootstrap_95ci_delta_r1_pp_vs_bsli"] = page_clustered_bootstrap_ci(
                records, post_flags, pre_key="bsli_top1_doc"
            )
            out["clustered_bootstrap_95ci_delta_r1_pp_vs_maxsim"] = page_clustered_bootstrap_ci(
                records, post_flags, pre_key="base_top1_doc"
            )
        return out

    # 0. 从不校验
    mask_never = np.zeros(n_q, dtype=bool)
    res_never = summarize_mask(mask_never, compute_ci=False)

    # 1. 按 BS-LI 分差触发
    margins = np.array([r["margin_12"] for r in records], dtype=np.float64)
    if fixed_budget_queries is not None:
        budget_b = max(0, min(n_q, int(fixed_budget_queries)))
        mask_margin = np.zeros(n_q, dtype=bool)
        if budget_b > 0:
            mask_margin[np.argsort(margins)[:budget_b]] = True
    else:
        mask_margin = margins < eta
        budget_b = int(mask_margin.sum())
    res_margin = summarize_mask(mask_margin, compute_ci=True)

    # 2. 严格同预算 (budget_b) 100 随机种子抽样
    rand_hits, rand_nets, rand_ndcgs = [], [], []
    for seed in range(num_random_seeds):
        rng = np.random.default_rng(seed)
        m_rand = np.zeros(n_q, dtype=bool)
        if 0 < budget_b < n_q:
            chosen = rng.choice(n_q, size=budget_b, replace=False)
            m_rand[chosen] = True
        elif budget_b >= n_q:
            m_rand[:] = True
        sr = summarize_mask(m_rand, compute_ci=False)
        rand_hits.append(sr["hits_r1"])
        rand_nets.append(sr["net_gain_queries_vs_bsli"])
        rand_ndcgs.append(sr["ndcg_at_5_pct"])

    rand_hits_arr = np.array(rand_hits, dtype=np.float64)
    rand_nets_arr = np.array(rand_nets, dtype=np.float64)
    rand_ndcgs_arr = np.array(rand_ndcgs, dtype=np.float64)
    num_rand_ge_margin = int(np.sum(rand_hits_arr >= res_margin["hits_r1"]))
    mc_p_vs_margin = float((num_rand_ge_margin + 1) / (num_random_seeds + 1))

    # 3 & 4. 同预算下的原始 MaxSim 分差门控 & Top-5 熵门控
    mask_raw_margin = np.zeros(n_q, dtype=bool)
    mask_entropy = np.zeros(n_q, dtype=bool)
    if budget_b > 0:
        raw_m = np.array([r["raw_maxsim_margin_12"] for r in records], dtype=np.float64)
        ent = np.array([r["top5_entropy"] for r in records], dtype=np.float64)
        mask_raw_margin[np.argsort(raw_m)[:budget_b]] = True
        mask_entropy[np.argsort(-ent)[:budget_b]] = True

    res_raw_margin = summarize_mask(mask_raw_margin, compute_ci=True)
    res_entropy = summarize_mask(mask_entropy, compute_ci=True)
    num_rand_ge_entropy = int(np.sum(rand_hits_arr >= res_entropy["hits_r1"]))
    mc_p_vs_entropy = float((num_rand_ge_entropy + 1) / (num_random_seeds + 1))

    # 5. 全量校验 (100%)
    mask_all = np.ones(n_q, dtype=bool)
    res_all = summarize_mask(mask_all, compute_ci=True)

    # 分差区间诊断桶
    bins = [(0.0, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.25), (1.25, 999.0)]
    bin_diagnostics = []
    for lo, hi in bins:
        idx_bin = [i for i in range(n_q) if lo <= records[i]["margin_12"] < hi]
        if not idx_bin:
            continue
        fx = sum(
            1 for i in idx_bin
            if (int(records[i]["bsli_top1_doc"]) != int(records[i]["gt_doc"]))
            and (verified_orders[i][0] == int(records[i]["gt_doc"]))
        )
        br = sum(
            1 for i in idx_bin
            if (int(records[i]["bsli_top1_doc"]) == int(records[i]["gt_doc"]))
            and (verified_orders[i][0] != int(records[i]["gt_doc"]))
        )
        bin_diagnostics.append(
            {
                "margin_bin": f"[{lo:.2f}, {hi:.2f})" if hi < 100 else f"[{lo:.2f}, +inf)",
                "num_queries": len(idx_bin),
                "pre_verify_r1_pct": round(
                    sum(1 for i in idx_bin if int(records[i]["bsli_top1_doc"]) == int(records[i]["gt_doc"]))
                    / len(idx_bin)
                    * 100.0,
                    2,
                ),
                "if_verified_fixed": fx,
                "if_verified_broken": br,
                "if_verified_net_gain": fx - br,
                "net_gain_rate_pct": round((fx - br) / len(idx_bin) * 100.0, 2),
            }
        )

    return {
        "score_field_evaluated": score_field,
        "num_queries": n_q,
        "maxsim_baseline_hits": base_top1_hits,
        "maxsim_baseline_r1_pct": round((base_top1_hits / max(n_q, 1)) * 100.0, 2),
        "bsli_prefilter_hits": bsli_top1_hits,
        "bsli_prefilter_r1_pct": round((bsli_top1_hits / max(n_q, 1)) * 100.0, 2),
        "never_verify": res_never,
        "bsli_margin_gate": res_margin,
        "equal_budget_random_100seeds": {
            "budget_queries": budget_b,
            "hits_mean": round(float(rand_hits_arr.mean()), 2),
            "hits_std": round(float(rand_hits_arr.std(ddof=1)), 2),
            "r1_mean_pct": round(float(rand_hits_arr.mean() / max(n_q, 1) * 100.0), 2),
            "r1_std_pct": round(float(rand_hits_arr.std(ddof=1) / max(n_q, 1) * 100.0), 2),
            "ndcg5_mean_pct": round(float(rand_ndcgs_arr.mean()), 2),
            "net_gain_mean_vs_bsli": round(float(rand_nets_arr.mean()), 2),
            "net_gain_p05_p95": [
                round(float(np.percentile(rand_nets_arr, 5)), 2),
                round(float(np.percentile(rand_nets_arr, 95)), 2),
            ],
            "num_random_seeds": num_random_seeds,
            "num_seeds_ge_margin_gate": num_rand_ge_margin,
            "mc_p_random_ge_margin_gate": round(mc_p_vs_margin, 4),
            "num_seeds_ge_entropy_gate": num_rand_ge_entropy,
            "mc_p_random_ge_entropy_gate": round(mc_p_vs_entropy, 4),
        },
        "equal_budget_raw_maxsim_margin_gate": res_raw_margin,
        "equal_budget_top5_entropy_gate": res_entropy,
        "always_verify_100pct": res_all,
        "margin_bin_diagnostics": bin_diagnostics,
    }


def evaluate_stratified_across_datasets(
    records_by_ds: Dict[str, List[Dict[str, Any]]],
    eta: float = 0.75,
    omega: float = 0.45,
    score_field: str = "vlm_fp_scores",
    num_random_seeds: int = 100,
) -> Dict[str, Any]:
    """
    跨数据集分层同预算合并评估（对应审阅意见第 3 页“每个数据集分别匹配题数 B_d”）：
    对每个数据集 d 先确定 Δ_{1,2} < η 的触发题数 B_d，所有对比策略（随机、原始 MaxSim 分差、Top-5 熵）
    均在数据集 d 内严格抽取 B_d 题，再跨数据集计算等权宏平均 (Macro) 与合并总题数微平均 (Pooled Micro)。
    """
    ds_names = list(records_by_ds.keys())
    per_ds_eval = {
        ds: evaluate_gating_policies_from_records(
            records_by_ds[ds], eta=eta, omega=omega, score_field=score_field, num_random_seeds=num_random_seeds
        )
        for ds in ds_names
    }
    all_records: List[Dict[str, Any]] = []
    offsets: Dict[str, Tuple[int, int]] = {}
    for ds in ds_names:
        start = len(all_records)
        all_records.extend(records_by_ds[ds])
        offsets[ds] = (start, len(all_records))

    total_q = len(all_records)
    if total_q == 0 or len(ds_names) == 0:
        return {}

    verified_top1: List[int] = []
    for r in all_records:
        st1 = np.array(r["top5_bsli_scores"], dtype=np.float32)
        vsc = np.array(r[score_field], dtype=np.float32)
        comb = (1.0 - omega) * zscore_1d(st1) + omega * zscore_1d(vsc)
        verified_top1.append(int(r["top5_docs"][int(np.argmax(comb))]))

    budgets = {ds: per_ds_eval[ds]["bsli_margin_gate"]["triggered_queries"] for ds in ds_names}
    total_budget = sum(budgets.values())

    def aggregate_deterministic_policy(policy_key: str) -> Dict[str, Any]:
        macro_r1 = sum(per_ds_eval[ds][policy_key]["recall_at_1_pct"] for ds in ds_names) / len(ds_names)
        macro_ndcg5 = sum(per_ds_eval[ds][policy_key]["ndcg_at_5_pct"] for ds in ds_names) / len(ds_names)
        macro_trig = sum(per_ds_eval[ds][policy_key]["trigger_rate_pct"] for ds in ds_names) / len(ds_names)
        pooled_hits = sum(per_ds_eval[ds][policy_key]["hits_r1"] for ds in ds_names)
        pooled_fixed = sum(per_ds_eval[ds][policy_key]["fixed_vs_bsli"] for ds in ds_names)
        pooled_broken = sum(per_ds_eval[ds][policy_key]["broken_vs_bsli"] for ds in ds_names)
        pooled_trig = sum(per_ds_eval[ds][policy_key]["triggered_queries"] for ds in ds_names)

        # 构造联合触发掩码用于整群 Bootstrap CI
        joint_mask = np.zeros(total_q, dtype=bool)
        for ds in ds_names:
            st, ed = offsets[ds]
            sub = records_by_ds[ds]
            n_sub = len(sub)
            b_d = budgets[ds]
            if policy_key == "never_verify":
                pass
            elif policy_key == "bsli_margin_gate":
                m = np.array([r["margin_12"] for r in sub], dtype=np.float64) < eta
                joint_mask[st:ed] = m
            elif policy_key == "equal_budget_raw_maxsim_margin_gate":
                if b_d > 0:
                    rm = np.array([r["raw_maxsim_margin_12"] for r in sub], dtype=np.float64)
                    joint_mask[st + np.argsort(rm)[:b_d]] = True
            elif policy_key == "equal_budget_top5_entropy_gate":
                if b_d > 0:
                    ent = np.array([r["top5_entropy"] for r in sub], dtype=np.float64)
                    joint_mask[st + np.argsort(-ent)[:b_d]] = True
            elif policy_key == "always_verify_100pct":
                joint_mask[st:ed] = True

        post_flags = [
            (verified_top1[i] == int(all_records[i]["gt_doc"]))
            if joint_mask[i]
            else (int(all_records[i]["bsli_top1_doc"]) == int(all_records[i]["gt_doc"]))
            for i in range(total_q)
        ]
        return {
            "triggered_queries_pooled": pooled_trig,
            "macro_trigger_rate_pct": round(macro_trig, 2),
            "micro_trigger_rate_pct": round((pooled_trig / total_q) * 100.0, 2),
            "pooled_hits_r1": pooled_hits,
            "macro_r1_pct": round(macro_r1, 2),
            "micro_r1_pct": round((pooled_hits / total_q) * 100.0, 2),
            "macro_ndcg5_pct": round(macro_ndcg5, 2),
            "pooled_fixed_vs_bsli": pooled_fixed,
            "pooled_broken_vs_bsli": pooled_broken,
            "pooled_net_gain_vs_bsli": pooled_fixed - pooled_broken,
            "pooled_mcnemar_p_vs_bsli": round(mcnemar_exact_two_sided(pooled_fixed, pooled_broken), 4),
            "clustered_bootstrap_95ci_delta_micro_r1_pp_vs_bsli": page_clustered_bootstrap_ci(
                all_records, post_flags, pre_key="bsli_top1_doc"
            ),
        }

    # 分层 100 随机种子同预算评估
    strat_pooled_hits = []
    strat_macro_r1 = []
    strat_pooled_net = []
    for seed in range(num_random_seeds):
        rng = np.random.default_rng(seed)
        seed_hits_total = 0
        seed_macro_sum = 0.0
        seed_net_total = 0
        for ds in ds_names:
            st, ed = offsets[ds]
            n_sub = ed - st
            b_d = budgets[ds]
            chosen_set = set()
            if 0 < b_d < n_sub:
                chosen_set = set(int(x) for x in rng.choice(n_sub, size=b_d, replace=False))
            elif b_d >= n_sub:
                chosen_set = set(range(n_sub))
            ds_hits = 0
            ds_bsli_hits = 0
            for local_i in range(n_sub):
                g_i = st + local_i
                gt = int(all_records[g_i]["gt_doc"])
                pre_ok = int(all_records[g_i]["bsli_top1_doc"]) == gt
                if pre_ok:
                    ds_bsli_hits += 1
                post_ok = (verified_top1[g_i] == gt) if (local_i in chosen_set) else pre_ok
                if post_ok:
                    ds_hits += 1
            seed_hits_total += ds_hits
            seed_macro_sum += (ds_hits / max(n_sub, 1)) * 100.0
            seed_net_total += ds_hits - ds_bsli_hits
        strat_pooled_hits.append(seed_hits_total)
        strat_macro_r1.append(seed_macro_sum / len(ds_names))
        strat_pooled_net.append(seed_net_total)

    sh_arr = np.array(strat_pooled_hits, dtype=np.float64)
    sm_arr = np.array(strat_macro_r1, dtype=np.float64)
    sn_arr = np.array(strat_pooled_net, dtype=np.float64)
    gate_agg = aggregate_deterministic_policy("bsli_margin_gate")
    ent_agg = aggregate_deterministic_policy("equal_budget_top5_entropy_gate")

    n_ge_gate_pooled = int(np.sum(sh_arr >= gate_agg["pooled_hits_r1"]))
    n_ge_gate_macro = int(np.sum(sm_arr >= gate_agg["macro_r1_pct"]))
    n_ge_ent_pooled = int(np.sum(sh_arr >= ent_agg["pooled_hits_r1"]))
    n_ge_ent_macro = int(np.sum(sm_arr >= ent_agg["macro_r1_pct"]))

    return {
        "score_field": score_field,
        "datasets_included": ds_names,
        "total_queries": total_q,
        "total_triggered_budget": total_budget,
        "per_dataset_budgets": budgets,
        "never_verify": aggregate_deterministic_policy("never_verify"),
        "bsli_margin_gate": gate_agg,
        "stratified_equal_budget_random_100seeds": {
            "total_budget_queries": total_budget,
            "num_random_seeds": num_random_seeds,
            "pooled_hits_mean": round(float(sh_arr.mean()), 2),
            "pooled_hits_std": round(float(sh_arr.std(ddof=1)), 2),
            "micro_r1_mean_pct": round(float(sh_arr.mean() / total_q * 100.0), 2),
            "micro_r1_std_pct": round(float(sh_arr.std(ddof=1) / total_q * 100.0), 2),
            "macro_r1_mean_pct": round(float(sm_arr.mean()), 2),
            "macro_r1_std_pct": round(float(sm_arr.std(ddof=1)), 2),
            "pooled_net_gain_mean_vs_bsli": round(float(sn_arr.mean()), 2),
            "pooled_net_gain_p05_p95": [
                round(float(np.percentile(sn_arr, 5)), 2),
                round(float(np.percentile(sn_arr, 95)), 2),
            ],
            "num_seeds_ge_margin_pooled_hits": n_ge_gate_pooled,
            "mc_p_random_ge_margin_pooled_hits": round(float((n_ge_gate_pooled + 1) / (num_random_seeds + 1)), 4),
            "num_seeds_ge_margin_macro_r1": n_ge_gate_macro,
            "mc_p_random_ge_margin_macro_r1": round(float((n_ge_gate_macro + 1) / (num_random_seeds + 1)), 4),
            "num_seeds_ge_entropy_pooled_hits": n_ge_ent_pooled,
            "mc_p_random_ge_entropy_pooled_hits": round(float((n_ge_ent_pooled + 1) / (num_random_seeds + 1)), 4),
            "num_seeds_ge_entropy_macro_r1": n_ge_ent_macro,
            "mc_p_random_ge_entropy_macro_r1": round(float((n_ge_ent_macro + 1) / (num_random_seeds + 1)), 4),
        },
        "equal_budget_raw_maxsim_margin_gate": aggregate_deterministic_policy(
            "equal_budget_raw_maxsim_margin_gate"
        ),
        "equal_budget_top5_entropy_gate": ent_agg,
        "always_verify_100pct": aggregate_deterministic_policy("always_verify_100pct"),
    }


def run_gpu_benchmark(args: argparse.Namespace) -> None:
    import torch
    from datasets import load_dataset
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from qwen_vl_utils import process_vision_info
    from colpali_engine.models import ColQwen2, ColQwen2Processor, ColQwen2_5, ColQwen2_5_Processor

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    datasets_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    bb_tag = "colqwen25" if "2.5" in args.backbone_id or "colqwen25" in args.backbone_id else "colqwen2"
    bb_label = "ColQwen2.5-3B" if bb_tag == "colqwen25" else "ColQwen2-2B"
    cache_suffix = f"sub{args.max_samples}" if args.max_samples > 0 else "full"

    if args.dtype == "float16":
        model_dtype = torch.float16
    elif args.dtype == "bfloat16":
        model_dtype = torch.bfloat16
    else:
        # auto: 仅在原生硬件支持 BF16 Tensor Core (sm_80+) 时使用 bfloat16，Turing (sm_75, T4) 使用原生硬件 float16
        cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 8
        model_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[Device Init] GPU={gpu_name} | dtype={model_dtype}", flush=True)

    def get_cache_path(short_name: str) -> Path:
        return cache_dir / f"{bb_tag}_{short_name}_{cache_suffix}_cache.pt"

    def load_dedup(ds_name: str, max_samples: int = 0):
        ds_dict = load_dataset(ds_name)
        split = "test" if "test" in ds_dict else list(ds_dict.keys())[0]
        ds = ds_dict[split]
        if max_samples > 0 and len(ds) > max_samples:
            ds = ds.select(range(max_samples))
        md5_to_idx: Dict[str, int] = {}
        corpus_imgs: List[Image.Image] = []
        queries: List[str] = []
        gt_idx: List[int] = []
        for row in ds:
            img = row["image"].convert("RGB").copy()
            h = hashlib.md5(img.tobytes()).hexdigest()
            if h not in md5_to_idx:
                md5_to_idx[h] = len(corpus_imgs)
                corpus_imgs.append(img)
            else:
                del img
            q = row.get("query")
            if q is not None and len(str(q).strip()) > 0:
                queries.append(str(q).strip())
                gt_idx.append(md5_to_idx[h])
        del ds_dict, ds
        gc.collect()
        return corpus_imgs, queries, gt_idx

    # Step 1: 按单数据集流式提取多向量特征缓存（绝不同时把四个数据集的原图驻留到 CPU 内存，彻底杜绝主机内存 OOM）
    missing_caches = [ds_name for ds_name in datasets_list if not get_cache_path(ds_name.split("/")[-1]).exists()]

    if missing_caches:
        print(f"[Stage-0] Encoding {bb_label} multi-vector cache ({cache_suffix}) for {missing_caches}...", flush=True)
        if bb_tag == "colqwen25":
            mod = ColQwen2_5.from_pretrained(args.backbone_id, torch_dtype=model_dtype, device_map=device).eval()
            proc = ColQwen2_5_Processor.from_pretrained(args.backbone_id)
        else:
            mod = ColQwen2.from_pretrained(args.backbone_id, torch_dtype=model_dtype, device_map=device).eval()
            proc = ColQwen2Processor.from_pretrained(args.backbone_id)
        sig_params = inspect.signature(proc.get_n_patches).parameters
        sp_merge = getattr(mod, "spatial_merge_size", getattr(getattr(mod, "model", None), "spatial_merge_size", 2))

        for ds_name in missing_caches:
            short = ds_name.split("/")[-1]
            c_imgs, qs, gt = load_dedup(ds_name, args.max_samples)
            print(f"  -> Encoding [{bb_label}] {short} ({len(c_imgs)} pages, {len(qs)} queries)...", flush=True)
            full_embs, vis_embs, grids = [], [], []
            for s in range(0, len(c_imgs), 4):
                if (s // 4) % 20 == 0:
                    print(f"    [encode-pages] {short} {s}/{len(c_imgs)}...", flush=True)
                b_imgs = c_imgs[s : s + 4]
                bi = proc.process_images(b_imgs).to(device)
                with torch.no_grad():
                    out = mod(**bi)
                    imask = proc.get_image_mask(bi)
                    amask = bi["attention_mask"].bool()
                for b, pil_img in enumerate(b_imgs):
                    full_embs.append(out[b][amask[b]].detach().to(torch.float16).cpu())
                    vis_embs.append(out[b][imask[b].bool()].detach().to(torch.float16).cpu())
                    kw = {"image_size": pil_img.size}
                    if "spatial_merge_size" in sig_params:
                        kw["spatial_merge_size"] = sp_merge
                    nx, ny = proc.get_n_patches(**kw)
                    grids.append((int(ny), int(nx)))
            q_embs = []
            for s in range(0, len(qs), 16):
                qi_batch = proc.process_queries(qs[s : s + 16]).to(device)
                with torch.no_grad():
                    qout = mod(**qi_batch)
                    qmask = qi_batch["attention_mask"].bool()
                for b in range(len(qs[s : s + 16])):
                    q_embs.append(qout[b][qmask[b]].detach().to(torch.float16).cpu())
            off_sc = proc.score_multi_vector(q_embs, full_embs).float().cpu().numpy()
            torch.save(
                {
                    "full_doc_embs": full_embs,
                    "vis_doc_embs": vis_embs,
                    "grids": grids,
                    "q_embs": q_embs,
                    "gt_idx": gt,
                    "official_scores": off_sc,
                },
                get_cache_path(short),
            )
            base_check = compute_ir_metrics_exact(off_sc, gt)
            print(
                f"  -> Cached {short}: MaxSim R@1={base_check['Recall@1']}% "
                f"({base_check['hits_r1']}/{len(qs)}), NDCG@5={base_check['NDCG@5']}%",
                flush=True,
            )
            del c_imgs, qs, gt, full_embs, vis_embs, grids, q_embs, off_sc
            gc.collect()
            torch.cuda.empty_cache()
        del mod, proc
        gc.collect()
        torch.cuda.empty_cache()

    # Step 2: 加载轻量跨模态校验器 Qwen2.5-VL-3B-Instruct
    print(f"[Stage-2 Init] Loading verifier {args.verifier_id} on {device}...", flush=True)
    vlm_proc = AutoProcessor.from_pretrained(args.verifier_id)
    vlm_proc.tokenizer.padding_side = "left"
    vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.verifier_id, torch_dtype=model_dtype, device_map=device
    ).eval()
    yes_id = vlm_proc.tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = vlm_proc.tokenizer.encode("No", add_special_tokens=False)[0]

    def verify_batch(
        full_imgs: List[Image.Image],
        query_str: str,
        roi_imgs: Optional[List[Image.Image]] = None,
        full_max_pixels: int = 256 * 28 * 28,
        roi_max_pixels: int = 196 * 28 * 28,
    ) -> Tuple[List[float], int]:
        texts, all_imgs = [], []
        for idx, f_img in enumerate(full_imgs):
            if roi_imgs is not None:
                content = [
                    {"type": "image", "image": f_img, "max_pixels": full_max_pixels},
                    {"type": "image", "image": roi_imgs[idx], "max_pixels": roi_max_pixels},
                    {
                        "type": "text",
                        "text": (
                            f"Image 1 is the full document page and Image 2 is a zoomed key evidence region. "
                            f"Does this page contain the exact information required to answer: '{query_str}'? Answer Yes or No."
                        ),
                    },
                ]
            else:
                content = [
                    {"type": "image", "image": f_img, "max_pixels": full_max_pixels},
                    {
                        "type": "text",
                        "text": f"Does this page contain the exact information required to answer: '{query_str}'? Answer Yes or No.",
                    },
                ]
            msgs = [{"role": "user", "content": content}]
            texts.append(vlm_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            img_in, _ = process_vision_info(msgs)
            all_imgs.extend(img_in)
        inputs = vlm_proc(text=texts, images=all_imgs, padding=True, return_tensors="pt").to(device)
        vis_tokens = (
            int(inputs["image_grid_thw"][:, 1:].prod(dim=1).sum().item() // 4)
            if "image_grid_thw" in inputs
            else 0
        )
        with torch.no_grad():
            logits = vlm(**inputs).logits[:, -1, :].float()
            scores = (logits[:, yes_id] - logits[:, no_id]).cpu().numpy().tolist()
        return [round(float(x), 7) for x in scores], vis_tokens

    # GPU 预热 2 次
    dummy_img = Image.new("RGB", (560, 560), color=(255, 255, 255))
    for _ in range(2):
        _ = verify_batch([dummy_img], "warmup query", roi_imgs=None)
        _ = verify_batch([dummy_img], "warmup query", roi_imgs=[dummy_img])

    all_summaries: Dict[str, Any] = {}
    records_by_ds: Dict[str, List[Dict[str, Any]]] = {}
    baseline_consistency_table: Dict[str, Any] = {}

    for ds_name in datasets_list:
        short = ds_name.split("/")[-1]
        c_imgs, qs, gt = load_dedup(ds_name, args.max_samples)
        cache = torch.load(get_cache_path(short), weights_only=False)
        assert len(cache["q_embs"]) == len(qs) and len(cache["full_doc_embs"]) == len(c_imgs), (
            f"Cache size mismatch for {short}: {len(cache['q_embs'])} vs {len(qs)}"
        )
        off_scores = cache["official_scores"]
        q_embs = cache["q_embs"]
        full_doc_embs = [t.to(device) for t in cache["full_doc_embs"]]
        vis_doc_embs = [t.to(device) for t in cache["vis_doc_embs"]]
        grids = cache["grids"]

        base_exact = compute_ir_metrics_exact(off_scores, gt)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        jsonl_path = out_dir / f"{bb_tag}_{short}_{cache_suffix}_per_query_all_scores.jsonl"
        records: List[Dict[str, Any]] = []
        if args.resume and jsonl_path.exists():
            for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(json.loads(line))
            print(f"  [Resume] Loaded {len(records)}/{len(qs)} existing records from {jsonl_path.name}", flush=True)

        start_qi = len(records)
        rng_crop = np.random.default_rng(2026)
        mode = "a" if (args.resume and start_qi > 0) else "w"
        if mode == "w":
            records = []
            start_qi = 0

        t_ds_start = time.perf_counter()
        end_qi = min(len(qs), args.stop_after_query) if args.stop_after_query > 0 else len(qs)
        with open(jsonl_path, mode, encoding="utf-8") as fout:
            for qi in range(start_qi, end_qi):
                if qi % 50 == 0 or qi == end_qi - 1:
                    elapsed = time.perf_counter() - t_ds_start
                    done_new = qi - start_qi
                    rate = (elapsed / done_new) if done_new > 0 else 0.0
                    print(
                        f"  [{bb_label} | {short}] query {qi}/{len(qs)} "
                        f"(avg {rate:.2f}s/q)...",
                        flush=True,
                    )
                M = min(20, off_scores.shape[1])
                full_order = np.argsort(-off_scores[qi])
                top_m = full_order[:M]
                base_top1 = int(top_m[0])
                base_rank = int(np.where(full_order == gt[qi])[0][0]) + 1

                # 独立计时 1：Stage-1 BS-LI 预筛
                cuda_sync_if_needed(torch, device)
                t0 = time.perf_counter()
                cand_f = [full_doc_embs[int(d)] for d in top_m]
                cand_v = [vis_doc_embs[int(d)] for d in top_m]
                bsli_out = compute_bsli_prefilter(
                    q_embs[qi].to(device), off_scores[qi, top_m], cand_f, cand_v, lambda_1=0.15, lambda_2=0.18
                )
                cuda_sync_if_needed(torch, device)
                t_bsli = (time.perf_counter() - t0) * 1000.0

                ord1 = bsli_out["order"]
                ordered_top_m_docs = [int(top_m[loc]) for loc in ord1]
                k_eff = min(5, len(ordered_top_m_docs))
                top5_docs = ordered_top_m_docs[:k_eff]
                top5_bsli = [round(float(bsli_out["s_hat"][loc]), 7) for loc in ord1[:k_eff]]
                bsli_rank = (
                    (ordered_top_m_docs.index(int(gt[qi])) + 1)
                    if int(gt[qi]) in ordered_top_m_docs
                    else base_rank
                )

                # 独立计时 2：二维证据图与等比例安全裁剪
                cuda_sync_if_needed(torch, device)
                t1 = time.perf_counter()
                full_imgs = [c_imgs[d] for d in top5_docs]
                roi_imgs = []
                roi_metas = []
                grid_mismatches = 0
                for d in top5_docs:
                    emap, mismatch = build_2d_spatial_evidence_map(q_embs[qi].to(device), vis_doc_embs[d], grids[d])
                    if mismatch:
                        grid_mismatches += 1
                    r_img, r_meta = extract_roi_aspect_preserving(c_imgs[d], emap)
                    roi_imgs.append(r_img)
                    roi_metas.append(r_meta)
                cuda_sync_if_needed(torch, device)
                t_crop = (time.perf_counter() - t1) * 1000.0

                # 独立计时 3：Full-Page 校验推理
                cuda_sync_if_needed(torch, device)
                t2 = time.perf_counter()
                fp_scores, fp_vis_tokens = verify_batch(full_imgs, qs[qi], roi_imgs=None)
                cuda_sync_if_needed(torch, device)
                t_fp = (time.perf_counter() - t2) * 1000.0

                # 独立计时 4：Full-Page + Evidence-ROI 校验推理
                cuda_sync_if_needed(torch, device)
                t3 = time.perf_counter()
                roi_scores, roi_vis_tokens = verify_batch(full_imgs, qs[qi], roi_imgs=roi_imgs)
                cuda_sync_if_needed(torch, device)
                t_roi = (time.perf_counter() - t3) * 1000.0

                rec: Dict[str, Any] = {
                    "dataset": short,
                    "backbone": bb_label,
                    "q_idx": qi,
                    "query": qs[qi],
                    "gt_doc": int(gt[qi]),
                    "base_top1_doc": base_top1,
                    "base_gt_rank": base_rank,
                    "bsli_top1_doc": top5_docs[0],
                    "bsli_gt_rank": bsli_rank,
                    "margin_12": round(bsli_out["margin_12"], 7),
                    "raw_maxsim_margin_12": round(bsli_out["raw_maxsim_margin_12"], 7),
                    "top5_entropy": round(bsli_out["top5_entropy"], 7),
                    "triggered_at_075": bool(bsli_out["margin_12"] < args.eta),
                    "top5_docs": top5_docs,
                    "top5_bsli_scores": top5_bsli,
                    "vlm_fp_scores": fp_scores,
                    "vlm_roi_scores": roi_scores,
                    "fp_visual_tokens_total5": fp_vis_tokens,
                    "roi_visual_tokens_total5": roi_vis_tokens,
                    "roi_bboxes_and_scales": roi_metas,
                    "grid_mismatch_count": grid_mismatches,
                    "latency_ms": {
                        "bsli_prefilter": round(t_bsli, 2),
                        "evidence_map_and_crop": round(t_crop, 2),
                        "vlm_fullpage_5cands": round(t_fp, 2),
                        "vlm_fullpage_plus_roi_5cands": round(t_roi, 2),
                    },
                }

                if args.include_roi_controls:
                    rand_rois = [
                        sample_matched_area_random_roi(
                            full_imgs[k],
                            tuple(roi_metas[k]["crop_wh"]),
                            rng_crop,
                            effective_scale=float(roi_metas[k]["effective_scale"]),
                        )[0]
                        for k in range(len(top5_docs))
                    ]
                    rand_roi_scores, rand_vis_tokens = verify_batch(full_imgs, qs[qi], roi_imgs=rand_rois)
                    hires_fp_scores, hires_vis_tokens = verify_batch(
                        full_imgs, qs[qi], roi_imgs=None, full_max_pixels=(256 + 196) * 28 * 28
                    )
                    rec["vlm_random_roi_scores"] = rand_roi_scores
                    rec["vlm_matched_token_hires_fp_scores"] = hires_fp_scores
                    rec["random_roi_visual_tokens_total5"] = rand_vis_tokens
                    rec["hires_fp_visual_tokens_total5"] = hires_vis_tokens

                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                records.append(rec)

        peak_mem_gb = (
            round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
        )
        num_unique_pages_ds = len(c_imgs)
        del c_imgs, cache, off_scores, q_embs, full_doc_embs, vis_doc_embs
        gc.collect()
        torch.cuda.empty_cache()

        if len(records) < len(qs):
            print(
                f"  [Chunk Checkpoint] {short}: persisted {len(records)}/{len(qs)} records to {jsonl_path.name}",
                flush=True,
            )
            return

        records_by_ds[short] = records
        bsli_lat_ms = [r["latency_ms"]["bsli_prefilter"] for r in records]
        crop_lat_ms = [r["latency_ms"]["evidence_map_and_crop"] for r in records]
        fp_lat_ms = [r["latency_ms"]["vlm_fullpage_5cands"] for r in records]
        roi_lat_ms = [r["latency_ms"]["vlm_fullpage_plus_roi_5cands"] for r in records]
        fp_toks = [r["fp_visual_tokens_total5"] for r in records]
        roi_toks = [r["roi_visual_tokens_total5"] for r in records]

        eval_fp = evaluate_gating_policies_from_records(
            records, eta=args.eta, omega=args.omega, score_field="vlm_fp_scores"
        )
        eval_roi = evaluate_gating_policies_from_records(
            records, eta=args.eta, omega=args.omega, score_field="vlm_roi_scores"
        )

        # 自动基线一致性核对（全量评测 ColQwen2-2B 或 ColQwen2.5-3B 时，逐项比对原始 CSV）
        ref_check = None
        ref_map = ORIGINAL_COLQWEN2_2B_REFERENCE if bb_tag == "colqwen2" else ORIGINAL_COLQWEN25_3B_REFERENCE
        if args.max_samples == 0 and short in ref_map:
            ref = ref_map[short]
            ref_check = {
                "original_reference": ref,
                "reproduced_now": {
                    "num_queries": len(records),
                    "maxsim_r1": base_exact["Recall@1"],
                    "maxsim_ndcg5": base_exact["NDCG@5"],
                    "bsli_r1": eval_fp["never_verify"]["recall_at_1_pct"],
                    "bsli_ndcg5": eval_fp["never_verify"]["ndcg_at_5_pct"],
                    "gated_fp_r1": eval_fp["bsli_margin_gate"]["recall_at_1_pct"],
                    "gated_fp_ndcg5": eval_fp["bsli_margin_gate"]["ndcg_at_5_pct"],
                    "gated_aspect_fixed_roi_r1": eval_roi["bsli_margin_gate"]["recall_at_1_pct"],
                    "gated_aspect_fixed_roi_ndcg5": eval_roi["bsli_margin_gate"]["ndcg_at_5_pct"],
                    "gate_rate_pct": round(eval_fp["bsli_margin_gate"]["trigger_rate_pct"], 1),
                },
                "exact_match_maxsim_r1": abs(base_exact["Recall@1"] - ref["maxsim_r1"]) <= 0.01,
                "exact_match_bsli_r1": (
                    abs(eval_fp["never_verify"]["recall_at_1_pct"] - ref["bsli_r1"]) <= 0.01
                    if "bsli_r1" in ref
                    else None
                ),
            }
            baseline_consistency_table[short] = ref_check

        ds_report = {
            "dataset": short,
            "backbone": bb_label,
            "gpu_name": gpu_name,
            "torch_dtype": str(model_dtype),
            "mode_suffix": cache_suffix,
            "num_unique_pages": num_unique_pages_ds,
            "num_queries": len(records),
            "peak_gpu_memory_gb": peak_mem_gb,
            "visual_tokens_5cands": {
                "fullpage_mean": round(float(np.mean(fp_toks)), 1),
                "fullpage_plus_roi_mean": round(float(np.mean(roi_toks)), 1),
            },
            "independent_stage_latency_ms": {
                "bsli_prefilter_mean": round(float(np.mean(bsli_lat_ms)), 2),
                "bsli_prefilter_p95": round(float(np.percentile(bsli_lat_ms, 95)), 2),
                "evidence_crop_mean": round(float(np.mean(crop_lat_ms)), 2),
                "evidence_crop_p95": round(float(np.percentile(crop_lat_ms, 95)), 2),
                "vlm_fullpage_5cands_mean": round(float(np.mean(fp_lat_ms)), 2),
                "vlm_fullpage_5cands_p95": round(float(np.percentile(fp_lat_ms, 95)), 2),
                "vlm_roi_5cands_mean": round(float(np.mean(roi_lat_ms)), 2),
                "vlm_roi_5cands_p95": round(float(np.percentile(roi_lat_ms, 95)), 2),
            },
            "baseline_consistency_check": ref_check,
            "equal_budget_eval_fullpage": eval_fp,
            "equal_budget_eval_roi": eval_roi,
        }
        all_summaries[short] = ds_report
        (out_dir / f"{bb_tag}_{short}_{cache_suffix}_equal_budget_summary.json").write_text(
            json.dumps(ds_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"  ★ [{short}] Done! MaxSim={base_exact['Recall@1']}% | BS-LI={eval_fp['never_verify']['recall_at_1_pct']}% "
            f"| MarginGate(FP)={eval_fp['bsli_margin_gate']['recall_at_1_pct']}% vs Rand={eval_fp['equal_budget_random_100seeds']['r1_mean_pct']}% "
            f"| MarginGate(ROI)={eval_roi['bsli_margin_gate']['recall_at_1_pct']}% vs Rand={eval_roi['equal_budget_random_100seeds']['r1_mean_pct']}%",
            flush=True,
        )

    # 跨数据集分层同预算总汇（全量 + 零调参留出集）
    combined_payload: Dict[str, Any] = {
        "backbone": bb_label,
        "gpu_name": gpu_name,
        "torch_dtype": str(model_dtype),
        "mode_suffix": cache_suffix,
        "eta": args.eta,
        "omega": args.omega,
        "baseline_consistency_table": baseline_consistency_table,
        "per_dataset": all_summaries,
        "stratified_all_datasets_fullpage": evaluate_stratified_across_datasets(
            records_by_ds, eta=args.eta, omega=args.omega, score_field="vlm_fp_scores"
        ),
        "stratified_all_datasets_roi": evaluate_stratified_across_datasets(
            records_by_ds, eta=args.eta, omega=args.omega, score_field="vlm_roi_scores"
        ),
    }

    # 若包含全部四库全量数据，同时计算剔除前 100 题探索看参样本后的纯净留出集 (2,743 题) 与零接触双库 (780 题)
    if args.max_samples == 0 and len(records_by_ds) == 4:
        heldout_2743 = {
            ds: (recs[100:] if ds in ("docvqa_test_subsampled", "tatdqa_test") else recs)
            for ds, recs in records_by_ds.items()
        }
        untouched_780 = {
            ds: recs
            for ds, recs in records_by_ds.items()
            if ds in ("tabfquad_test_subsampled", "arxivqa_test_subsampled")
        }
        combined_payload["heldout_2743_excluding_tuning200_fullpage"] = evaluate_stratified_across_datasets(
            heldout_2743, eta=args.eta, omega=args.omega, score_field="vlm_fp_scores"
        )
        combined_payload["heldout_2743_excluding_tuning200_roi"] = evaluate_stratified_across_datasets(
            heldout_2743, eta=args.eta, omega=args.omega, score_field="vlm_roi_scores"
        )
        combined_payload["zero_touch_780_tabfquad_arxivqa_fullpage"] = evaluate_stratified_across_datasets(
            untouched_780, eta=args.eta, omega=args.omega, score_field="vlm_fp_scores"
        )
        combined_payload["zero_touch_780_tabfquad_arxivqa_roi"] = evaluate_stratified_across_datasets(
            untouched_780, eta=args.eta, omega=args.omega, score_field="vlm_roi_scores"
        )

    master_json = out_dir / f"{bb_tag}_{cache_suffix}_master_equal_budget_report.json"
    master_json.write_text(json.dumps(combined_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ALL_BENCHMARKS_COMPLETED | Master report saved to: {master_json}", flush=True)


def run_synthetic_self_test() -> None:
    rng = np.random.default_rng(42)
    fake_by_ds: Dict[str, List[Dict[str, Any]]] = {"fake_ds1": [], "fake_ds2": []}
    for d_i, ds in enumerate(["fake_ds1", "fake_ds2"]):
        for i in range(50):
            margin = float(rng.uniform(0.05, 1.8))
            gt = i // 2
            bsli_top1 = (gt + 1) if (margin < 0.75 and i % 3 == 0) else (gt if margin >= 0.75 or i % 2 == 0 else (gt + 1))
            top5_docs = [gt, gt + 1, gt + 2, gt + 3, gt + 4] if bsli_top1 == gt else [gt + 1, gt, gt + 2, gt + 3, gt + 4]
            vlm_scores = [-1.0, 2.2, -1.5, -2.0, -2.5] if (bsli_top1 != gt and margin < 0.75) else [2.0, -1.0, -1.5, -2.0, -2.5]
            fake_by_ds[ds].append(
                {
                    "dataset": ds,
                    "q_idx": i,
                    "gt_doc": gt,
                    "base_top1_doc": bsli_top1,
                    "bsli_top1_doc": bsli_top1,
                    "margin_12": margin,
                    "raw_maxsim_margin_12": margin * 0.8 + d_i * 0.01,
                    "top5_entropy": 1.5 - min(margin, 1.4),
                    "top5_docs": top5_docs,
                    "top5_bsli_scores": [1.2, 1.2 - margin, 0.1, -0.4, -0.9],
                    "vlm_fp_scores": vlm_scores,
                }
            )
    strat = evaluate_stratified_across_datasets(fake_by_ds, eta=0.75, omega=0.45)
    print(json.dumps(strat, indent=2, ensure_ascii=False))


def aggregate_saved_directory(out_dir: Path, eta: float = 0.75, omega: float = 0.45, bb_tag: str = "colqwen2") -> None:
    """离线汇总已落盘的四套全量逐题 JSONL 与分库 JSON，生成跨数据集 2,943 题总报告（无需 GPU）"""
    ordered_shorts = [d.split("/")[-1] for d in DEFAULT_DATASETS]
    records_by_ds: Dict[str, List[Dict[str, Any]]] = {}
    all_summaries: Dict[str, Any] = {}
    baseline_consistency_table: Dict[str, Any] = {}

    for short in ordered_shorts:
        jp = out_dir / f"{bb_tag}_{short}_full_per_query_all_scores.jsonl"
        sp = out_dir / f"{bb_tag}_{short}_full_equal_budget_summary.json"
        if not jp.exists():
            raise FileNotFoundError(f"Missing per-query JSONL: {jp}")
        recs = [json.loads(line) for line in jp.read_text(encoding="utf-8").splitlines() if line.strip()]
        records_by_ds[short] = recs
        if sp.exists():
            ds_rep = json.loads(sp.read_text(encoding="utf-8"))
            ds_rep["equal_budget_eval_fullpage"] = evaluate_gating_policies_from_records(
                recs, eta=eta, omega=omega, score_field="vlm_fp_scores"
            )
            ds_rep["equal_budget_eval_roi"] = evaluate_gating_policies_from_records(
                recs, eta=eta, omega=omega, score_field="vlm_roi_scores"
            )
            sp.write_text(json.dumps(ds_rep, indent=2, ensure_ascii=False), encoding="utf-8")
            all_summaries[short] = ds_rep
            if ds_rep.get("baseline_consistency_check"):
                baseline_consistency_table[short] = ds_rep["baseline_consistency_check"]

    sample_rep = next(iter(all_summaries.values()), {})
    combined_payload: Dict[str, Any] = {
        "backbone": "ColQwen2-2B" if bb_tag == "colqwen2" else "ColQwen2.5-3B",
        "gpu_name": sample_rep.get("gpu_name", "Tesla T4"),
        "torch_dtype": sample_rep.get("torch_dtype", "torch.float16"),
        "mode_suffix": "full",
        "eta": eta,
        "omega": omega,
        "baseline_consistency_table": baseline_consistency_table,
        "per_dataset": all_summaries,
        "stratified_all_datasets_fullpage": evaluate_stratified_across_datasets(
            records_by_ds, eta=eta, omega=omega, score_field="vlm_fp_scores"
        ),
        "stratified_all_datasets_roi": evaluate_stratified_across_datasets(
            records_by_ds, eta=eta, omega=omega, score_field="vlm_roi_scores"
        ),
    }

    if len(records_by_ds) == 4:
        heldout_2743 = {
            ds: (recs[100:] if ds in ("docvqa_test_subsampled", "tatdqa_test") else recs)
            for ds, recs in records_by_ds.items()
        }
        untouched_780 = {
            ds: recs
            for ds, recs in records_by_ds.items()
            if ds in ("tabfquad_test_subsampled", "arxivqa_test_subsampled")
        }
        combined_payload["heldout_2743_excluding_tuning200_fullpage"] = evaluate_stratified_across_datasets(
            heldout_2743, eta=eta, omega=omega, score_field="vlm_fp_scores"
        )
        combined_payload["heldout_2743_excluding_tuning200_roi"] = evaluate_stratified_across_datasets(
            heldout_2743, eta=eta, omega=omega, score_field="vlm_roi_scores"
        )
        combined_payload["zero_touch_780_tabfquad_arxivqa_fullpage"] = evaluate_stratified_across_datasets(
            untouched_780, eta=eta, omega=omega, score_field="vlm_fp_scores"
        )
        combined_payload["zero_touch_780_tabfquad_arxivqa_roi"] = evaluate_stratified_across_datasets(
            untouched_780, eta=eta, omega=omega, score_field="vlm_roi_scores"
        )

    master_json = out_dir / f"{bb_tag}_full_master_equal_budget_report.json"
    master_json.write_text(json.dumps(combined_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"OFFLINE_MASTER_REPORT_SAVED: {master_json} (total_queries={sum(len(v) for v in records_by_ds.values())})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="S²-MRAG 期刊版同预算门控与分阶段计时评测程序")
    parser.add_argument("--self_test", action="store_true", help="运行 CPU 离线自检，验证同预算与跨数据集分层统计器")
    parser.add_argument("--evaluate_saved_jsonl", type=str, default="", help="对已跑出的逐题 JSONL 离线重算全部门控对照")
    parser.add_argument("--aggregate_dir", type=str, default="", help="离线汇总指定目录下已跑完的四套全量 JSONL 生成总报告")
    parser.add_argument("--bb_tag", type=str, default="colqwen2", choices=["colqwen2", "colqwen25"])
    parser.add_argument("--run_gpu_eval", action="store_true", help="在 GPU 环境运行完整逐题校验落盘与同预算评测")
    parser.add_argument("--resume", action="store_true", help="若 JSONL 已存在部分逐题结果，自动断点续跑")
    parser.add_argument("--stop_after_query", type=int, default=0, help="分块运行时在指定题号处安全落盘退出（0=不限制）")
    parser.add_argument("--datasets", type=str, default=",".join(DEFAULT_DATASETS))
    parser.add_argument("--backbone_id", type=str, default="vidore/colqwen2-v1.0")
    parser.add_argument("--verifier_id", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--cache_dir", type=str, default="/content/out/caches")
    parser.add_argument("--output_dir", type=str, default="/content/out/journal_v1_equal_budget")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bfloat16", "float16"])
    parser.add_argument("--max_samples", type=int, default=0, help="开发冒烟测试时设为 30；0 表示跑全量 2,943 题")
    parser.add_argument("--include_roi_controls", action="store_true", help="同时评测等面积随机裁剪与等词元高分辨率单页")
    parser.add_argument("--score_field", type=str, default="vlm_fp_scores")
    parser.add_argument("--eta", type=float, default=0.75)
    parser.add_argument("--omega", type=float, default=0.45)
    args = parser.parse_args()

    if args.self_test:
        run_synthetic_self_test()
    elif args.aggregate_dir:
        aggregate_saved_directory(Path(args.aggregate_dir), eta=args.eta, omega=args.omega, bb_tag=args.bb_tag)
    elif args.evaluate_saved_jsonl:
        p = Path(args.evaluate_saved_jsonl)
        recs = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        out = evaluate_gating_policies_from_records(
            recs, eta=args.eta, omega=args.omega, score_field=args.score_field
        )
        print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.run_gpu_eval:
        run_gpu_benchmark(args)
    else:
        parser.print_help()
