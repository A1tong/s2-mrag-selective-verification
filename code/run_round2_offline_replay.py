# -*- coding: utf-8 -*-
r"""
第二轮学术精修离线完整统计与预算曲线回放脚本 (run_round2_offline_replay.py)
原则：
  1. 零 GPU 消耗，完全只读访问 d:\论文\journal_v1\results\full_2943\ 与 full_2943_3b\ 下的逐题原始 JSONL，
     不修改任何原始论文、原始结果或 manuscript_v1 文件。
  2. 显式说明并执行【全量打分后的离线策略回放 (Offline Policy Replay over Pre-Scored Full-Dataset Outputs)】：
     - 精确对比各选择性门控策略相对于【完全不校验基线 (0% 调用：Stage-1 BS-LI Only 及 Coarse MaxSim)】的直接配对差异：
       包含四库等权宏平均 (Dataset-Stratified Macro)、四库合并微平均 (Dataset-Stratified Micro)、单库，以及
       “非 TAT-DQA 三库 (1,280 题, 1,070 页面簇)” vs “TAT-DQA (1,663 题, 271 页面簇)” 的结构性对比，
       并对“双基座 × 3 门控 vs 不校验基线 (m=6)”建立统一 Holm-Bonferroni 检验族 (F0_vs_BSLI 与 F0_vs_MaxSim)。
     - 生成完整的【不同调用预算下的精度—成本离线回放曲线】：
       (a) 按数据集等比例预算扫描 q in {0%, 5%, 10%, 15%, 20%, 25%, 30%, 40%, 50%, 60%, 75%, 100%}（及 1% 步长精细曲线供绘图）：
           对比 BS-LI Margin、Raw MaxSim Margin、Top-5 Entropy 与同预算随机解析期望（及标准差带）；
       (b) 按全局阈值 η 扫描 η in {0.00, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.90, 1.00, 1.25, 1.50, 2.00, +inf}：
           同时报告等权宏平均触发率/绕过率与实际合并微平均触发率/调用节省率（严格区分 74.26%/74.43% 宏平均绕过率与 71.32%/69.79% 实际总调用节省率！）。
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from run_rigorous_stats_v2 import (
    DATASETS,
    GATES,
    holm_bonferroni,
    load_backbone_records,
    mcnemar_exact,
    stratified_page_cluster_bootstrap_compare,
)

NON_TAT_DATASETS = [
    "docvqa_test_subsampled",
    "tabfquad_test_subsampled",
    "arxivqa_test_subsampled",
]


def compute_fractional_budget_curves(
    by_ds: Dict[str, List[Dict[str, Any]]],
    mode_tag: str = "fp",
    grid_pcts: List[int] | None = None,
) -> Dict[str, Any]:
    """
    在每个数据集 d 内按统一预算比例 q% (0..100%) 离线回放触发 B_d(q) = round(q/100 * N_d) 道查询，
    精确计算各门控策略及同预算随机期望的每库 R@1、四库宏平均 R@1、四库合并微平均 R@1，以及非 TAT-DQA 三库平均。
    """
    if grid_pcts is None:
        grid_pcts = list(range(0, 101, 1))

    # 预先为每个数据集排好三种门控的查询优先级顺序
    ds_prep: Dict[str, Any] = {}
    for ds in DATASETS:
        recs = by_ds[ds]
        n = len(recs)
        pre = np.array([1.0 if r["_pre_ok"] else 0.0 for r in recs], dtype=np.float64)
        post = np.array([1.0 if r[f"_{mode_tag}_ok"] else 0.0 for r in recs], dtype=np.float64)
        base = np.array([1.0 if r["_base_ok"] else 0.0 for r in recs], dtype=np.float64)
        dy = post - pre

        margins = np.array([float(r["margin_12"]) for r in recs], dtype=np.float64)
        raw_m = np.array([float(r["raw_maxsim_margin_12"]) for r in recs], dtype=np.float64)
        ents = np.array([float(r["top5_entropy"]) for r in recs], dtype=np.float64)

        ds_prep[ds] = {
            "n": n,
            "base_hits": int(base.sum()),
            "pre": pre,
            "post": post,
            "dy": dy,
            "pre_hits": int(pre.sum()),
            "post_hits": int(post.sum()),
            "ord_bsli_margin": np.argsort(margins, kind="mergesort"),
            "ord_raw_margin": np.argsort(raw_m, kind="mergesort"),
            "ord_entropy": np.argsort(-ents, kind="mergesort"),
        }

    curve_rows: List[Dict[str, Any]] = []
    for q_pct in grid_pcts:
        q_frac = q_pct / 100.0
        tot_q = 0
        tot_b = 0
        mac_sum = {"bsli_margin": 0.0, "raw_margin": 0.0, "entropy": 0.0, "random_exp": 0.0}
        mic_hits = {"bsli_margin": 0.0, "raw_margin": 0.0, "entropy": 0.0, "random_exp": 0.0}
        mic_rand_var = 0.0
        mac_rand_var = 0.0

        nontat_q = 0
        nontat_b = 0
        nontat_mac_sum = {"bsli_margin": 0.0, "raw_margin": 0.0, "entropy": 0.0, "random_exp": 0.0}
        nontat_mic_hits = {"bsli_margin": 0.0, "raw_margin": 0.0, "entropy": 0.0, "random_exp": 0.0}

        per_ds_point: Dict[str, Any] = {}
        for ds in DATASETS:
            info = ds_prep[ds]
            n = info["n"]
            b = int(round(q_frac * n))
            tot_q += n
            tot_b += b

            pre_h = info["pre_hits"]
            dy = info["dy"]

            h_bsli = pre_h + int(dy[info["ord_bsli_margin"][:b]].sum()) if b > 0 else pre_h
            h_raw = pre_h + int(dy[info["ord_raw_margin"][:b]].sum()) if b > 0 else pre_h
            h_ent = pre_h + int(dy[info["ord_entropy"][:b]].sum()) if b > 0 else pre_h

            # 超几何无放回随机抽样的精确解析均值与方差
            eff_f = b / float(n)
            h_rand_mean = pre_h + eff_f * float(dy.sum())
            if 0 < b < n and n > 1:
                s2_dy = float(np.var(dy, ddof=1))
                var_hits = b * (1.0 - b / float(n)) * s2_dy
            else:
                var_hits = 0.0

            mic_rand_var += var_hits
            mac_rand_var += (var_hits / float(n * n)) * (100.0 ** 2) / 16.0

            r_bsli = h_bsli / float(n) * 100.0
            r_raw = h_raw / float(n) * 100.0
            r_ent = h_ent / float(n) * 100.0
            r_rand = h_rand_mean / float(n) * 100.0

            mac_sum["bsli_margin"] += r_bsli / 4.0
            mac_sum["raw_margin"] += r_raw / 4.0
            mac_sum["entropy"] += r_ent / 4.0
            mac_sum["random_exp"] += r_rand / 4.0

            mic_hits["bsli_margin"] += h_bsli
            mic_hits["raw_margin"] += h_raw
            mic_hits["entropy"] += h_ent
            mic_hits["random_exp"] += h_rand_mean

            if ds in NON_TAT_DATASETS:
                nontat_q += n
                nontat_b += b
                nontat_mac_sum["bsli_margin"] += r_bsli / 3.0
                nontat_mac_sum["raw_margin"] += r_raw / 3.0
                nontat_mac_sum["entropy"] += r_ent / 3.0
                nontat_mac_sum["random_exp"] += r_rand / 3.0
                nontat_mic_hits["bsli_margin"] += h_bsli
                nontat_mic_hits["raw_margin"] += h_raw
                nontat_mic_hits["entropy"] += h_ent
                nontat_mic_hits["random_exp"] += h_rand_mean

            per_ds_point[ds] = {
                "budget_queries": b,
                "actual_rate_pct": round(eff_f * 100.0, 2),
                "bsli_margin_r1": round(r_bsli, 2),
                "raw_margin_r1": round(r_raw, 2),
                "entropy_r1": round(r_ent, 2),
                "random_exp_r1": round(r_rand, 2),
                "random_sd_r1": round(math.sqrt(var_hits) / float(n) * 100.0, 2),
            }

        curve_rows.append(
            {
                "nominal_budget_pct": q_pct,
                "total_triggered_queries": tot_b,
                "micro_trigger_rate_pct": round(tot_b / float(tot_q) * 100.0, 2),
                "micro_calls_saved_pct": round((1.0 - tot_b / float(tot_q)) * 100.0, 2),
                "macro_r1": {k: round(v, 2) for k, v in mac_sum.items()},
                "macro_random_sd_pp": round(math.sqrt(mac_rand_var), 2),
                "micro_r1": {k: round(v / float(tot_q) * 100.0, 2) for k, v in mic_hits.items()},
                "micro_hits": {k: round(v, 2) for k, v in mic_hits.items()},
                "micro_random_sd_pp": round(math.sqrt(mic_rand_var) / float(tot_q) * 100.0, 2),
                "non_tatdqa_3sets_macro_r1": {k: round(v, 2) for k, v in nontat_mac_sum.items()},
                "non_tatdqa_3sets_micro_r1": {
                    k: round(v / float(nontat_q) * 100.0, 2) for k, v in nontat_mic_hits.items()
                },
                "per_dataset": per_ds_point,
            }
        )

    key_pcts = {0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100}
    return {
        "key_table_points": [row for row in curve_rows if row["nominal_budget_pct"] in key_pcts],
        "fine_1pct_curve": curve_rows,
    }


def compute_eta_threshold_sweep(
    by_ds: Dict[str, List[Dict[str, Any]]],
    mode_tag: str = "fp",
) -> List[Dict[str, Any]]:
    """
    扫描全局固定阈值 η，精确展示自适应数据集触发率：
    同时列出等权宏平均触发率/绕过率 vs 实际查询合并微平均触发率/调用节省率。
    """
    etas = [0.00, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.90, 1.00, 1.25, 1.50, 2.00, 999.0]
    rows: List[Dict[str, Any]] = []
    for eta in etas:
        tot_q = 0
        tot_b = 0
        mac_trig_sum = 0.0
        mac_r1_bsli = 0.0
        mac_r1_ent_matched = 0.0
        mac_r1_rand_matched = 0.0
        mic_hits_bsli = 0
        mic_hits_ent_matched = 0
        mic_hits_rand_matched = 0.0
        per_ds_eta: Dict[str, Any] = {}

        for ds in DATASETS:
            recs = by_ds[ds]
            n = len(recs)
            pre = np.array([1.0 if r["_pre_ok"] else 0.0 for r in recs], dtype=np.float64)
            post = np.array([1.0 if r[f"_{mode_tag}_ok"] else 0.0 for r in recs], dtype=np.float64)
            dy = post - pre
            margins = np.array([float(r["margin_12"]) for r in recs], dtype=np.float64)
            ents = np.array([float(r["top5_entropy"]) for r in recs], dtype=np.float64)

            mask = margins < eta if eta < 900.0 else np.ones(n, dtype=bool)
            if eta <= 0.0:
                mask = np.zeros(n, dtype=bool)
            b = int(mask.sum())
            rate = b / float(n) * 100.0

            h_bsli = int(np.where(mask, post, pre).sum())
            e_mask = np.zeros(n, dtype=bool)
            if b > 0:
                e_mask[np.argsort(-ents, kind="mergesort")[:b]] = True
            h_ent = int(np.where(e_mask, post, pre).sum())
            h_rand = float(pre.sum()) + (b / float(n)) * float(dy.sum())

            tot_q += n
            tot_b += b
            mac_trig_sum += rate / 4.0
            mac_r1_bsli += (h_bsli / float(n) * 100.0) / 4.0
            mac_r1_ent_matched += (h_ent / float(n) * 100.0) / 4.0
            mac_r1_rand_matched += (h_rand / float(n) * 100.0) / 4.0

            mic_hits_bsli += h_bsli
            mic_hits_ent_matched += h_ent
            mic_hits_rand_matched += h_rand

            per_ds_eta[ds] = {
                "triggered": b,
                "rate_pct": round(rate, 2),
                "bsli_margin_r1": round(h_bsli / float(n) * 100.0, 2),
                "matched_entropy_r1": round(h_ent / float(n) * 100.0, 2),
                "matched_random_exp_r1": round(h_rand / float(n) * 100.0, 2),
            }

        mic_rate = tot_b / float(tot_q) * 100.0
        rows.append(
            {
                "eta": ("+inf" if eta >= 900.0 else eta),
                "total_triggered_queries": tot_b,
                "macro_trigger_rate_pct": round(mac_trig_sum, 2),
                "macro_bypass_rate_pct": round(100.0 - mac_trig_sum, 2),
                "micro_trigger_rate_pct": round(mic_rate, 2),
                "micro_actual_calls_saved_pct": round(100.0 - mic_rate, 2),
                "bsli_margin_macro_r1": round(mac_r1_bsli, 2),
                "bsli_margin_micro_r1": round(mic_hits_bsli / float(tot_q) * 100.0, 2),
                "bsli_margin_micro_hits": mic_hits_bsli,
                "matched_entropy_macro_r1": round(mac_r1_ent_matched, 2),
                "matched_entropy_micro_r1": round(mic_hits_ent_matched / float(tot_q) * 100.0, 2),
                "matched_entropy_micro_hits": mic_hits_ent_matched,
                "matched_random_macro_r1": round(mac_r1_rand_matched, 2),
                "matched_random_micro_r1": round(mic_hits_rand_matched / float(tot_q) * 100.0, 2),
                "per_dataset": per_ds_eta,
            }
        )
    return rows


def compute_never_verify_paired_audit(
    recs_2b: Dict[str, List[Dict[str, Any]]],
    recs_3b: Dict[str, List[Dict[str, Any]]],
    eta: float = 0.75,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    """
    直接配对比较：选择性校验 (BS-LI Margin, Raw MaxSim Margin, Top-5 Entropy) 及 100% 全量校验
    相对于【完全不校验基线】(0% 调用：Stage-1 BS-LI Only 与 Coarse MaxSim)。
    同时输出：
      1. 全四库 (2,943 题, 1,341 页面簇) 的分层宏平均与分层微平均聚类 Bootstrap 及 m=6 Holm 校正 (F0_vs_BSLI, F0_vs_MaxSim)；
      2. 非 TAT-DQA 三库 (DocVQA + TabFQuAD + ArxivQA: 1,280 题, 1,070 页面簇) vs TAT-DQA (1,663 题, 271 页面簇) 的预算消耗占比与净收益分解。
    """
    bb_inputs = {"2B": recs_2b, "3B": recs_3b}
    res: Dict[str, Any] = {}

    f0_bsli_mac_raw, f0_bsli_mic_raw = {}, {}
    f0_maxsim_mac_raw, f0_maxsim_mic_raw = {}, {}
    f0_nontat_bsli_mac_raw, f0_nontat_bsli_mic_raw = {}, {}
    f0_nontat_maxsim_mac_raw, f0_nontat_maxsim_mic_raw = {}, {}

    for bb, by_ds in bb_inputs.items():
        vecs: Dict[str, Dict[str, np.ndarray]] = {
            "maxsim": {},
            "bsli": {},
            "bsli_margin": {},
            "raw_margin": {},
            "entropy": {},
            "always": {},
        }
        budget_breakdown: Dict[str, int] = {}
        for ds in DATASETS:
            recs = by_ds[ds]
            n = len(recs)
            base_v = np.array([1.0 if r["_base_ok"] else 0.0 for r in recs], dtype=np.float64)
            pre_v = np.array([1.0 if r["_pre_ok"] else 0.0 for r in recs], dtype=np.float64)
            post_v = np.array([1.0 if r["_fp_ok"] else 0.0 for r in recs], dtype=np.float64)
            margins = np.array([float(r["margin_12"]) for r in recs], dtype=np.float64)
            raw_m = np.array([float(r["raw_maxsim_margin_12"]) for r in recs], dtype=np.float64)
            ents = np.array([float(r["top5_entropy"]) for r in recs], dtype=np.float64)

            m_mask = margins < eta
            b = int(m_mask.sum())
            budget_breakdown[ds] = b
            rm_mask = np.zeros(n, dtype=bool)
            e_mask = np.zeros(n, dtype=bool)
            if b > 0:
                rm_mask[np.argsort(raw_m, kind="mergesort")[:b]] = True
                e_mask[np.argsort(-ents, kind="mergesort")[:b]] = True

            vecs["maxsim"][ds] = base_v
            vecs["bsli"][ds] = pre_v
            vecs["always"][ds] = post_v
            vecs["bsli_margin"][ds] = np.where(m_mask, post_v, pre_v)
            vecs["raw_margin"][ds] = np.where(rm_mask, post_v, pre_v)
            vecs["entropy"][ds] = np.where(e_mask, post_v, pre_v)

        tot_b = sum(budget_breakdown.values())
        tat_b = budget_breakdown["tatdqa_test"]
        nontat_b = tot_b - tat_b

        bb_out: Dict[str, Any] = {
            "budget_allocation": {
                "total_calls": tot_b,
                "tatdqa_calls": tat_b,
                "tatdqa_share_of_all_calls_pct": round(tat_b / float(tot_b) * 100.0, 2),
                "non_tatdqa_3sets_calls": nontat_b,
                "non_tatdqa_share_of_all_calls_pct": round(nontat_b / float(tot_b) * 100.0, 2),
                "non_tatdqa_micro_trigger_rate_pct": round(nontat_b / 1280.0 * 100.0, 2),
                "non_tatdqa_macro_trigger_rate_pct": round(
                    sum(budget_breakdown[d] / float(len(by_ds[d])) * 100.0 for d in NON_TAT_DATASETS) / 3.0, 2
                ),
            },
            "all_4_datasets_vs_bsli0": {},
            "all_4_datasets_vs_maxsim0": {},
            "non_tatdqa_3_datasets_vs_bsli0": {},
            "non_tatdqa_3_datasets_vs_maxsim0": {},
        }

        for p_name in ["bsli_margin", "raw_margin", "entropy", "always"]:
            # vs BS-LI (0%)
            cmp_bsli = stratified_page_cluster_bootstrap_compare(
                by_ds, vecs[p_name], vecs["bsli"], DATASETS, n_boot=n_boot
            )
            # discordant query counts vs BS-LI & vs MaxSim
            fix_b = brk_b = fix_m = brk_m = 0
            fix_b_nt = brk_b_nt = fix_m_nt = brk_m_nt = 0
            for ds in DATASETS:
                vp, vb, vm = vecs[p_name][ds], vecs["bsli"][ds], vecs["maxsim"][ds]
                fb = int(np.sum((vb == 0) & (vp == 1)))
                bb_c = int(np.sum((vb == 1) & (vp == 0)))
                fm = int(np.sum((vm == 0) & (vp == 1)))
                bm_c = int(np.sum((vm == 1) & (vp == 0)))
                fix_b += fb
                brk_b += bb_c
                fix_m += fm
                brk_m += bm_c
                if ds in NON_TAT_DATASETS:
                    fix_b_nt += fb
                    brk_b_nt += bb_c
                    fix_m_nt += fm
                    brk_m_nt += bm_c

            cmp_bsli["pooled_discordant"] = {
                "fixed": fix_b,
                "broken": brk_b,
                "net": fix_b - brk_b,
                "mcnemar_p": round(mcnemar_exact(fix_b, brk_b), 4),
            }
            bb_out["all_4_datasets_vs_bsli0"][p_name] = cmp_bsli

            # vs Coarse MaxSim (0%)
            cmp_max = stratified_page_cluster_bootstrap_compare(
                by_ds, vecs[p_name], vecs["maxsim"], DATASETS, n_boot=n_boot
            )
            cmp_max["pooled_discordant"] = {
                "fixed": fix_m,
                "broken": brk_m,
                "net": fix_m - brk_m,
                "mcnemar_p": round(mcnemar_exact(fix_m, brk_m), 4),
            }
            bb_out["all_4_datasets_vs_maxsim0"][p_name] = cmp_max

            # Non-TAT-DQA 3 datasets (1,280 queries, 1,070 page clusters)
            cmp_nt_bsli = stratified_page_cluster_bootstrap_compare(
                by_ds, vecs[p_name], vecs["bsli"], NON_TAT_DATASETS, n_boot=n_boot
            )
            cmp_nt_bsli["pooled_discordant"] = {
                "fixed": fix_b_nt,
                "broken": brk_b_nt,
                "net": fix_b_nt - brk_b_nt,
                "mcnemar_p": round(mcnemar_exact(fix_b_nt, brk_b_nt), 4),
            }
            bb_out["non_tatdqa_3_datasets_vs_bsli0"][p_name] = cmp_nt_bsli

            cmp_nt_max = stratified_page_cluster_bootstrap_compare(
                by_ds, vecs[p_name], vecs["maxsim"], NON_TAT_DATASETS, n_boot=n_boot
            )
            cmp_nt_max["pooled_discordant"] = {
                "fixed": fix_m_nt,
                "broken": brk_m_nt,
                "net": fix_m_nt - brk_m_nt,
                "mcnemar_p": round(mcnemar_exact(fix_m_nt, brk_m_nt), 4),
            }
            bb_out["non_tatdqa_3_datasets_vs_maxsim0"][p_name] = cmp_nt_max

            if p_name in GATES:
                k = f"{bb}::{p_name}"
                f0_bsli_mac_raw[k] = cmp_bsli["stratified_macro"]["p_cluster_z_raw"]
                f0_bsli_mic_raw[k] = cmp_bsli["stratified_micro"]["p_cluster_z_raw"]
                f0_maxsim_mac_raw[k] = cmp_max["stratified_macro"]["p_cluster_z_raw"]
                f0_maxsim_mic_raw[k] = cmp_max["stratified_micro"]["p_cluster_z_raw"]
                f0_nontat_bsli_mac_raw[k] = cmp_nt_bsli["stratified_macro"]["p_cluster_z_raw"]
                f0_nontat_bsli_mic_raw[k] = cmp_nt_bsli["stratified_micro"]["p_cluster_z_raw"]
                f0_nontat_maxsim_mac_raw[k] = cmp_nt_max["stratified_macro"]["p_cluster_z_raw"]
                f0_nontat_maxsim_mic_raw[k] = cmp_nt_max["stratified_micro"]["p_cluster_z_raw"]

        res[bb] = bb_out

    res["holm_families_vs_never_verify_m6"] = {
        "F0a_all4_gates_vs_bsli0_macro": {
            "raw_p": {k: round(v, 4) for k, v in f0_bsli_mac_raw.items()},
            "holm_p_m6": holm_bonferroni(f0_bsli_mac_raw),
        },
        "F0a_all4_gates_vs_bsli0_micro": {
            "raw_p": {k: round(v, 4) for k, v in f0_bsli_mic_raw.items()},
            "holm_p_m6": holm_bonferroni(f0_bsli_mic_raw),
        },
        "F0b_all4_gates_vs_maxsim0_macro": {
            "raw_p": {k: round(v, 4) for k, v in f0_maxsim_mac_raw.items()},
            "holm_p_m6": holm_bonferroni(f0_maxsim_mac_raw),
        },
        "F0b_all4_gates_vs_maxsim0_micro": {
            "raw_p": {k: round(v, 4) for k, v in f0_maxsim_mic_raw.items()},
            "holm_p_m6": holm_bonferroni(f0_maxsim_mic_raw),
        },
        "exploratory_non_tatdqa_3sets_gates_vs_bsli0_macro": {
            "raw_p": {k: round(v, 4) for k, v in f0_nontat_bsli_mac_raw.items()},
            "holm_p_m6": holm_bonferroni(f0_nontat_bsli_mac_raw),
        },
        "exploratory_non_tatdqa_3sets_gates_vs_bsli0_micro": {
            "raw_p": {k: round(v, 4) for k, v in f0_nontat_bsli_mic_raw.items()},
            "holm_p_m6": holm_bonferroni(f0_nontat_bsli_mic_raw),
        },
        "exploratory_non_tatdqa_3sets_gates_vs_maxsim0_macro": {
            "raw_p": {k: round(v, 4) for k, v in f0_nontat_maxsim_mac_raw.items()},
            "holm_p_m6": holm_bonferroni(f0_nontat_maxsim_mac_raw),
        },
        "exploratory_non_tatdqa_3sets_gates_vs_maxsim0_micro": {
            "raw_p": {k: round(v, 4) for k, v in f0_nontat_maxsim_mic_raw.items()},
            "holm_p_m6": holm_bonferroni(f0_nontat_maxsim_mic_raw),
        },
    }
    return res


def main() -> None:
    j_root = Path(__file__).resolve().parent
    recs_2b = load_backbone_records(j_root / "results" / "full_2943", "colqwen2")
    recs_3b = load_backbone_records(j_root / "results" / "full_2943_3b", "colqwen25")

    payload = {
        "replay_methodology": (
            "Offline Policy Replay over Pre-Scored Full-Dataset Outputs: Stage-2 VLM log-odds (Full-Page and "
            "Full-Page + Spatial-ROI) were computed and logged for 100% of the 2,943 queries per backbone on "
            "Tesla T4 (torch.float16 forward / float32 scoring). All gating policies, threshold sweeps, and "
            "0%-100% fractional budget curves are evaluated deterministically via offline replay on these "
            "identical per-query score logs."
        ),
        "never_verify_paired_audit_fp": compute_never_verify_paired_audit(recs_2b, recs_3b, eta=0.75, n_boot=10000),
        "fractional_budget_curves_fp": {
            "ColQwen2-2B": compute_fractional_budget_curves(recs_2b, mode_tag="fp"),
            "ColQwen2.5-3B": compute_fractional_budget_curves(recs_3b, mode_tag="fp"),
        },
        "eta_threshold_sweeps_fp": {
            "ColQwen2-2B": compute_eta_threshold_sweep(recs_2b, mode_tag="fp"),
            "ColQwen2.5-3B": compute_eta_threshold_sweep(recs_3b, mode_tag="fp"),
        },
    }

    out_p = j_root / "audit_outputs" / "round2_offline_replay_and_never_verify_audit.json"
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED_ROUND2_REPLAY_AUDIT: {out_p}")


if __name__ == "__main__":
    main()
