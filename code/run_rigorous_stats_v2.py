# -*- coding: utf-8 -*-
r"""
终版修订统计审计脚本 (v2)：
  1. 删除全部“独立留出集”划分（经核查 ViDoRe 四库仅提供 test 集且早期探索已接触全库或已观测旧版四库结果，无真正事前隔离留出集）。
  2. 按数据集分层（Dataset-Stratified）执行 1,341 个唯一文档页簇（500 + 271 + 70 + 500）的整群配对 Bootstrap (B=10,000)，
     同时输出【四库等权宏平均 (Stratified Macro-Average)】与【四库合并微平均 (Stratified Micro-Average)】及【单库】的聚类标准误、95% CI 与双侧 p 值。
  3. 完整补齐原始 MaxSim 分差门控 (Raw MaxSim Margin) 对随机基线、对 100% 全量校验及门控间互比的全部统计指标（含随机基线的 NDCG@5 均值±标准差）。
  4. 统一定义预注册式 Holm-Bonferroni 多重比较校正检验族 (F1-F6)，显式输出 6 项双基座宏平均校正结果、6 项微平均校正结果、
     单库 (m=4 与联合 m=12) 校正结果、门控两两互比 (m=3 与双基座 m=6) 校正结果、局部图 vs 整页 (m=6 与 m=8) 校正结果。
  5. 明确将 M=10,000 随机种子无偏 Monte Carlo 检验 p_MC = (r+1)/(M+1) 限定为“当前固定测试集上的条件随机触发比较”。
  6. 严格区分“阶段二校验调用次数/触发比例”与“单次实测阶段耗时/视觉词元数”，绝不将触发比例线性换算为端到端墙钟耗时。

完全只读访问 *_per_query_all_scores.jsonl 与原始 results/table1_main_retrieval.csv，不改动任何原始文件。
"""

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.s2_mrag_journal import zscore_1d

DATASETS = [
    "docvqa_test_subsampled",
    "tatdqa_test",
    "tabfquad_test_subsampled",
    "arxivqa_test_subsampled",
]

GATES = ["bsli_margin", "raw_margin", "entropy"]


def mcnemar_exact(win_a: int, win_b: int) -> float:
    n = win_a + win_b
    if n == 0:
        return 1.0
    k_min = min(win_a, win_b)
    tail = sum(math.comb(n, k) * (0.5 ** n) for k in range(k_min + 1))
    return min(1.0, 2.0 * tail)


def holm_bonferroni(p_dict: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni 逐步递减 FWER 校正（返回 4 位小数及高精度浮点）"""
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for rank_0, (k, p_raw) in enumerate(items):
        p_corr = min(1.0, float(p_raw) * (m - rank_0))
        running_max = max(running_max, p_corr)
        adj[k] = round(running_max, 4)
    return adj


def _ndcg5_from_ordered_top5(ordered_top5: List[int], gt_doc: int) -> float:
    if gt_doc in ordered_top5:
        rank_1based = ordered_top5.index(gt_doc) + 1
        return 1.0 / math.log2(rank_1based + 1)
    return 0.0


def summarize_boot_array(obs_diff_pp: float, boots: np.ndarray, obs_diff_queries: float | None = None) -> Dict[str, Any]:
    n_boot = int(boots.shape[0])
    ci_lo = float(np.percentile(boots, 2.5))
    ci_hi = float(np.percentile(boots, 97.5))
    le_zero = int(np.sum(boots <= 0.0))
    ge_zero = int(np.sum(boots >= 0.0))
    p_boot = min(1.0, 2.0 * min((le_zero + 1) / (n_boot + 1), (ge_zero + 1) / (n_boot + 1)))

    se_boot = float(boots.std(ddof=1))
    if se_boot > 1e-12:
        z_stat = abs(obs_diff_pp) / se_boot
        p_z = float(math.erfc(z_stat / math.sqrt(2.0)))
    elif abs(obs_diff_pp) < 1e-12:
        p_z = 1.0
    else:
        p_z = 0.0

    res: Dict[str, Any] = {
        "diff_pp": round(obs_diff_pp, 2),
        "diff_pp_raw": round(obs_diff_pp, 5),
        "se_cluster_pp": round(se_boot, 3),
        "ci95_pp": [round(ci_lo, 2), round(ci_hi, 2)],
        "p_cluster_z": round(p_z, 4),
        "p_cluster_z_raw": p_z,
        "p_cluster_boot": round(p_boot, 4),
        "p_cluster_boot_raw": p_boot,
    }
    if obs_diff_queries is not None:
        res["diff_queries"] = round(obs_diff_queries, 2)
    return res


def stratified_page_cluster_bootstrap_compare(
    by_ds_records: Dict[str, List[Dict[str, Any]]],
    by_ds_val_a: Dict[str, np.ndarray],
    by_ds_val_b: Dict[str, np.ndarray],
    datasets_list: List[str] = DATASETS,
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    对给定两个逐题结果向量 A 与 B（每个元素为 0/1 或期望概率），按数据集分层在每个数据集内部独立执行
    真实文档页 gt_doc 整群有放回重采样 (B=10,000)：
      - 单数据集 d: ΔR_d^{*(b)} = sum_{c in I_d^{*(b)}} S_{d,c} / sum_{c in I_d^{*(b)}} m_{d,c}
      - 分层宏平均: ΔR_macro^{*(b)} = (1 / |D|) * sum_{d in D} ΔR_d^{*(b)}
      - 分层合并微平均: ΔR_micro^{*(b)} = (sum_{d in D} sum_{c in I_d^{*(b)}} S_{d,c}) / (sum_{d in D} sum_{c in I_d^{*(b)}} m_{d,c})
    """
    rng = np.random.default_rng(seed)
    per_ds_boots: Dict[str, np.ndarray] = {}
    per_ds_num_sums: Dict[str, np.ndarray] = {}
    per_ds_den_cnts: Dict[str, np.ndarray] = {}
    per_ds_summary: Dict[str, Any] = {}

    obs_ds_pp: List[float] = []
    total_obs_diff_q = 0.0
    total_q = 0
    total_clusters = 0

    for ds in datasets_list:
        recs = by_ds_records[ds]
        va = by_ds_val_a[ds]
        vb = by_ds_val_b[ds]
        n_q = len(recs)
        total_q += n_q

        clusters: Dict[int, List[int]] = {}
        for idx, r in enumerate(recs):
            clusters.setdefault(int(r["gt_doc"]), []).append(idx)
        c_keys = sorted(clusters.keys())
        n_c = len(c_keys)
        total_clusters += n_c

        diffs_pp = (va - vb) * 100.0
        obs_pp = float(diffs_pp.mean())
        obs_q = float((va - vb).sum())
        obs_ds_pp.append(obs_pp)
        total_obs_diff_q += obs_q

        c_sums = np.array([diffs_pp[clusters[k]].sum() for k in c_keys], dtype=np.float64)
        c_cnts = np.array([len(clusters[k]) for k in c_keys], dtype=np.float64)

        idx_mat = rng.integers(0, n_c, size=(n_boot, n_c))
        b_sums = c_sums[idx_mat].sum(axis=1)
        b_cnts = c_cnts[idx_mat].sum(axis=1)
        b_pp = b_sums / np.maximum(b_cnts, 1.0)

        per_ds_boots[ds] = b_pp
        per_ds_num_sums[ds] = b_sums
        per_ds_den_cnts[ds] = b_cnts

        ds_stat = summarize_boot_array(obs_pp, b_pp, obs_diff_queries=obs_q)
        ds_stat["num_queries"] = n_q
        ds_stat["num_page_clusters"] = n_c
        per_ds_summary[ds] = ds_stat

    macro_obs_pp = float(np.mean(obs_ds_pp))
    macro_boots = np.mean(np.stack([per_ds_boots[ds] for ds in datasets_list], axis=0), axis=0)
    macro_summary = summarize_boot_array(macro_obs_pp, macro_boots, obs_diff_queries=None)
    macro_summary["num_datasets"] = len(datasets_list)
    macro_summary["num_queries"] = total_q
    macro_summary["num_page_clusters"] = total_clusters

    micro_obs_pp = (total_obs_diff_q / float(max(total_q, 1))) * 100.0
    micro_num = np.sum(np.stack([per_ds_num_sums[ds] for ds in datasets_list], axis=0), axis=0)
    micro_den = np.sum(np.stack([per_ds_den_cnts[ds] for ds in datasets_list], axis=0), axis=0)
    micro_boots = micro_num / np.maximum(micro_den, 1.0)
    micro_summary = summarize_boot_array(micro_obs_pp, micro_boots, obs_diff_queries=total_obs_diff_q)
    micro_summary["num_datasets"] = len(datasets_list)
    micro_summary["num_queries"] = total_q
    micro_summary["num_page_clusters"] = total_clusters

    return {
        "per_dataset": per_ds_summary,
        "stratified_macro": macro_summary,
        "stratified_micro": micro_summary,
    }


def stratified_page_cluster_gate_vs_matched_random(
    by_ds_records: Dict[str, List[Dict[str, Any]]],
    by_ds_gate_mask: Dict[str, np.ndarray],
    by_ds_pre: Dict[str, np.ndarray],
    by_ds_post: Dict[str, np.ndarray],
    datasets_list: List[str] = DATASETS,
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    门控策略相对【分层同预算随机期望】的页面聚类配对 Bootstrap (B=10,000)：
    在每一次整群重采样样本 d^{*(b)} 内，门控触发比例为 q_d^{*(b)} = sum(g_i) / N_d^{*(b)}，
    同预算随机期望在 d^{*(b)} 上的收益为 q_d^{*(b)} * mean(ΔY_i)，
    故重采样差值严格满足同预算约束：
      ΔR_d^{*(b)} = 100 * [ (sum g_i ΔY_i)/N_d^{*(b)} - (sum g_i / N_d^{*(b)}) * (sum ΔY_i / N_d^{*(b)}) ]
    """
    rng = np.random.default_rng(seed)
    per_ds_boots: Dict[str, np.ndarray] = {}
    per_ds_num_sums: Dict[str, np.ndarray] = {}
    per_ds_den_cnts: Dict[str, np.ndarray] = {}
    per_ds_summary: Dict[str, Any] = {}

    obs_ds_pp: List[float] = []
    total_obs_diff_q = 0.0
    total_q = 0
    total_clusters = 0

    for ds in datasets_list:
        recs = by_ds_records[ds]
        g = by_ds_gate_mask[ds].astype(np.float64)
        pre = by_ds_pre[ds]
        post = by_ds_post[ds]
        dy = post - pre
        n_q = len(recs)
        total_q += n_q

        clusters: Dict[int, List[int]] = {}
        for idx, r in enumerate(recs):
            clusters.setdefault(int(r["gt_doc"]), []).append(idx)
        c_keys = sorted(clusters.keys())
        n_c = len(c_keys)
        total_clusters += n_c

        q_obs = float(g.sum()) / float(n_q)
        obs_diff_q = float((g * dy).sum() - q_obs * dy.sum())
        obs_pp = (obs_diff_q / float(n_q)) * 100.0
        obs_ds_pp.append(obs_pp)
        total_obs_diff_q += obs_diff_q

        c_gdy = np.array([(g[clusters[k]] * dy[clusters[k]]).sum() for k in c_keys], dtype=np.float64)
        c_g = np.array([g[clusters[k]].sum() for k in c_keys], dtype=np.float64)
        c_dy = np.array([dy[clusters[k]].sum() for k in c_keys], dtype=np.float64)
        c_cnt = np.array([len(clusters[k]) for k in c_keys], dtype=np.float64)

        idx_mat = rng.integers(0, n_c, size=(n_boot, n_c))
        b_gdy = c_gdy[idx_mat].sum(axis=1)
        b_g = c_g[idx_mat].sum(axis=1)
        b_dy = c_dy[idx_mat].sum(axis=1)
        b_cnt = np.maximum(c_cnt[idx_mat].sum(axis=1), 1.0)

        b_diff_q = b_gdy - (b_g / b_cnt) * b_dy
        b_pp = (b_diff_q / b_cnt) * 100.0

        per_ds_boots[ds] = b_pp
        per_ds_num_sums[ds] = b_diff_q * 100.0
        per_ds_den_cnts[ds] = b_cnt

        ds_stat = summarize_boot_array(obs_pp, b_pp, obs_diff_queries=obs_diff_q)
        ds_stat["num_queries"] = n_q
        ds_stat["num_page_clusters"] = n_c
        per_ds_summary[ds] = ds_stat

    macro_obs_pp = float(np.mean(obs_ds_pp))
    macro_boots = np.mean(np.stack([per_ds_boots[ds] for ds in datasets_list], axis=0), axis=0)
    macro_summary = summarize_boot_array(macro_obs_pp, macro_boots, obs_diff_queries=None)
    macro_summary["num_datasets"] = len(datasets_list)
    macro_summary["num_queries"] = total_q
    macro_summary["num_page_clusters"] = total_clusters

    micro_obs_pp = (total_obs_diff_q / float(max(total_q, 1))) * 100.0
    micro_num = np.sum(np.stack([per_ds_num_sums[ds] for ds in datasets_list], axis=0), axis=0)
    micro_den = np.sum(np.stack([per_ds_den_cnts[ds] for ds in datasets_list], axis=0), axis=0)
    micro_boots = micro_num / np.maximum(micro_den, 1.0)
    micro_summary = summarize_boot_array(micro_obs_pp, micro_boots, obs_diff_queries=total_obs_diff_q)
    micro_summary["num_datasets"] = len(datasets_list)
    micro_summary["num_queries"] = total_q
    micro_summary["num_page_clusters"] = total_clusters

    return {
        "per_dataset": per_ds_summary,
        "stratified_macro": macro_summary,
        "stratified_micro": micro_summary,
    }


def load_backbone_records(res_dir: Path, bb_tag: str, omega: float = 0.45) -> Dict[str, List[Dict[str, Any]]]:
    by_ds: Dict[str, List[Dict[str, Any]]] = {}
    for ds in DATASETS:
        p = res_dir / f"{bb_tag}_{ds}_full_per_query_all_scores.jsonl"
        recs = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        for r in recs:
            gt = int(r["gt_doc"])
            top5_docs = [int(d) for d in r["top5_docs"]]
            base_rk = int(r["base_gt_rank"])
            r["_base_ok"] = int(r["base_top1_doc"]) == gt
            r["_base_r5_ok"] = base_rk <= 5
            r["_base_r10_ok"] = base_rk <= 10
            r["_base_ndcg5"] = (1.0 / math.log2(base_rk + 1)) if base_rk <= 5 else 0.0
            r["_base_mrr10"] = (1.0 / base_rk) if base_rk <= 10 else 0.0
            r["_pre_ok"] = int(r["bsli_top1_doc"]) == gt
            r["_r5_ok"] = gt in top5_docs
            r["_pre_ndcg5"] = _ndcg5_from_ordered_top5(top5_docs, gt)

            st1 = np.array(r["top5_bsli_scores"], dtype=np.float32)
            z1 = zscore_1d(st1)
            for tag, sf in [("fp", "vlm_fp_scores"), ("roi", "vlm_roi_scores")]:
                vsc = np.array(r[sf], dtype=np.float32)
                comb = (1.0 - omega) * z1 + omega * zscore_1d(vsc)
                ord2 = np.argsort(-comb)
                v_top5 = [top5_docs[int(idx)] for idx in ord2]
                r[f"_{tag}_ok"] = int(v_top5[0]) == gt
                r[f"_{tag}_ndcg5"] = _ndcg5_from_ordered_top5(v_top5, gt)
                r[f"_{tag}_top1_doc"] = int(v_top5[0])
        by_ds[ds] = recs
    return by_ds


def evaluate_single_backbone(
    by_ds: Dict[str, List[Dict[str, Any]]],
    eta: float = 0.75,
    num_mc_seeds: int = 10000,
    num_boot: int = 10000,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "monte_carlo_scope": (
            "Fixed-test-set conditional randomization test (M=10,000 seeds): tests only whether deterministic "
            "uncertainty gating outperforms uniform without-replacement random trigger allocation of the identical "
            "per-dataset budget B_d on the fixed 2,943-query benchmark."
        ),
        "cluster_bootstrap_scope": (
            "Dataset-stratified page-clustered paired bootstrap (B=10,000 resamples across 1,341 unique "
            "(dataset, gt_doc) page clusters: 500 + 271 + 70 + 500), resampling page clusters independently "
            "within each dataset to quantify page-level sampling uncertainty for per-dataset, equal-dataset "
            "macro-averaged, and query-pooled micro-averaged differences."
        ),
        "stage_cost_accounting": {},
        "modes": {},
    }

    # 直接实测单题分阶段耗时与视觉词元统计（严禁按触发率线性外推端到端墙钟耗时）
    cost_per_ds: Dict[str, Any] = {}
    for ds in DATASETS:
        recs = by_ds[ds]
        st1_ms = np.array([float(r["latency_ms"]["bsli_prefilter"]) for r in recs], dtype=np.float64)
        crop_ms = np.array([float(r["latency_ms"]["evidence_map_and_crop"]) for r in recs], dtype=np.float64)
        fp_ms = np.array([float(r["latency_ms"]["vlm_fullpage_5cands"]) for r in recs], dtype=np.float64)
        roi_ms = np.array([float(r["latency_ms"]["vlm_fullpage_plus_roi_5cands"]) for r in recs], dtype=np.float64)
        fp_tok = np.array([float(r["fp_visual_tokens_total5"]) for r in recs], dtype=np.float64)
        roi_tok = np.array([float(r["roi_visual_tokens_total5"]) for r in recs], dtype=np.float64)
        cost_per_ds[ds] = {
            "num_queries": len(recs),
            "stage1_bsli_ms_mean": round(float(st1_ms.mean()), 2),
            "stage1_bsli_ms_p95": round(float(np.percentile(st1_ms, 95)), 2),
            "stage2_roi_crop_ms_mean": round(float(crop_ms.mean()), 2),
            "stage2_roi_crop_ms_p95": round(float(np.percentile(crop_ms, 95)), 2),
            "stage2_vlm_fp_ms_per_verified_query_mean": round(float(fp_ms.mean()), 2),
            "stage2_vlm_fp_ms_per_verified_query_p95": round(float(np.percentile(fp_ms, 95)), 2),
            "stage2_vlm_roi_ms_per_verified_query_mean": round(float(roi_ms.mean()), 2),
            "stage2_vlm_roi_ms_per_verified_query_p95": round(float(np.percentile(roi_ms, 95)), 2),
            "fp_visual_tokens_per_verified_query_mean": round(float(fp_tok.mean()), 1),
            "roi_visual_tokens_per_verified_query_mean": round(float(roi_tok.mean()), 1),
            "roi_vs_fp_token_overhead_pct": round(float((roi_tok.mean() / fp_tok.mean() - 1.0) * 100.0), 1),
            "roi_vs_fp_vlm_time_overhead_pct": round(float((roi_ms.mean() / fp_ms.mean() - 1.0) * 100.0), 1),
        }
    out["stage_cost_accounting"] = {
        "note": "Per-verified-query synchronous stage measurements only; trigger counts are NOT extrapolated into end-to-end wall-clock latency.",
        "per_dataset": cost_per_ds,
        "macro_mean": {
            "stage1_bsli_ms": round(sum(cost_per_ds[d]["stage1_bsli_ms_mean"] for d in DATASETS) / 4.0, 2),
            "stage2_roi_crop_ms": round(sum(cost_per_ds[d]["stage2_roi_crop_ms_mean"] for d in DATASETS) / 4.0, 2),
            "stage2_vlm_fp_ms_per_verified_query": round(
                sum(cost_per_ds[d]["stage2_vlm_fp_ms_per_verified_query_mean"] for d in DATASETS) / 4.0, 2
            ),
            "stage2_vlm_roi_ms_per_verified_query": round(
                sum(cost_per_ds[d]["stage2_vlm_roi_ms_per_verified_query_mean"] for d in DATASETS) / 4.0, 2
            ),
            "fp_visual_tokens_per_verified_query": round(
                sum(cost_per_ds[d]["fp_visual_tokens_per_verified_query_mean"] for d in DATASETS) / 4.0, 1
            ),
            "roi_visual_tokens_per_verified_query": round(
                sum(cost_per_ds[d]["roi_visual_tokens_per_verified_query_mean"] for d in DATASETS) / 4.0, 1
            ),
        },
    }

    for mode_tag in ["fp", "roi"]:
        by_ds_base: Dict[str, np.ndarray] = {}
        by_ds_pre: Dict[str, np.ndarray] = {}
        by_ds_post: Dict[str, np.ndarray] = {}
        by_ds_masks: Dict[str, Dict[str, np.ndarray]] = {g: {} for g in GATES}
        by_ds_vecs: Dict[str, Dict[str, np.ndarray]] = {
            "maxsim": {},
            "never": {},
            "bsli_margin": {},
            "raw_margin": {},
            "entropy": {},
            "always": {},
        }

        per_ds_table: Dict[str, Any] = {}
        strat_pooled_rand_hits = np.zeros(num_mc_seeds, dtype=np.int32)
        strat_macro_rand_r1 = np.zeros(num_mc_seeds, dtype=np.float64)
        strat_macro_rand_ndcg5 = np.zeros(num_mc_seeds, dtype=np.float64)
        strat_pooled_rand_ndcg5_sum = np.zeros(num_mc_seeds, dtype=np.float64)

        for ds_idx, ds in enumerate(DATASETS):
            recs = by_ds[ds]
            n = len(recs)
            base_v = np.array([1.0 if r["_base_ok"] else 0.0 for r in recs], dtype=np.float64)
            pre_v = np.array([1.0 if r["_pre_ok"] else 0.0 for r in recs], dtype=np.float64)
            post_v = np.array([1.0 if r[f"_{mode_tag}_ok"] else 0.0 for r in recs], dtype=np.float64)
            pre_ndcg = np.array([float(r["_pre_ndcg5"]) for r in recs], dtype=np.float64)
            post_ndcg = np.array([float(r[f"_{mode_tag}_ndcg5"]) for r in recs], dtype=np.float64)
            r5_hits = sum(1 for r in recs if r["_r5_ok"])

            by_ds_base[ds] = base_v
            by_ds_pre[ds] = pre_v
            by_ds_post[ds] = post_v
            by_ds_vecs["maxsim"][ds] = base_v
            by_ds_vecs["never"][ds] = pre_v
            by_ds_vecs["always"][ds] = post_v

            margins = np.array([float(r["margin_12"]) for r in recs], dtype=np.float64)
            raw_m = np.array([float(r["raw_maxsim_margin_12"]) for r in recs], dtype=np.float64)
            ents = np.array([float(r["top5_entropy"]) for r in recs], dtype=np.float64)

            m_mask = margins < eta
            b = int(m_mask.sum())
            rm_mask = np.zeros(n, dtype=bool)
            e_mask = np.zeros(n, dtype=bool)
            if b > 0:
                rm_mask[np.argsort(raw_m)[:b]] = True
                e_mask[np.argsort(-ents)[:b]] = True

            by_ds_masks["bsli_margin"][ds] = m_mask
            by_ds_masks["raw_margin"][ds] = rm_mask
            by_ds_masks["entropy"][ds] = e_mask

            by_ds_vecs["bsli_margin"][ds] = np.where(m_mask, post_v, pre_v)
            by_ds_vecs["raw_margin"][ds] = np.where(rm_mask, post_v, pre_v)
            by_ds_vecs["entropy"][ds] = np.where(e_mask, post_v, pre_v)

            # Fixed-set 10,000-seed conditional Monte Carlo SRS without replacement
            delta_hit = (post_v - pre_v).astype(np.int32)
            delta_ndcg = post_ndcg - pre_ndcg
            base_pre_hits = int(pre_v.sum())
            base_pre_ndcg_sum = float(pre_ndcg.sum())

            ds_rand_hits = np.full(num_mc_seeds, base_pre_hits, dtype=np.int32)
            ds_rand_ndcg_sum = np.full(num_mc_seeds, base_pre_ndcg_sum, dtype=np.float64)
            if 0 < b < n:
                rng = np.random.default_rng(100000 + ds_idx)
                for s in range(num_mc_seeds):
                    chosen = rng.choice(n, size=b, replace=False)
                    ds_rand_hits[s] += int(delta_hit[chosen].sum())
                    ds_rand_ndcg_sum[s] += float(delta_ndcg[chosen].sum())
            elif b >= n:
                ds_rand_hits[:] = int(post_v.sum())
                ds_rand_ndcg_sum[:] = float(post_ndcg.sum())

            strat_pooled_rand_hits += ds_rand_hits
            strat_macro_rand_r1 += (ds_rand_hits / float(n)) * 100.0 / 4.0
            strat_macro_rand_ndcg5 += (ds_rand_ndcg_sum / float(n)) * 100.0 / 4.0
            strat_pooled_rand_ndcg5_sum += ds_rand_ndcg_sum

            def _policy_row(vec: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
                hits = int(vec.sum())
                ndcg_val = float(np.where(mask, post_ndcg, pre_ndcg).mean() * 100.0)
                fixed = int(np.sum((pre_v == 0) & (vec == 1)))
                broken = int(np.sum((pre_v == 1) & (vec == 0)))
                return {
                    "triggered_queries": int(mask.sum()),
                    "trigger_rate_pct": round(int(mask.sum()) / float(n) * 100.0, 2),
                    "trigger_rate_raw": int(mask.sum()) / float(n) * 100.0,
                    "hits_r1": hits,
                    "r1_pct": round(hits / float(n) * 100.0, 2),
                    "r1_raw": hits / float(n) * 100.0,
                    "ndcg5_pct": round(ndcg_val, 2),
                    "ndcg5_raw": ndcg_val,
                    "r5_pct": round(r5_hits / float(n) * 100.0, 2),
                    "r5_raw": r5_hits / float(n) * 100.0,
                    "fixed_vs_bsli": fixed,
                    "broken_vs_bsli": broken,
                    "net_vs_bsli": fixed - broken,
                    "net_vs_maxsim": hits - int(base_v.sum()),
                    "mcnemar_p_vs_bsli": round(mcnemar_exact(fixed, broken), 4),
                }

            ds_entry: Dict[str, Any] = {
                "n_queries": n,
                "n_unique_page_clusters": len(set(int(r["gt_doc"]) for r in recs)),
                "queries_per_page": round(n / float(len(set(int(r["gt_doc"]) for r in recs))), 2),
                "budget_queries": b,
                "budget_rate_pct": round(b / float(n) * 100.0, 2),
                "maxsim_baseline": {
                    "hits_r1": int(base_v.sum()),
                    "r1_pct": round(int(base_v.sum()) / float(n) * 100.0, 2),
                    "r1_raw": int(base_v.sum()) / float(n) * 100.0,
                    "ndcg5_pct": round(sum(float(r["_base_ndcg5"]) for r in recs) / float(n) * 100.0, 2),
                    "ndcg5_raw": sum(float(r["_base_ndcg5"]) for r in recs) / float(n) * 100.0,
                    "r5_pct": round(sum(1 for r in recs if r["_base_r5_ok"]) / float(n) * 100.0, 2),
                    "r5_raw": sum(1 for r in recs if r["_base_r5_ok"]) / float(n) * 100.0,
                    "r10_pct": round(sum(1 for r in recs if r["_base_r10_ok"]) / float(n) * 100.0, 2),
                    "r10_raw": sum(1 for r in recs if r["_base_r10_ok"]) / float(n) * 100.0,
                    "mrr10_pct": round(sum(float(r["_base_mrr10"]) for r in recs) / float(n) * 100.0, 2),
                    "mrr10_raw": sum(float(r["_base_mrr10"]) for r in recs) / float(n) * 100.0,
                },
                "never_verify_bsli": _policy_row(pre_v, np.zeros(n, dtype=bool)),
                "equal_budget_random_10000mc": {
                    "triggered_queries": b,
                    "trigger_rate_pct": round(b / float(n) * 100.0, 2),
                    "hits_mean": round(float(ds_rand_hits.mean()), 2),
                    "hits_std": round(float(ds_rand_hits.std(ddof=1)), 2),
                    "r1_mean_pct": round(float(ds_rand_hits.mean() / float(n) * 100.0), 2),
                    "r1_std_pct": round(float(ds_rand_hits.std(ddof=1) / float(n) * 100.0), 2),
                    "ndcg5_mean_pct": round(float(ds_rand_ndcg_sum.mean() / float(n) * 100.0), 2),
                    "ndcg5_std_pct": round(float(ds_rand_ndcg_sum.std(ddof=1) / float(n) * 100.0), 2),
                },
                "bsli_margin": _policy_row(by_ds_vecs["bsli_margin"][ds], m_mask),
                "raw_margin": _policy_row(by_ds_vecs["raw_margin"][ds], rm_mask),
                "entropy": _policy_row(by_ds_vecs["entropy"][ds], e_mask),
                "always_verify_100pct": _policy_row(post_v, np.ones(n, dtype=bool)),
            }

            # Fixed-set MC counts for ALL 3 uncertainty gates on dataset ds
            for g_name in GATES:
                h_g = ds_entry[g_name]["hits_r1"]
                r_ge = int(np.sum(ds_rand_hits >= h_g))
                p_mc = (r_ge + 1) / float(num_mc_seeds + 1)
                ds_entry[g_name]["mc_r_ge_random"] = r_ge
                ds_entry[g_name]["mc_p_vs_random"] = round(p_mc, 4)
                ds_entry[g_name]["mc_p_vs_random_raw"] = p_mc

            per_ds_table[ds] = ds_entry

        # Aggregate Macro & Micro summaries
        total_q = sum(per_ds_table[d]["n_queries"] for d in DATASETS)
        total_b = sum(per_ds_table[d]["budget_queries"] for d in DATASETS)
        macro_trig_pct = sum(per_ds_table[d]["never_verify_bsli"]["trigger_rate_raw"] for d in DATASETS) / 4.0
        macro_gate_trig_pct = sum(per_ds_table[d]["bsli_margin"]["trigger_rate_raw"] for d in DATASETS) / 4.0

        agg_policies: Dict[str, Any] = {
            "maxsim_baseline": {
                "macro_r1_pct": round(sum(per_ds_table[d]["maxsim_baseline"]["r1_raw"] for d in DATASETS) / 4.0, 2),
                "macro_ndcg5_pct": round(
                    sum(per_ds_table[d]["maxsim_baseline"]["ndcg5_raw"] for d in DATASETS) / 4.0, 2
                ),
                "macro_r5_pct": round(sum(per_ds_table[d]["maxsim_baseline"]["r5_raw"] for d in DATASETS) / 4.0, 2),
                "macro_r10_pct": round(sum(per_ds_table[d]["maxsim_baseline"]["r10_raw"] for d in DATASETS) / 4.0, 2),
                "macro_mrr10_pct": round(
                    sum(per_ds_table[d]["maxsim_baseline"]["mrr10_raw"] for d in DATASETS) / 4.0, 2
                ),
                "micro_hits_r1": sum(per_ds_table[d]["maxsim_baseline"]["hits_r1"] for d in DATASETS),
                "micro_r1_pct": round(
                    sum(per_ds_table[d]["maxsim_baseline"]["hits_r1"] for d in DATASETS) / float(total_q) * 100.0, 2
                ),
                "micro_ndcg5_pct": round(
                    sum(
                        per_ds_table[d]["maxsim_baseline"]["ndcg5_raw"] * per_ds_table[d]["n_queries"]
                        for d in DATASETS
                    )
                    / float(total_q),
                    2,
                ),
            },
            "equal_budget_random_10000mc": {
                "total_triggered_queries": total_b,
                "macro_trigger_rate_pct": round(macro_gate_trig_pct, 2),
                "micro_trigger_rate_pct": round(total_b / float(total_q) * 100.0, 2),
                "macro_r1_mean_pct": round(float(strat_macro_rand_r1.mean()), 2),
                "macro_r1_std_pct": round(float(strat_macro_rand_r1.std(ddof=1)), 2),
                "macro_ndcg5_mean_pct": round(float(strat_macro_rand_ndcg5.mean()), 2),
                "macro_ndcg5_std_pct": round(float(strat_macro_rand_ndcg5.std(ddof=1)), 2),
                "micro_hits_mean": round(float(strat_pooled_rand_hits.mean()), 2),
                "micro_hits_std": round(float(strat_pooled_rand_hits.std(ddof=1)), 2),
                "micro_r1_mean_pct": round(float(strat_pooled_rand_hits.mean() / float(total_q) * 100.0), 2),
                "micro_r1_std_pct": round(float(strat_pooled_rand_hits.std(ddof=1) / float(total_q) * 100.0), 2),
                "micro_ndcg5_mean_pct": round(float(strat_pooled_rand_ndcg5_sum.mean() / float(total_q) * 100.0), 2),
                "micro_ndcg5_std_pct": round(
                    float(strat_pooled_rand_ndcg5_sum.std(ddof=1) / float(total_q) * 100.0), 2
                ),
            },
        }

        for p_key in ["never_verify_bsli", "bsli_margin", "raw_margin", "entropy", "always_verify_100pct"]:
            mac_r1_raw = sum(per_ds_table[d][p_key]["r1_raw"] for d in DATASETS) / 4.0
            mac_ndcg_raw = sum(per_ds_table[d][p_key]["ndcg5_raw"] for d in DATASETS) / 4.0
            mac_trig_raw = sum(per_ds_table[d][p_key]["trigger_rate_raw"] for d in DATASETS) / 4.0
            mic_hits = sum(per_ds_table[d][p_key]["hits_r1"] for d in DATASETS)
            mic_trig = sum(per_ds_table[d][p_key]["triggered_queries"] for d in DATASETS)
            mic_ndcg_raw = (
                sum(per_ds_table[d][p_key]["ndcg5_raw"] * per_ds_table[d]["n_queries"] for d in DATASETS)
                / float(total_q)
            )
            fixed_tot = sum(per_ds_table[d][p_key]["fixed_vs_bsli"] for d in DATASETS)
            broken_tot = sum(per_ds_table[d][p_key]["broken_vs_bsli"] for d in DATASETS)

            entry_p: Dict[str, Any] = {
                "total_triggered_queries": mic_trig,
                "macro_trigger_rate_pct": round(mac_trig_raw, 2),
                "micro_trigger_rate_pct": round(mic_trig / float(total_q) * 100.0, 2),
                "verifier_calls_saved_vs_100pct_queries": total_q - mic_trig,
                "verifier_calls_saved_micro_pct": round((1.0 - mic_trig / float(total_q)) * 100.0, 2),
                "verifier_calls_saved_macro_pct": round(100.0 - mac_trig_raw, 2),
                "macro_r1_pct": round(mac_r1_raw, 2),
                "macro_r1_raw": mac_r1_raw,
                "macro_ndcg5_pct": round(mac_ndcg_raw, 2),
                "micro_hits_r1": mic_hits,
                "micro_r1_pct": round(mic_hits / float(total_q) * 100.0, 2),
                "micro_ndcg5_pct": round(mic_ndcg_raw, 2),
                "fixed_vs_bsli": fixed_tot,
                "broken_vs_bsli": broken_tot,
                "net_vs_bsli": fixed_tot - broken_tot,
                "net_vs_maxsim": mic_hits - agg_policies["maxsim_baseline"]["micro_hits_r1"],
            }

            if p_key in GATES:
                # 精确使用未四舍五入浮点值比较 (-1e-12 容差防止有理数浮点误差)
                r_mac = int(np.sum(strat_macro_rand_r1 >= (mac_r1_raw - 1e-12)))
                p_mac = (r_mac + 1) / float(num_mc_seeds + 1)
                r_mic = int(np.sum(strat_pooled_rand_hits >= mic_hits))
                p_mic = (r_mic + 1) / float(num_mc_seeds + 1)
                entry_p["mc_macro_r_ge_random"] = r_mac
                entry_p["mc_macro_p_vs_random"] = round(p_mac, 4)
                entry_p["mc_macro_p_vs_random_raw"] = p_mac
                entry_p["mc_micro_r_ge_random"] = r_mic
                entry_p["mc_micro_p_vs_random"] = round(p_mic, 4)
                entry_p["mc_micro_p_vs_random_raw"] = p_mic

            agg_policies[p_key] = entry_p

        # Dataset-Stratified Page-Clustered Paired Bootstrap (B=10,000, 1,341 clusters)
        strat_cluster: Dict[str, Any] = {
            "gates_vs_matched_random": {
                g: stratified_page_cluster_gate_vs_matched_random(
                    by_ds, by_ds_masks[g], by_ds_pre, by_ds_post, DATASETS, n_boot=num_boot
                )
                for g in GATES
            },
            "gates_vs_always100": {
                g: stratified_page_cluster_bootstrap_compare(
                    by_ds, by_ds_vecs[g], by_ds_vecs["always"], DATASETS, n_boot=num_boot
                )
                for g in GATES
            },
            "gates_vs_never0_bsli": {
                g: stratified_page_cluster_bootstrap_compare(
                    by_ds, by_ds_vecs[g], by_ds_vecs["never"], DATASETS, n_boot=num_boot
                )
                for g in GATES
            },
            "gates_vs_maxsim": {
                g: stratified_page_cluster_bootstrap_compare(
                    by_ds, by_ds_vecs[g], by_ds_vecs["maxsim"], DATASETS, n_boot=num_boot
                )
                for g in GATES
            },
            "always100_vs_never0_bsli": stratified_page_cluster_bootstrap_compare(
                by_ds, by_ds_vecs["always"], by_ds_vecs["never"], DATASETS, n_boot=num_boot
            ),
            "bsli_vs_maxsim": stratified_page_cluster_bootstrap_compare(
                by_ds, by_ds_vecs["never"], by_ds_vecs["maxsim"], DATASETS, n_boot=num_boot
            ),
            "pairwise_gates": {
                "entropy_vs_bsli_margin": stratified_page_cluster_bootstrap_compare(
                    by_ds, by_ds_vecs["entropy"], by_ds_vecs["bsli_margin"], DATASETS, n_boot=num_boot
                ),
                "bsli_margin_vs_raw_margin": stratified_page_cluster_bootstrap_compare(
                    by_ds, by_ds_vecs["bsli_margin"], by_ds_vecs["raw_margin"], DATASETS, n_boot=num_boot
                ),
                "entropy_vs_raw_margin": stratified_page_cluster_bootstrap_compare(
                    by_ds, by_ds_vecs["entropy"], by_ds_vecs["raw_margin"], DATASETS, n_boot=num_boot
                ),
            },
            "non_tatdqa_3datasets_pairwise_gates": {
                "entropy_vs_bsli_margin": stratified_page_cluster_bootstrap_compare(
                    by_ds,
                    by_ds_vecs["entropy"],
                    by_ds_vecs["bsli_margin"],
                    ["docvqa_test_subsampled", "tabfquad_test_subsampled", "arxivqa_test_subsampled"],
                    n_boot=num_boot,
                ),
            },
        }

        out["modes"][mode_tag] = {
            "per_dataset": per_ds_table,
            "aggregate_policies": agg_policies,
            "stratified_page_cluster_bootstrap": strat_cluster,
        }

    # Direct paired Visual-Granularity Ablation: Spatial-ROI minus Full-Page (Stratified Macro & Micro)
    roi_minus_fp: Dict[str, Any] = {}
    for p_name in ["bsli_margin", "raw_margin", "entropy", "always_100pct"]:
        by_ds_fp_v: Dict[str, np.ndarray] = {}
        by_ds_roi_v: Dict[str, np.ndarray] = {}
        discordant_per_ds: Dict[str, Any] = {}
        tot_w_roi, tot_w_fp = 0, 0
        for ds in DATASETS:
            recs = by_ds[ds]
            n = len(recs)
            pre = np.array([1.0 if r["_pre_ok"] else 0.0 for r in recs], dtype=np.float64)
            fp = np.array([1.0 if r["_fp_ok"] else 0.0 for r in recs], dtype=np.float64)
            roi = np.array([1.0 if r["_roi_ok"] else 0.0 for r in recs], dtype=np.float64)
            margins = np.array([float(r["margin_12"]) for r in recs], dtype=np.float64)
            raw_m = np.array([float(r["raw_maxsim_margin_12"]) for r in recs], dtype=np.float64)
            ents = np.array([float(r["top5_entropy"]) for r in recs], dtype=np.float64)

            m_mask = margins < eta
            b = int(m_mask.sum())
            if p_name == "bsli_margin":
                mask = m_mask
            elif p_name == "raw_margin":
                mask = np.zeros(n, dtype=bool)
                if b > 0:
                    mask[np.argsort(raw_m)[:b]] = True
            elif p_name == "entropy":
                mask = np.zeros(n, dtype=bool)
                if b > 0:
                    mask[np.argsort(-ents)[:b]] = True
            else:
                mask = np.ones(n, dtype=bool)

            v_fp = np.where(mask, fp, pre)
            v_roi = np.where(mask, roi, pre)
            by_ds_fp_v[ds] = v_fp
            by_ds_roi_v[ds] = v_roi
            w_roi = int(np.sum((v_roi == 1) & (v_fp == 0)))
            w_fp = int(np.sum((v_fp == 1) & (v_roi == 0)))
            tot_w_roi += w_roi
            tot_w_fp += w_fp
            discordant_per_ds[ds] = {
                "fp_hits": int(v_fp.sum()),
                "roi_hits": int(v_roi.sum()),
                "roi_minus_fp_queries": int(v_roi.sum() - v_fp.sum()),
                "roi_win_fp_lose": w_roi,
                "fp_win_roi_lose": w_fp,
                "mcnemar_p": round(mcnemar_exact(w_roi, w_fp), 4),
            }

        strat_cmp = stratified_page_cluster_bootstrap_compare(by_ds, by_ds_roi_v, by_ds_fp_v, DATASETS, n_boot=num_boot)
        roi_minus_fp[p_name] = {
            "discordant_counts_per_dataset": discordant_per_ds,
            "pooled_discordant": {
                "roi_win_fp_lose": tot_w_roi,
                "fp_win_roi_lose": tot_w_fp,
                "net_queries": tot_w_roi - tot_w_fp,
                "mcnemar_p": round(mcnemar_exact(tot_w_roi, tot_w_fp), 4),
            },
            "stratified_page_cluster": strat_cmp,
        }
    out["visual_granularity_roi_minus_fullpage"] = roi_minus_fp
    return out


def build_unified_holm_families(stats_2b: Dict[str, Any], stats_3b: Dict[str, Any]) -> Dict[str, Any]:
    """
    统一构造并输出全部预定义 Holm-Bonferroni 检验族 (F1-F6)，消除任何跨表不一致：
      - F1: 双基座 × 3 种门控 宏平均 R@1 对随机基线 (m = 6)，分别给出固定测试集条件 MC p_MC 与分层页面聚类 p_cluster_z 校正结果
      - F2: 双基座 × 3 种门控 合并微平均 R@1 对随机基线 (m = 6)，分别给出 p_MC 与分层页面聚类 p_cluster_z 校正结果
      - F3: 双基座 × 3 种门控 对 100% 全量校验 (m = 6)，分别给出分层宏平均与分层微平均 p_cluster_z 校正结果
      - F4: 单基座内各门控分数据集对随机基线：既给出按门控的 4 数据集族 (m = 4)，也给出单基座 4×3 联合族 (m = 12)
      - F5: 门控信号两两配对比较：既给出单基座内 3 对族 (m = 3)，也给出双基座 2×3 联合族 (m = 6)（宏平均与微平均均给）
      - F6: 局部图减去整页 (Spatial-ROI minus Full-Page)：双基座 × 3 选择性门控 (m = 6) 及含 100% 全量的 (m = 8)（宏平均与微平均均给）
    """
    bb_map = {"2B": stats_2b, "3B": stats_3b}
    unified: Dict[str, Any] = {}

    for mode_tag in ["fp", "roi"]:
        f1_mc_raw, f1_cl_raw = {}, {}
        f2_mc_raw, f2_cl_raw = {}, {}
        f3_mac_raw, f3_mic_raw = {}, {}
        f5_mac_6_raw, f5_mic_6_raw = {}, {}
        f5_within_3: Dict[str, Any] = {}
        f4_per_bb: Dict[str, Any] = {}

        for bb_name, st in bb_map.items():
            m_obj = st["modes"][mode_tag]
            agg = m_obj["aggregate_policies"]
            cl = m_obj["stratified_page_cluster_bootstrap"]

            for g in GATES:
                key = f"{bb_name}::{g}"
                f1_mc_raw[key] = agg[g]["mc_macro_p_vs_random_raw"]
                f1_cl_raw[key] = cl["gates_vs_matched_random"][g]["stratified_macro"]["p_cluster_z_raw"]

                f2_mc_raw[key] = agg[g]["mc_micro_p_vs_random_raw"]
                f2_cl_raw[key] = cl["gates_vs_matched_random"][g]["stratified_micro"]["p_cluster_z_raw"]

                f3_mac_raw[key] = cl["gates_vs_always100"][g]["stratified_macro"]["p_cluster_z_raw"]
                f3_mic_raw[key] = cl["gates_vs_always100"][g]["stratified_micro"]["p_cluster_z_raw"]

            # F4: per-dataset (m=4 per gate, and joint m=12 across 4 datasets x 3 gates)
            per_gate_m4_mc, per_gate_m4_cl = {}, {}
            joint_m12_mc_raw, joint_m12_cl_raw = {}, {}
            for g in GATES:
                g_mc = {d: m_obj["per_dataset"][d][g]["mc_p_vs_random_raw"] for d in DATASETS}
                g_cl = {
                    d: cl["gates_vs_matched_random"][g]["per_dataset"][d]["p_cluster_z_raw"] for d in DATASETS
                }
                per_gate_m4_mc[g] = {
                    "raw_p": {k: round(v, 4) for k, v in g_mc.items()},
                    "holm_p_m4": holm_bonferroni(g_mc),
                }
                per_gate_m4_cl[g] = {
                    "raw_p": {k: round(v, 4) for k, v in g_cl.items()},
                    "holm_p_m4": holm_bonferroni(g_cl),
                }
                for d in DATASETS:
                    joint_m12_mc_raw[f"{g}::{d}"] = g_mc[d]
                    joint_m12_cl_raw[f"{g}::{d}"] = g_cl[d]

            f4_per_bb[bb_name] = {
                "per_gate_4datasets_m4_mc": per_gate_m4_mc,
                "per_gate_4datasets_m4_cluster": per_gate_m4_cl,
                "joint_12tests_4datasets_x_3gates_mc": {
                    "raw_p": {k: round(v, 4) for k, v in joint_m12_mc_raw.items()},
                    "holm_p_m12": holm_bonferroni(joint_m12_mc_raw),
                },
                "joint_12tests_4datasets_x_3gates_cluster": {
                    "raw_p": {k: round(v, 4) for k, v in joint_m12_cl_raw.items()},
                    "holm_p_m12": holm_bonferroni(joint_m12_cl_raw),
                },
            }

            # F5: 3 pairwise gate comparisons
            pw_mac_3, pw_mic_3 = {}, {}
            for pw_key, pw_val in cl["pairwise_gates"].items():
                pw_mac_3[pw_key] = pw_val["stratified_macro"]["p_cluster_z_raw"]
                pw_mic_3[pw_key] = pw_val["stratified_micro"]["p_cluster_z_raw"]
                f5_mac_6_raw[f"{bb_name}::{pw_key}"] = pw_val["stratified_macro"]["p_cluster_z_raw"]
                f5_mic_6_raw[f"{bb_name}::{pw_key}"] = pw_val["stratified_micro"]["p_cluster_z_raw"]

            f5_within_3[bb_name] = {
                "stratified_macro_m3": {
                    "raw_p": {k: round(v, 4) for k, v in pw_mac_3.items()},
                    "holm_p_m3": holm_bonferroni(pw_mac_3),
                },
                "stratified_micro_m3": {
                    "raw_p": {k: round(v, 4) for k, v in pw_mic_3.items()},
                    "holm_p_m3": holm_bonferroni(pw_mic_3),
                },
            }

        unified[mode_tag] = {
            "F1_macro_gates_vs_random_m6": {
                "fixed_set_mc": {
                    "raw_p": {k: round(v, 4) for k, v in f1_mc_raw.items()},
                    "holm_p_m6": holm_bonferroni(f1_mc_raw),
                },
                "stratified_page_cluster": {
                    "raw_p": {k: round(v, 4) for k, v in f1_cl_raw.items()},
                    "holm_p_m6": holm_bonferroni(f1_cl_raw),
                },
            },
            "F2_micro_gates_vs_random_m6": {
                "fixed_set_mc": {
                    "raw_p": {k: round(v, 4) for k, v in f2_mc_raw.items()},
                    "holm_p_m6": holm_bonferroni(f2_mc_raw),
                },
                "stratified_page_cluster": {
                    "raw_p": {k: round(v, 4) for k, v in f2_cl_raw.items()},
                    "holm_p_m6": holm_bonferroni(f2_cl_raw),
                },
            },
            "F3_selective_gates_vs_always100_m6": {
                "stratified_macro_page_cluster": {
                    "raw_p": {k: round(v, 4) for k, v in f3_mac_raw.items()},
                    "holm_p_m6": holm_bonferroni(f3_mac_raw),
                },
                "stratified_micro_page_cluster": {
                    "raw_p": {k: round(v, 4) for k, v in f3_mic_raw.items()},
                    "holm_p_m6": holm_bonferroni(f3_mic_raw),
                },
            },
            "F4_per_dataset_gates_vs_random": f4_per_bb,
            "F5_pairwise_gates_head_to_head": {
                "within_backbone_m3": f5_within_3,
                "across_backbones_m6_stratified_macro": {
                    "raw_p": {k: round(v, 4) for k, v in f5_mac_6_raw.items()},
                    "holm_p_m6": holm_bonferroni(f5_mac_6_raw),
                },
                "across_backbones_m6_stratified_micro": {
                    "raw_p": {k: round(v, 4) for k, v in f5_mic_6_raw.items()},
                    "holm_p_m6": holm_bonferroni(f5_mic_6_raw),
                },
            },
        }

    # F6: Visual-granularity ROI minus Full-Page
    f6_mac_6, f6_mic_6 = {}, {}
    f6_mac_8, f6_mic_8 = {}, {}
    for bb_name, st in bb_map.items():
        gran = st["visual_granularity_roi_minus_fullpage"]
        for p_name in ["bsli_margin", "raw_margin", "entropy", "always_100pct"]:
            key = f"{bb_name}::{p_name}"
            p_mac = gran[p_name]["stratified_page_cluster"]["stratified_macro"]["p_cluster_z_raw"]
            p_mic = gran[p_name]["stratified_page_cluster"]["stratified_micro"]["p_cluster_z_raw"]
            f6_mac_8[key] = p_mac
            f6_mic_8[key] = p_mic
            if p_name != "always_100pct":
                f6_mac_6[key] = p_mac
                f6_mic_6[key] = p_mic

    unified["F6_roi_minus_fullpage_granularity"] = {
        "selective_gates_m6_stratified_macro": {
            "raw_p": {k: round(v, 4) for k, v in f6_mac_6.items()},
            "holm_p_m6": holm_bonferroni(f6_mac_6),
        },
        "selective_gates_m6_stratified_micro": {
            "raw_p": {k: round(v, 4) for k, v in f6_mic_6.items()},
            "holm_p_m6": holm_bonferroni(f6_mic_6),
        },
        "all_policies_m8_stratified_macro": {
            "raw_p": {k: round(v, 4) for k, v in f6_mac_8.items()},
            "holm_p_m8": holm_bonferroni(f6_mac_8),
        },
        "all_policies_m8_stratified_micro": {
            "raw_p": {k: round(v, 4) for k, v in f6_mic_8.items()},
            "holm_p_m8": holm_bonferroni(f6_mic_8),
        },
    }
    return unified


def main():
    j_root = Path(__file__).resolve().parent
    dir_2b = j_root / "results" / "full_2943"
    dir_3b = j_root / "results" / "full_2943_3b"

    recs_2b = load_backbone_records(dir_2b, "colqwen2")
    recs_3b = load_backbone_records(dir_3b, "colqwen25")

    stats_2b = evaluate_single_backbone(recs_2b, eta=0.75, num_mc_seeds=10000, num_boot=10000)
    stats_3b = evaluate_single_backbone(recs_3b, eta=0.75, num_mc_seeds=10000, num_boot=10000)
    holm_families = build_unified_holm_families(stats_2b, stats_3b)

    payload = {
        "protocol_metadata": {
            "held_out_split_status": (
                "NO_INDEPENDENT_HELD_OUT_SET: All four ViDoRe benchmarks provide test splits only. "
                "Initial hyperparameters (M=20, K=5, k_p=3, k_v=32, lambda_1=0.15, lambda_2=0.18, eta=0.75, omega=0.45) "
                "were fixed during initial ColQwen2-2B prototyping after preliminary exploration on DocVQA/TAT-DQA and "
                "prior conference evaluation across all four benchmarks, then frozen without modification across all "
                "T4-FP16 equal-budget experiments on both ColQwen2-2B and ColQwen2.5-3B. All 'held-out set' terminology "
                "has been removed."
            ),
            "gpu": "NVIDIA Tesla T4 (15,360 MiB VRAM)",
            "model_forward_dtype": "torch.float16",
            "similarity_and_logit_dtype": "torch.float32",
            "stage2_verifier": "Qwen/Qwen2.5-VL-3B-Instruct (5 candidates batched, single-step Yes/No log-odds)",
            "fullpage_max_pixels": "256 * 28 * 28 (200,704 px)",
            "roi_max_pixels": "196 * 28 * 28 (153,664 px, aspect-ratio-preserving crop, allow_downscale=False)",
            "frozen_hyperparameters": {
                "M": 20,
                "K": 5,
                "k_p": 3,
                "k_v": 32,
                "lambda_1": 0.15,
                "lambda_2": 0.18,
                "eta": 0.75,
                "omega": 0.45,
            },
            "monte_carlo_random_seeds": 10000,
            "monte_carlo_unbiased_formula": "p_MC = (r + 1) / (M + 1), min reportable = 0.0001, strictly scoped to fixed-test-set random trigger comparison",
            "stratified_page_cluster_bootstrap": "B = 10,000 resamples independently stratified across the 4 datasets (500 + 271 + 70 + 500 = 1,341 unique page clusters)",
            "primary_cluster_p_definition": "Two-sided Wald normal p_cluster_z from stratified page-clustered bootstrap SE (also reporting two-sided empirical percentile sign p_cluster_boot and 95% percentile CI)",
            "multiple_comparison_method": "Holm-Bonferroni step-down FWER adjustment across unified pre-specified families F1-F6",
            "wall_clock_extrapolation_policy": "STRICTLY_PROHIBITED: Trigger proportions and call savings are reported strictly as verifier invocation counts/rates; stage timings are reported strictly as per-verified-query synchronous measurements.",
        },
        "unified_holm_bonferroni_families": holm_families,
        "colqwen2_2b_v2_stats": stats_2b,
        "colqwen25_3b_v2_stats": stats_3b,
    }

    out_path = j_root / "audit_outputs" / "rigorous_v2_stratified_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED_V2_AUDIT: {out_path}")


if __name__ == "__main__":
    main()
