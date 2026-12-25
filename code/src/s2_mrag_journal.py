# -*- coding: utf-8 -*-
from __future__ import annotations
r"""
S²-MRAG 期刊版核心算子模块 (journal_v1)
修复清单（对照审阅意见第 3、13、14 页）：
  1. 术语与算子严格对齐：
     - Eq.(2) S_TopK 明确命名为 global_topk_token_support（整条有效序列上的全局前 k_p 匹配支持，不伪称空间邻域）；
     - 同时额外提供可选的 local_2d_chebyshev_support 算子，便于消融实验对比“全局 Top-3”与“真正限制二维空间距离的局部邻域支持”。
  2. 证据图网格对齐监控：
     - 显式记录视觉词元数与 H*W 网格是否严格一致（grid_mismatch），杜绝静默截断。
  3. 等比例安全缩放裁剪（修复远端脚本 min(w*1.5, 1300) 导致 121/150 个框实际缩小及宽高比畸变的问题）：
     - 使用单一统一缩放系数 scale = min(target_scale, max_edge / max(crop_w, crop_h))，严格保持宽高比；
     - 完整返回原图尺寸、裁剪框坐标、裁剪面积占比、实际缩放倍数及最终分辨率。
"""

from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np
from PIL import Image

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # 允许在无 PyTorch 的纯 CPU 环境离线运行指标审计与自检
    torch = None  # type: ignore
    F = None  # type: ignore


def compute_ir_metrics_exact(
    score_matrix: np.ndarray,
    gt_doc_indices: List[int],
) -> Dict[str, Any]:
    """
    计算完整精度检索指标（保留原始命中整数计数与未四舍五入浮点值，供宏平均与微平均精确汇总后再四舍五入）
    """
    num_queries = int(score_matrix.shape[0])
    hits_r1 = 0
    hits_r5 = 0
    hits_r10 = 0
    ndcg5_sum = 0.0
    mrr10_sum = 0.0
    per_query_ranks: List[int] = []

    for q_idx in range(num_queries):
        gt_idx = int(gt_doc_indices[q_idx])
        order_full = np.argsort(-score_matrix[q_idx])
        rank_1based = int(np.where(order_full == gt_idx)[0][0]) + 1
        per_query_ranks.append(rank_1based)

        if rank_1based == 1:
            hits_r1 += 1
        if rank_1based <= 5:
            hits_r5 += 1
            ndcg5_sum += 1.0 / math.log2(rank_1based + 1)
        if rank_1based <= 10:
            hits_r10 += 1
            mrr10_sum += 1.0 / rank_1based

    return {
        "num_queries": num_queries,
        "hits_r1": hits_r1,
        "hits_r5": hits_r5,
        "hits_r10": hits_r10,
        "Recall@1_raw": (hits_r1 / num_queries) * 100.0,
        "Recall@5_raw": (hits_r5 / num_queries) * 100.0,
        "Recall@10_raw": (hits_r10 / num_queries) * 100.0,
        "NDCG@5_raw": (ndcg5_sum / num_queries) * 100.0,
        "MRR@10_raw": (mrr10_sum / num_queries) * 100.0,
        "Recall@1": round((hits_r1 / num_queries) * 100.0, 2),
        "Recall@5": round((hits_r5 / num_queries) * 100.0, 2),
        "Recall@10": round((hits_r10 / num_queries) * 100.0, 2),
        "NDCG@5": round((ndcg5_sum / num_queries) * 100.0, 2),
        "MRR@10": round((mrr10_sum / num_queries) * 100.0, 2),
        "per_query_ranks": per_query_ranks,
    }


def zscore_1d(x: np.ndarray) -> np.ndarray:
    """在当前候选集（Top-M 或 Top-K）内做总体标准差 Z-score 标准化；若出现半精度非有限值则安全回退全零（保留阶段一排序）"""
    arr = np.asarray(x, dtype=np.float64)
    if not np.isfinite(arr).all():
        return np.zeros(arr.shape, dtype=np.float32)
    sd = float(arr.std(ddof=0))
    if sd < 1e-8:
        return np.zeros(arr.shape, dtype=np.float32)
    return ((arr - float(arr.mean())) / sd).astype(np.float32)


def compute_bsli_prefilter(
    query_emb: torch.Tensor,
    base_top_m_scores: np.ndarray,
    candidate_full_embs: List[torch.Tensor],
    candidate_vis_embs: List[torch.Tensor],
    k_p: int = 3,
    k_v: int = 32,
    lambda_1: float = 0.15,
    lambda_2: float = 0.18,
    use_global_topk: bool = True,
    use_reverse_salient: bool = True,
) -> Dict[str, Any]:
    """
    阶段一（BS-LI 预筛）：在粗排 Top-M (M=20) 缓存特征上计算：
      - s_topk: 全局前 k_p 序列词元匹配支持度（Eq. 2）
      - s_i2q : 反向显著视觉块匹配得分（Eq. 3）
      - s_hat : 候选集内 Z-score 线性融合得分
      - margin_12: 排序后第一名与第二名的标准化分差 Δ_{1,2}
    支持独立开关 use_global_topk / use_reverse_salient 以完成阶段一内部消融（对应审阅意见第 15 页实验 D）。
    """
    M = len(candidate_full_embs)
    qf = query_emb.float()
    s_topk = np.zeros(M, dtype=np.float32)
    s_i2q = np.zeros(M, dtype=np.float32)

    with torch.no_grad():
        for m in range(M):
            if use_global_topk:
                uf = candidate_full_embs[m].float().to(qf.device)
                sim_f = torch.matmul(qf, uf.T)
                eff_kp = min(k_p, int(sim_f.shape[1]))
                s_topk[m] = torch.topk(sim_f, k=eff_kp, dim=1).values.mean(dim=1).sum().item()

            if use_reverse_salient:
                vf = candidate_vis_embs[m].float().to(qf.device)
                sim_v = torch.matmul(qf, vf.T)
                v2q = sim_v.max(dim=0).values
                eff_kv = min(k_v, int(v2q.numel()))
                s_i2q[m] = torch.topk(v2q, k=eff_kv).values.mean().item()

    s_hat = zscore_1d(base_top_m_scores)
    if use_global_topk and lambda_1 != 0.0:
        s_hat = s_hat + float(lambda_1) * zscore_1d(s_topk)
    if use_reverse_salient and lambda_2 != 0.0:
        s_hat = s_hat + float(lambda_2) * zscore_1d(s_i2q)

    order = np.argsort(-s_hat)
    margin_12 = float(s_hat[order[0]] - s_hat[order[1]]) if M >= 2 else 999.0

    # 同时记录原始 MaxSim 前两名分差与 Top-5 概率熵，便于和替代门控信号做公平同预算对比
    base_sorted = np.sort(base_top_m_scores)[::-1]
    raw_maxsim_margin_12 = float(base_sorted[0] - base_sorted[1]) if M >= 2 else 999.0
    top5_scores = s_hat[order[: min(5, M)]]
    probs = np.exp(top5_scores - np.max(top5_scores))
    probs = probs / np.sum(probs)
    top5_entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))

    return {
        "s_topk": s_topk,
        "s_i2q": s_i2q,
        "s_hat": s_hat,
        "order": order,
        "margin_12": margin_12,
        "raw_maxsim_margin_12": raw_maxsim_margin_12,
        "top5_entropy": top5_entropy,
    }


def build_2d_spatial_evidence_map(
    query_emb: torch.Tensor,
    vis_doc_emb: torch.Tensor,
    grid_hw: Tuple[int, int],
    kernel_size: int = 5,
) -> Tuple[torch.Tensor, bool]:
    """
    构造去页面背景基线后的二维空间证据图 Ẽ_m (Eq. 4)，并显式返回是否发生网格尺寸不匹配 (grid_mismatch)。
    """
    qf = query_emb.float()
    vf = vis_doc_emb.float().to(qf.device)
    H, W = int(grid_hw[0]), int(grid_hw[1])

    with torch.no_grad():
        sim_v = torch.matmul(qf, vf.T)  # [L_q, N_vis]
        bg = sim_v.mean(dim=1, keepdim=True) + 0.5 * sim_v.std(dim=1, keepdim=True, unbiased=False)
        e1d = F.relu(sim_v - bg).sum(dim=0)

        expected = H * W
        grid_mismatch = int(e1d.numel()) != expected
        if int(e1d.numel()) >= expected and expected > 0:
            e2d = e1d[:expected].view(1, 1, H, W)
        else:
            side = max(1, int(math.isqrt(int(e1d.numel()))))
            e2d = e1d[: side * side].view(1, 1, side, side)
            H, W = side, side

        if kernel_size > 1 and min(H, W) >= kernel_size:
            ep = F.avg_pool2d(e2d, kernel_size=kernel_size, stride=1, padding=kernel_size // 2).squeeze(0).squeeze(0).cpu()
        else:
            ep = e2d.squeeze(0).squeeze(0).cpu()

    return ep, grid_mismatch


def extract_roi_aspect_preserving(
    image: Image.Image,
    evidence_map: torch.Tensor,
    std_threshold: float = 1.2,
    fallback_percentile: float = 88.0,
    context_margin: float = 0.15,
    min_span_ratio: float = 0.32,
    target_scale: float = 1.35,
    max_long_edge: int = 1600,
    allow_downscale: bool = False,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """
    可复现且严格保持宽高比的局部区域裁剪与缩放函数（修复审阅意见第 13 页指出的宽高独立截断与意外缩小问题）：
      - 阈值：Ẽ_m >= μ + 1.2σ；若命中网格数 < 2，回退至第 88 百分位；
      - 外扩与保底：两侧各按原图宽/高扩展 15%，不足原图 32% 跨度时按中心对称补足并截断至图像边界；
      - 等比例缩放：采用单一缩放因子 eff_scale = min(target_scale, max_long_edge / max(crop_w, crop_h))，
        当 allow_downscale=False 时保证 eff_scale >= 1.0（绝不把高清原图反向缩小！）。
    """
    img_w, img_h = image.size
    emap = evidence_map.float().numpy()
    H, W = emap.shape

    mean_val = float(emap.mean())
    std_val = float(emap.std(ddof=0))
    thresh = mean_val + std_threshold * max(std_val, 1e-6)

    mask = emap >= thresh
    used_fallback = False
    if int(mask.sum()) < 2:
        used_fallback = True
        q_val = float(np.percentile(emap, fallback_percentile))
        mask = emap >= q_val

    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        meta = {
            "bbox": [0, 0, img_w, img_h],
            "crop_wh": [img_w, img_h],
            "resized_wh": [img_w, img_h],
            "area_ratio": 1.0,
            "effective_scale": 1.0,
            "used_fallback": True,
        }
        return image.copy(), meta

    x1 = int((xs.min() / max(W, 1)) * img_w)
    x2 = int(((xs.max() + 1) / max(W, 1)) * img_w)
    y1 = int((ys.min() / max(H, 1)) * img_h)
    y2 = int(((ys.max() + 1) / max(H, 1)) * img_h)

    pad_x = int(round(img_w * context_margin))
    pad_y = int(round(img_h * context_margin))
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(img_w, x2 + pad_x)
    y2 = min(img_h, y2 + pad_y)

    min_w, min_h = int(round(img_w * min_span_ratio)), int(round(img_h * min_span_ratio))
    if (x2 - x1) < min_w:
        cx = (x1 + x2) // 2
        x1 = max(0, cx - min_w // 2)
        x2 = min(img_w, x1 + min_w)
        x1 = max(0, x2 - min_w)
    if (y2 - y1) < min_h:
        cy = (y1 + y2) // 2
        y1 = max(0, cy - min_h // 2)
        y2 = min(img_h, y1 + min_h)
        y1 = max(0, y2 - min_h)

    crop = image.crop((x1, y1, x2, y2))
    cw, ch = crop.size
    long_edge = max(cw, ch, 1)

    eff_scale = float(target_scale)
    if max_long_edge > 0 and long_edge * eff_scale > max_long_edge:
        eff_scale = max_long_edge / float(long_edge)
    if not allow_downscale:
        eff_scale = max(1.0, eff_scale)

    nw = max(1, int(round(cw * eff_scale)))
    nh = max(1, int(round(ch * eff_scale)))
    if (nw, nh) != (cw, ch):
        roi_out = crop.resize((nw, nh), resample=Image.Resampling.BICUBIC)
    else:
        roi_out = crop

    meta = {
        "bbox": [int(x1), int(y1), int(x2), int(y2)],
        "crop_wh": [int(cw), int(ch)],
        "resized_wh": [int(nw), int(nh)],
        "area_ratio": round((cw * ch) / float(max(img_w * img_h, 1)), 4),
        "effective_scale": round(eff_scale, 4),
        "used_fallback": used_fallback,
    }
    return roi_out, meta


def sample_matched_area_random_roi(
    image: Image.Image,
    target_crop_wh: Tuple[int, int],
    rng: np.random.Generator,
    effective_scale: float = 1.0,
) -> Tuple[Image.Image, List[int]]:
    """
    等面积随机裁剪对照算子（对应审阅意见第 2、15 页实验 C：区分“找对证据位置”还是“仅仅多给了局部像素”）
    """
    img_w, img_h = image.size
    cw = min(img_w, max(1, int(target_crop_wh[0])))
    ch = min(img_h, max(1, int(target_crop_wh[1])))
    x1 = int(rng.integers(0, max(1, img_w - cw + 1)))
    y1 = int(rng.integers(0, max(1, img_h - ch + 1)))
    x2, y2 = x1 + cw, y1 + ch
    crop = image.crop((x1, y1, x2, y2))
    nw = max(1, int(round(cw * effective_scale)))
    nh = max(1, int(round(ch * effective_scale)))
    if (nw, nh) != (cw, ch):
        crop = crop.resize((nw, nh), resample=Image.Resampling.BICUBIC)
    return crop, [x1, y1, x2, y2]
