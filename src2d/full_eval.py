"""全指标总表评估：九组（A1–A6/B1–B3）精度全指标 + 复杂度 + 融合分析。

指导教师要求（2026-12-24）：对比表带全套指标，精度或复杂度任一
占优都算优势，如实呈现不挑数据。产出（output_dir）：
- <variant>_full_per_case.csv：逐病例 WT/TC/ET+mean 全指标
- full_metrics_summary.csv：一行一模型总表（精度均值 + 复杂度）
- full_metrics_summary.json：同上 + 逐指标 std + 口径说明
- fusion_metrics.csv：a2/a3/a6 融合效果（逐病例均值，F1–F4+mean）
- fusion_per_case.csv：融合指标逐病例原始值
口径见 metrics_full.py 头注释。测试集 37 例；A1–A5 权重为既有
best.pt 补跑全指标，A6/B1–B3 为新训练 best.pt。
"""
import csv
import json
import os
from collections import defaultdict

import numpy as np
import torch

from .data import SliceDataset, load_json, load_manifest
from .evaluate import predict_case
from .metrics_full import (METRIC_KEYS, full_case_metrics,
                           fusion_case_metrics, profile_complexity)
from .test_eval import VARIANT_LABELS, load_variant_model, locate_cache, \
    locate_variant_files

ALL_VARIANTS = ('a1', 'a2', 'a3', 'a4', 'a5', 'a6', 'b1', 'b2', 'b3')
FUSION_VARIANTS = ('a2', 'a3', 'a6')

CALIBER = {
    'split_cases': 'test 37 例，病例级堆叠 3D 后逐例计算再取均值',
    'acc': 'Acc=(TP+TN)/N，含背景体素，数值接近 1 属正常',
    'mae': 'MAE=(FP+FN)/N，前景错误率',
    'nsd': 'NSD 容差 tau=2mm',
    'empty_region': '双空 Dice/IoU/F1/NSD=1、HD95/ASD=0；单空 Dice/IoU/F1/NSD=0、HD95/ASD=体积对角线',
    'flops': '单张 224x224 前向卷积/转置卷积/全连接 FLOPs=2xMACs',
    'latency_fps': 'batch=1，warmup 10 + 计时 50 次均值',
    'throughput': 'batch=16 images/s',
    'peak_mem': 'batch=16 前向 CUDA peak allocated MB',
    'fusion': '特征级融合适配：F1-F4 融合特征通道均值图为融合图，'
              '各序列编码特征通道均值图为源图（A2 源图为输入池化）；'
              '肿瘤阳性切片逐片计算、逐例均值、37 例再均值；'
              'QAB/F 未做（特征图语义弱、成本高），只报 EN/SD/SF/AG/MI/SSIM',
}


def _write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_full_eval(input_root='/kaggle/input',
                  output_dir='/kaggle/working/full_eval',
                  cfg_dir='configs2d', split='test',
                  variants=ALL_VARIANTS, fusion_variants=FUSION_VARIANTS):
    os.makedirs(output_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', device, flush=True)
    splits_path, cache_dir = locate_cache(input_root)
    ckpt_paths = locate_variant_files(input_root, variants=variants)
    splits = load_json(splits_path)
    case_ids = splits[split]
    manifest = [e for e in load_manifest(cache_dir) if e['split'] == split]
    dataset = SliceDataset(cache_dir, manifest, augment=False, preload=True)
    by_case = defaultdict(list)
    for i, e in enumerate(manifest):
        by_case[e['case_id']].append(i)

    summary_rows, summary_json = [], {}
    fusion_per_case = []
    for v in variants:
        model, cfg, ckpt = load_variant_model(v, ckpt_paths[v], cfg_dir,
                                              device)
        per_case = []
        for case_id in case_ids:
            indices = by_case[case_id]
            entries = [manifest[i] for i in indices]
            pred_vol, true_vol, _ = predict_case(
                model, cache_dir, entries, device,
                batch_size=cfg.get('eval_batch_size', 32),
                dataset=dataset, indices=indices)
            m = full_case_metrics(pred_vol, true_vol)
            m = {'case_id': case_id, **m}
            per_case.append(m)
            if v in fusion_variants:
                # 融合分析：本例全部切片图像/标签（224 中心裁剪口径）
                order = sorted(range(len(entries)),
                               key=lambda i: entries[i]['z'])
                idx_sorted = [indices[i] for i in order]
                images = np.stack([dataset._images[i]
                                   for i in idx_sorted]).astype(np.float32)
                labels = np.stack([dataset._labels[i]
                                   for i in idx_sorted])
                fm = fusion_case_metrics(model, images, labels, device)
                if fm is not None:
                    fusion_per_case.append(
                        {'variant': v, 'case_id': case_id, **fm})
        _write_csv(os.path.join(output_dir, f'{v}_full_per_case.csv'),
                   per_case)
        means = {k: float(np.mean([c[k] for c in per_case]))
                 for k in per_case[0] if k != 'case_id'}
        stds = {k: float(np.std([c[k] for c in per_case]))
                for k in per_case[0] if k != 'case_id'}
        complexity = profile_complexity(model, device)
        row = {'variant': v, 'label': VARIANT_LABELS[v],
               'checkpoint_epoch': int(ckpt['epoch']),
               'best_val_dice': float(ckpt['best_dice']),
               **{f'{r}_{k}': means[f'{r}_{k}']
                  for r in ('WT', 'TC', 'ET', 'mean') for k in METRIC_KEYS},
               **complexity}
        summary_rows.append(row)
        summary_json[v] = {'label': VARIANT_LABELS[v],
                           'checkpoint': ckpt_paths[v],
                           'checkpoint_epoch': int(ckpt['epoch']),
                           'best_val_dice': float(ckpt['best_dice']),
                           'metrics_mean': means, 'metrics_std': stds,
                           'complexity': complexity}
        print(f"{v} mean_dice={means['mean_dice']:.4f} "
              f"mean_iou={means['mean_iou']:.4f} "
              f"mean_hd95={means['mean_hd95']:.2f} "
              f"params={complexity['params_M']:.2f}M "
              f"flops={complexity['flops_G']:.2f}G "
              f"fps={complexity['fps_batch1']:.1f}", flush=True)
        del model
        if device == 'cuda':
            torch.cuda.empty_cache()

    _write_csv(os.path.join(output_dir, 'full_metrics_summary.csv'),
               summary_rows)
    with open(os.path.join(output_dir, 'full_metrics_summary.json'), 'w',
              encoding='utf-8') as f:
        json.dump({'split': split, 'n_cases': len(case_ids),
                   'caliber': CALIBER, 'variants': summary_json},
                  f, indent=2, ensure_ascii=False)

    if fusion_per_case:
        _write_csv(os.path.join(output_dir, 'fusion_per_case.csv'),
                   fusion_per_case)
        fusion_rows = []
        for v in fusion_variants:
            rows = [r for r in fusion_per_case if r['variant'] == v]
            if not rows:
                continue
            agg = {'variant': v, 'label': VARIANT_LABELS[v],
                   'n_cases': len(rows)}
            for k in rows[0]:
                if k not in ('variant', 'case_id'):
                    agg[k] = float(np.mean([r[k] for r in rows]))
            fusion_rows.append(agg)
            print(f"fusion {v}: EN={agg['mean_EN']:.3f} "
                  f"MI={agg['mean_MI']:.3f} SSIM={agg['mean_SSIM']:.3f} "
                  f"SF={agg['mean_SF']:.4f} AG={agg['mean_AG']:.4f}",
                  flush=True)
        _write_csv(os.path.join(output_dir, 'fusion_metrics.csv'),
                   fusion_rows)
    print('FULL EVAL DONE ->', output_dir, flush=True)
    return summary_rows
