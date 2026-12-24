"""测试集一次性评估：五组 best.pt 在 test split 上的病例级堆叠指标。

口径：测试集 37 例此前未触碰，只评估一次，不据此调参/选模型。
每组输出逐病例 CSV（WT/TC/ET Dice + HD95 + 切片级指标）与汇总 JSON，
另输出五组汇总表、A4 vs A2 逐病例 Wilcoxon 配对检验（WT/TC/ET/mean）、
A3/A4 注意力权重均值（evaluate_cases 已支持）、可视化素材
（3 例高/中/低 WT Dice 切片对照图 + 训练曲线图）。

检查点定位：在 input_root 下递归查找 results2d/<variant>/best.pt
（兼容直接挂载 <variant>/best.pt 的布局）；任一组找不到直接报错并
打印全部已找到路径，绝不跳过某组静默继续。
"""
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np
import torch
import yaml

from .data import SEQUENCES, SliceDataset, load_json, load_manifest
from .evaluate import compare, evaluate_cases, predict_case
from .models import build_model

VARIANTS = ('a1', 'a2', 'a3', 'a4', 'a5')
VARIANT_LABELS = {
    'a1': 'A1 single FLAIR',
    'a2': 'A2 concat fusion',
    'a3': 'A3 attention fusion',
    'a4': 'A4 full (correction+attention+context)',
    'a5': 'A5 correction+equal-weight+context',
    'a6': 'A6 correction+attention (main)',
    'b1': 'B1 Attention U-Net',
    'b2': 'B2 UNet++',
    'b3': 'B3 DeepLabv3+',
}
# 标签 0背景 1NCR 2ED 3ET 的显示色（黑/红/绿/黄，BraTS 常用配色）
LABEL_COLORS = np.array([[0, 0, 0], [1, 0, 0], [0, 0.8, 0], [1, 1, 0]],
                        dtype=np.float32)


def locate_variant_files(input_root, variants=VARIANTS, filename='best.pt'):
    """递归查找每组文件；返回 {variant: path}，缺组抛 AssertionError。

    同一组多处命中（如同时挂了检查点数据集与 resume 输出）时打印全部
    候选并取排序后第一个，不静默。
    """
    found, all_hits = {}, []
    for v in variants:
        hits = sorted(set(
            glob.glob(os.path.join(input_root, '**', 'results2d', v, filename),
                      recursive=True)
            + glob.glob(os.path.join(input_root, '**', v, filename),
                        recursive=True)))
        all_hits += hits
        if len(hits) > 1:
            print(f'[warn] {v}/{filename} 多处命中，取第一个:', flush=True)
            for h in hits:
                print('   ', h, flush=True)
        if hits:
            found[v] = hits[0]
    missing = [v for v in variants if v not in found]
    assert not missing, (
        f'未找到 {missing} 的 {filename}（input_root={input_root}）。'
        f'已找到的全部 {filename}: {all_hits}。'
        '请确认对应训练 notebook 输出已挂载（results2d/<variant>/best.pt）')
    for v in variants:
        print(f'{v} {filename}: {found[v]}', flush=True)
    return found


def locate_cache(input_root):
    """定位 N0 输出的 splits2d.json 与同目录 cache2d/。"""
    candidates = sorted(glob.glob(
        os.path.join(input_root, '**', 'splits2d.json'), recursive=True))
    assert candidates, ('未找到 splits2d.json：请把 N0_2d_preprocess '
                        '的输出作为输入挂载')
    splits_path = candidates[0]
    cache_dir = os.path.join(os.path.dirname(splits_path), 'cache2d')
    assert os.path.isdir(cache_dir), f'未找到 cache2d 目录: {cache_dir}'
    print('splits_path:', splits_path, flush=True)
    print('cache_dir:', cache_dir, flush=True)
    return splits_path, cache_dir


def load_variant_model(variant, ckpt_path, cfg_dir, device):
    with open(os.path.join(cfg_dir, f'{variant}.yaml'),
              encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    print(f"{variant}: checkpoint epoch={ckpt['epoch']} "
          f"best_val_dice={ckpt['best_dice']:.4f}", flush=True)
    return model, cfg, ckpt


def _label_rgb(label_slice):
    return LABEL_COLORS[np.clip(label_slice, 0, 3)]


def save_case_figure(path, case_id, z, images, true_slice, pred_a2, pred_a4,
                     wt_dice, label_a='A2 concat', label_b='A4 full'):
    """切片对照图：四序列 + 真实标签 + A2 预测 + A4 预测（1x7）。

    images: [4,H,W] 已归一化切片；true/pred: [H,W] 标签（0-3）。
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 7, figsize=(21, 3.2))
    for i, seq in enumerate(SEQUENCES):
        axes[i].imshow(images[i], cmap='gray', vmin=-2, vmax=3)
        axes[i].set_title(seq.upper())
    axes[4].imshow(_label_rgb(true_slice), interpolation='nearest')
    axes[4].set_title('Ground truth')
    axes[5].imshow(_label_rgb(pred_a2), interpolation='nearest')
    axes[5].set_title(label_a)
    axes[6].imshow(_label_rgb(pred_a4), interpolation='nearest')
    axes[6].set_title(label_b)
    for ax in axes:
        ax.axis('off')
    fig.suptitle(f'{case_id}  z={z}  {label_b} WT Dice={wt_dice:.3f}  '
                 '(red=NCR, green=ED, yellow=ET)')
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)


def save_training_curves(path, log_paths, variants=VARIANTS):
    """五组训练曲线：train loss + val mean Dice（日志缺组则跳过该组并打印）。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    plotted = []
    for v in variants:
        if v not in log_paths:
            print(f'[warn] {v} train_log.csv 未找到，曲线图跳过该组',
                  flush=True)
            continue
        with open(log_paths[v], newline='') as f:
            rows = list(csv.DictReader(f))
        epochs = [int(r['epoch']) for r in rows]
        axes[0].plot(epochs, [float(r['train_loss']) for r in rows],
                     label=v.upper())
        val = [(int(r['epoch']), float(r['val_mean_dice']))
               for r in rows if r['val_mean_dice'] not in ('', None)]
        if val:
            axes[1].plot([e for e, _ in val], [d for _, d in val],
                         marker='o', ms=3, label=v.upper())
        plotted.append(v)
    axes[0].set_xlabel('epoch')
    axes[0].set_ylabel('train loss (Dice+CE)')
    axes[0].set_title('Training loss')
    axes[1].set_xlabel('epoch')
    axes[1].set_ylabel('val case mean Dice')
    axes[1].set_title('Validation mean Dice (WT/TC/ET)')
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    return plotted


def run_test_eval(input_root='/kaggle/input',
                  output_dir='/kaggle/working/test_eval',
                  cfg_dir='configs2d', split='test', variants=VARIANTS,
                  wilcoxon_pair=('a2', 'a4'), figure_pair=('a2', 'a4')):
    """指定变体 best.pt 在 test split 上评估，返回汇总 dict。

    默认行为与原五组一次性评估完全一致（A1–A5、A4 vs A2 Wilcoxon、
    A2/A4 对照图）。新一轮（A6/B1–B3）传 variants 与
    wilcoxon_pair=('a2','a6')、figure_pair=('a2','a6') 即可；
    wilcoxon_pair/figure_pair 为 None 或不在 variants 内则跳过对应产出。
    """
    os.makedirs(os.path.join(output_dir, 'figures'), exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', device, flush=True)
    splits_path, cache_dir = locate_cache(input_root)
    ckpt_paths = locate_variant_files(input_root, variants=variants)
    try:
        log_paths = locate_variant_files(input_root, variants=variants,
                                         filename='train_log.csv')
    except AssertionError as e:
        print('[warn] 训练日志不齐，曲线图按可得组绘制:', e, flush=True)
        log_paths = {}
        for v in variants:
            hits = sorted(glob.glob(os.path.join(
                input_root, '**', 'results2d', v, 'train_log.csv'),
                recursive=True))
            if hits:
                log_paths[v] = hits[0]

    splits = load_json(splits_path)
    case_ids = splits[split]
    manifest = [e for e in load_manifest(cache_dir) if e['split'] == split]
    print(f'{split}: {len(case_ids)} cases, {len(manifest)} slices',
          flush=True)
    # 整集预加载一次，五组评估与可视化共享（约 2.6GB）
    dataset = SliceDataset(cache_dir, manifest, augment=False, preload=True)

    summaries, per_case_all, models = {}, {}, {}
    for v in variants:
        model, cfg, ckpt = load_variant_model(v, ckpt_paths[v], cfg_dir,
                                              device)
        models[v] = model
        per_case, summary, attention_means = evaluate_cases(
            model, cache_dir, manifest, case_ids, device,
            batch_size=cfg.get('eval_batch_size', 32), log=None,
            dataset=dataset)
        per_case_all[v] = per_case
        summaries[v] = {
            'label': VARIANT_LABELS[v],
            'checkpoint': ckpt_paths[v],
            'checkpoint_epoch': int(ckpt['epoch']),
            'best_val_dice': float(ckpt['best_dice']),
            'summary': summary,
            'attention_means': attention_means,
        }
        with open(os.path.join(output_dir, f'{v}_{split}_per_case.csv'),
                  'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(per_case[0].keys()))
            writer.writeheader()
            writer.writerows(per_case)
        with open(os.path.join(output_dir, f'{v}_{split}_summary.json'),
                  'w', encoding='utf-8') as f:
            json.dump(summaries[v], f, indent=2, ensure_ascii=False)
        print(f"{v} {split} mean_dice={summary['mean_dice']['mean']:.4f} "
              f"WT={summary['WT_dice']['mean']:.4f} "
              f"TC={summary['TC_dice']['mean']:.4f} "
              f"ET={summary['ET_dice']['mean']:.4f}", flush=True)
        if attention_means:
            print(f'{v} attention means (flair/t1/t1ce/t2):',
                  {k: [round(x, 4) for x in w]
                   for k, w in attention_means.items()}, flush=True)

    # 五组汇总表
    print('\n=== Test set summary (case-level, n=%d) ===' % len(case_ids))
    header = (f"{'variant':<38}{'mean':>8}{'WT':>8}{'TC':>8}{'ET':>8}"
              f"{'WT_HD95':>9}{'TC_HD95':>9}{'ET_HD95':>9}")
    print(header)
    for v in variants:
        s = summaries[v]['summary']
        print(f"{VARIANT_LABELS[v]:<38}"
              f"{s['mean_dice']['mean']:>8.4f}{s['WT_dice']['mean']:>8.4f}"
              f"{s['TC_dice']['mean']:>8.4f}{s['ET_dice']['mean']:>8.4f}"
              f"{s['WT_hd95']['mean']:>9.2f}{s['TC_hd95']['mean']:>9.2f}"
              f"{s['ET_hd95']['mean']:>9.2f}")
    with open(os.path.join(output_dir, f'summary_all_{split}.json'),
              'w', encoding='utf-8') as f:
        json.dump({'split': split, 'n_cases': len(case_ids),
                   'variants': summaries}, f, indent=2, ensure_ascii=False)

    # 逐病例 Wilcoxon 配对检验（默认 A4 vs A2，WT/TC/ET/mean）
    if wilcoxon_pair and all(v in variants for v in wilcoxon_pair):
        wa, wb = wilcoxon_pair
        wilcoxon = compare(
            os.path.join(output_dir, f'{wa}_{split}_per_case.csv'),
            os.path.join(output_dir, f'{wb}_{split}_per_case.csv'))
        with open(os.path.join(output_dir,
                               f'wilcoxon_{wb}_vs_{wa}.json'),
                  'w', encoding='utf-8') as f:
            json.dump({'a': wa, 'b': wb, 'split': split,
                       'results': wilcoxon}, f, indent=2, ensure_ascii=False)
        print(f'wilcoxon {wb} vs {wa}:', wilcoxon, flush=True)

    # 可视化：按 figure_pair 第二组 WT Dice 高/中/低各选 1 例
    if figure_pair and all(v in variants for v in figure_pair):
        fa, fb = figure_pair
        ranked = sorted(per_case_all[fb], key=lambda m: m['WT_dice'])
        picks = [('low', ranked[0]), ('mid', ranked[len(ranked) // 2]),
                 ('high', ranked[-1])]
        by_case = defaultdict(list)
        for i, e in enumerate(manifest):
            by_case[e['case_id']].append(i)
        margin = (240 - 224) // 2
        for tag, m in picks:
            case_id = m['case_id']
            indices = by_case[case_id]
            entries = [manifest[i] for i in indices]
            pred_a, true_vol, _ = predict_case(
                models[fa], cache_dir, entries, device,
                dataset=dataset, indices=indices)
            pred_b, _, _ = predict_case(
                models[fb], cache_dir, entries, device,
                dataset=dataset, indices=indices)
            z = int(np.argmax([(true_vol[:, :, zz] > 0).sum()
                               for zz in range(true_vol.shape[2])]))
            pos = next(i for i, e in enumerate(entries) if e['z'] == z)
            images = dataset._images[indices[pos]].astype(np.float32)
            crop = slice(margin, margin + 224)
            fig_path = os.path.join(
                output_dir, 'figures', f'case_{tag}_{case_id}.png')
            save_case_figure(
                fig_path, case_id, z, images,
                true_vol[crop, crop, z].T, pred_a[crop, crop, z].T,
                pred_b[crop, crop, z].T, m['WT_dice'],
                label_a=VARIANT_LABELS[fa], label_b=VARIANT_LABELS[fb])
            print('figure:', fig_path, flush=True)

    curves_path = os.path.join(output_dir, 'figures', 'training_curves.png')
    plotted = save_training_curves(curves_path, log_paths,
                                   variants=variants)
    print('training curves:', curves_path, 'variants:', plotted, flush=True)
    print('TEST EVAL DONE', flush=True)
    return summaries
