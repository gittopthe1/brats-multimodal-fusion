"""2D 模型评估：切片级指标 + 病例级堆叠 3D Dice/HD95（WT/TC/ET）。

python -m src2d.evaluate --config configs2d/a4.yaml --split test
python -m src2d.evaluate --compare results2d/a2/test_per_case.csv results2d/a4/test_per_case.csv

堆叠口径：验证/测试保留全部 155 层切片，预测逐层堆回 224x224x155，
零填充至原始 240x240x155 后与原标签逐体素计算 Dice/HD95（spacing 1mm）。
切片级指标在真值 WT>0 的阳性切片上统计（全切片均值会被空层 Dice=1 稀释，
另在汇总中附 slice_all_mean_dice 备查）。
输出 results2d/<exp>/<split>_per_case.csv 与 <split>_summary.json。
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.metrics import evaluate_case, region_mask, dice_score, summarize
from .data import SliceDataset, load_json, load_manifest, IMAGE_SIZE, ORIG_SIZE
from .models import build_model

REGIONS = ('WT', 'TC', 'ET')


@torch.no_grad()
def predict_case(model, cache_dir, entries, device, batch_size=32,
                 dataset=None, indices=None):
    """entries: 同一病例全部切片 manifest 条目。返回 (pred_vol, true_vol, attn_weights)。

    pred_vol/true_vol: uint8 [240,240,Z]（x,y,z 顺序与原始 NIfTI 一致）。
    attn_weights: {F1..F4: [4] 平均注意力融合权重} 或 {}（无注意力融合模型）。
    dataset/indices: 传入整集预加载的 SliceDataset 及其全局索引（与 entries
    一一对应）时直接共享内存取数，避免逐病例重复解压分片；不传则本例预加载。
    """
    order = sorted(range(len(entries)), key=lambda i: entries[i]['z'])
    entries = [entries[i] for i in order]
    depth = max(e['z'] for e in entries) + 1
    margin = (ORIG_SIZE - IMAGE_SIZE) // 2
    pred_vol = np.zeros((ORIG_SIZE, ORIG_SIZE, depth), dtype=np.uint8)
    true_vol = np.zeros((ORIG_SIZE, ORIG_SIZE, depth), dtype=np.uint8)
    if dataset is None:
        dataset = SliceDataset(cache_dir, entries, augment=False,
                               preload=True, log=None)
        indices = list(range(len(entries)))
    else:
        indices = [indices[i] for i in order]
    from torch.utils.data import Subset
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size,
                        shuffle=False, num_workers=2)
    model.eval()
    attn_sums, attn_n = defaultdict(float), 0
    idx = 0
    for x, y in loader:
        x = x.to(device)
        with torch.autocast(device_type='cuda', enabled=(device == 'cuda')):
            out = model(x, return_attention=True)
        if isinstance(out, tuple):
            logits, attn_weights = out
            for name, w in attn_weights.items():
                attn_sums[name] = attn_sums[name] + \
                    w.float().mean(dim=(0, 2)).cpu().numpy()
            attn_n += 1
        else:
            logits = out
        pred = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)  # [B,H,W]
        for b in range(pred.shape[0]):
            z = entries[idx]['z']
            # 切片[H=y,W=x] -> 体积[x,y,z]
            pred_vol[margin:margin + IMAGE_SIZE,
                     margin:margin + IMAGE_SIZE, z] = pred[b].T
            true_vol[margin:margin + IMAGE_SIZE,
                     margin:margin + IMAGE_SIZE, z] = \
                y[b].numpy().astype(np.uint8).T
            idx += 1
    attn_weights = {k: (v / attn_n).tolist() for k, v in attn_sums.items()} \
        if attn_n else {}
    return pred_vol, true_vol, attn_weights


def slice_metrics(pred_vol, true_vol):
    """阳性切片（真值 WT>0）上的区域 Dice 均值 + 全切片 mean Dice。"""
    depth = true_vol.shape[2]
    pos_scores = {r: [] for r in REGIONS}
    all_mean = []
    for z in range(depth):
        p, t = pred_vol[:, :, z], true_vol[:, :, z]
        scores = [dice_score(region_mask(p, r), region_mask(t, r))
                  for r in REGIONS]
        all_mean.append(float(np.mean(scores)))
        if (t > 0).any():
            for r, s in zip(REGIONS, scores):
                pos_scores[r].append(s)
    out = {}
    for r in REGIONS:
        out[f'slice_{r}_dice'] = float(np.mean(pos_scores[r])) \
            if pos_scores[r] else 1.0
    out['slice_mean_dice'] = float(np.mean(
        [out[f'slice_{r}_dice'] for r in REGIONS]))
    out['slice_all_mean_dice'] = float(np.mean(all_mean))
    out['positive_slices'] = len(pos_scores['WT'])
    return out


def evaluate_cases(model, cache_dir, manifest, case_ids, device,
                   batch_size=32, log=print, dataset=None):
    """逐病例堆叠评估，返回 (per_case list, summary dict, attention_means)。

    dataset: 与 manifest 一一对应的整集预加载 SliceDataset（训练循环传入
    复用，避免每轮验证重复解压）；不传则在此预加载一次，全部病例共享。
    """
    if dataset is None:
        dataset = SliceDataset(cache_dir, manifest, augment=False,
                               preload=True)
    by_case = defaultdict(list)
    for i, e in enumerate(manifest):
        by_case[e['case_id']].append(i)
    per_case, attn_acc = [], defaultdict(list)
    for case_id in case_ids:
        indices = by_case[case_id]
        entries = [manifest[i] for i in indices]
        pred_vol, true_vol, attn_weights = predict_case(
            model, cache_dir, entries, device, batch_size,
            dataset=dataset, indices=indices)
        m = evaluate_case(pred_vol, true_vol)  # 病例级 3D Dice/HD95
        m.update(slice_metrics(pred_vol, true_vol))
        m['case_id'] = case_id
        per_case.append(m)
        for name, w in attn_weights.items():
            attn_acc[name].append(w)
        if log:
            log(case_id, {k: round(v, 4) for k, v in m.items()
                          if k != 'case_id' and isinstance(v, float)})
    summary = summarize(per_case)
    attention_means = {k: np.mean(v, axis=0).tolist()
                  for k, v in attn_acc.items()}
    return per_case, summary, attention_means


def evaluate_split(cfg, split='test', checkpoint='best.pt'):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    exp_dir = os.path.join(cfg.get('results_dir', 'results2d'), cfg['exp_name'])
    ckpt = torch.load(os.path.join(exp_dir, checkpoint), map_location=device,
                      weights_only=False)
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt['model'])
    splits = load_json(cfg['splits_path'])
    manifest = [e for e in load_manifest(cfg['cache_dir'])
                if e['split'] == split]
    per_case, summary, attention_means = evaluate_cases(
        model, cfg['cache_dir'], manifest, splits[split], device,
        batch_size=cfg.get('eval_batch_size', 32))
    with open(os.path.join(exp_dir, f'{split}_per_case.csv'), 'w',
              newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(per_case[0].keys()))
        writer.writeheader()
        writer.writerows(per_case)
    with open(os.path.join(exp_dir, f'{split}_summary.json'), 'w') as f:
        json.dump({'split': split, 'checkpoint_epoch': ckpt['epoch'],
                   'summary': summary, 'attention_means': attention_means}, f, indent=2)
    print(json.dumps(summary, indent=2))
    if attention_means:
        print('attention means (flair/t1/t1ce/t2):', attention_means)
    return per_case, summary


def compare(csv_a, csv_b):
    """逐病例配对 Wilcoxon 检验（A4 vs A2：mean_dice 与各区域 Dice）。"""
    from scipy.stats import wilcoxon

    def load(path):
        with open(path) as f:
            return {r['case_id']: r for r in csv.DictReader(f)}

    a, b = load(csv_a), load(csv_b)
    common = sorted(set(a) & set(b))
    out = {}
    for key in ('WT_dice', 'TC_dice', 'ET_dice', 'mean_dice'):
        xa = [float(a[c][key]) for c in common]
        xb = [float(b[c][key]) for c in common]
        diffs = [y - x for x, y in zip(xa, xb)]
        p = 1.0 if all(d == 0 for d in diffs) \
            else float(wilcoxon(xa, xb).pvalue)
        out[key] = {'n': len(common), 'mean_a': sum(xa) / len(xa),
                    'mean_b': sum(xb) / len(xb),
                    'mean_diff_b_minus_a': sum(diffs) / len(diffs),
                    'wilcoxon_p': p}
    print(json.dumps(out, indent=2))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config')
    parser.add_argument('--split', default='test')
    parser.add_argument('--checkpoint', default='best.pt')
    parser.add_argument('--compare', nargs=2)
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        with open(args.config, encoding='utf-8') as f:
            config = yaml.safe_load(f)
        evaluate_split(config, split=args.split, checkpoint=args.checkpoint)
