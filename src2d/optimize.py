"""2D 限定零训练优化：翻转 TTA + 小连通域后处理（2026-12-29）。

口径纪律：超参（TTA 开关、最小连通域体积、ET 概率加权系数）
只在验证集 37 例上网格选择，测试集只用选定配置评估一次，
不据测试集调参。病例级堆叠 240x240x155 与既有评估一致。

用法（Kaggle N7 notebook 内调用）：
  grid = select_on_val(model, cache_dir, manifest, val_ids, device)
  test = eval_config(model, cache_dir, manifest, test_ids, device, grid['best'])
"""
import itertools
from collections import defaultdict

import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import DataLoader, Subset

from src.metrics import dice_score, region_mask
from .data import IMAGE_SIZE, ORIG_SIZE, SliceDataset

REGIONS = ('WT', 'TC', 'ET')
FLIPS = [(), (-1,), (-2,), (-2, -1)]  # 水平/垂直/双翻转（H,W 维）


@torch.no_grad()
def predict_probs_case(model, dataset, indices, entries, device,
                       batch_size=32, tta=True):
    """返回 probs [4,240,240,Z] float16 与 true_vol uint8 [240,240,Z]。"""
    order = sorted(range(len(entries)), key=lambda i: entries[i]['z'])
    entries = [entries[i] for i in order]
    indices = [indices[i] for i in order]
    depth = max(e['z'] for e in entries) + 1
    margin = (ORIG_SIZE - IMAGE_SIZE) // 2
    probs = np.zeros((4, ORIG_SIZE, ORIG_SIZE, depth), dtype=np.float16)
    true_vol = np.zeros((ORIG_SIZE, ORIG_SIZE, depth), dtype=np.uint8)
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size,
                        shuffle=False, num_workers=2)
    model.eval()
    idx = 0
    for x, y in loader:
        x = x.to(device)
        flips = FLIPS if tta else [()]
        acc = None
        for flip in flips:
            inp = torch.flip(x, dims=flip) if flip else x
            with torch.autocast(device_type='cuda',
                                enabled=(device == 'cuda')):
                out = model(inp)
            logits = out[0] if isinstance(out, tuple) else out
            p = torch.softmax(logits.float(), dim=1)
            if flip:
                p = torch.flip(p, dims=flip)
            acc = p if acc is None else acc + p
        acc = (acc / len(flips)).cpu().numpy()  # [B,4,H,W]
        for b in range(acc.shape[0]):
            z = entries[idx]['z']
            probs[:, margin:margin + IMAGE_SIZE,
                  margin:margin + IMAGE_SIZE, z] = \
                acc[b].transpose(0, 2, 1).astype(np.float16)
            true_vol[margin:margin + IMAGE_SIZE,
                     margin:margin + IMAGE_SIZE, z] = \
                y[b].numpy().astype(np.uint8).T
            idx += 1
    return probs, true_vol


def apply_config(probs, min_comp=0, et_boost=1.0):
    """概率 -> 标签图：ET 通道加权后 argmax，再去小连通域。

    min_comp: 前景每类连通域最小体素数（3D 堆叠后，6 连通），
    小于者置背景。0 表示不做后处理。
    """
    p = probs.astype(np.float32)
    if et_boost != 1.0:
        p = p.copy()
        p[3] *= et_boost
    pred = p.argmax(axis=0).astype(np.uint8)
    if min_comp and min_comp > 0:
        structure = ndimage.generate_binary_structure(3, 1)
        for cls in (1, 2, 3):
            mask = pred == cls
            if not mask.any():
                continue
            labeled, n = ndimage.label(mask, structure=structure)
            if n <= 1:
                continue
            sizes = ndimage.sum_labels(mask, labeled,
                                       index=np.arange(1, n + 1))
            small = np.isin(labeled,
                            np.nonzero(sizes < min_comp)[0] + 1)
            pred[small] = 0
    return pred


def case_scores(pred, true_vol):
    scores = {r: dice_score(region_mask(pred, r),
                            region_mask(true_vol, r)) for r in REGIONS}
    scores['mean_dice'] = float(np.mean(list(scores.values())))
    return scores


def _case_entries(manifest, case_ids):
    by_case = defaultdict(list)
    for i, e in enumerate(manifest):
        by_case[e['case_id']].append(i)
    return [(cid, by_case[cid], [manifest[i] for i in by_case[cid]])
            for cid in case_ids]


def select_on_val(model, cache_dir, manifest, case_ids, device,
                  batch_size=32, log=print):
    """验证集网格：TTA{开,关} x min_comp{0,50,100,200,500}
    x et_boost{1.0,1.1,1.25}。每例算两套概率（TTA/无 TTA），
    全部配置逐例打分取均值，返回排序表与最佳配置。"""
    dataset = SliceDataset(cache_dir, manifest, augment=False, preload=True)
    combos = list(itertools.product(
        [False, True], [0, 50, 100, 200, 500], [1.0, 1.1, 1.25]))
    totals = {c: [] for c in combos}
    for cid, indices, entries in _case_entries(manifest, case_ids):
        for tta in (False, True):
            probs, true_vol = predict_probs_case(
                model, dataset, indices, entries, device, batch_size, tta)
            for combo in combos:
                if combo[0] != tta:
                    continue
                pred = apply_config(probs, combo[1], combo[2])
                totals[combo].append(case_scores(pred, true_vol))
        if log:
            log(f'val grid {cid} done', flush=True)
    table = []
    for combo, rows in totals.items():
        table.append({
            'tta': combo[0], 'min_comp': combo[1], 'et_boost': combo[2],
            **{f'{r}_dice': float(np.mean([x[r] for x in rows]))
               for r in REGIONS},
            'mean_dice': float(np.mean([x['mean_dice'] for x in rows]))})
    table.sort(key=lambda r: -r['mean_dice'])
    return {'table': table, 'best': table[0],
            'baseline': next(r for r in table if not r['tta']
                             and r['min_comp'] == 0
                             and r['et_boost'] == 1.0)}


def eval_config(model, cache_dir, manifest, case_ids, device, config,
                batch_size=32, log=print):
    """用选定配置评估一个 split（测试集只调用一次）。"""
    dataset = SliceDataset(cache_dir, manifest, augment=False, preload=True)
    per_case = []
    for cid, indices, entries in _case_entries(manifest, case_ids):
        probs, true_vol = predict_probs_case(
            model, dataset, indices, entries, device, batch_size,
            tta=config['tta'])
        pred = apply_config(probs, config['min_comp'], config['et_boost'])
        row = {'case_id': cid, **case_scores(pred, true_vol)}
        per_case.append(row)
        if log:
            log(cid, {k: round(v, 4) for k, v in row.items()
                      if isinstance(v, float)}, flush=True)
    summary = {f'{r}_dice': float(np.mean([x[r] for x in per_case]))
               for r in REGIONS}
    summary['mean_dice'] = float(np.mean([x['mean_dice']
                                          for x in per_case]))
    return {'config': {k: config[k] for k in
                       ('tta', 'min_comp', 'et_boost')},
            'summary': summary, 'per_case': per_case}
