#!/usr/bin/env python3
"""生成 N7 notebook：TTA/后处理验证集选参 + A7 训练 + 测试集一次评估。

挂载：N0 输出（cache2d+splits）、N2 resume 输出（a3 best.pt）、
N4 输出（a6 best.pt）。GPU T4 x2。预计 TTA 选参约 30-50 分钟、
A7 训练约 5-7 小时、测试评估约 20 分钟，合计 <9 小时，
在 12h 会话上限与剩余约 14h 配额内；中断后挂上一轮输出续训。
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from make_notebooks_2d import (CFG_FILES, ROOT, SETUP, SRC_FILES, code_cell,
                               md_cell, notebook, validate, writefile_cells)

FILES = SRC_FILES + ['src2d/optimize.py'] + CFG_FILES + ['configs2d/a7.yaml']

SMOKE = """# A7 前向冒烟：形状/参数量/空间门控装配，失败立即停不浪费配额
import torch, yaml
from src2d.models import build_model, count_parameters
cfg = yaml.safe_load(open('configs2d/a7.yaml'))
model = build_model(cfg).cuda().eval()
with torch.no_grad():
    logits, attn = model(torch.randn(2, 4, 224, 224).cuda(),
                         return_attention=True)
assert logits.shape == (2, 4, 224, 224), logits.shape
assert set(attn) == {'F1', 'F2', 'F3', 'F4'}
assert all(abs(float(w.sum(1).mean()) - 1) < 1e-4 for w in attn.values())
print('A7 params M:', round(count_parameters(model) / 1e6, 2))
print('A7 SMOKE PASS')
del model
torch.cuda.empty_cache()
"""

BODY = """import csv, glob, json, os, shutil, yaml
import torch
from src2d.data import load_json, load_manifest
from src2d.models import build_model
from src2d.optimize import eval_config, select_on_val

device = 'cuda'
splits_path = glob.glob('/kaggle/input/**/splits2d.json', recursive=True)[0]
cache_dir = os.path.join(os.path.dirname(splits_path), 'cache2d')
splits = load_json(splits_path)
manifest_all = load_manifest(cache_dir)
out_dir = '/kaggle/working/optimize'
os.makedirs(out_dir, exist_ok=True)
results = {}

def load_variant(variant):
    cfg = yaml.safe_load(open(f'configs2d/{variant}.yaml'))
    hits = glob.glob(f'/kaggle/input/**/results2d/{variant}/best.pt',
                     recursive=True) or glob.glob(
        f'/kaggle/working/results2d/{variant}/best.pt')
    assert hits, f'{variant} best.pt 未找到，请检查挂载'
    ckpt = torch.load(hits[0], map_location=device, weights_only=False)
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt['model'])
    print(variant, 'checkpoint', hits[0], 'epoch', ckpt['epoch'],
          'best_val', ckpt['best_dice'], flush=True)
    return model

def manifest_of(split):
    return [e for e in manifest_all if e['split'] == split]

# 1) A3/A6 现有权重：验证集选 TTA/后处理配置，测试集只评一次
for variant in ('a3', 'a6'):
    model = load_variant(variant)
    grid = select_on_val(model, cache_dir, manifest_of('val'),
                         splits['val'], device)
    print(variant, 'val baseline', grid['baseline'], flush=True)
    print(variant, 'val best', grid['best'], flush=True)
    test = eval_config(model, cache_dir, manifest_of('test'),
                       splits['test'], device, grid['best'])
    print(variant, 'test optimized', test['summary'], flush=True)
    results[variant] = {'val_grid': grid, 'test': test}
    del model
    torch.cuda.empty_cache()

# 2) A7 训练（断点续训保护：挂上一轮输出则续）
cfg = yaml.safe_load(open('configs2d/a7.yaml'))
cfg.update(cache_dir=cache_dir, splits_path=splits_path,
           results_dir='/kaggle/working/results2d')
prev = glob.glob('/kaggle/input/**/results2d/a7/last.pt', recursive=True)
resume = False
if prev:
    dst = '/kaggle/working/results2d/a7'
    os.makedirs(dst, exist_ok=True)
    for name in ('last.pt', 'best.pt', 'train_log.csv', 'val_metrics.json'):
        src = os.path.join(os.path.dirname(prev[0]), name)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(dst, name))
    resume = True
    print('a7 断点续训', prev[0], flush=True)
from src2d.train import train
best_val = train(cfg, resume=resume)
print('a7 best val', best_val, flush=True)

# 3) A7 验证集选配置 + 测试集一次评估（原始 argmax 与优化配置都报）
model = load_variant('a7')
grid = select_on_val(model, cache_dir, manifest_of('val'),
                     splits['val'], device)
print('a7 val baseline', grid['baseline'], flush=True)
print('a7 val best', grid['best'], flush=True)
test_opt = eval_config(model, cache_dir, manifest_of('test'),
                       splits['test'], device, grid['best'])
test_raw = eval_config(model, cache_dir, manifest_of('test'),
                       splits['test'], device,
                       {'tta': False, 'min_comp': 0, 'et_boost': 1.0})
print('a7 test raw', test_raw['summary'], flush=True)
print('a7 test optimized', test_opt['summary'], flush=True)
results['a7'] = {'best_val_dice': best_val, 'val_grid': grid,
                 'test_raw': test_raw, 'test': test_opt}

with open(os.path.join(out_dir, 'optimize_results.json'), 'w') as f:
    json.dump(results, f, indent=2)
with open(os.path.join(out_dir, 'optimize_summary.csv'), 'w',
          newline='') as f:
    w = csv.writer(f)
    w.writerow(['variant', 'val_baseline', 'val_best', 'test_mean_dice',
                'test_WT', 'test_TC', 'test_ET', 'tta', 'min_comp',
                'et_boost'])
    for v, r in results.items():
        b, t = r['val_grid']['best'], r['test']['summary']
        w.writerow([v, r['val_grid']['baseline']['mean_dice'],
                    b['mean_dice'], t['mean_dice'], t['WT_dice'],
                    t['TC_dice'], t['ET_dice'], b['tta'], b['min_comp'],
                    b['et_boost']])
print('N7 DONE')
"""

if __name__ == '__main__':
    cells = [md_cell(
        '# N7 2D 限定优化：TTA/后处理选参 + A7 优化版主模型\n'
        '挂载三个输入：**N0 输出**（cache2d + splits2d.json）、'
        '**N2 resume 输出**（a3 best.pt）、**N4 输出**（a6 best.pt）。'
        'Accelerator GPU T4 x2，Internet 打开，Save & Run All。\n'
        'A7 = 特征修正 + 通道注意力 + 空间级跨序列门控 + '
        'Focal-Tversky(ET 加权) + 强增强（弹性形变/仿射/强度），纯 2D。'
        'TTA/后处理超参只在验证集选，测试集只评估一次选定配置。'
        '预计合计 <9 GPU 小时；中断后挂上一轮输出断点续训。'),
        code_cell(SETUP)]
    cells += writefile_cells(FILES)
    cells.append(code_cell(SMOKE))
    cells.append(code_cell(BODY))
    cells.append(code_cell(
        "import os\n"
        "for root, _, files in os.walk('/kaggle/working'):\n"
        "    for f in sorted(files):\n"
        "        if 'cache2d' not in root:\n"
        "            print(os.path.join(root, f))"))
    nb = notebook(cells)
    validate(nb, 'N7')
    out = os.path.join(ROOT, 'notebooks', 'N7_optimize_a7.ipynb')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    json.load(open(out, encoding='utf-8'))
    print(out, len(nb['cells']), 'cells validated')
