"""最终评估：python -m src.evaluate --config configs/a4.yaml --split test [--tta]

输出 results/<exp>/<split>_per_case.csv 与 <split>_summary.json。
A2 vs A4 配对显著性：python -m src.evaluate --compare results/a2/test_per_case.csv results/a4/test_per_case.csv
"""
import argparse
import csv
import json
import os

import torch
import yaml

from .data import load_cached, load_splits
from .inference import sliding_window_predict
from .metrics import evaluate_case, summarize
from .models import build_model


def evaluate_split(cfg, split='test', checkpoint='best.pt', tta=False, overlap=0.5):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    exp_dir = os.path.join(cfg.get('results_dir', 'results'), cfg['exp_name'])
    ckpt = torch.load(os.path.join(exp_dir, checkpoint), map_location=device,
                      weights_only=False)
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    splits = load_splits(cfg['splits_path'])
    per_case = []
    gate_weights = []
    for case_id in splits[split]:
        image, label = load_cached(cfg['cache_dir'], case_id)
        pred = sliding_window_predict(model, image, patch=cfg['patch_size'],
                                      overlap=overlap, device=device, tta=tta)
        m = evaluate_case(pred, label)
        m['case_id'] = case_id
        per_case.append(m)
        print(case_id, {k: round(v, 4) for k, v in m.items() if k != 'case_id'}, flush=True)
    summary = summarize(per_case)
    with open(os.path.join(exp_dir, f'{split}_per_case.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(per_case[0].keys()))
        writer.writeheader()
        writer.writerows(per_case)
    with open(os.path.join(exp_dir, f'{split}_summary.json'), 'w') as f:
        json.dump({'split': split, 'tta': tta, 'checkpoint_epoch': ckpt['epoch'],
                   'summary': summary}, f, indent=2)
    print(json.dumps(summary, indent=2))
    return per_case, summary


def compare(csv_a, csv_b):
    """逐病例配对 Wilcoxon 检验（mean_dice 与各区域 Dice）。"""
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
        if all(d == 0 for d in diffs):
            p = 1.0
        else:
            p = float(wilcoxon(xa, xb).pvalue)
        out[key] = {'n': len(common), 'mean_a': sum(xa) / len(xa),
                    'mean_b': sum(xb) / len(xb), 'mean_diff_b_minus_a': sum(diffs) / len(diffs),
                    'wilcoxon_p': p}
    print(json.dumps(out, indent=2))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config')
    parser.add_argument('--split', default='test')
    parser.add_argument('--checkpoint', default='best.pt')
    parser.add_argument('--tta', action='store_true')
    parser.add_argument('--compare', nargs=2)
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        with open(args.config, encoding='utf-8') as f:
            config = yaml.safe_load(f)
        evaluate_split(config, split=args.split, checkpoint=args.checkpoint, tta=args.tta)
