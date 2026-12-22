"""训练入口：python -m src.train --config configs/a4.yaml [--resume]

每 epoch 保存 last 检查点（断点续训），验证 mean Dice 最优保存 best。
日志写 results/<exp>/train_log.csv，验证指标写 val_metrics.json。
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from .data import PatchDataset, load_cached, load_splits
from .inference import sliding_window_predict
from .metrics import evaluate_case, summarize
from .models import build_model, count_parameters


class DiceCELoss(nn.Module):
    """Dice + 交叉熵等权组合；类别权重逆频率开方（配置传入）。"""

    def __init__(self, class_weights=None):
        super().__init__()
        self.register_buffer('class_weights',
                             torch.tensor(class_weights, dtype=torch.float32)
                             if class_weights else None)

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.class_weights)
        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(target, num_classes=logits.shape[1]).permute(0, 4, 1, 2, 3).float()
        dims = (0, 2, 3, 4)
        inter = (probs * one_hot).sum(dims)
        denom = probs.sum(dims) + one_hot.sum(dims)
        dice = 1.0 - ((2 * inter + 1e-5) / (denom + 1e-5)).mean()
        return 0.5 * ce + 0.5 * dice


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def validate(model, cache_dir, case_ids, cfg, device):
    per_case = []
    for case_id in case_ids:
        image, label = load_cached(cache_dir, case_id)
        pred = sliding_window_predict(model, image, patch=cfg['patch_size'],
                                      overlap=cfg.get('val_overlap', 0.25),
                                      device=device)
        m = evaluate_case(pred, label)
        m['case_id'] = case_id
        per_case.append(m)
    return per_case, summarize(per_case)


def save_checkpoint(path, model, optimizer, epoch, best_dice, cfg):
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'epoch': epoch, 'best_dice': best_dice, 'config': cfg}, path)


def train(cfg, resume=False):
    set_seed(cfg.get('seed', 42))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    exp_dir = os.path.join(cfg.get('results_dir', 'results'), cfg['exp_name'])
    os.makedirs(exp_dir, exist_ok=True)
    splits = load_splits(cfg['splits_path'])
    dataset = PatchDataset(cfg['cache_dir'], splits['train'],
                           patch_size=cfg['patch_size'],
                           patches_per_case=cfg.get('patches_per_case', 2),
                           fg_prob=cfg.get('fg_prob', 0.7),
                           seed=cfg.get('seed', 42))
    loader = DataLoader(dataset, batch_size=cfg.get('batch_size', 2), shuffle=True,
                        num_workers=cfg.get('num_workers', 4), pin_memory=(device == 'cuda'),
                        drop_last=True)
    model = build_model(cfg).to(device)
    print(f"[{cfg['exp_name']}] params={count_parameters(model)/1e6:.2f}M device={device} "
          f"train_cases={len(splits['train'])} steps/epoch={len(loader)}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.get('lr', 2e-4),
                                  weight_decay=cfg.get('weight_decay', 1e-5))
    total_epochs = cfg['epochs']
    warmup = cfg.get('warmup_epochs', 3)

    def lr_at(epoch):
        if epoch < warmup:
            return cfg.get('lr', 2e-4) * (epoch + 1) / warmup
        t = (epoch - warmup) / max(1, total_epochs - warmup)
        return cfg.get('min_lr', 1e-6) + 0.5 * (cfg.get('lr', 2e-4) - cfg.get('min_lr', 1e-6)) * \
            (1 + np.cos(np.pi * t))

    criterion = DiceCELoss(cfg.get('class_weights')).to(device)
    scaler = torch.amp.GradScaler('cuda', enabled=(device == 'cuda'))
    accum = cfg.get('grad_accum', 1)
    start_epoch, best_dice, bad_epochs = 0, -1.0, 0
    last_path = os.path.join(exp_dir, 'last.pt')
    if resume and os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch, best_dice = ckpt['epoch'] + 1, ckpt['best_dice']
        print(f'resumed from epoch {ckpt["epoch"]}, best_dice={best_dice:.4f}', flush=True)

    log_path = os.path.join(exp_dir, 'train_log.csv')
    log_exists = os.path.exists(log_path) and resume
    with open(log_path, 'a' if log_exists else 'w', newline='') as f:
        writer = csv.writer(f)
        if not log_exists:
            writer.writerow(['epoch', 'train_loss', 'lr', 'val_mean_dice', 'seconds'])
        for epoch in range(start_epoch, total_epochs):
            t0 = time.time()
            for g in optimizer.param_groups:
                g['lr'] = lr_at(epoch)
            dataset.set_epoch(epoch)
            model.train()
            running, steps = 0.0, 0
            optimizer.zero_grad(set_to_none=True)
            for i, (x, y) in enumerate(loader):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device_type='cuda', enabled=(device == 'cuda')):
                    loss = criterion(model(x), y) / accum
                scaler.scale(loss).backward()
                running += loss.item() * accum
                steps += 1
                if (i + 1) % accum == 0 or i == len(loader) - 1:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            val_dice = ''
            if (epoch + 1) % cfg.get('val_every', 2) == 0 or epoch == total_epochs - 1:
                per_case, summary = validate(model, cfg['cache_dir'], splits['val'], cfg, device)
                val_dice = summary['mean_dice']['mean']
                with open(os.path.join(exp_dir, 'val_metrics.json'), 'w') as vf:
                    json.dump({'epoch': epoch, 'summary': summary, 'per_case': per_case},
                              vf, indent=2)
                if val_dice > best_dice:
                    best_dice, bad_epochs = val_dice, 0
                    save_checkpoint(os.path.join(exp_dir, 'best.pt'), model, optimizer,
                                    epoch, best_dice, cfg)
                else:
                    bad_epochs += cfg.get('val_every', 2)
                print(f"epoch {epoch} loss={running/max(steps,1):.4f} "
                      f"val_mean_dice={val_dice:.4f} best={best_dice:.4f}", flush=True)
            else:
                print(f"epoch {epoch} loss={running/max(steps,1):.4f}", flush=True)
            save_checkpoint(last_path, model, optimizer, epoch, best_dice, cfg)
            writer.writerow([epoch, f'{running/max(steps,1):.5f}', f"{lr_at(epoch):.2e}",
                             val_dice, f'{time.time()-t0:.1f}'])
            f.flush()
            if bad_epochs >= cfg.get('patience', 15):
                print(f'early stop at epoch {epoch}', flush=True)
                break
    print(f"[{cfg['exp_name']}] done best_val_mean_dice={best_dice:.4f}", flush=True)
    return best_dice


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    with open(args.config, encoding='utf-8') as f:
        config = yaml.safe_load(f)
    train(config, resume=args.resume)
