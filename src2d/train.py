"""2D 训练入口：python -m src2d.train --config configs2d/a4.yaml [--resume]

Dice+CE 等权损失，AdamW，AMP，batch 16（T4），60 epoch，
验证集病例级堆叠 mean Dice 选 best，早停 patience 个 epoch 无提升。
每 epoch 保存 last 检查点（断点续训），日志 results2d/<exp>/train_log.csv。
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

from .data import SliceDataset, load_json, load_manifest
from .evaluate import evaluate_cases
from .models import build_model, count_parameters


class DiceCELoss2d(nn.Module):
    """Dice + 交叉熵等权组合；类别权重由配置传入。"""

    def __init__(self, class_weights=None):
        super().__init__()
        self.register_buffer(
            'class_weights',
            torch.tensor(class_weights, dtype=torch.float32)
            if class_weights else None)

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.class_weights)
        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(target, num_classes=logits.shape[1]) \
            .permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        inter = (probs * one_hot).sum(dims)
        denom = probs.sum(dims) + one_hot.sum(dims)
        dice = 1.0 - ((2 * inter + 1e-5) / (denom + 1e-5)).mean()
        return 0.5 * ce + 0.5 * dice



class FocalTverskyCELoss2d(nn.Module):
    """加权 CE + Focal-Tversky（A7，针对 ET 小目标召回）。

    Tversky 指数 TP/(TP+alpha*FP+beta*FN)，beta>alpha 更罚漏检；
    Focal 形式 (1-TI)^gamma 聚焦难类。前景三类平均，背景只进 CE。
    """

    def __init__(self, class_weights=None, alpha=0.3, beta=0.7,
                 gamma=0.75):
        super().__init__()
        self.register_buffer(
            'class_weights',
            torch.tensor(class_weights, dtype=torch.float32)
            if class_weights else None)
        self.alpha, self.beta, self.gamma = alpha, beta, gamma

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.class_weights)
        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(target, num_classes=logits.shape[1]) \
            .permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        tp = (probs * one_hot).sum(dims)
        fp = (probs * (1 - one_hot)).sum(dims)
        fn = ((1 - probs) * one_hot).sum(dims)
        ti = (tp + 1e-5) / (tp + self.alpha * fp + self.beta * fn + 1e-5)
        focal_tversky = ((1 - ti[1:]) ** self.gamma).mean()
        return 0.5 * ce + 0.5 * focal_tversky


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(path, model, optimizer, epoch, best_dice, cfg):
    torch.save({'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch, 'best_dice': best_dice, 'config': cfg}, path)


def train(cfg, resume=False):
    set_seed(cfg.get('seed', 42))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    exp_dir = os.path.join(cfg.get('results_dir', 'results2d'), cfg['exp_name'])
    os.makedirs(exp_dir, exist_ok=True)
    splits = load_json(cfg['splits_path'])
    manifest = load_manifest(cfg['cache_dir'])
    train_entries = [e for e in manifest if e['split'] == 'train']
    val_entries = [e for e in manifest if e['split'] == 'val']
    # preload 全量进内存：shuffle 随机访问压缩分片会卡死数据加载（见 data.py）。
    # num_workers=2，fork 共享预加载内存页，不重复占用 RAM。
    dataset = SliceDataset(cfg['cache_dir'], train_entries, augment=True,
                           seed=cfg.get('seed', 42), preload=True,
                           augment_level=cfg.get('augment_level', 'base'))
    val_dataset = SliceDataset(cfg['cache_dir'], val_entries, augment=False,
                               preload=True)
    loader = DataLoader(dataset, batch_size=cfg.get('batch_size', 16),
                        shuffle=True, num_workers=cfg.get('num_workers', 2),
                        pin_memory=(device == 'cuda'), drop_last=True)
    if device == 'cuda':
        torch.backends.cudnn.benchmark = True
    model = build_model(cfg).to(device)
    print(f"[{cfg['exp_name']}] params={count_parameters(model)/1e6:.2f}M "
          f"device={device} train_slices={len(dataset)} "
          f"steps/epoch={len(loader)} val_cases={len(splits['val'])}",
          flush=True)
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=cfg.get('lr', 3e-4),
                                  weight_decay=cfg.get('weight_decay', 1e-5))
    total_epochs = cfg.get('epochs', 60)
    warmup = cfg.get('warmup_epochs', 3)

    def lr_at(epoch):
        if epoch < warmup:
            return cfg.get('lr', 3e-4) * (epoch + 1) / warmup
        t = (epoch - warmup) / max(1, total_epochs - warmup)
        return cfg.get('min_lr', 1e-6) + 0.5 * \
            (cfg.get('lr', 3e-4) - cfg.get('min_lr', 1e-6)) * \
            (1 + np.cos(np.pi * t))

    if cfg.get('loss') == 'focal_tversky_ce':
        criterion = FocalTverskyCELoss2d(
            cfg.get('class_weights'),
            alpha=cfg.get('tversky_alpha', 0.3),
            beta=cfg.get('tversky_beta', 0.7),
            gamma=cfg.get('focal_gamma', 0.75)).to(device)
    else:
        criterion = DiceCELoss2d(cfg.get('class_weights')).to(device)
    scaler = torch.amp.GradScaler('cuda', enabled=(device == 'cuda'))
    start_epoch, best_dice, bad_epochs = 0, -1.0, 0
    last_path = os.path.join(exp_dir, 'last.pt')
    if resume and os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch, best_dice = ckpt['epoch'] + 1, ckpt['best_dice']
        print(f'resumed from epoch {ckpt["epoch"]}, '
              f'best_dice={best_dice:.4f}', flush=True)

    log_path = os.path.join(exp_dir, 'train_log.csv')
    log_exists = os.path.exists(log_path) and resume
    with open(log_path, 'a' if log_exists else 'w', newline='') as f:
        writer = csv.writer(f)
        if not log_exists:
            writer.writerow(['epoch', 'train_loss', 'lr', 'val_mean_dice',
                             'val_slice_mean_dice', 'seconds'])
        for epoch in range(start_epoch, total_epochs):
            t0 = time.time()
            for g in optimizer.param_groups:
                g['lr'] = lr_at(epoch)
            dataset.set_epoch(epoch)
            model.train()
            running, steps = 0.0, 0
            optimizer.zero_grad(set_to_none=True)
            for x, y in loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.autocast(device_type='cuda',
                                    enabled=(device == 'cuda')):
                    loss = criterion(model(x), y)
                scaler.scale(loss).backward()
                running += loss.item()
                steps += 1
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            val_dice, val_slice = '', ''
            if (epoch + 1) % cfg.get('val_every', 2) == 0 \
                    or epoch == total_epochs - 1:
                per_case, summary, _ = evaluate_cases(
                    model, cfg['cache_dir'], val_entries, splits['val'],
                    device, batch_size=cfg.get('eval_batch_size', 32),
                    log=None, dataset=val_dataset)
                val_dice = summary['mean_dice']['mean']
                val_slice = summary['slice_mean_dice']['mean']
                with open(os.path.join(exp_dir, 'val_metrics.json'), 'w') as vf:
                    json.dump({'epoch': epoch, 'summary': summary,
                               'per_case': per_case}, vf, indent=2)
                if val_dice > best_dice:
                    best_dice, bad_epochs = val_dice, 0
                    save_checkpoint(os.path.join(exp_dir, 'best.pt'), model,
                                    optimizer, epoch, best_dice, cfg)
                else:
                    bad_epochs += cfg.get('val_every', 2)
                print(f"epoch {epoch} loss={running/max(steps,1):.4f} "
                      f"val_case_dice={val_dice:.4f} "
                      f"val_slice_dice={val_slice:.4f} best={best_dice:.4f}",
                      flush=True)
            else:
                print(f"epoch {epoch} loss={running/max(steps,1):.4f}",
                      flush=True)
            save_checkpoint(last_path, model, optimizer, epoch, best_dice, cfg)
            writer.writerow([epoch, f'{running/max(steps,1):.5f}',
                             f"{lr_at(epoch):.2e}", val_dice, val_slice,
                             f'{time.time()-t0:.1f}'])
            f.flush()
            if bad_epochs >= cfg.get('patience', 12):
                print(f'early stop at epoch {epoch}', flush=True)
                break
    print(f"[{cfg['exp_name']}] done best_val_mean_dice={best_dice:.4f}",
          flush=True)
    return best_dice


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    with open(args.config, encoding='utf-8') as f:
        config = yaml.safe_load(f)
    train(config, resume=args.resume)
