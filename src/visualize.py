"""可视化：切片对照图、门控权重统计、训练曲线。"""
import csv
import os

import numpy as np

MODALITY_NAMES = ['FLAIR', 'T1', 'T1ce', 'T2']
# BraTS 惯例配色：ED 绿、NCR 红、ET 黄（标签 2/1/3）
LABEL_COLORS = {1: (1.0, 0.2, 0.2), 2: (0.2, 0.9, 0.3), 3: (1.0, 0.85, 0.1)}


def _overlay(ax, image_slice, label_slice, title):
    ax.imshow(np.rot90(image_slice), cmap='gray')
    overlay = np.zeros(label_slice.shape + (4,), dtype=np.float32)
    for lab, color in LABEL_COLORS.items():
        m = label_slice == lab
        overlay[m, :3] = color
        overlay[m, 3] = 0.55
    ax.imshow(np.rot90(overlay))
    ax.set_title(title, fontsize=10)
    ax.axis('off')


def slice_figure(image, true_label, preds, out_path, case_id=''):
    """image [4,D,H,W]；preds: {名称: label}。取肿瘤面积最大切片。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    areas = [(true_label[z] > 0).sum() for z in range(true_label.shape[0])]
    z = int(np.argmax(areas))
    n = 4 + 1 + len(preds)
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3.2))
    for i, name in enumerate(MODALITY_NAMES):
        axes[i].imshow(np.rot90(image[i, z]), cmap='gray')
        axes[i].set_title(name, fontsize=10)
        axes[i].axis('off')
    _overlay(axes[4], image[0, z], true_label[z], 'Ground Truth')
    for j, (name, pred) in enumerate(preds.items()):
        _overlay(axes[5 + j], image[0, z], pred[z], name)
    fig.suptitle(case_id)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return out_path


def gate_weight_figure(gate_stats, out_path):
    """gate_stats: {'F1': [w_flair, w_t1, w_t1ce, w_t2], ...} 各尺度平均权重。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    scales = sorted(gate_stats.keys())
    x = np.arange(len(scales))
    width = 0.2
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for m, name in enumerate(MODALITY_NAMES):
        vals = [gate_stats[s][m] for s in scales]
        ax.bar(x + (m - 1.5) * width, vals, width, label=name)
    ax.set_xticks(x, scales)
    ax.set_ylabel('Mean gate weight')
    ax.set_xlabel('Fusion scale')
    ax.set_title('Cross-modal gate weights by scale')
    ax.legend()
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return out_path


def collect_gate_stats(model, cache_dir, case_ids, patch=128, device='cpu', max_cases=37):
    """在验证/测试病例中心 Patch 上统计 F1–F4 门控权重均值。"""
    import torch
    from .data import load_cached
    model.eval()
    sums, counts = {}, 0
    with torch.no_grad():
        for case_id in case_ids[:max_cases]:
            image, label = load_cached(cache_dir, case_id)
            areas = [(label[z] > 0).sum() for z in range(label.shape[0])]
            z = int(np.argmax(areas))
            starts = []
            for i, size in enumerate(label.shape):
                center = z if i == 0 else size // 2
                starts.append(max(0, min(center - patch // 2, max(0, size - patch))))
            pad = [(0, 0)] + [(0, max(0, patch - s)) for s in label.shape]
            img = np.pad(image, pad) if any(p[1] for p in pad) else image
            crop = img[:, starts[0]:starts[0] + patch,
                       starts[1]:starts[1] + patch, starts[2]:starts[2] + patch]
            tensor = torch.from_numpy(np.ascontiguousarray(crop[None])).to(device)
            _, gates = model(tensor, return_gates=True)
            for name, w in gates.items():
                mean_w = w[0].mean(dim=1).cpu().numpy()  # [M]
                sums[name] = sums.get(name, 0) + mean_w
            counts += 1
    return {k: (v / max(counts, 1)).tolist() for k, v in sorted(sums.items())}


def training_curve(log_paths, out_path):
    """log_paths: {名称: train_log.csv 路径}"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, path in log_paths.items():
        if not os.path.exists(path):
            continue
        with open(path) as f:
            rows = list(csv.DictReader(f))
        epochs = [int(r['epoch']) for r in rows]
        axes[0].plot(epochs, [float(r['train_loss']) for r in rows], label=name)
        val = [(int(r['epoch']), float(r['val_mean_dice']))
               for r in rows if r['val_mean_dice'] not in ('', None)]
        if val:
            axes[1].plot([v[0] for v in val], [v[1] for v in val], marker='o', label=name)
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Train loss'); axes[0].legend()
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Val mean Dice'); axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return out_path
