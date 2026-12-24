"""单病例推理演示：加载 A1–A5 任一权重，对四序列 NIfTI 输出分割结果。

预处理与训练严格一致（src2d/data.py::load_case_slices）：逐序列逐病例
非零 z-score、240x240 中心裁剪至 224x224、轴状切片逐层推理；预测
零填充回 240x240 后堆叠为三维 mask 保存，空间信息（affine/header）
沿用输入序列文件，可直接在 ITK-SNAP / 3D Slicer 中与原图叠加查看。

输出（--out-dir）：
  <case>_pred.nii.gz   分割 mask，标签 0 背景 / 1 NCR / 2 ED / 3 ET
                       （训练口径标签 4->3；与 BraTS 原始 seg 的
                       ET=4 不同，对照时注意）
  <case>_stats.json    WT/TC/ET 体素数与体积（mL）；给了 --seg 时
                       附病例级 Dice / HD95（口径同 src/metrics.py）
  <case>_viz.png       四序列 / 真值（若有）/ 预测 / 叠加对照图，
                       默认选预测 WT 面积最大的轴状层

用法：
  # 病例目录（BraTS 命名 *_flair.nii.gz 等自动识别，seg 可选）
  python -m src2d.infer --variant a4 --weights weights/a4-best.pt \
      --case-dir /path/to/BraTS20_Training_001 --out-dir outputs/demo
  # 显式指定四个序列文件
  python -m src2d.infer --variant a3 --weights weights/a3-best.pt \
      --flair f.nii.gz --t1 t1.nii.gz --t1ce t1ce.nii.gz --t2 t2.nii.gz
  # 无真实数据时合成病例自测（随机初始化权重，仅验证流水线）
  python -m src2d.infer --variant a4 --synthetic --out-dir outputs/selftest
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src2d.data import IMAGE_SIZE, ORIG_SIZE, SEQUENCES  # noqa: E402
from src2d.models import build_model  # noqa: E402

REGIONS = {'WT': (1, 2, 3), 'TC': (1, 3), 'ET': (3,)}
LABEL_NAMES = {0: 'background', 1: 'NCR', 2: 'ED', 3: 'ET'}


def find_case_files(case_dir):
    """在病例目录里按 BraTS 命名找四序列与可选 seg。"""
    files = {}
    for seq in SEQUENCES + ['seg']:
        hits = sorted(glob.glob(os.path.join(case_dir, f'*_{seq}.nii*'))
                      + glob.glob(os.path.join(case_dir, f'{seq}.nii*')))
        if hits:
            files[seq] = hits[0]
    missing = [s for s in SEQUENCES if s not in files]
    if missing:
        raise FileNotFoundError(
            f'{case_dir} 缺少序列文件: {missing}（期望 *_flair.nii.gz 等）')
    return files


def load_volumes(files):
    """读四序列 (+可选 seg)，返回原始体积 dict 与参考 header 信息。"""
    import nibabel as nib
    vols, ref = {}, None
    for seq in SEQUENCES:
        img = nib.load(files[seq])
        vols[seq] = img.get_fdata(dtype=np.float32)  # [x,y,z]
        if ref is None:
            ref = img
    seg = None
    if files.get('seg'):
        seg = nib.load(files['seg']).get_fdata(dtype=np.float32).astype(np.uint8)
        seg[seg == 4] = 3  # 训练口径 4->3
    return vols, seg, ref


def preprocess(vols, image_size=IMAGE_SIZE):
    """与训练一致：非零 z-score + 中心裁剪 + 切轴状切片。

    返回 float32 [Z,4,H,W]（通道顺序 flair/t1/t1ce/t2）。"""
    depth = vols[SEQUENCES[0]].shape[2]
    h, w = vols[SEQUENCES[0]].shape[:2]
    my, mx = (h - image_size) // 2, (w - image_size) // 2
    crop_y, crop_x = slice(my, my + image_size), slice(mx, mx + image_size)
    images = np.zeros((depth, len(SEQUENCES), image_size, image_size),
                      dtype=np.float32)
    for i, seq in enumerate(SEQUENCES):
        vol = vols[seq]
        nz = vol[vol > 0]
        mean, std = float(nz.mean()), float(nz.std()) + 1e-8
        vol = np.where(vol > 0, (vol - mean) / std, 0.0)
        images[:, i] = vol[crop_x, crop_y, :].transpose(2, 1, 0)
    return images


def load_model(variant, weights, device):
    model = build_model({'variant': variant})
    if weights:
        ckpt = torch.load(weights, map_location='cpu', weights_only=False)
        state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt \
            else ckpt
        model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def predict_slices(model, images, device, batch_size=16):
    """逐层推理，返回预测标签 [Z,H,W] uint8 与注意力权重均值（若有）。"""
    preds, attn_sum, attn_n = [], {}, 0
    for start in range(0, len(images), batch_size):
        batch = torch.from_numpy(images[start:start + batch_size]).to(device)
        logits, attn = model(batch, return_attention=True)
        preds.append(logits.argmax(dim=1).cpu().numpy().astype(np.uint8))
        for scale, w in attn.items():  # [B,4,C] -> 通道均值后累加
            attn_sum[scale] = attn_sum.get(scale, 0) + \
                w.mean(dim=2).sum(dim=0).cpu().numpy()
        attn_n += len(batch)
    pred = np.concatenate(preds, axis=0)
    attn_means = {s: (v / attn_n).tolist() for s, v in attn_sum.items()}
    return pred, attn_means


def stack_to_volume(pred_slices, shape_xy):
    """224 切片零填充回原始平面尺寸，堆叠为 [x,y,z] 体积。"""
    depth, h, w = pred_slices.shape
    H, W = shape_xy
    vol = np.zeros((H, W, depth), dtype=np.uint8)
    my, mx = (H - h) // 2, (W - w) // 2
    vol[mx:mx + w, my:my + h, :] = pred_slices.transpose(2, 1, 0)
    return vol


def region_stats(pred_vol, zooms):
    voxel_ml = float(np.prod(zooms)) / 1000.0
    stats = {}
    for name, labels in REGIONS.items():
        n = int(np.isin(pred_vol, labels).sum())
        stats[name] = {'voxels': n, 'volume_ml': round(n * voxel_ml, 3)}
    stats['by_label'] = {
        LABEL_NAMES[k]: int((pred_vol == k).sum()) for k in LABEL_NAMES}
    return stats


def save_visualization(path, vols, seg, pred_vol, z):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(['black', '#e41a1c', '#377eb8', '#4daf4a'])
    panels = [(seq.upper(), np.rot90(vols[seq][:, :, z]), 'gray', None)
              for seq in SEQUENCES]
    if seg is not None:
        panels.append(('Ground truth', np.rot90(seg[:, :, z]), cmap, (0, 3)))
    panels.append(('Prediction', np.rot90(pred_vol[:, :, z]), cmap, (0, 3)))
    fig, axes = plt.subplots(1, len(panels) + 1,
                             figsize=(3 * (len(panels) + 1), 3.2))
    for ax, (title, img, cm, vlim) in zip(axes, panels):
        kw = {'vmin': vlim[0], 'vmax': vlim[1]} if vlim else {}
        ax.imshow(img, cmap=cm, interpolation='nearest', **kw)
        ax.set_title(title, fontsize=10)
        ax.axis('off')
    axes[-1].imshow(np.rot90(vols['flair'][:, :, z]), cmap='gray')
    overlay = np.ma.masked_where(np.rot90(pred_vol[:, :, z]) == 0,
                                 np.rot90(pred_vol[:, :, z]))
    axes[-1].imshow(overlay, cmap=cmap, vmin=0, vmax=3, alpha=0.55,
                    interpolation='nearest')
    axes[-1].set_title('FLAIR + pred overlay', fontsize=10)
    axes[-1].axis('off')
    fig.suptitle(f'axial slice z={z}  (red NCR / blue ED / green ET)',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def synthetic_case(seed=42):
    """合成病例：脑形椭球 + 三层嵌套肿瘤，四序列不同对比度。"""
    rng = np.random.default_rng(seed)
    shape = (ORIG_SIZE, ORIG_SIZE, 155)
    x, y, z = np.meshgrid(*[np.arange(s) for s in shape], indexing='ij')
    brain = (((x - 120) / 85) ** 2 + ((y - 120) / 100) ** 2
             + ((z - 77) / 65) ** 2) < 1
    r2 = (x - 95) ** 2 + (y - 130) ** 2 + (z - 80) ** 2
    seg = np.zeros(shape, dtype=np.uint8)
    seg[r2 < 32 ** 2] = 2   # ED
    seg[r2 < 20 ** 2] = 1   # NCR
    seg[(r2 < 20 ** 2) & (r2 > 13 ** 2)] = 3  # ET 环
    seg[~brain] = 0
    contrast = {  # 各序列对各标签的灰度（示意真实对比关系）
        'flair': {0: 0.45, 1: 0.55, 2: 0.95, 3: 0.75},
        't1':    {0: 0.55, 1: 0.35, 2: 0.40, 3: 0.45},
        't1ce':  {0: 0.55, 1: 0.35, 2: 0.42, 3: 1.00},
        't2':    {0: 0.40, 1: 0.70, 2: 0.95, 3: 0.60},
    }
    vols = {}
    for seq, table in contrast.items():
        vol = np.zeros(shape, dtype=np.float32)
        vol[brain] = table[0]
        for label in (1, 2, 3):
            vol[seg == label] = table[label]
        vol += rng.normal(0, 0.04, shape).astype(np.float32)
        vol[~brain] = 0
        vols[seq] = np.clip(vol, 0, None) * 1000
    return vols, seg


def run_inference(variant, weights, vols, seg, ref, out_dir, case_name,
                  device='cpu', batch_size=16, viz_z=None):
    os.makedirs(out_dir, exist_ok=True)
    images = preprocess(vols)
    model = load_model(variant, weights, device)
    pred_slices, attn_means = predict_slices(model, images, device,
                                             batch_size)
    shape_xy = vols[SEQUENCES[0]].shape[:2]
    pred_vol = stack_to_volume(pred_slices, shape_xy)
    zooms = ref.header.get_zooms()[:3] if ref is not None else (1, 1, 1)

    import nibabel as nib
    affine = ref.affine if ref is not None else np.eye(4)
    header = ref.header.copy() if ref is not None else None
    mask_path = os.path.join(out_dir, f'{case_name}_pred.nii.gz')
    nib.save(nib.Nifti1Image(pred_vol, affine, header), mask_path)

    stats = {'case': case_name, 'variant': variant, 'weights': weights,
             'regions': region_stats(pred_vol, zooms)}
    if attn_means:
        stats['attention_means'] = {
            s: dict(zip(SEQUENCES, [round(v, 4) for v in vals]))
            for s, vals in sorted(attn_means.items())}
    if seg is not None:
        from src.metrics import evaluate_case
        stats['metrics_vs_seg'] = {
            k: round(float(v), 4)
            for k, v in evaluate_case(pred_vol, seg).items()}
    stats_path = os.path.join(out_dir, f'{case_name}_stats.json')
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    if viz_z is None:
        wt_per_z = np.isin(pred_vol, REGIONS['WT']).sum(axis=(0, 1))
        viz_z = int(np.argmax(wt_per_z)) if wt_per_z.max() > 0 \
            else pred_vol.shape[2] // 2
    viz_path = os.path.join(out_dir, f'{case_name}_viz.png')
    save_visualization(viz_path, vols, seg, pred_vol, viz_z)
    return {'mask': mask_path, 'stats': stats_path, 'viz': viz_path,
            'stats_data': stats}


def main():
    p = argparse.ArgumentParser(description='BraTS 多序列 2D 分割单病例推理')
    p.add_argument('--variant', default='a4',
                   choices=['a1', 'a2', 'a3', 'a4', 'a5', 'a6', 'b1', 'b2', 'b3'])
    p.add_argument('--weights', help='best.pt 路径（Release 下载）；'
                                     '合成自测可省略（随机初始化）')
    p.add_argument('--case-dir', help='病例目录（BraTS 命名自动识别）')
    for seq in SEQUENCES + ['seg']:
        p.add_argument(f'--{seq}', help=f'{seq} NIfTI 路径')
    p.add_argument('--synthetic', action='store_true',
                   help='合成病例自测（无真实数据时验证流水线）')
    p.add_argument('--out-dir', default='outputs/infer')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available()
                   else 'cpu')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--viz-z', type=int, default=None,
                   help='可视化层号（默认预测 WT 最大层）')
    args = p.parse_args()

    if args.synthetic:
        vols, seg = synthetic_case()
        ref, case_name = None, 'synthetic_case'
    else:
        if args.case_dir:
            files = find_case_files(args.case_dir)
            case_name = os.path.basename(os.path.normpath(args.case_dir))
        else:
            files = {s: getattr(args, s) for s in SEQUENCES + ['seg']
                     if getattr(args, s)}
            missing = [s for s in SEQUENCES if s not in files]
            if missing:
                p.error(f'缺少序列: {missing}，用 --case-dir 或逐个指定')
            case_name = os.path.basename(files['flair']).split('_flair')[0]
        vols, seg, ref = load_volumes(files)

    out = run_inference(args.variant, args.weights, vols, seg, ref,
                        args.out_dir, case_name, device=args.device,
                        batch_size=args.batch_size, viz_z=args.viz_z)
    print(json.dumps(out['stats_data'], ensure_ascii=False, indent=2))
    print(f"mask : {out['mask']}\nstats: {out['stats']}\nviz  : {out['viz']}")


if __name__ == '__main__':
    main()
