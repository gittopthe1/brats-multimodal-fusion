"""全套评估指标：精度（区域级）+ 复杂度 + 特征融合效果。

指导教师要求对比表带全套指标（2026-12-24）。口径：
- 精度：WT/TC/ET 三区域 + 三区域均值，病例级堆叠 3D 后逐例计算
  再对病例取均值（与既有 Dice/HD95 口径一致，spacing 1mm）。
  Acc=(TP+TN)/N 含背景体素（背景占绝大多数，数值必然接近 1，
  论文表格须注明）；Precision/Recall/Specificity/F1/IoU/Dice 为
  区域二值口径；MAE=|pred-true| 均值=(FP+FN)/N，为前景错误率。
  空区域：双空 Dice/IoU/F1/Precision/Recall/Specificity/NSD=1、
  HD95/ASD=0、MAE=0；单空 Dice/IoU/F1=0、HD95/ASD=体积对角线、
  NSD=0（与 src/metrics.py 既有口径一致）。
- NSD（Normalized Surface Dice）容差 tau=2mm：双向表面点中距对方
  表面 <=2mm 的比例。
- 复杂度：同一硬件同一 batch 测（Kaggle T4）；FLOPs 为单张
  224x224 前向的卷积/转置卷积/全连接乘加 x2（MACs 口径注明）；
  延迟/FPS 为 batch=1、吞吐为 batch=16，warmup 10 次后计时
  50 次取均值；峰值显存为 batch=16 前向的 CUDA peak allocated。
- 融合效果：本方法是特征级融合而非图像融合，适配定义见
  fusion_metrics 段注释与 README「融合效果分析」。
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_erosion, distance_transform_edt

REGIONS = {'WT': (1, 2, 3), 'TC': (1, 3), 'ET': (3,)}
NSD_TAU_MM = 2.0


def _surface(mask):
    return mask & ~binary_erosion(mask)


def _surface_distances(pred_mask, true_mask, spacing=(1.0, 1.0, 1.0)):
    """双向表面点到对方表面的距离数组（mm）拼接。"""
    spacing = tuple(spacing[:pred_mask.ndim]) if len(spacing) >= pred_mask.ndim \
        else tuple(spacing) + (1.0,) * (pred_mask.ndim - len(spacing))
    pred_surf, true_surf = _surface(pred_mask), _surface(true_mask)
    dt_true = distance_transform_edt(~true_surf, sampling=spacing)
    dt_pred = distance_transform_edt(~pred_surf, sampling=spacing)
    return np.concatenate([dt_true[pred_surf], dt_pred[true_surf]])


def binary_metrics(pred_mask, true_mask, spacing=(1.0, 1.0, 1.0),
                   nsd_tau=NSD_TAU_MM):
    """单区域二值指标 dict。pred/true: bool ndarray（任意维，病例级 3D）。"""
    pred_mask = np.asarray(pred_mask, dtype=bool)
    true_mask = np.asarray(true_mask, dtype=bool)
    tp = int((pred_mask & true_mask).sum())
    fp = int((pred_mask & ~true_mask).sum())
    fn = int((~pred_mask & true_mask).sum())
    tn = int((~pred_mask & ~true_mask).sum())
    n = tp + fp + fn + tn
    diag = float(np.sqrt(sum((s * d) ** 2 for s, d in
                              zip(pred_mask.shape,
                                  spacing[:pred_mask.ndim]))))
    out = {'acc': (tp + tn) / n, 'mae': (fp + fn) / n}
    if tp + fp == 0 and tp + fn == 0:  # 双空
        out.update(precision=1.0, recall=1.0, specificity=1.0, f1=1.0,
                   dice=1.0, iou=1.0, hd95=0.0, asd=0.0, nsd=1.0)
        return out
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 1.0
    dice = 2 * tp / (2 * tp + fp + fn)
    iou = tp / (tp + fp + fn)
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    if not pred_mask.any() or not true_mask.any():  # 单空
        hd95 = asd = diag
        nsd = 0.0
    else:
        dists = _surface_distances(pred_mask, true_mask, spacing)
        hd95 = float(np.percentile(dists, 95))
        asd = float(dists.mean())
        nsd = float((dists <= nsd_tau).mean())
    out.update(precision=precision, recall=recall,
               specificity=specificity, f1=f1, dice=dice, iou=iou,
               hd95=hd95, asd=asd, nsd=nsd)
    return out


METRIC_KEYS = ('acc', 'precision', 'recall', 'specificity', 'f1', 'mae',
               'dice', 'iou', 'hd95', 'asd', 'nsd')


def full_case_metrics(pred_label, true_label, spacing=(1.0, 1.0, 1.0)):
    """病例级全指标：{WT_acc, ..., ET_nsd, mean_acc, ...}（mean 为三区域均值）。"""
    out = {}
    for region, labels in REGIONS.items():
        pm = np.isin(pred_label, labels)
        tm = np.isin(true_label, labels)
        for k, v in binary_metrics(pm, tm, spacing).items():
            out[f'{region}_{k}'] = float(v)
    for k in METRIC_KEYS:
        out[f'mean_{k}'] = float(np.mean([out[f'{r}_{k}'] for r in REGIONS]))
    return out


# ---------------- 复杂度 ----------------

def count_all_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def estimate_flops(model, input_shape=(1, 4, 224, 224), device='cpu'):
    """单张前向 FLOPs（卷积/转置卷积/全连接 MACs x2，hook 实测形状）。"""
    macs = [0]
    hooks = []

    def conv_hook(module, inp, out):
        # out: [B,Cout,H,W]；每输出元素 MACs = Cin/groups * Kh * Kw
        kh, kw = module.kernel_size
        macs[0] += (out.numel() * (module.in_channels // module.groups)
                    * kh * kw)

    def linear_hook(module, inp, out):
        macs[0] += out.numel() * module.in_features

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(torch.randn(*input_shape, device=device))
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)
    return macs[0] * 2  # FLOPs = 2 x MACs


@torch.no_grad()
def profile_complexity(model, device, image_size=224, warmup=10, iters=50,
                       throughput_batch=16):
    """同一硬件同一口径测复杂度。返回 dict（显存仅 CUDA 有值，否则 None）。"""
    model = model.to(device).eval()
    total, trainable = count_all_parameters(model)
    flops = estimate_flops(model, (1, 4, image_size, image_size), device)
    x1 = torch.randn(1, 4, image_size, image_size, device=device)
    xb = torch.randn(throughput_batch, 4, image_size, image_size,
                     device=device)

    def timed(x):
        for _ in range(warmup):
            model(x)
        if device == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        if device == 'cuda':
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters  # 秒/次

    latency_s = timed(x1)
    batch_s = timed(xb)
    peak_mb = None
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        model(xb)
        torch.cuda.synchronize()
        peak_mb = torch.cuda.max_memory_allocated() / 1024 ** 2
    return {
        'params_total': total,
        'params_trainable': trainable,
        'params_M': total / 1e6,
        'flops_G': flops / 1e9,
        'latency_ms_per_image': latency_s * 1000,
        'fps_batch1': 1.0 / latency_s,
        'throughput_images_per_s': throughput_batch / batch_s,
        'peak_gpu_mem_MB_batch16': peak_mb,
        'device': (torch.cuda.get_device_name(0)
                   if device == 'cuda' else 'CPU'),
    }


# ---------------- 融合效果（特征级融合适配） ----------------
# 本方法是特征级融合：没有像素级「融合图像」。适配定义：取某尺度
# 融合特征的通道均值图为「融合图」，各序列同尺度编码特征的通道
# 均值图为「源图」，在特征图上计算图像融合指标，衡量融合特征的
# 信息量（EN/SD/SF/AG）与对源信息的保留（MI/SSIM）。A2 拼接无
# 单序列编码分支，源图取输入序列平均池化到同尺度（注明口径差异）。
# QAB/F 需边缘强度/方向的逐像素加权，特征图上语义弱且实现成本高，
# 本轮不做，论文注明只报前六项。

def _normalize01(img):
    img = np.asarray(img, dtype=np.float64)
    lo, hi = img.min(), img.max()
    if hi - lo < 1e-12:
        return np.zeros_like(img)
    return (img - lo) / (hi - lo)


def entropy_en(img, bins=256):
    """信息熵 EN（bit）：归一化到 [0,1] 后直方图熵。"""
    hist, _ = np.histogram(_normalize01(img), bins=bins, range=(0, 1))
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def std_sd(img):
    """标准差 SD（归一化图上，反映对比度/离散程度）。"""
    return float(_normalize01(img).std())


def spatial_frequency_sf(img):
    """空间频率 SF = sqrt(RF^2 + CF^2)（行/列一阶差分均方根）。"""
    x = _normalize01(img)
    rf = np.sqrt(np.mean(np.diff(x, axis=0) ** 2)) if x.shape[0] > 1 else 0.0
    cf = np.sqrt(np.mean(np.diff(x, axis=1) ** 2)) if x.shape[1] > 1 else 0.0
    return float(np.sqrt(rf ** 2 + cf ** 2))


def average_gradient_ag(img):
    """平均梯度 AG：梯度幅值均值（清晰度）。"""
    x = _normalize01(img)
    # 前向差分（中心差分对棋盘格等高频纹理会抵消为 0）
    gy = np.diff(x, axis=0)[:, :-1]
    gx = np.diff(x, axis=1)[:-1, :]
    return float(np.sqrt((gx ** 2 + gy ** 2) / 2).mean())


def mutual_information_mi(a, b, bins=64):
    """互信息 MI（bit）：联合直方图估计。"""
    a_n, b_n = _normalize01(a).ravel(), _normalize01(b).ravel()
    joint, _, _ = np.histogram2d(a_n, b_n, bins=bins, range=[[0, 1], [0, 1]])
    pxy = joint / joint.sum()
    px, py = pxy.sum(axis=1, keepdims=True), pxy.sum(axis=0, keepdims=True)
    nz = pxy > 0
    return float((pxy[nz] * np.log2(pxy[nz] / (px @ py)[nz])).sum())


def ssim_global(a, b):
    """全局 SSIM（单窗口统计量版，C1/C2 取 (0.01)^2/(0.03)^2，值域 [0,1]）。"""
    x, y = _normalize01(a), _normalize01(b)
    mu_x, mu_y = x.mean(), y.mean()
    var_x, var_y = x.var(), y.var()
    cov = ((x - mu_x) * (y - mu_y)).mean()
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float(((2 * mu_x * mu_y + c1) * (2 * cov + c2))
                 / ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)))


def fusion_image_metrics(fused, sources):
    """融合图 + 源图列表 -> {EN, SD, SF, AG, MI(与各源图之和), SSIM(均值)}。"""
    return {
        'EN': entropy_en(fused),
        'SD': std_sd(fused),
        'SF': spatial_frequency_sf(fused),
        'AG': average_gradient_ag(fused),
        'MI': float(sum(mutual_information_mi(fused, s) for s in sources)),
        'SSIM': float(np.mean([ssim_global(fused, s) for s in sources])),
    }


@torch.no_grad()
def extract_fusion_maps(model, x):
    """取 F1–F4 融合图与源图（通道均值）。x: [B,4,H,W]。

    返回 {scale: (fused [B,H,W] numpy, sources list of [B,H,W] numpy)}。
    仅支持 a2（拼接，源图为输入池化）/ a3 / a6（注意力融合）。
    """
    model.eval()
    variant = getattr(model, 'variant', None)
    out = {}
    if variant in ('a3', 'a6'):
        per_seq = [branch(x[:, i:i + 1])
                   for i, branch in enumerate(model.branches)]
        for scale in range(4):
            feats = [per_seq[m][scale] for m in range(4)]
            fused, _ = model.fusions[scale](feats)
            out[f'F{scale + 1}'] = (
                fused.mean(dim=1).cpu().numpy(),
                [f.mean(dim=1).cpu().numpy() for f in feats])
    elif variant == 'a2':
        skips = model.encoder(x)
        for scale in range(4):
            fused = skips[scale].mean(dim=1)
            sources = [F.adaptive_avg_pool2d(
                x[:, i:i + 1], fused.shape[1:]).squeeze(1)
                for i in range(4)]
            out[f'F{scale + 1}'] = (
                fused.cpu().numpy(),
                [s.cpu().numpy() for s in sources])
    else:
        raise ValueError(f'融合分析仅支持 a2/a3/a6，收到 {variant}')
    return out


@torch.no_grad()
def fusion_case_metrics(model, images, labels, device, batch_size=32):
    """单病例融合指标：肿瘤阳性切片（真值 WT>0）逐片计算后取均值。

    images: [N,4,224,224] float tensor/numpy；labels: [N,224,224]。
    返回 {F1_EN, ..., F4_SSIM, mean_EN, ...}（mean 为四尺度均值）。
    无阳性切片返回 None。
    """
    if isinstance(images, np.ndarray):
        images = torch.from_numpy(images.astype(np.float32))
    labels = np.asarray(labels)
    pos = np.where((labels > 0).reshape(len(labels), -1).any(axis=1))[0]
    if len(pos) == 0:
        return None
    sums, counts = {}, 0
    for start in range(0, len(pos), batch_size):
        idx = pos[start:start + batch_size]
        x = images[idx].to(device)
        maps = extract_fusion_maps(model, x)
        for scale, (fused, sources) in maps.items():
            for b in range(len(idx)):
                m = fusion_image_metrics(
                    fused[b], [s[b] for s in sources])
                for k, v in m.items():
                    key = f'{scale}_{k}'
                    sums[key] = sums.get(key, 0.0) + v
        counts += len(idx)
    out = {k: v / counts for k, v in sums.items()}
    for k in ('EN', 'SD', 'SF', 'AG', 'MI', 'SSIM'):
        out[f'mean_{k}'] = float(np.mean(
            [out[f'F{s}_{k}'] for s in range(1, 5)]))
    return out
