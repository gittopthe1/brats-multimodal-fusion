"""全指标自测：已知混淆矩阵手算对照 + 融合指标合成特征对照。

python tests/test_metrics_full.py（CPU，不依赖真实数据）
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src2d.metrics_full import (  # noqa: E402
    average_gradient_ag, binary_metrics, entropy_en, extract_fusion_maps,
    full_case_metrics, fusion_case_metrics, fusion_image_metrics,
    mutual_information_mi, profile_complexity, spatial_frequency_sf,
    ssim_global, std_sd)
from src2d.models import build_model  # noqa: E402


def close(a, b, tol=1e-9):
    return abs(a - b) < tol


def test_binary_hand_calc():
    # 4x4：真值前景 6（左上 2x3），预测前景 6（右移一列）
    true = np.zeros((4, 4), bool)
    true[:2, :3] = True
    pred = np.zeros((4, 4), bool)
    pred[:2, 1:4] = True
    # TP=4 FP=2 FN=2 TN=8 N=16
    m = binary_metrics(pred, true)
    assert close(m['acc'], 12 / 16)
    assert close(m['precision'], 4 / 6)
    assert close(m['recall'], 4 / 6)
    assert close(m['specificity'], 8 / 10)
    assert close(m['f1'], 4 / 6)
    assert close(m['dice'], 8 / 12)
    assert close(m['iou'], 4 / 8)
    assert close(m['mae'], 4 / 16)
    assert 0 < m['hd95'] <= 2 and m['asd'] > 0 and 0 <= m['nsd'] <= 1
    # 完全重合：全部最优
    m = binary_metrics(true, true)
    assert m['dice'] == 1 and m['hd95'] == 0 and m['asd'] == 0
    assert m['nsd'] == 1 and m['mae'] == 0 and m['acc'] == 1
    # 双空 / 单空口径
    empty = np.zeros((4, 4), bool)
    m = binary_metrics(empty, empty)
    assert m['dice'] == 1 and m['hd95'] == 0 and m['nsd'] == 1
    m = binary_metrics(empty, true)
    assert m['dice'] == 0 and m['recall'] == 0 and m['nsd'] == 0
    assert close(m['hd95'], np.sqrt(32))  # 4x4 对角线
    print('binary hand-calc ok')


def test_full_case_regions():
    # 标签体积 4x4x2：ET=3 一格，ED=2 一格，NCR=1 一格，预测全对
    vol = np.zeros((4, 4, 2), dtype=np.uint8)
    vol[0, 0, 0], vol[1, 1, 0], vol[2, 2, 1] = 3, 2, 1
    m = full_case_metrics(vol, vol)
    for r in ('WT', 'TC', 'ET'):
        assert m[f'{r}_dice'] == 1 and m[f'{r}_hd95'] == 0
    assert m['mean_dice'] == 1 and m['mean_nsd'] == 1
    # 预测全空：WT/TC/ET dice 均为 0
    m = full_case_metrics(np.zeros_like(vol), vol)
    assert m['mean_dice'] == 0 and m['WT_recall'] == 0
    assert m['WT_specificity'] == 1
    print('full case regions ok')


def test_fusion_synthetic():
    rng = np.random.default_rng(42)
    const = np.ones((16, 16))
    checker = (np.indices((16, 16)).sum(axis=0) % 2).astype(float)
    noise = rng.random((16, 16))
    # 常量图：熵 0、SD 0、SF 0、AG 0
    assert entropy_en(const) == 0 and std_sd(const) == 0
    assert spatial_frequency_sf(const) == 0
    assert average_gradient_ag(const) == 0
    # 棋盘格比噪声梯度/空间频率更高；噪声熵高
    assert average_gradient_ag(checker) > average_gradient_ag(noise)
    assert spatial_frequency_sf(checker) > spatial_frequency_sf(noise)
    assert entropy_en(noise) > 5
    # MI：与自身最大，与独立噪声小；SSIM 自身=1
    assert mutual_information_mi(noise, noise) > \
        mutual_information_mi(noise, rng.random((16, 16))) + 1
    assert close(ssim_global(noise, noise), 1.0, 1e-6)
    assert ssim_global(noise, rng.random((16, 16))) < 0.5
    m = fusion_image_metrics(noise, [noise, checker])
    assert set(m) == {'EN', 'SD', 'SF', 'AG', 'MI', 'SSIM'}
    assert m['MI'] > 0 and 0 <= m['SSIM'] <= 1
    print('fusion synthetic ok', {k: round(v, 3) for k, v in m.items()})


def test_fusion_maps_and_case():
    x = torch.randn(2, 4, 64, 64)
    for v in ('a2', 'a3', 'a6'):
        model = build_model({'variant': v}).eval()
        maps = extract_fusion_maps(model, x)
        assert sorted(maps) == ['F1', 'F2', 'F3', 'F4'], v
        for scale, (fused, sources) in maps.items():
            assert len(sources) == 4
            assert all(s.shape == fused.shape for s in sources), (v, scale)
    model = build_model({'variant': 'a6'}).eval()
    images = torch.randn(3, 4, 64, 64)
    labels = np.zeros((3, 64, 64), dtype=np.uint8)
    labels[0, 10:20, 10:20] = 2  # 仅第 0 片阳性
    out = fusion_case_metrics(model, images, labels, 'cpu')
    assert out is not None and 'mean_EN' in out and 'F4_MI' in out
    assert fusion_case_metrics(
        model, images, np.zeros_like(labels), 'cpu') is None
    print('fusion maps/case ok')


def test_profile_small():
    model = build_model({'variant': 'b3', 'base_channels': 8,
                         'bottleneck_ch': 64})
    prof = profile_complexity(model, 'cpu', image_size=64, warmup=1,
                              iters=3, throughput_batch=4)
    assert prof['params_total'] >= prof['params_trainable'] > 0
    assert prof['flops_G'] > 0 and prof['latency_ms_per_image'] > 0
    assert prof['fps_batch1'] > 0 and prof['throughput_images_per_s'] > 0
    assert prof['peak_gpu_mem_MB_batch16'] is None  # CPU 无显存
    print('profile ok', {k: prof[k] for k in
                         ('params_M', 'flops_G', 'fps_batch1')})


if __name__ == '__main__':
    test_binary_hand_calc()
    test_full_case_regions()
    test_fusion_synthetic()
    test_fusion_maps_and_case()
    test_profile_small()
    print('ALL PASS')
