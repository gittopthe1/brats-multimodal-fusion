"""CPU 前向冒烟测试：九组变体（A1–A6/B1–B3）小尺寸前向 + 推理流水线合成自测。

不依赖真实数据与权重，CI 直接跑：
  python tests/test_forward.py
也兼容 pytest 收集（test_* 函数）。
"""
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src2d.models import build_model, count_parameters  # noqa: E402

EXPECTED_PARAMS_M = {'a1': 5.49, 'a2': 5.49, 'a3': 9.31,
                     'a4': 10.18, 'a5': 10.13, 'a6': 9.49,
                     'b1': 5.58, 'b2': 7.61, 'b3': 2.92}


def test_forward_all_variants():
    x = torch.randn(2, 4, 64, 64)
    for variant in ('a1', 'a2', 'a3', 'a4', 'a5', 'a6',
                    'b1', 'b2', 'b3'):
        model = build_model({'variant': variant}).eval()
        with torch.no_grad():
            logits, attn = model(x, return_attention=True)
        assert logits.shape == (2, 4, 64, 64), (variant, logits.shape)
        assert torch.isfinite(logits).all(), variant
        params_m = count_parameters(model) / 1e6
        assert abs(params_m - EXPECTED_PARAMS_M[variant]) < 0.05, \
            (variant, params_m)
        if variant in ('a3', 'a4', 'a6'):
            assert sorted(attn) == ['F1', 'F2', 'F3', 'F4'], variant
            for scale, w in attn.items():
                # [B,4序列,C]，序列维权重和为 1
                assert w.shape[1] == 4, (variant, scale, w.shape)
                assert torch.allclose(w.sum(dim=1),
                                      torch.ones_like(w.sum(dim=1)),
                                      atol=1e-5), (variant, scale)
        else:
            assert attn == {}, variant
        print(f'{variant}: logits {tuple(logits.shape)} '
              f'params {params_m:.2f}M ok')


def test_infer_synthetic_pipeline():
    """合成病例走完整推理：预处理->预测->堆叠->mask/stats/viz 落盘。"""
    from src2d.infer import run_inference, synthetic_case
    vols, seg = synthetic_case()
    # CI 提速：只取含肿瘤的 40 层走流水线（真实推理为全部 155 层）
    vols = {k: v[:, :, 60:100] for k, v in vols.items()}
    seg = seg[:, :, 60:100]
    with tempfile.TemporaryDirectory() as tmp:
        out = run_inference('a4', None, vols, seg, None, tmp,
                            'synthetic_case', device='cpu', batch_size=32)
        for key in ('mask', 'stats', 'viz'):
            assert os.path.getsize(out[key]) > 0, key
        stats = out['stats_data']
        assert {'WT', 'TC', 'ET'} <= set(stats['regions'])
        assert 'metrics_vs_seg' in stats
        assert sorted(stats['attention_means']) == ['F1', 'F2', 'F3', 'F4']
        import nibabel as nib
        mask = nib.load(out['mask']).get_fdata()
        assert mask.shape == seg.shape, (mask.shape, seg.shape)
        assert set(np_unique(mask)) <= {0, 1, 2, 3}
    print('infer synthetic pipeline ok')


def np_unique(arr):
    import numpy as np
    return np.unique(arr).astype(int).tolist()


if __name__ == '__main__':
    test_forward_all_variants()
    test_infer_synthetic_pipeline()
    print('ALL PASS')
