"""WT/TC/ET 区域 Dice 与 HD95，口径与 BraTS 官方一致。标签: 0背景 1NCR 2ED 3ET。"""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

REGIONS = {'WT': (1, 2, 3), 'TC': (1, 3), 'ET': (3,)}


def region_mask(label, region):
    return np.isin(label, REGIONS[region])


def dice_score(pred_mask, true_mask):
    pred_sum, true_sum = int(pred_mask.sum()), int(true_mask.sum())
    if pred_sum == 0 and true_sum == 0:
        return 1.0
    if pred_sum == 0 or true_sum == 0:
        return 0.0
    inter = int((pred_mask & true_mask).sum())
    return 2.0 * inter / (pred_sum + true_sum)


def _surface(mask):
    eroded = binary_erosion(mask)
    return mask & ~eroded


def hd95(pred_mask, true_mask, spacing=(1.0, 1.0, 1.0)):
    """95% Hausdorff 距离（mm）。双空记 0；单空记体积对角线距离（论文注明口径）。"""
    if not pred_mask.any() and not true_mask.any():
        return 0.0
    diag = float(np.sqrt(sum((s * d) ** 2 for s, d in zip(pred_mask.shape, spacing))))
    if not pred_mask.any() or not true_mask.any():
        return diag
    pred_surf, true_surf = _surface(pred_mask), _surface(true_mask)
    dt_true = distance_transform_edt(~true_surf, sampling=spacing)
    dt_pred = distance_transform_edt(~pred_surf, sampling=spacing)
    dists = np.concatenate([dt_true[pred_surf], dt_pred[true_surf]])
    return float(np.percentile(dists, 95))


def evaluate_case(pred_label, true_label):
    out = {}
    for region in REGIONS:
        pm, tm = region_mask(pred_label, region), region_mask(true_label, region)
        out[f'{region}_dice'] = dice_score(pm, tm)
        out[f'{region}_hd95'] = hd95(pm, tm)
    out['mean_dice'] = float(np.mean([out[f'{r}_dice'] for r in REGIONS]))
    return out


def summarize(per_case):
    """per_case: list[dict] -> {metric: {mean, std}}"""
    keys = [k for k in per_case[0] if k != 'case_id']
    return {k: {'mean': float(np.mean([c[k] for c in per_case])),
                'std': float(np.std([c[k] for c in per_case]))} for k in keys}
