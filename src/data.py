"""数据扫描、患者级划分、预处理缓存、Patch 采样与增强。

原始数据（Kaggle BraTS2020 挂载后）:
  <root>/MICCAI_BraTS2020_TrainingData/BraTS20_Training_001/
      BraTS20_Training_001_flair.nii / _t1.nii / _t1ce.nii / _t2.nii / _seg.nii
预处理缓存: <cache>/<case_id>.npz，image float16 [4,D,H,W]，label uint8 [D,H,W]（0/1/2/3）
"""
import json
import os
import random

import numpy as np

MODALITIES = ['flair', 't1', 't1ce', 't2']  # 通道顺序固定，A1 取第0通道 FLAIR


def scan_cases(root):
    """扫描带标签病例目录，返回 {case_id: {modality: path, 'seg': path}}。"""
    cases = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        seg = [f for f in filenames if f.endswith('_seg.nii') or f.endswith('_seg.nii.gz')]
        if not seg:
            continue
        case_id = seg[0].replace('_seg.nii.gz', '').replace('_seg.nii', '')
        entry = {}
        ok = True
        for mod in MODALITIES:
            cand = [f for f in filenames
                    if f in (f'{case_id}_{mod}.nii', f'{case_id}_{mod}.nii.gz')]
            if not cand:
                ok = False
                break
            entry[mod] = os.path.join(dirpath, cand[0])
        if ok:
            entry['seg'] = os.path.join(dirpath, seg[0])
            cases[case_id] = entry
    return dict(sorted(cases.items()))


def make_splits(case_ids, et_volumes, seed=42, ratios=(0.8, 0.1, 0.1)):
    """按 ET 体积三档分层、患者级划分。et_volumes: {case_id: int}。"""
    rng = random.Random(seed)
    ids = sorted(case_ids, key=lambda c: et_volumes.get(c, 0))
    tiers = [ids[i::3] for i in range(3)]  # 按 ET 体积排序后轮转分档，保证各档分布均衡
    splits = {'train': [], 'val': [], 'test': []}
    for tier in tiers:
        tier = tier[:]
        rng.shuffle(tier)
        n = len(tier)
        n_train = int(round(n * ratios[0]))
        n_val = int(round(n * ratios[1]))
        splits['train'] += tier[:n_train]
        splits['val'] += tier[n_train:n_train + n_val]
        splits['test'] += tier[n_train + n_val:]
    # 总数校正到精确比例（369 -> 295/37/37）
    total = len(case_ids)
    target = {'train': int(round(total * ratios[0])),
              'val': int(round(total * ratios[1]))}
    target['test'] = total - target['train'] - target['val']
    for name in ('train', 'val', 'test'):
        while len(splits[name]) > target[name]:
            donor = splits[name].pop()
            need = min(splits, key=lambda k: len(splits[k]) - target[k])
            splits[need].append(donor)
    return {k: sorted(v) for k, v in splits.items()}


def preprocess_case(entry, margin=4):
    """读四模态+标签，裁剪脑部包围盒，逐模态非零 Z-score，标签 4->3。"""
    import nibabel as nib
    imgs = []
    for mod in MODALITIES:
        vol = nib.load(entry[mod]).get_fdata(dtype=np.float32)
        imgs.append(vol)
    label = nib.load(entry['seg']).get_fdata(dtype=np.float32).astype(np.uint8)
    label[label == 4] = 3
    mask = np.zeros(label.shape, dtype=bool)
    for vol in imgs:
        mask |= vol > 0
    coords = np.argwhere(mask)
    lo = np.maximum(coords.min(axis=0) - margin, 0)
    hi = np.minimum(coords.max(axis=0) + margin + 1, np.array(label.shape))
    sl = tuple(slice(int(lo[i]), int(hi[i])) for i in range(3))
    out = []
    for vol in imgs:
        v = vol[sl]
        nz = v[v > 0]
        mean, std = float(nz.mean()), float(nz.std()) + 1e-8
        v = np.where(v > 0, (v - mean) / std, 0.0)
        out.append(v.astype(np.float16))
    image = np.stack(out, axis=0)
    return image, label[sl].astype(np.uint8)


def build_cache(cases, cache_dir, log=print):
    """全量预处理并缓存为 npz；返回每例统计 {case_id: {label_counts, shape}}。"""
    os.makedirs(cache_dir, exist_ok=True)
    stats = {}
    for i, (case_id, entry) in enumerate(cases.items()):
        path = os.path.join(cache_dir, case_id + '.npz')
        if os.path.exists(path):
            with np.load(path) as z:
                label = z['label']
                shape = list(z['image'].shape)
        else:
            image, label = preprocess_case(entry)
            np.savez_compressed(path, image=image, label=label)
            shape = list(image.shape)
        counts = {int(k): int((label == k).sum()) for k in (0, 1, 2, 3)}
        stats[case_id] = {'label_counts': counts, 'shape': shape}
        if (i + 1) % 50 == 0 or i == 0:
            log(f'preprocess {i + 1}/{len(cases)}')
    return stats


def load_cached(cache_dir, case_id):
    with np.load(os.path.join(cache_dir, case_id + '.npz')) as z:
        return z['image'].astype(np.float32), z['label'].astype(np.int64)


class PatchDataset:
    """每 epoch 每例采 patches_per_case 个 Patch；前景中心采样概率 fg_prob。"""

    def __init__(self, cache_dir, case_ids, patch_size=128, patches_per_case=2,
                 fg_prob=0.7, augment=True, seed=42):
        self.cache_dir = cache_dir
        self.case_ids = list(case_ids)
        self.patch = patch_size
        self.patches_per_case = patches_per_case
        self.fg_prob = fg_prob
        self.augment = augment
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.case_ids) * self.patches_per_case

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _sample_patch(self, image, label, rng):
        p = self.patch
        shape = label.shape
        # 尺寸不足时零填充到 patch 大小
        pad = [(0, 0)] + [(0, max(0, p - s)) for s in shape]
        if any(x[1] for x in pad):
            image = np.pad(image, pad)
            label = np.pad(label, [(0, max(0, p - s)) for s in shape])
            shape = label.shape
        center = None
        if rng.random() < self.fg_prob:
            fg = np.argwhere(label > 0)
            if len(fg):
                center = fg[rng.randrange(len(fg))]
        starts = []
        for i in range(3):
            hi = shape[i] - p
            if center is not None:
                s = int(center[i]) - rng.randrange(p)
                s = max(0, min(s, hi))
            else:
                s = rng.randrange(hi + 1) if hi > 0 else 0
            starts.append(s)
        sl = tuple(slice(starts[i], starts[i] + p) for i in range(3))
        return image[(slice(None),) + sl].copy(), label[sl].copy()

    def _augment(self, image, label, rng):
        for axis in range(3):  # 随机翻转
            if rng.random() < 0.5:
                image = np.flip(image, axis=axis + 1)
                label = np.flip(label, axis=axis)
        if rng.random() < 0.5:  # 轴向 90° 旋转
            k = rng.choice([1, 2, 3])
            image = np.rot90(image, k, axes=(1, 2))
            label = np.rot90(label, k, axes=(0, 1))
        if rng.random() < 0.3:  # 强度缩放/平移
            image = image * rng.uniform(0.9, 1.1) + rng.uniform(-0.1, 0.1)
        if rng.random() < 0.1:  # 高斯噪声
            image = image + np.random.default_rng(rng.randrange(1 << 30)).normal(
                0, 0.05, image.shape).astype(np.float32)
        return np.ascontiguousarray(image), np.ascontiguousarray(label)

    def __getitem__(self, idx):
        import torch
        case_id = self.case_ids[idx // self.patches_per_case]
        rng = random.Random(self.seed * 1000003 + self.epoch * 10007 + idx)
        image, label = load_cached(self.cache_dir, case_id)
        image, label = self._sample_patch(image, label, rng)
        if self.augment:
            image, label = self._augment(image, label, rng)
        return torch.from_numpy(image), torch.from_numpy(label)


def save_splits(splits, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(splits, f, ensure_ascii=False, indent=2)


def load_splits(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)
