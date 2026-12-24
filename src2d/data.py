"""2D 多序列数据：病例审计、患者级划分、轴状切片缓存与采样。

口径（2026-12-22 lao 最终决定）：
- 数据集为多序列 MRI：BraTS 四序列 FLAIR/T1/T1ce/T2 + seg 标签，已配准；
- 切成 2D 轴状切片训练以降低成本；
- Kaggle 挂载实际扫描到 368 个完整病例（ID 为 BraTS2021_xxxxx 命名），
  因此先审计完整病例（四序列 + seg 齐全），按实际数量划分，不硬断言 369。

切片几何：原始体积 240x240x155（x, y, z），沿 z 轴取轴状切片，
240x240 中心裁剪至 224x224。选中心裁剪而非缩放：BraTS 脑部已配准居中，
裁掉的 8 像素边缘基本为空气/颅骨外背景；裁剪不引入插值，标签边界不失真，
且堆叠评估时零填充回 240x240 即可与原标签逐体素对齐。

缓存格式（分片 npz，避免逐样本解压整例体积）：
  <cache_dir>/shard_XXXX.npz: images float16 [N,4,224,224], labels uint8 [N,224,224]
  <cache_dir>/manifest.json:  每条切片 {case_id, z, positive, shard, index, split}
训练集保留全部阳性切片（WT>0）+ 阴性切片采样（阴性:阳性约 1:2）；
验证/测试保留全部切片，保证病例级堆叠评估完整。
"""
import json
import os
import random

import numpy as np

SEQUENCES = ['flair', 't1', 't1ce', 't2']  # 通道顺序固定，A1 取第 0 通道 FLAIR
IMAGE_SIZE = 224
ORIG_SIZE = 240


def _find_file(filenames, case_id, suffix):
    for ext in ('.nii', '.nii.gz'):
        name = f'{case_id}_{suffix}{ext}'
        if name in filenames:
            return name
    return None


def audit_cases(root):
    """递归审计病例完整性。

    返回 (complete, incomplete)：
      complete:   {case_id: {sequence: path, ..., 'seg': path}} 四序列+seg 齐全
      incomplete: [{case_id, dir, missing: [...]}, ...] 缺文件的病例（只记录不报错）
    以 seg 文件为锚点识别病例；无 seg 的目录（如官方 validation）不计入。
    """
    complete, incomplete = {}, []
    for dirpath, _dirnames, filenames in os.walk(root):
        seg_files = [f for f in filenames
                     if f.endswith('_seg.nii') or f.endswith('_seg.nii.gz')]
        for seg_name in seg_files:
            case_id = seg_name.replace('_seg.nii.gz', '').replace('_seg.nii', '')
            entry, missing = {}, []
            for seq in SEQUENCES:
                found = _find_file(filenames, case_id, seq)
                if found is None:
                    missing.append(seq)
                else:
                    entry[seq] = os.path.join(dirpath, found)
            if missing:
                incomplete.append({'case_id': case_id, 'dir': dirpath,
                                   'missing': missing})
            else:
                entry['seg'] = os.path.join(dirpath, seg_name)
                complete[case_id] = entry
    return dict(sorted(complete.items())), incomplete


def make_splits(case_ids, et_volumes, seed=42, ratios=(0.8, 0.1, 0.1)):
    """患者级 8:1:1 划分，按 ET 体积三档分层，seed 固定。

    按实际病例数计算目标人数（如 368 -> 294/37/37），不假设总数。
    """
    rng = random.Random(seed)
    ids = sorted(case_ids, key=lambda c: et_volumes.get(c, 0))
    tiers = [ids[i::3] for i in range(3)]  # ET 体积排序后轮转分档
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


def load_label(entry):
    """读 seg 标签，4->3 重映射，返回 uint8 [240,240,155]（x,y,z）。"""
    import nibabel as nib
    label = nib.load(entry['seg']).get_fdata(dtype=np.float32).astype(np.uint8)
    label[label == 4] = 3
    return label


def label_stats(label):
    """每例标签计数、ET 体积、阳性切片 z 列表（WT>0 的轴状层）。"""
    counts = {int(k): int((label == k).sum()) for k in (0, 1, 2, 3)}
    wt_per_z = (label > 0).sum(axis=(0, 1))
    positive_z = [int(z) for z in np.nonzero(wt_per_z > 0)[0]]
    return {'label_counts': counts, 'et_volume': counts[3],
            'positive_z': positive_z, 'depth': int(label.shape[2])}


def load_case_slices(entry, image_size=IMAGE_SIZE):
    """读四序列，逐序列逐病例非零 z-score，中心裁剪，切轴状切片。

    返回 images float16 [Z,4,H,W]、label uint8 [Z,H,W]（H=W=image_size）。
    非零统计在全脑体积上计算（不用单切片统计，避免空切片数值漂移）。
    """
    import nibabel as nib
    label = load_label(entry)
    depth = label.shape[2]
    margin = (ORIG_SIZE - image_size) // 2
    crop = slice(margin, margin + image_size)
    images = np.zeros((depth, len(SEQUENCES), image_size, image_size),
                      dtype=np.float16)
    for i, seq in enumerate(SEQUENCES):
        vol = nib.load(entry[seq]).get_fdata(dtype=np.float32)
        nz = vol[vol > 0]
        mean, std = float(nz.mean()), float(nz.std()) + 1e-8
        vol = np.where(vol > 0, (vol - mean) / std, 0.0)
        # vol[x,y,z] -> 切片[z, y, x]，与标签切片方向一致
        images[:, i] = vol[crop, crop, :].transpose(2, 1, 0).astype(np.float16)
    label_slices = label[crop, crop, :].transpose(2, 1, 0).astype(np.uint8)
    return images, label_slices


def select_train_z(positive_z, depth, neg_ratio=0.5, seed=42, case_id=''):
    """训练集切片选择：阳性全保留，阴性采样至 阴性:阳性 ≈ neg_ratio:1。

    neg_ratio=0.5 即阴性:阳性约 1:2。阴性切片在全深度均匀随机抽取（固定种子，
    与 case_id 绑定保证可复现）；阴性不足时全取。
    """
    pos = sorted(positive_z)
    neg_pool = [z for z in range(depth) if z not in set(pos)]
    n_neg = min(len(neg_pool), int(round(len(pos) * neg_ratio)))
    rng = random.Random(f'{seed}:{case_id}')
    neg = sorted(rng.sample(neg_pool, n_neg)) if n_neg else []
    return sorted(pos + neg)


def build_slice_cache(cases, splits, cache_dir, neg_ratio=0.5, seed=42,
                      shard_size=1024, log=print):
    """构建分片切片缓存 + manifest。返回统计 dict。

    训练集按 select_train_z 采样；验证/测试保留全部切片。
    """
    os.makedirs(cache_dir, exist_ok=True)
    split_of = {cid: name for name, ids in splits.items() for cid in ids}
    manifest = []
    shard_images, shard_labels = [], []
    shard_idx = 0
    stats = {'cases': len(cases),
             'slices': {'train': 0, 'val': 0, 'test': 0},
             'positive_slices': {'train': 0, 'val': 0, 'test': 0}}

    def flush():
        nonlocal shard_idx, shard_images, shard_labels
        if not shard_images:
            return
        path = os.path.join(cache_dir, f'shard_{shard_idx:04d}.npz')
        np.savez_compressed(path,
                            images=np.stack(shard_images).astype(np.float16),
                            labels=np.stack(shard_labels).astype(np.uint8))
        shard_idx += 1
        shard_images, shard_labels = [], []

    for i, (case_id, entry) in enumerate(sorted(cases.items())):
        split = split_of[case_id]
        images, label_slices = load_case_slices(entry)
        depth = images.shape[0]
        positive_z = [z for z in range(depth) if (label_slices[z] > 0).any()]
        if split == 'train':
            keep_z = select_train_z(positive_z, depth, neg_ratio, seed, case_id)
        else:
            keep_z = list(range(depth))
        pos_set = set(positive_z)
        for z in keep_z:
            manifest.append({'case_id': case_id, 'z': int(z),
                             'positive': bool(z in pos_set), 'split': split,
                             'shard': shard_idx, 'index': len(shard_images)})
            shard_images.append(images[z])
            shard_labels.append(label_slices[z])
            stats['slices'][split] += 1
            if z in pos_set:
                stats['positive_slices'][split] += 1
            if len(shard_images) >= shard_size:
                flush()
        if (i + 1) % 50 == 0 or i == 0:
            log(f'slice cache {i + 1}/{len(cases)} cases, '
                f'{len(manifest)} slices so far')
    flush()
    stats['shards'] = shard_idx
    with open(os.path.join(cache_dir, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False)
    return stats


def load_manifest(cache_dir):
    with open(os.path.join(cache_dir, 'manifest.json'), encoding='utf-8') as f:
        return json.load(f)


class SliceDataset:
    """按 manifest 索引切片。

    preload=True（训练/评估默认应开）：初始化时把 entries 涉及的全部分片
    一次性解压进内存，按 entry 顺序组装 images float16 / labels uint8 数组，
    __getitem__ 直接内存取数。训练集约 29269 切片 ≈ 11.7GB 图像 + 1.5GB
    标签，Kaggle 约 30GB RAM 可承受；DataLoader fork worker 共享内存页
    （copy-on-write），不重复占用。必须预加载的原因：分片为 npz 压缩存储、
    每片 1024 切片，shuffle 随机访问数十个分片时 LRU 几乎每次都要解压
    整个分片，训练会卡在数据加载上（2026-12-23 N1 实测 1h46m 无 epoch 输出）。
    preload=False：分片 LRU 缓存（最多常驻 4 片），仅适合顺序小规模访问。

    augment: 水平/垂直翻转、90° 旋转、强度缩放平移、高斯噪声（仅训练）。
    """

    def __init__(self, cache_dir, entries, augment=False, seed=42,
                 preload=False, log=print):
        self.cache_dir = cache_dir
        self.entries = list(entries)
        self.augment = augment
        self.seed = seed
        self.epoch = 0
        self._shard_cache = {}
        self._shard_order = []
        self.preload = preload
        self._images = None
        self._labels = None
        self.preload_bytes = 0
        if preload:
            self._preload(log)

    def _preload(self, log=print):
        import time
        t0 = time.time()
        if not self.entries:
            return
        by_shard = {}
        for pos, entry in enumerate(self.entries):
            by_shard.setdefault(entry['shard'], []).append(
                (pos, entry['index']))
        images = labels = None
        for shard_idx in sorted(by_shard):
            path = os.path.join(self.cache_dir,
                                f'shard_{shard_idx:04d}.npz')
            with np.load(path) as z:
                shard_images, shard_labels = z['images'], z['labels']
            if images is None:
                images = np.empty((len(self.entries),)
                                  + shard_images.shape[1:],
                                  dtype=shard_images.dtype)
                labels = np.empty((len(self.entries),)
                                  + shard_labels.shape[1:],
                                  dtype=shard_labels.dtype)
            positions = by_shard[shard_idx]
            dst = np.array([p for p, _ in positions])
            src = np.array([i for _, i in positions])
            images[dst] = shard_images[src]
            labels[dst] = shard_labels[src]
        self._images, self._labels = images, labels
        self.preload_bytes = int(images.nbytes + labels.nbytes) \
            if images is not None else 0
        if log:
            log(f'preloaded {len(self.entries)} slices from '
                f'{len(by_shard)} shards: '
                f'{self.preload_bytes / 1e9:.2f} GB RAM '
                f'(images {images.nbytes / 1e9:.2f} GB + '
                f'labels {labels.nbytes / 1e9:.2f} GB) '
                f'in {time.time() - t0:.1f}s', flush=True)

    def __len__(self):
        return len(self.entries)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _load_shard(self, shard_idx):
        if shard_idx in self._shard_cache:
            return self._shard_cache[shard_idx]
        path = os.path.join(self.cache_dir, f'shard_{shard_idx:04d}.npz')
        with np.load(path) as z:
            data = (z['images'], z['labels'])
        self._shard_cache[shard_idx] = data
        self._shard_order.append(shard_idx)
        if len(self._shard_order) > 4:  # 最多常驻 4 个分片
            old = self._shard_order.pop(0)
            self._shard_cache.pop(old, None)
        return data

    def _augment(self, image, label, rng):
        if rng.random() < 0.5:
            image, label = image[:, :, ::-1], label[:, ::-1]
        if rng.random() < 0.5:
            image, label = image[:, ::-1], label[::-1]
        if rng.random() < 0.5:
            k = rng.choice([1, 2, 3])
            image = np.rot90(image, k, axes=(1, 2))
            label = np.rot90(label, k)
        if rng.random() < 0.3:
            image = image * rng.uniform(0.9, 1.1) + rng.uniform(-0.1, 0.1)
        if rng.random() < 0.1:
            noise = np.random.default_rng(rng.randrange(1 << 30)).normal(
                0, 0.05, image.shape).astype(np.float32)
            image = image + noise
        return np.ascontiguousarray(image), np.ascontiguousarray(label)

    def __getitem__(self, idx):
        import torch
        if self.preload:
            image = self._images[idx].astype(np.float32)
            label = self._labels[idx].astype(np.int64)
        else:
            entry = self.entries[idx]
            images, labels = self._load_shard(entry['shard'])
            image = images[entry['index']].astype(np.float32)
            label = labels[entry['index']].astype(np.int64)
        if self.augment:
            rng = random.Random(self.seed * 1000003 + self.epoch * 10007 + idx)
            image, label = self._augment(image, label, rng)
        return torch.from_numpy(np.ascontiguousarray(image)), \
            torch.from_numpy(np.ascontiguousarray(label))


def save_json(obj, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)
