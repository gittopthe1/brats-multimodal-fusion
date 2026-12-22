"""合成数据冒烟测试：上 Kaggle 前必须全过。python tests/smoke_test.py"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data import PatchDataset, build_cache, make_splits, scan_cases
from src.inference import sliding_window_predict
from src.metrics import dice_score, evaluate_case, hd95
from src.models import BraTSModel, count_parameters
from src.train import DiceCELoss, save_checkpoint

PASS = []


def check(name, cond):
    status = 'PASS' if cond else 'FAIL'
    PASS.append(cond)
    print(f'[{status}] {name}')
    assert cond, name


def test_models():
    x = torch.randn(1, 4, 32, 32, 32)
    y = torch.randint(0, 4, (1, 32, 32, 32))
    for variant in ('a1', 'a2', 'a3', 'a4', 'a5'):
        model = BraTSModel(variant=variant, base_channels=4)
        logits, gates = model(x, return_gates=True)
        check(f'{variant} forward shape', logits.shape == (1, 4, 32, 32, 32))
        loss = DiceCELoss([0.2, 1.0, 0.6, 1.2])(logits, y)
        loss.backward()
        grads = [p.grad is not None for p in model.parameters() if p.requires_grad]
        check(f'{variant} backward grads', all(grads))
        print(f'    {variant} params(base4)={count_parameters(model)} loss={loss.item():.4f} '
              f'gates={sorted(gates.keys())}')
    # 门控权重模态维和为1
    model = BraTSModel(variant='a4', base_channels=4)
    _, gates = model(x, return_gates=True)
    for name, w in gates.items():
        check(f'gate {name} weights sum to 1',
              torch.allclose(w.sum(dim=1), torch.ones_like(w.sum(dim=1)), atol=1e-5))
    # 真实配置参数量
    for variant in ('a2', 'a4'):
        m = BraTSModel(variant=variant, base_channels=16)
        print(f'    {variant} params(base16)={count_parameters(m)/1e6:.2f}M')


def test_metrics():
    a = np.zeros((10, 10, 10), dtype=bool); a[2:5, 2:5, 2:5] = True
    check('dice identical = 1', dice_score(a, a) == 1.0)
    check('dice both empty = 1', dice_score(np.zeros_like(a), np.zeros_like(a)) == 1.0)
    check('dice one empty = 0', dice_score(a, np.zeros_like(a)) == 0.0)
    check('hd95 identical = 0', hd95(a, a) == 0.0)
    check('hd95 both empty = 0', hd95(np.zeros_like(a), np.zeros_like(a)) == 0.0)
    label = np.zeros((16, 16, 16), dtype=np.uint8)
    label[4:12, 4:12, 4:12] = 2
    label[6:10, 6:10, 6:10] = 1
    label[7:9, 7:9, 7:9] = 3
    m = evaluate_case(label, label)
    check('evaluate_case perfect', m['mean_dice'] == 1.0 and m['WT_hd95'] == 0.0)


def test_data_pipeline():
    import nibabel as nib
    with tempfile.TemporaryDirectory() as tmp:
        raw = os.path.join(tmp, 'MICCAI_BraTS2020_TrainingData')
        rng = np.random.default_rng(0)
        for i in range(1, 11):
            case = f'BraTS20_Training_{i:03d}'
            os.makedirs(os.path.join(raw, case))
            shape = (48, 48, 40)
            brain = np.zeros(shape, dtype=np.float32)
            brain[6:42, 6:42, 5:35] = 1
            for mod in ('flair', 't1', 't1ce', 't2'):
                vol = (brain * rng.normal(100, 15, shape)).astype(np.float32)
                nib.save(nib.Nifti1Image(vol, np.eye(4)),
                         os.path.join(raw, case, f'{case}_{mod}.nii'))
            seg = np.zeros(shape, dtype=np.uint8)
            seg[18:30, 18:30, 14:26] = 2
            seg[21:27, 21:27, 17:23] = 1
            seg[23:25, 23:25, 19:21] = 4  # 原始 ET 标签为 4
            nib.save(nib.Nifti1Image(seg, np.eye(4)),
                     os.path.join(raw, case, f'{case}_seg.nii'))
        cases = scan_cases(tmp)
        check('scan_cases finds 10', len(cases) == 10)
        cache = os.path.join(tmp, 'cache')
        stats = build_cache(cases, cache, log=lambda *a: None)
        check('cache built', len(os.listdir(cache)) == 10)
        et_vol = {c: s['label_counts'][3] for c, s in stats.items()}
        check('label 4 remapped to 3 (ET counted)', all(v > 0 for v in et_vol.values()))
        splits = make_splits(list(cases), et_vol, seed=42)
        total = sum(len(v) for v in splits.values())
        check('splits cover all, no overlap',
              total == 10 and len(set(splits['train']) & set(splits['test'])) == 0)
        # 369 例划分精确性
        ids = [f'case_{i:03d}' for i in range(369)]
        s369 = make_splits(ids, {c: i for i, c in enumerate(ids)}, seed=42)
        check('369 split = 295/37/37',
              (len(s369['train']), len(s369['val']), len(s369['test'])) == (295, 37, 37))
        ds = PatchDataset(cache, splits['train'], patch_size=32, patches_per_case=2)
        x, y = ds[0]
        check('patch shapes', x.shape == (4, 32, 32, 32) and y.shape == (32, 32, 32))
        check('patch label range', int(y.max()) <= 3)


def test_inference_and_checkpoint():
    model = BraTSModel(variant='a4', base_channels=4)
    image = np.random.default_rng(1).normal(0, 1, (4, 40, 36, 34)).astype(np.float32)
    pred = sliding_window_predict(model, image, patch=32, overlap=0.5, device='cpu')
    check('sliding window shape', pred.shape == (40, 36, 34))
    check('sliding window label range', int(pred.max()) <= 3)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'ckpt.pt')
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        save_checkpoint(path, model, opt, epoch=3, best_dice=0.5, cfg={'variant': 'a4'})
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        model2 = BraTSModel(variant='a4', base_channels=4)
        model2.load_state_dict(ckpt['model'])
        check('checkpoint save/load', ckpt['epoch'] == 3 and ckpt['best_dice'] == 0.5)


if __name__ == '__main__':
    test_models()
    test_metrics()
    test_data_pipeline()
    test_inference_and_checkpoint()
    print(f'\nALL {len(PASS)} CHECKS PASSED')
