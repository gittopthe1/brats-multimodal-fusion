#!/usr/bin/env python3
"""2D 多序列版合成数据冒烟测试：上 Kaggle 前必须全过。

覆盖：病例审计（含缺文件病例）、368 例划分人数、切片采样比例、
缓存构建与 manifest、五组模型前向/反向、注意力权重和为 1、特征修正/多尺度上下文装配、
堆叠评估、Wilcoxon 对比、检查点保存/加载、参数量统计。
运行：.venv/bin/python tests/smoke_test_2d.py
"""
import csv
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src2d.data import (audit_cases, build_slice_cache, load_manifest,
                        make_splits, select_train_z, SliceDataset, save_json)
from src2d.evaluate import compare, evaluate_cases
from src2d.models import (BraTSModel2d, CrossSequenceAttentionFusion2d,
                        FeatureCorrection2d, MultiScaleContext2d,
                        count_parameters)
from src2d.train import DiceCELoss2d, save_checkpoint

PASS = []


def check(name, cond):
    PASS.append((name, bool(cond)))
    print(('PASS' if cond else 'FAIL'), name)
    assert cond, name


def make_synthetic_cases(root, n_cases=12, depth=20):
    """造 n_cases 个完整病例 + 1 个缺 t2 的不完整病例（240x240xdepth）。"""
    import nibabel as nib
    rng = np.random.default_rng(0)
    for i in range(n_cases):
        cid = f'BraTS2021_{i:05d}'
        d = os.path.join(root, cid)
        os.makedirs(d)
        label = np.zeros((240, 240, depth), dtype=np.uint8)
        # 肿瘤团块：ED 包 NCR 包 ET（原始标签 ET=4）
        label[100:140, 100:140, 5:15] = 2
        label[110:130, 110:130, 7:13] = 1
        label[115:125, 115:125, 8:12] = 4
        nib.save(nib.Nifti1Image(label, np.eye(4)),
                 os.path.join(d, f'{cid}_seg.nii.gz'))
        for j, seq in enumerate(['flair', 't1', 't1ce', 't2']):
            vol = rng.normal(100 + 10 * j, 15, (240, 240, depth)).astype(
                np.float32)
            vol[:20] = 0
            vol[label > 0] += 50
            nib.save(nib.Nifti1Image(vol, np.eye(4)),
                     os.path.join(d, f'{cid}_{seq}.nii.gz'))
    cid = 'BraTS2021_99999'
    d = os.path.join(root, cid)
    os.makedirs(d)
    for seq in ['flair', 't1', 't1ce', 'seg']:  # 缺 t2
        nib.save(nib.Nifti1Image(np.zeros((240, 240, depth), np.float32),
                                 np.eye(4)),
                 os.path.join(d, f'{cid}_{seq}.nii.gz'))


def main():
    tmp = tempfile.mkdtemp(prefix='brats2d_smoke_')
    raw = os.path.join(tmp, 'raw')
    make_synthetic_cases(raw, n_cases=12, depth=20)

    # 1. 审计：12 完整 + 1 缺 t2
    complete, incomplete = audit_cases(raw)
    check('audit complete=12', len(complete) == 12)
    check('audit incomplete=1 missing t2',
          len(incomplete) == 1 and incomplete[0]['missing'] == ['t2'])

    # 2. 368 例划分人数（不硬断言总数，按实际数量 8:1:1）
    ids368 = [f'c{i}' for i in range(368)]
    et = {c: i * 10 for i, c in enumerate(ids368)}
    s368 = make_splits(ids368, et, seed=42)
    check('368 split 294/37/37',
          (len(s368['train']), len(s368['val']), len(s368['test']))
          == (294, 37, 37))
    check('split disjoint & complete',
          sorted(s368['train'] + s368['val'] + s368['test']) == sorted(ids368))
    check('split reproducible', make_splits(ids368, et, seed=42) == s368)

    # 3. 切片采样：阳性 10 层、深度 155、neg_ratio=0.5 -> 阴性 5 层
    keep = select_train_z(list(range(50, 60)), 155, neg_ratio=0.5,
                          seed=42, case_id='x')
    check('train sampling pos10+neg5', len(keep) == 15
          and all(z in keep for z in range(50, 60)))
    check('train sampling reproducible',
          select_train_z(list(range(50, 60)), 155, 0.5, 42, 'x') == keep)

    # 4. 缓存构建：12 例划分 10/1/1（round），训练采样、验证/测试全保留
    from src2d.data import load_label, label_stats
    et_vol = {cid: label_stats(load_label(e))['et_volume']
              for cid, e in complete.items()}
    splits = make_splits(list(complete), et_vol, seed=42)
    cache = os.path.join(tmp, 'cache2d')
    stats = build_slice_cache(complete, splits, cache, neg_ratio=0.5,
                              seed=42, shard_size=64, log=lambda *a: None)
    manifest = load_manifest(cache)
    check('manifest matches stats', len(manifest) == sum(stats['slices'].values()))
    n_train_cases = len(splits['train'])
    # 每例阳性 10 层（z=5..14），训练每例 10+5=15 层；val/test 每例 20 层
    check('train slices = cases*15',
          stats['slices']['train'] == n_train_cases * 15)
    check('val slices all kept', stats['slices']['val']
          == len(splits['val']) * 20)
    check('positive slices counted',
          stats['positive_slices']['train'] == n_train_cases * 10)

    # 5. 数据集读取与标签范围（4->3 已重映射）
    ds = SliceDataset(cache, [e for e in manifest if e['split'] == 'train'],
                      augment=True)
    x, y = ds[0]
    check('slice shape', tuple(x.shape) == (4, 224, 224)
          and tuple(y.shape) == (224, 224))
    check('label values 0..3', set(y.unique().tolist()) <= {0, 1, 2, 3})

    # 5b. preload 与 LRU 取数一致（无增强 + 同种子增强 + 乱序访问跨分片）
    train_entries = [e for e in manifest if e['split'] == 'train']
    ds_lru = SliceDataset(cache, train_entries, augment=False)
    ds_pre = SliceDataset(cache, train_entries, augment=False, preload=True,
                          log=None)
    order = list(range(len(train_entries)))[::-1]  # 逆序，跨多个分片
    check('preload matches LRU (no augment)',
          all(torch.equal(ds_pre[i][0], ds_lru[i][0])
              and torch.equal(ds_pre[i][1], ds_lru[i][1]) for i in order))
    ds_lru_aug = SliceDataset(cache, train_entries, augment=True, seed=7)
    ds_pre_aug = SliceDataset(cache, train_entries, augment=True, seed=7,
                              preload=True, log=None)
    ds_lru_aug.set_epoch(3)
    ds_pre_aug.set_epoch(3)
    check('preload matches LRU (augment, same seed/epoch)',
          all(torch.equal(ds_pre_aug[i][0], ds_lru_aug[i][0])
              and torch.equal(ds_pre_aug[i][1], ds_lru_aug[i][1])
              for i in order))
    n = len(train_entries)
    check('preload bytes accounted',
          ds_pre.preload_bytes
          == n * 4 * 224 * 224 * 2 + n * 224 * 224)
    check('preload arrays dtype',
          ds_pre._images.dtype == np.float16
          and ds_pre._labels.dtype == np.uint8)

    # 6. 五组模型前向/反向（小通道加速）+ 注意力权重和为 1 + 模块装配
    criterion = DiceCELoss2d([0.2, 1.0, 0.6, 1.2])
    xb = torch.randn(2, 4, 64, 64)
    yb = torch.randint(0, 4, (2, 64, 64))

    def n_modules(model, cls):
        return sum(1 for m in model.modules() if isinstance(m, cls))

    # 消融装配：(特征修正数, 注意力融合数, 多尺度上下文数)
    # A3 仅自适应融合；A4 完整；A5 特征修正+等权+上下文（无注意力）
    expected_modules = {
        'a1': (0, 0, 0), 'a2': (0, 0, 0), 'a3': (0, 4, 0),
        'a4': (16, 4, 1), 'a5': (16, 0, 1), 'a6': (16, 4, 0),
    }
    for variant in ('a1', 'a2', 'a3', 'a4', 'a5', 'a6'):
        model = BraTSModel2d(variant=variant, base_channels=8,
                             bottleneck_ch=64)
        logits, attn = model(xb, return_attention=True)
        loss = criterion(logits, yb)
        loss.backward()
        grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all()
                      for p in model.parameters() if p.requires_grad)
        check(f'{variant} forward/backward',
              tuple(logits.shape) == (2, 4, 64, 64) and grad_ok)
        got = (n_modules(model, FeatureCorrection2d),
               n_modules(model, CrossSequenceAttentionFusion2d),
               n_modules(model, MultiScaleContext2d))
        check(f'{variant} modules correction/attention/context',
              got == expected_modules[variant])
        if variant in ('a3', 'a4', 'a6'):
            check(f'{variant} attention F1-F4',
                  sorted(attn) == ['F1', 'F2', 'F3', 'F4'])
            for name, w in attn.items():
                check(f'{variant} {name} attention weights sum to 1',
                      torch.allclose(w.sum(dim=1),
                                     torch.ones_like(w.sum(dim=1)),
                                     atol=1e-5))
        if variant in ('a1', 'a2', 'a5'):
            check(f'{variant} no attention weights', attn == {})

    # 7. 正式通道参数量
    params = {}
    for variant in ('a1', 'a2', 'a3', 'a4', 'a5', 'a6'):
        params[variant] = count_parameters(BraTSModel2d(variant=variant))
    # 外部对比 B1–B3：前向/反向 + 参数量（小通道与正式通道）
    from src2d.models import build_model
    for variant in ('b1', 'b2', 'b3'):
        model = build_model({'variant': variant, 'base_channels': 8,
                             'bottleneck_ch': 64})
        logits, attn = model(xb, return_attention=True)
        loss = criterion(logits, yb)
        loss.backward()
        grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all()
                      for p in model.parameters() if p.requires_grad)
        check(f'{variant} forward/backward',
              tuple(logits.shape) == (2, 4, 64, 64) and grad_ok)
        check(f'{variant} no attention weights', attn == {})
        params[variant] = count_parameters(build_model({'variant': variant}))
    print('params:', {k: f'{v/1e6:.2f}M' for k, v in params.items()})
    check('a4 params < 40M', params['a4'] < 40e6)
    check('a1 < a2 < a3 < a6 < a5 < a4 params',
          params['a1'] < params['a2'] < params['a3'] < params['a6']
          < params['a5'] < params['a4'])
    check('b3 < b1 < b2 params',
          params['b3'] < params['b1'] < params['b2'])

    # 8. 堆叠评估：val 病例全切片堆回 240x240x20
    model = BraTSModel2d(variant='a4', base_channels=8, bottleneck_ch=64)
    val_entries = [e for e in manifest if e['split'] == 'val']
    per_case, summary, attention_means = evaluate_cases(
        model, cache, val_entries, splits['val'], 'cpu',
        batch_size=8, log=None)
    check('stacked eval per-case', len(per_case) == len(splits['val']))
    check('stacked eval metrics present',
          all(k in per_case[0] for k in
              ('WT_dice', 'TC_dice', 'ET_dice', 'WT_hd95', 'mean_dice',
               'slice_mean_dice')))
    check('attention means F1-F4 each 4 seqs',
          sorted(attention_means) == ['F1', 'F2', 'F3', 'F4']
          and all(len(v) == 4 for v in attention_means.values()))
    check('attention means sum to 1',
          all(abs(sum(v) - 1.0) < 1e-4 for v in attention_means.values()))

    # 9. 检查点保存/加载
    ckpt_path = os.path.join(tmp, 'best.pt')
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    save_checkpoint(ckpt_path, model, opt, epoch=3, best_dice=0.5,
                    cfg={'variant': 'a4'})
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model2 = BraTSModel2d(variant='a4', base_channels=8, bottleneck_ch=64)
    model2.load_state_dict(ckpt['model'])
    check('checkpoint roundtrip', ckpt['epoch'] == 3
          and ckpt['best_dice'] == 0.5)

    # 10. Wilcoxon 对比
    def write_csv(path, offset):
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['case_id', 'WT_dice', 'TC_dice',
                                              'ET_dice', 'mean_dice'])
            w.writeheader()
            for i in range(10):
                base = 0.7 + 0.01 * i + offset
                w.writerow({'case_id': f'c{i}', 'WT_dice': base,
                            'TC_dice': base - 0.05, 'ET_dice': base - 0.1,
                            'mean_dice': base - 0.05})
    csv_a, csv_b = os.path.join(tmp, 'a.csv'), os.path.join(tmp, 'b.csv')
    write_csv(csv_a, 0.0)
    write_csv(csv_b, 0.02)
    out = compare(csv_a, csv_b)
    check('wilcoxon compare', out['mean_dice']['n'] == 10
          and out['mean_dice']['wilcoxon_p'] < 0.05)

    # 11. 测试集评估入口（N3）：合成挂载树 + 五组小模型 best.pt 全流程
    import json as _json
    import shutil

    import yaml as _yaml

    from src2d.test_eval import locate_variant_files, run_test_eval

    fake_input = os.path.join(tmp, 'kaggle_input')
    n0_out = os.path.join(fake_input, 'brats-n0-2d-preprocess')
    os.makedirs(n0_out)
    shutil.copytree(cache, os.path.join(n0_out, 'cache2d'))
    save_json(splits, os.path.join(n0_out, 'splits2d.json'))
    # 模拟挂载布局：N1 输出含 a2/a4，N2 resume 输出含 a1/a3/a5
    cfg_dir = os.path.join(tmp, 'configs2d_small')
    os.makedirs(cfg_dir)
    for variant, src in (('a2', 'n1'), ('a4', 'n1'), ('a1', 'n2'),
                         ('a3', 'n2'), ('a5', 'n2')):
        exp_dir = os.path.join(fake_input, src, 'results2d', variant)
        os.makedirs(exp_dir)
        m = BraTSModel2d(variant=variant, base_channels=8, bottleneck_ch=64)
        o = torch.optim.AdamW(m.parameters(), lr=1e-3)
        save_checkpoint(os.path.join(exp_dir, 'best.pt'), m, o, epoch=9,
                        best_dice=0.8, cfg={'variant': variant})
        with open(os.path.join(exp_dir, 'train_log.csv'), 'w',
                  newline='') as f:
            w = csv.writer(f)
            w.writerow(['epoch', 'train_loss', 'lr', 'val_mean_dice',
                        'val_slice_mean_dice', 'seconds'])
            for ep in range(10):
                w.writerow([ep, 0.5 - 0.03 * ep, '3.00e-04',
                            0.6 + 0.02 * ep if ep % 2 else '', '', '10.0'])
        with open(os.path.join(cfg_dir, f'{variant}.yaml'), 'w') as f:
            _yaml.safe_dump({'exp_name': variant, 'variant': variant,
                             'base_channels': 8, 'bottleneck_ch': 64,
                             'eval_batch_size': 8}, f)
    found = locate_variant_files(fake_input)
    check('test_eval locate 5 checkpoints', sorted(found) == [
        'a1', 'a2', 'a3', 'a4', 'a5'])
    # 缺组必须报错，不静默跳过
    os.rename(os.path.join(fake_input, 'n2', 'results2d', 'a5', 'best.pt'),
              os.path.join(fake_input, 'n2', 'results2d', 'a5', 'best.pt.bak'))
    try:
        locate_variant_files(fake_input)
        missing_raised = False
    except AssertionError:
        missing_raised = True
    check('test_eval missing variant raises', missing_raised)
    os.rename(os.path.join(fake_input, 'n2', 'results2d', 'a5', 'best.pt.bak'),
              os.path.join(fake_input, 'n2', 'results2d', 'a5', 'best.pt'))

    out_dir = os.path.join(tmp, 'test_eval_out')
    summaries = run_test_eval(input_root=fake_input, output_dir=out_dir,
                              cfg_dir=cfg_dir, split='test')
    check('test_eval summaries 5 variants',
          sorted(summaries) == ['a1', 'a2', 'a3', 'a4', 'a5'])
    check('test_eval per-case csv rows = test cases', all(
        sum(1 for _ in open(os.path.join(
            out_dir, f'{v}_test_per_case.csv'))) - 1 == len(splits['test'])
        for v in summaries))
    check('test_eval summary json + wilcoxon written',
          os.path.exists(os.path.join(out_dir, 'summary_all_test.json'))
          and os.path.exists(os.path.join(out_dir,
                                          'wilcoxon_a4_vs_a2.json')))
    wil = _json.load(open(os.path.join(out_dir, 'wilcoxon_a4_vs_a2.json')))
    check('test_eval wilcoxon regions',
          sorted(wil['results']) == ['ET_dice', 'TC_dice', 'WT_dice',
                                     'mean_dice'])
    check('test_eval a4 attention means saved',
          sorted(summaries['a4']['attention_means'])
          == ['F1', 'F2', 'F3', 'F4'])
    figs = os.listdir(os.path.join(out_dir, 'figures'))
    check('test_eval figures written',
          'training_curves.png' in figs
          and sum(f.startswith('case_') for f in figs) == 3)

    print(f'\n{sum(1 for _, ok in PASS if ok)}/{len(PASS)} checks passed')


if __name__ == '__main__':
    main()
