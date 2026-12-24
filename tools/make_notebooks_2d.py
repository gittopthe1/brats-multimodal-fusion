#!/usr/bin/env python3
"""生成自包含 Kaggle Notebook（2D 多序列版）N0/N1/N2/N3。

把 src/__init__.py、src/metrics.py（堆叠评估复用）、src2d/ 与 configs2d/
以 %%writefile 嵌入，保证 Notebook 内代码与仓库一致（私有仓库无法在
Kaggle 直接 clone）。改完代码后重跑本脚本再上传。

挂载规则：
- N0_2d_preprocess（CPU）：挂载原始数据集
  awsaf49/brats20-dataset-training-validation，审计完整病例（实际约 368，
  不硬断言），输出 cache2d/ 分片 + splits2d.json + audit2d.json。
- N1_2d_train / N2_2d_ablations（GPU T4）：挂载 N0 输出作为输入，
  代码在 /kaggle/input 下递归定位 splits2d.json 与同目录 cache2d/。
- N3_test_eval（GPU T4）：挂载 N0 输出（cache2d+splits2d.json）、
  N1 输出（results2d/a2、a4 的 best.pt）、N2 resume 输出
  （results2d/a1、a3、a5 的 best.pt）；五组 best.pt 在 test split
  37 例上一次性评估，缺任一组直接报错。预计 GPU 约 10–20 分钟。
"""
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), '..')
SRC_FILES = ['src/__init__.py', 'src/metrics.py',
             'src2d/__init__.py', 'src2d/data.py', 'src2d/models.py',
             'src2d/evaluate.py', 'src2d/train.py', 'src2d/test_eval.py']
CFG_FILES = [f'configs2d/a{i}.yaml' for i in range(1, 6)]


def code_cell(source):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {},
            'outputs': [], 'source': source.splitlines(keepends=True)}


def md_cell(source):
    return {'cell_type': 'markdown', 'metadata': {},
            'source': source.splitlines(keepends=True)}


def writefile_cells(files):
    cells = []
    for rel in files:
        with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
            content = f.read()
        if not content.strip():
            # %%writefile 正文为空会报 UsageError（旧 N0 V2 因此失败），兜底填注释
            content = '# (empty file)\n'
        cells.append(code_cell(f'%%writefile {rel}\n{content}'))
    return cells


def notebook(cells):
    return {'cells': cells,
            'metadata': {'kernelspec': {'display_name': 'Python 3',
                                        'language': 'python',
                                        'name': 'python3'},
                         'language_info': {'name': 'python',
                                           'version': '3.11'}},
            'nbformat': 4, 'nbformat_minor': 5}


SETUP = """import os, sys, subprocess
for d in ('src', 'src2d', 'configs2d'):
    os.makedirs(d, exist_ok=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'nibabel'],
               check=False)
import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
print('input dirs:', os.listdir('/kaggle/input')
      if os.path.exists('/kaggle/input') else 'none')
"""

N0_BODY = """# 审计完整病例 -> ET 分层划分 -> 2D 切片分片缓存
# 口径：多序列 MRI（FLAIR/T1/T1ce/T2 + seg），实际完整病例数以审计为准
# （此前扫描到 368 例 BraTS2021_xxxxx 命名），不硬断言 369。
import json, os
from src2d.data import (audit_cases, build_slice_cache, label_stats,
                        load_label, make_splits, save_json)

complete, incomplete = audit_cases('/kaggle/input')
print('完整病例（四序列+seg 齐全）:', len(complete))
print('不完整病例:', len(incomplete), incomplete[:10])
assert len(complete) >= 300, '完整病例过少，检查数据集挂载是否正确'

et_volumes, case_stats = {}, {}
for cid, entry in complete.items():
    st = label_stats(load_label(entry))
    et_volumes[cid] = st['et_volume']
    case_stats[cid] = st
splits = make_splits(list(complete), et_volumes, seed=42)
print('划分（患者级 8:1:1，ET 三档分层，seed 42）:',
      {k: len(v) for k, v in splits.items()})
save_json(splits, '/kaggle/working/splits2d.json')
save_json({'complete_cases': len(complete), 'incomplete': incomplete,
           'et_zero_cases': sum(1 for v in et_volumes.values() if v == 0),
           'case_stats': case_stats},
          '/kaggle/working/audit2d.json')

stats = build_slice_cache(complete, splits, '/kaggle/working/cache2d',
                          neg_ratio=0.5, seed=42)
print('切片统计:', json.dumps(stats, indent=2))
cache_bytes = sum(os.path.getsize(f'/kaggle/working/cache2d/{f}')
                  for f in os.listdir('/kaggle/working/cache2d'))
print('cache2d 总大小 GB:', round(cache_bytes / 1e9, 2))
print('N0_2D DONE')
"""

LOCATE_CACHE = """# 定位 N0 输出：训练 notebook 必须挂载 N0_2d_preprocess 的输出作为输入
import glob, json, os, shutil, yaml
splits_candidates = glob.glob('/kaggle/input/**/splits2d.json', recursive=True)
assert splits_candidates, '未找到 splits2d.json：请把 N0 的输出作为输入挂载'
splits_path = splits_candidates[0]
cache_dir = os.path.join(os.path.dirname(splits_path), 'cache2d')
assert os.path.isdir(cache_dir), f'未找到 cache2d 目录: {cache_dir}'
manifest = json.load(open(os.path.join(cache_dir, 'manifest.json')))
from collections import Counter
print('cache_dir', cache_dir)
print('splits', {k: len(v) for k, v in json.load(open(splits_path)).items()})
print('slices by split', dict(Counter(e['split'] for e in manifest)))
print('positive slices by split',
      dict(Counter(e['split'] for e in manifest if e['positive'])))

COMPLETED_VARIANTS = __COMPLETED__
RESUME_REQUIRED_VARIANTS = __RESUME_REQUIRED__

def run_experiment(variant):
    with open(f'configs2d/{variant}.yaml', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['cache_dir'] = cache_dir
    cfg['splits_path'] = splits_path
    cfg['results_dir'] = '/kaggle/working/results2d'
    # 若挂载了上一轮输出且含检查点，复制回来断点续训
    prev = glob.glob(f'/kaggle/input/**/results2d/{variant}/last.pt',
                     recursive=True)
    print(variant, 'prev checkpoints:', prev, flush=True)
    dst = f'/kaggle/working/results2d/{variant}'
    if variant in COMPLETED_VARIANTS:
        # 上一轮已早停完成：只复制结果，不重跑（省 GPU 配额）；
        # 未挂上上一轮输出时直接失败，绝不从头重跑。
        assert prev, (f'{variant} 已完成但未找到上一轮检查点：'
                      '请挂载本 notebook 上一版输出后重跑')
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        shutil.copytree(os.path.dirname(prev[0]), dst)
        import torch
        ckpt = torch.load(os.path.join(dst, 'best.pt'),
                          map_location='cpu', weights_only=False)
        print(f"{variant}: 已完成，跳过训练，"
              f"best_dice={ckpt['best_dice']:.4f}", flush=True)
        return ckpt['best_dice']
    if variant in RESUME_REQUIRED_VARIANTS:
        assert prev, (f'{variant} 必须断点续训但未找到上一轮检查点：'
                      '请挂载本 notebook 上一版输出后重跑，'
                      '不要从头训练')
    resume = False
    if prev:
        os.makedirs(dst, exist_ok=True)
        shutil.copy(prev[0], os.path.join(dst, 'last.pt'))
        for name in ('best.pt', 'train_log.csv', 'val_metrics.json'):
            src = os.path.join(os.path.dirname(prev[0]), name)
            if os.path.exists(src):
                shutil.copy(src, os.path.join(dst, name))
        resume = True
        print(f'{variant}: 找到历史检查点，断点续训')
    from src2d.train import train
    return train(cfg, resume=resume)
"""

LIST_RESULTS = """import os
for root, _, files in os.walk('/kaggle/working/results2d'):
    for f in files:
        print(os.path.join(root, f))
"""


def make_n0():
    cells = [md_cell(
        '# N0_2d 预处理：审计 + 划分 + 2D 切片缓存\n'
        '挂载数据集 `awsaf49/brats20-dataset-training-validation`，'
        'Accelerator 选 None（纯 CPU，勿开 GPU 浪费配额），Internet 打开。\n'
        '多序列 MRI（FLAIR/T1/T1ce/T2 + seg，已配准），轴状切片 224x224 中心裁剪。'
        'Save & Run All 后把本 Notebook 输出挂载给 N1/N2。'),
        code_cell(SETUP)]
    cells += writefile_cells(SRC_FILES + CFG_FILES)
    cells.append(code_cell(N0_BODY))
    return notebook(cells)


def make_train_nb(title, variants, note, completed=(), resume_required=()):
    cells = [md_cell(
        f'# {title}\n{note}\n'
        '挂载 N0_2d_preprocess 输出作为输入，开启 GPU（T4），'
        'Internet 打开，Save & Run All 后台运行。'
        '中断后重新挂载上一轮输出即可断点续训。'),
        code_cell(SETUP)]
    cells += writefile_cells(SRC_FILES + CFG_FILES)
    locate = (LOCATE_CACHE
              .replace('__COMPLETED__', repr(list(completed)))
              .replace('__RESUME_REQUIRED__', repr(list(resume_required))))
    cells.append(code_cell(locate))
    for v in variants:
        cells.append(code_cell(
            f"best = run_experiment('{v}')\n"
            f"print('{v} best val case mean dice:', best)"))
    cells.append(code_cell(LIST_RESULTS))
    return notebook(cells)


N3_BODY = """# 五组 best.pt 在 test split（37 例，此前未触碰）上一次性评估
# 缺任一组 best.pt 直接报错并打印已找到路径，不跳过。
from src2d.test_eval import run_test_eval
summaries = run_test_eval(input_root='/kaggle/input',
                          output_dir='/kaggle/working/test_eval',
                          cfg_dir='configs2d', split='test')
"""

LIST_TEST_EVAL = """import os
for root, _, files in os.walk('/kaggle/working/test_eval'):
    for f in sorted(files):
        p = os.path.join(root, f)
        print(p, round(os.path.getsize(p) / 1e6, 2), 'MB')
"""


def make_n3():
    cells = [md_cell(
        '# N3 测试集评估（五组 best.pt，test split 一次性评估）\n'
        '挂载三个输入：**N0_2d_preprocess 输出**（cache2d + splits2d.json）、'
        '**N1_2d_train 输出**（results2d/a2、a4 的 best.pt）、'
        '**N2 resume 输出**（results2d/a1、a3、a5 的 best.pt）。'
        'Accelerator 选 GPU T4 x2，Internet 打开，Save & Run All。\n'
        '测试集 37 例此前未触碰，只评估一次，不据此调参。'
        '输出 test_eval/：逐病例 CSV、五组汇总 JSON、'
        'A4 vs A2 Wilcoxon 检验、figures/ 切片对照图与训练曲线图。'
        '预计 GPU 约 10–20 分钟。'),
        code_cell(SETUP)]
    cells += writefile_cells(SRC_FILES + CFG_FILES)
    cells.append(code_cell(N3_BODY))
    cells.append(code_cell(LIST_TEST_EVAL))
    return notebook(cells)


def validate(nb, name):
    """生成后自检：JSON 可序列化、无空 %%writefile 单元格。"""
    json.dumps(nb)
    for i, cell in enumerate(nb['cells']):
        src = ''.join(cell['source'])
        if src.startswith('%%writefile'):
            body = src.split('\n', 1)[1] if '\n' in src else ''
            assert body.strip(), f'{name} cell {i} 空 writefile 正文'


if __name__ == '__main__':
    import sys
    only = sys.argv[1] if len(sys.argv) > 1 else None  # 例：n1n2 只生成训练本
    out = os.path.join(ROOT, 'notebooks')
    os.makedirs(out, exist_ok=True)
    nbs = {
        'N0_2d_preprocess.ipynb': make_n0(),
        'N1_2d_train.ipynb': make_train_nb(
            'N1_2d 主训练 A2 + A4', ['a2', 'a4'],
            'A2 四序列直接拼接基线、A4 完整模型（特征修正+跨序列注意力'
            '自适应融合+多尺度上下文），各 60 epoch，'
            'batch 16。预计合计约 5–10 GPU 小时（以首 epoch 实测为准），'
            '接近 12h 会话上限时靠检查点续训。'),
        'N2_2d_ablations.ipynb': make_train_nb(
            'N2_2d 消融 A1/A3/A5', ['a1', 'a3', 'a5'],
            'A1 单序列 FLAIR、A3 自适应融合（无特征修正/多尺度上下文）、'
            'A5 特征修正+等权平均+多尺度上下文，各 60 epoch。'
            '三组预计合计约 7–13 GPU 小时，可能需分两次运行续训。'
            '2026-12-23 Version 2 因 12h 会话上限中断：A1/A3 已早停完成'
            '（best 0.6547 / 0.8154），续跑时只复制其结果不重训；'
            'A5 停在 epoch 19，必须挂载本 notebook Version 2 输出'
            '断点续训，未挂上时代码直接报错停止，不从头训练。',
            completed=['a1', 'a3'], resume_required=['a5']),
        'N3_test_eval.ipynb': make_n3(),
    }
    for name, nb in nbs.items():
        if only == 'n1n2' and name.startswith('N0'):
            print(name, 'skipped (N0 不受模型改动影响)')
            continue
        if only == 'n3' and not name.startswith('N3'):
            print(name, 'skipped (只生成 N3，已跑完的 N0/N1/N2 不动)')
            continue
        validate(nb, name)
        with open(os.path.join(out, name), 'w', encoding='utf-8') as f:
            json.dump(nb, f, ensure_ascii=False, indent=1)
        # 回读验证 ipynb JSON 合法
        with open(os.path.join(out, name), encoding='utf-8') as f:
            json.load(f)
        print(name, len(nb['cells']), 'cells, validated')
