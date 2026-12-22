#!/usr/bin/env python3
"""生成自包含 Kaggle Notebook N0–N3：把 src/ 与 configs/ 以 %%writefile 嵌入，
保证 Notebook 内代码与仓库版本一致（私有仓库无法在 Kaggle 直接 clone）。
改完代码后重跑本脚本再上传 Notebook。"""
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), '..')
SRC_FILES = ['src/__init__.py', 'src/data.py', 'src/models.py', 'src/metrics.py',
             'src/inference.py', 'src/train.py', 'src/evaluate.py', 'src/visualize.py']
CFG_FILES = [f'configs/a{i}.yaml' for i in range(1, 6)]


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
            # %%writefile 正文为空会报 UsageError（N0 V2 因此失败），兜底填注释
            content = '# (empty file)\n'
        cells.append(code_cell(f'%%writefile {rel}\n{content}'))
    return cells


def notebook(cells):
    return {'cells': cells,
            'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python',
                                        'name': 'python3'},
                         'language_info': {'name': 'python', 'version': '3.11'}},
            'nbformat': 4, 'nbformat_minor': 5}


SETUP = """import os, sys, subprocess
os.makedirs('src', exist_ok=True)
os.makedirs('configs', exist_ok=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'nibabel'], check=False)
import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
print('input dirs:', os.listdir('/kaggle/input') if os.path.exists('/kaggle/input') else 'none')
"""

LOCATE_CACHE = """# 定位 N0 输出挂载的 cache 与 splits.json（在 /kaggle/input 下递归查找）
import glob, json, os, shutil, yaml
splits_candidates = glob.glob('/kaggle/input/**/splits.json', recursive=True)
assert splits_candidates, '未找到 splits.json：请把 N0 的输出作为输入挂载到本 Notebook'
splits_path = splits_candidates[0]
cache_dir = os.path.join(os.path.dirname(splits_path), 'cache')
assert os.path.isdir(cache_dir), f'未找到 cache 目录: {cache_dir}'
n_cache = len([f for f in os.listdir(cache_dir) if f.endswith('.npz')])
print('cache_dir', cache_dir, 'cases', n_cache)
print('splits', {k: len(v) for k, v in json.load(open(splits_path)).items()})
assert n_cache == 369, f'缓存病例数应为 369，实际 {n_cache}'

def run_experiment(variant):
    with open(f'configs/{variant}.yaml', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['cache_dir'] = cache_dir
    cfg['splits_path'] = splits_path
    cfg['results_dir'] = '/kaggle/working/results'
    # 若挂载了上一轮输出且含检查点，复制回来断点续训
    prev = glob.glob(f'/kaggle/input/**/results/{variant}/last.pt', recursive=True)
    resume = False
    if prev:
        dst = f'/kaggle/working/results/{variant}'
        os.makedirs(dst, exist_ok=True)
        shutil.copy(prev[0], os.path.join(dst, 'last.pt'))
        best_prev = prev[0].replace('last.pt', 'best.pt')
        if os.path.exists(best_prev):
            shutil.copy(best_prev, os.path.join(dst, 'best.pt'))
        resume = True
        print(f'{variant}: 找到历史检查点，断点续训')
    from src.train import train
    return train(cfg, resume=resume)
"""


def make_n0():
    cells = [md_cell('# N0 预处理与划分\n挂载数据集 `awsaf49/brats20-dataset-training-validation`，'
                     'GPU 可关（纯 CPU 预处理）。Save & Run All 后把本 Notebook 输出挂载给 N1–N3。'),
             code_cell(SETUP)]
    cells += writefile_cells(SRC_FILES + CFG_FILES)
    cells.append(code_cell("""# 扫描病例 -> 预处理缓存 -> 划分 -> 统计
import json, os
from src.data import scan_cases, build_cache, make_splits, save_splits
cases = scan_cases('/kaggle/input')
print('带标签病例数:', len(cases))
assert len(cases) == 369, f'应为 369 例，实际 {len(cases)}，检查数据集挂载'
os.makedirs('/kaggle/working/cache', exist_ok=True)
stats = build_cache(cases, '/kaggle/working/cache')
et_volumes = {c: s['label_counts'][3] for c, s in stats.items()}
splits = make_splits(list(cases), et_volumes, seed=42)
print({k: len(v) for k, v in splits.items()})
assert (len(splits['train']), len(splits['val']), len(splits['test'])) == (295, 37, 37)
save_splits(splits, '/kaggle/working/splits.json')
with open('/kaggle/working/data_stats.json', 'w') as f:
    json.dump(stats, f, indent=2)
import numpy as np
shapes = [s['shape'] for s in stats.values()]
print('裁剪后尺寸均值:', np.mean(shapes, axis=0).round(1))
print('ET 体积为 0 的病例数:', sum(1 for v in et_volumes.values() if v == 0))
print('缓存总大小 GB:', round(sum(os.path.getsize(f'/kaggle/working/cache/{f}')
      for f in os.listdir('/kaggle/working/cache')) / 1e9, 2))
print('N0 DONE')
"""))
    return notebook(cells)


def make_train_nb(title, variants, note):
    cells = [md_cell(f'# {title}\n{note}\n挂载 N0 输出作为输入，开启 GPU（T4 x2），Save & Run All 后台运行。'),
             code_cell(SETUP)]
    cells += writefile_cells(SRC_FILES + CFG_FILES)
    cells.append(code_cell(LOCATE_CACHE))
    for v in variants:
        cells.append(code_cell(f"best = run_experiment('{v}')\nprint('{v} best val mean dice:', best)"))
    cells.append(code_cell("import os\nfor root, _, files in os.walk('/kaggle/working/results'):\n"
                           "    for f in files:\n        print(os.path.join(root, f))"))
    return notebook(cells)


if __name__ == '__main__':
    out = os.path.join(ROOT, 'notebooks')
    os.makedirs(out, exist_ok=True)
    nbs = {
        'N0_preprocess.ipynb': make_n0(),
        'N1_baseline_a2.ipynb': make_train_nb(
            'N1 基线 A2 全量训练', ['a2'], '四模态直接拼接 3D U-Net，80 epoch，预计 3–6 GPU 小时。'),
        'N2_full_a4.ipynb': make_train_nb(
            'N2 完整模型 A4 全量训练', ['a4'], '多尺度跨模态门控协同融合，80 epoch，预计 5–9 GPU 小时。'),
        'N3_ablations.ipynb': make_train_nb(
            'N3 消融 A1/A3/A5', ['a1', 'a3', 'a5'],
            '三组消融依次训练，各 50 epoch，预计合计 6–10 GPU 小时。'),
    }
    for name, nb in nbs.items():
        with open(os.path.join(out, name), 'w', encoding='utf-8') as f:
            json.dump(nb, f, ensure_ascii=False, indent=1)
        print(name, len(nb['cells']), 'cells')
