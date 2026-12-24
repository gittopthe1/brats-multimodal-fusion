"""跨序列注意力权重可视化：从测试集 summary JSON 画权重热力图与柱状图。

数据来源：results/test_eval/test_eval/{a3,a4}_test_summary.json 的
attention_means（测试集 37 例、全部切片、通道均值后的序列权重均值，
序列顺序 flair/t1/t1ce/t2，F1 浅层 -> F4 深层）。

结论背景：权重整体接近均匀分布 0.25（范围 0.21–0.29），注意力未
形成强选择性，与 A5 等权融合不输 A4 互相印证；图中以 0.25 为
基准着色，直观呈现偏离均匀的程度。

用法：
  python tools/plot_attention.py                 # 默认路径，输出 PNG
  python tools/plot_attention.py --out figs/attn.png
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SEQUENCES = ['FLAIR', 'T1', 'T1ce', 'T2']
SCALES = ['F1', 'F2', 'F3', 'F4']
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_attention(variant, results_dir):
    path = os.path.join(results_dir, f'{variant}_test_summary.json')
    with open(path, encoding='utf-8') as f:
        means = json.load(f)['attention_means']
    return np.array([means[s] for s in SCALES])  # [4 scales, 4 sequences]


def plot(results_dir, out_path):
    data = {v: load_attention(v, results_dir) for v in ('a3', 'a4')}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8),
                             gridspec_kw={'width_ratios': [1, 1.6]})
    for row, (variant, title) in enumerate(
            [('a3', 'A3 attention fusion'),
             ('a4', 'A4 full model (correction + attention + context)')]):
        mat = data[variant]
        ax = axes[row][0]
        im = ax.imshow(mat, cmap='RdBu_r', vmin=0.19, vmax=0.31)
        ax.set_xticks(range(4), SEQUENCES)
        ax.set_yticks(range(4), [f'{s} ({"shallow" if s == "F1" else "deep" if s == "F4" else ""})'.replace(' ()', '') for s in SCALES])
        ax.set_title(f'{title}\nmean attention weight', fontsize=10)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f'{mat[i, j]:.3f}', ha='center', va='center',
                        fontsize=9,
                        color='white' if abs(mat[i, j] - 0.25) > 0.03
                        else 'black')
        fig.colorbar(im, ax=ax, shrink=0.85, label='weight (uniform = 0.25)')

        ax = axes[row][1]
        x = np.arange(4)
        width = 0.19
        for j, seq in enumerate(SEQUENCES):
            ax.bar(x + (j - 1.5) * width, mat[:, j], width, label=seq)
        ax.axhline(0.25, color='gray', linestyle='--', linewidth=1,
                   label='uniform 0.25')
        ax.set_xticks(x, SCALES)
        ax.set_ylim(0.15, 0.35)
        ax.set_ylabel('mean attention weight')
        ax.set_xlabel('fusion scale (F1 shallow -> F4 deep)')
        ax.set_title(f'{title} by scale', fontsize=10)
        ax.legend(ncol=5, fontsize=8, frameon=False)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Cross-sequence attention weights on test set '
                 '(37 cases, channel-averaged)', fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return data


def main():
    p = argparse.ArgumentParser(description='注意力权重可视化')
    p.add_argument('--results-dir',
                   default=os.path.join(ROOT, 'results', 'test_eval',
                                        'test_eval'))
    p.add_argument('--out', default=os.path.join(
        ROOT, 'results', 'test_eval', 'test_eval', 'figures',
        'attention_weights.png'))
    args = p.parse_args()
    data = plot(args.results_dir, args.out)
    for variant, mat in data.items():
        print(variant, 'weight range '
              f'{mat.min():.3f}-{mat.max():.3f} (uniform 0.25)')
    print('saved:', args.out)


if __name__ == '__main__':
    main()
