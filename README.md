# 基于自适应融合的多序列 MRI 图像分割方法设计与实现

贵州大学计算机科学与技术学院人工智能专业本科毕业设计。

BraTS 脑肿瘤四序列 MRI（FLAIR / T1 / T1ce / T2，已配准至同一空间）
切成 2D 轴状切片，训练四分支 2D U-Net：每序列每尺度先经**特征修正**
（通道重标定 + 空间重标定），再经**跨序列注意力自适应融合**
（F1–F4 多尺度）。主模型为 **A6（特征修正 + 跨序列注意力融合）**。

> **2026-12-24 指导教师意见修改轮**：等权平均与多尺度上下文叠加后
> 效果无提升且复杂度增加，按导师意见**移除**，主线定为特征修正 +
> 跨序列注意力融合（A6）；A4/A5 保留为已验证的历史消融。同时补
> 外部对比模型 B1 Attention U-Net / B2 UNet++ / B3 DeepLabv3+
> （同划分同配置），对比表带全套精度 + 复杂度指标，并做特征级
> 融合效果分析。A6/B1–B3 待 Kaggle GPU 配额刷新后按 N4→N5→N6
> 顺序运行（见「复现步骤」），结果出来前不预填任何数字。

**权重下载**：[Release v1.0-weights](https://github.com/gittopthe1/brats-multimodal-fusion/releases/tag/v1.0-weights)
（`a1-best.pt` … `a5-best.pt`）｜**模型卡**：[docs/MODEL_CARD.md](docs/MODEL_CARD.md)

## 结果速览（测试集 37 例，病例级堆叠）

| 组别 | 设置 | mean Dice | WT | TC | ET | HD95 WT/TC/ET |
|---|---|---|---|---|---|---|
| A1 | 单序列 FLAIR | 0.6556 | 0.8933 | 0.7035 | 0.3701 | 13.19 / 11.25 / 36.43 |
| A2 | 四序列直接拼接（基线） | 0.8135 | 0.9098 | 0.8129 | 0.7179 | 5.42 / 6.95 / 34.36 |
| A3 | 跨序列注意力融合（无修正、无上下文） | **0.8270** | 0.9114 | 0.8380 | 0.7318 | 4.02 / 5.37 / 24.75 |
| A4 | 完整模型（修正 + 注意力 + 多尺度上下文） | 0.8218 | 0.9102 | 0.8216 | 0.7337 | 5.71 / 7.90 / 24.82 |
| A5 | 特征修正 + 等权平均 + 多尺度上下文 | 0.8222 | 0.9090 | 0.8328 | 0.7248 | 5.55 / 5.48 / 25.01 |

> **诚实结论**：多序列显著优于单序列（0.6556 → 0.81+）；自适应融合
> （A3）均值最高，完整模型（A4）未超过 A3/A5；A4 vs A2 逐病例
> Wilcoxon 配对检验全部不显著（WT p=0.952、TC p=0.255、ET p=0.404、
> mean Dice p=0.777，n=37），不能宣称显著提升。注意力权重均值接近
> 均匀分布（0.21–0.29），与等权融合不输完整模型互相印证，模块叠加
> 边际收益递减。逐病例 CSV、汇总 JSON、检验结果见 `results/test_eval/`，
> 注意力权重图用 `python tools/plot_attention.py` 生成。

## 快速开始

```bash
git clone https://github.com/gittopthe1/brats-multimodal-fusion.git
cd brats-multimodal-fusion
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# 冒烟测试（合成数据，不依赖真实数据与权重）
.venv/bin/python tests/test_forward.py

# 单病例推理：从 Release 下载权重后（病例目录为 BraTS 命名，seg 可选）
.venv/bin/python -m src2d.infer --variant a4 --weights weights/a4-best.pt \
    --case-dir /path/to/BraTS20_Training_001 --out-dir outputs/demo
# 输出：<case>_pred.nii.gz（mask）+ <case>_stats.json（WT/TC/ET 体积，
# 有 seg 时附 Dice/HD95）+ <case>_viz.png（四序列/真值/预测对照图）

# 无真实数据时合成病例自测推理流水线
.venv/bin/python -m src2d.infer --variant a4 --synthetic --out-dir outputs/selftest

# 注意力权重可视化（读 results/test_eval 的 summary JSON）
.venv/bin/python tools/plot_attention.py
```

训练与评估在 Kaggle 上完成（见「复现步骤」）；本地入口为
`src2d/train.py` 与 `src2d/evaluate.py`，配置见 `configs2d/a1–a6.yaml`、`b1–b3.yaml`，
需要先按 `src2d/data.py` 的缓存格式准备切片分片与划分文件。

## 方法架构

```mermaid
flowchart TD
    subgraph IN["输入 224×224 轴状切片（逐序列非零 z-score）"]
        F[FLAIR] --- T1[T1] --- T1C[T1ce] --- T2[T2]
    end
    F --> B1[编码分支 1<br/>32/64/128/256]
    T1 --> B2[编码分支 2]
    T1C --> B3[编码分支 3]
    T2 --> B4[编码分支 4]
    B1 & B2 & B3 & B4 --> C["特征修正（每序列每尺度）<br/>通道重标定 GAP→MLP→sigmoid<br/>+ 空间重标定 1×1 conv→sigmoid"]
    C --> FU["跨序列注意力自适应融合 F1–F4<br/>共享 MLP 生成通道级权重<br/>序列维 softmax 加权求和"]
    FU --> SK[多尺度融合特征<br/>作跳跃连接]
    SK --> BN["瓶颈 14×14×256<br/>（A4/A5 历史消融含 ASPP 上下文<br/>A6 主模型已按导师意见移除）"]
    BN --> DEC[解码器<br/>逐级上采样 + 跳跃拼接]
    SK -.-> DEC
    DEC --> OUT["四类分割<br/>背景 / NCR / ED / ET"]
```

消融装配（`src2d/models.py::VARIANT_SPECS`，五组共用同一代码路径）：

| 编号 | 特征修正 | 融合方式 | 多尺度上下文 | 参数量 | 验证的问题 |
|---|---|---|---|---|---|
| A1 | — | 单编码器（仅 FLAIR） | — | 5.49M | 多序列输入的增益 |
| A2 | — | 单编码器（四序列拼接） | — | 5.49M | 无显式融合机制的基线 |
| A3 | ✗ | 跨序列注意力 | ✗ | 9.31M | 特征修正 + 上下文的联合增益 |
| A4 | ✓ | 跨序列注意力 | ✓ | 10.18M | 完整模型整体效果 |
| A5 | ✓ | 等权平均 | ✓ | 10.13M | 注意力自适应加权的贡献（历史消融，已移除） |
| **A6** | ✓ | 跨序列注意力 | ✗ | 9.49M | **主模型**：删等权/上下文后修正+注意力（待跑） |

外部对比（四序列拼接输入，`src2d/compare_models.py`，同划分/预处理/
损失/训练配置，通道宽度 32/64/128/256 与主模型一致）：

| 编号 | 模型 | 参数量 | 说明 |
|---|---|---|---|
| B1 | Attention U-Net | 5.58M | 跳跃连接注意力门（Oktay et al. 2018） |
| B2 | UNet++ | 7.61M | 嵌套密集跳跃连接（Zhou et al. 2018） |
| B3 | DeepLabv3+ | 2.92M | ASPP dilation 1/6/12/18 + 解码器（Chen et al. 2018） |

训练：Dice+CE 损失（类权重 0.2/1.0/0.6/1.2），AdamW lr 3e-4，
batch 16，AMP，60 epoch，验证病例级 mean Dice 早停（patience 12），
Kaggle T4。通道 32/64/128/256，瓶颈 256。

## 对比实验计划（全指标，待 N4–N6 运行后填）

精度或复杂度任一占优都算优势，九组同表如实呈现，不挑数据。
精度口径：WT/TC/ET 三区域 + 均值，病例级堆叠 3D 后逐例计算再取
均值；复杂度同一硬件（Kaggle T4）同一 batch 测。指标实现见
`src2d/metrics_full.py`，总表由 N6 产出
`full_eval/full_metrics_summary.csv`（一行一模型，含逐区域列；
下表为 mean 列摘录模板，结果未出前留空）。

| 模型 | Acc | Prec | Recall | Spec | F1 | MAE | Dice | IoU | HD95 | ASD | NSD(2mm) | 参数量 | FLOPs | 延迟ms | FPS | 吞吐img/s | 峰值显存MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 单序列 | | | | | | | 0.6556 | | | | | 5.49M | | | | | |
| A2 拼接基线 | | | | | | | 0.8135 | | | | | 5.49M | | | | | |
| A3 注意力融合 | | | | | | | 0.8270 | | | | | 9.31M | | | | | |
| A4 完整（历史） | | | | | | | 0.8218 | | | | | 10.18M | | | | | |
| A5 等权（历史） | | | | | | | 0.8222 | | | | | 10.13M | | | | | |
| **A6 主模型** | | | | | | | 待跑 | | | | | 9.49M | | | | | |
| B1 Attention U-Net | | | | | | | 待跑 | | | | | 5.58M | | | | | |
| B2 UNet++ | | | | | | | 待跑 | | | | | 7.61M | | | | | |
| B3 DeepLabv3+ | | | | | | | 待跑 | | | | | 2.92M | | | | | |

口径注明：Acc=(TP+TN)/N **含背景**（背景占绝大多数，接近 1 属正常）；
Precision/Recall/Specificity/F1/IoU/Dice 为区域二值口径；
MAE=(FP+FN)/N 为前景错误率；NSD 容差 2mm；空区域双空
Dice/IoU/F1/NSD=1、HD95/ASD=0，单空 Dice/IoU/F1/NSD=0、
HD95/ASD=体积对角线；FLOPs 为单张 224×224 前向 2×MACs；
延迟/FPS 为 batch=1（warmup 10 + 计时 50 次），吞吐与峰值显存
为 batch=16。A1–A5 已有 Dice 为既有测试集结果，其余全指标由 N6
挂已有权重补跑。

## 融合效果分析（特征级融合适配）

本方法是**特征级融合**，没有像素级「融合图像」，图像融合指标需
适配定义：取 F1–F4 融合特征的**通道均值图**为「融合图」，各序列
同尺度编码特征的通道均值图为「源图」（A2 拼接无单序列编码分支，
源图取输入序列平均池化到同尺度，口径差异在表中注明），在特征图上
计算 EN（信息熵）、SD（标准差）、SF（空间频率）、AG（平均梯度）、
MI（融合图与四源图互信息之和）、SSIM（与各源图均值），衡量融合
特征的信息量与对源信息的保留。QAB/F 需边缘强度/方向逐像素加权，
在特征图上语义弱且实现成本高，本轮不做并注明。测试集 37 例：
肿瘤阳性切片逐片计算、逐例均值、37 例再均值，对比 a2 拼接 /
a3 注意力 / a6 主模型，N6 产出 `full_eval/fusion_metrics.csv`。
实现见 `src2d/metrics_full.py`，合成特征自测见
`tests/test_metrics_full.py`。

## 数据说明与划分

- 主数据：Kaggle `awsaf49/brats20-dataset-training-validation`，实际扫描到
  **368 个完整病例**（ID 为 `BraTS2021_xxxxx` 命名，非页面宣称的 369；
  预处理先审计四序列 + seg 齐全，按实际数量划分，不硬断言总数）。
- 划分：患者级 8:1:1（train 294 / val 37 / test 37），种子 42，
  按 ET 体积三档分层，避免同患者切片跨集泄漏。
- 切片：轴状切片 240×240 **中心裁剪至 224×224**（脑部已配准居中，
  裁剪无插值、标签不失真，堆叠评估时零填充回 240 对齐）；逐序列逐病例
  非零 z-score；标签 4→3（背景 / NCR / ED / ET）。
- 采样：训练集阳性切片（WT>0）全保留 + 阴性采样至阴性:阳性约 1:2
  （训练切片 29,269）；验证/测试保留全部 155 层（各 5,735 切片），
  保证病例级堆叠评估完整。
- 指标：切片级 Dice（阳性切片）+ 病例级堆叠 3D Dice / HD95
  （WT / TC / ET），逐病例 CSV + 汇总 JSON，A4 vs A2 配对 Wilcoxon 检验。
  空区域口径：真值与预测均空 Dice=1、HD95=0；一方为空 Dice=0、
  HD95 取体积对角线（ET 的 HD95 均值因此被空预测拉高，见逐病例数据）。

BraTS 数据用于学术研究，引用官方文献（Menze et al. 2015；
Bakas et al. 2017/2018），不以 Kaggle 上传者标注的许可证为依据。
原始数据与模型权重不提交到本仓库（权重见 Release）。

## 复现步骤（Kaggle）

Notebook 由 `tools/make_notebooks_2d.py` 生成（自包含 `%%writefile`
嵌入，生成时自检无空单元格），只做挂载与调用，业务逻辑都在 `src2d/`。

1. **N0 预处理**（`notebooks/N0_2d_preprocess.ipynb`，CPU，
   Kaggle `brats-n0-2d-preprocess`）：挂载原始数据集 → 审计完整病例 →
   ET 分层划分（`splits2d.json`）→ 切片分片缓存（`cache2d/`）。
   输出保存后挂载给 N1/N2。
2. **N1 主训练**（`notebooks/N1_2d_train.ipynb`，GPU T4，
   `brats-n1-2d-train`）：A2 + A4 各 60 epoch（早停），每 epoch 存
   检查点可断点续训。
3. **N2 消融**（`notebooks/N2_2d_ablations.ipynb`，GPU，
   `brats-n2-2d-ablations-resume`）：A1 / A3 / A5；单次会话 12 小时
   上限内未跑完时，用上一轮输出作输入续训（被取消版本的输出不能
   直接挂载，需先复制为数据集，见 `docs/DECISIONS.md`）。
4. **N3 测试集评估**（`notebooks/N3_test_eval.ipynb`，GPU，
   `brats-n3-test-eval`）：挂 N0/N1/N2 三个输出，五组 best 权重在
   测试集评估一次，产出逐病例 CSV、汇总 JSON、Wilcoxon 检验与图件，
   即本仓库 `results/test_eval/` 的内容。
5. **N4 主模型+对比**（`notebooks/N4_train_a6_b1.ipynb`，GPU T4）：
   A6 + B1 各 60 epoch，挂 N0 输出，检查点断点续训。
6. **N5 对比**（`notebooks/N5_train_b2_b3.ipynb`，GPU T4）：
   B2 + B3 各 60 epoch，挂 N0 输出。
7. **N6 全指标+融合分析**（`notebooks/N6_full_eval.ipynb`，GPU T4）：
   挂 N0/N1/N2/N4/N5 五个输出，九组全指标总表 + a2/a3/a6 融合
   指标，产出 `full_eval/`。

> **运行顺序与配额**：Kaggle 本周 GPU 配额仅剩约 2 小时，
> **不要立即启动 N4/N5**；待配额刷新后按 N4 → N5 → N6 顺序运行
> （N4/N5 各约 4–8 GPU 小时，N6 约 30–60 分钟）。

挂载硬规则：N1/N2 必须挂载 N0 的输出（代码在 `/kaggle/input` 下递归
定位 `splits2d.json` 与同目录 `cache2d/`）。本地冒烟测试
`tests/smoke_test_2d.py` 全过才上 Kaggle；CI 跑不依赖数据的
`tests/test_forward.py` 与注意力绘图。

## 仓库结构

```
configs2d/          九组实验 YAML 配置（a1–a6、b1–b3）
src2d/
  data.py           病例审计、患者级划分、切片缓存、采样与增强
  models.py         四分支 2D U-Net、特征修正、注意力融合、多尺度上下文
  compare_models.py 外部对比 B1 Attention U-Net / B2 UNet++ / B3 DeepLabv3+
  metrics_full.py   全套精度/复杂度指标 + 特征融合效果指标
  full_eval.py      九组全指标总表 + 融合分析入口（N6）
  train.py          训练循环、验证（堆叠评估）、检查点与断点续训
  evaluate.py       切片级 + 病例级堆叠评估、Wilcoxon 配对检验
  test_eval.py      测试集一次性评估入口（N3）
  infer.py          单病例推理 CLI（mask + 体积统计 + 对照图）
src/                旧 3D 路径共享指标模块 + 已停用的 3D 代码（见文末）
tools/
  make_notebooks_2d.py  生成 Kaggle notebook
  plot_attention.py     注意力权重热力图/柱状图
tests/
  test_forward.py   CPU 前向 + 推理流水线冒烟（CI）
  test_metrics_full.py 全指标手算对照 + 融合指标合成自测
  smoke_test_2d.py  上 Kaggle 前全量冒烟
notebooks/          Kaggle 执行入口 N0–N6
results/test_eval/  测试集逐病例 CSV、汇总 JSON、Wilcoxon、图件
docs/
  MODEL_CARD.md     五组模型卡（结构/指标/局限）
  DECISIONS.md      设计决策记录
.github/workflows/  CI（CPU 冒烟）
CITATION.cff        引用信息
```

## 背景与口径变更

原方案为四模态 3D，后因「多模态须为 MRI+CT」的数据可得性问题
（GLIS-RT 为 NIH 受控访问、中国研究者被禁止申请），2026-12-22 改用
**多序列 MRI 数据集**并**切成 2D** 以降低成本。指导教师方向：题目
《基于自适应融合的多序列 MRI 图像分割方法设计与实现》，建议「先做
特征修正，再通过注意力实现」，并提到多尺度上下文 / 对抗融合较热门；
本设计采纳特征修正 + 跨序列注意力自适应融合 + 多尺度上下文，
不采用对抗融合（训练不稳定、调参成本高、毕设周期内风险大，
理由见 `docs/DECISIONS.md`）。2026-12-24 指导教师复核后指出等权
平均与多尺度上下文叠加无提升且增复杂度，要求移除并补基线与对比
模型；据此主模型改为 A6（特征修正 + 跨序列注意力），新增
B1–B3 外部对比与全指标/融合分析（N4–N6 待配额刷新后运行）。

## 旧 3D 路径（保留，不再推进）

`src/` + `configs/` + `notebooks/N0–N3`（无 `2d` 后缀者）为原四模态
3D 方案（四分支 3D U-Net、Patch 128³），2026-12-22 口径变更后停用，
代码保留备查，不删除、不再启动训练。`src/metrics.py` 仍被 2D 评估复用。
