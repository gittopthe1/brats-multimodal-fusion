# 基于多模态协同融合的脑肿瘤图像分割算法设计与实现

毕业设计项目。基于 BraTS2020 四模态 MRI（FLAIR / T1 / T1ce / T2），
设计四分支 3D U-Net + 多尺度跨模态门控融合（F1–F4）网络，
与直接拼接基线及消融设置在同一患者级划分下系统对比。

- 主数据：Kaggle `awsaf49/brats20-dataset-training-validation`（BraTS2020，369 例带标签）
- 补充数据（可选泛化验证）：Kaggle `dschettler8845/brats-2021-task1`（BraTS2021）
- 算力：Kaggle GPU（T4 x2）全程训练与评估；本地 RTX 4060 仅作答辩演示与备份
- 划分：患者级 8:1:1（训练 295 / 验证 37 / 测试 37），种子 42，按 ET 体积三档分层
- 指标：WT / TC / ET 三区域 Dice + HD95，逐病例统计，A2 vs A4 配对 Wilcoxon 检验

## 实验矩阵

| 编号 | 设置 | 验证的问题 | 轮次 |
|---|---|---|---|
| A1 | 单模态（仅 FLAIR）3D U-Net | 多模态输入的增益 | 50 epoch |
| A2 | 四模态直接拼接（早期融合） | 基线：无显式融合机制 | 80 epoch |
| A3 | 单尺度门控融合（仅 F4） | 多尺度融合的必要性 | 50 epoch |
| A4 | 多尺度跨模态门控协同融合（F1–F4） | 本课题完整模型 | 80 epoch |
| A5 | 多尺度融合但去门控（等权平均） | 门控加权的贡献 | 50 epoch |

A2 参数量 6.84M，A4 参数量 9.65M（base_channels=16，冒烟测试实测）。

## 目录结构

```
configs/     每组实验一份 YAML 配置（改实验只改配置）
src/
  data.py       病例扫描、划分、预处理缓存、Patch 采样与增强
  models.py     编码分支、门控融合、解码器、A1–A5 装配
  train.py      训练循环、验证、检查点与断点续训
  inference.py  滑窗推理（高斯加权拼接、可选翻转 TTA）
  metrics.py    WT/TC/ET Dice 与 HD95
  evaluate.py   最终评估与配对显著性检验
  visualize.py  切片对照图、门控权重图、训练曲线
notebooks/   Kaggle 执行入口 N0–N3（只做挂载与调用，不写业务逻辑）
tests/       合成数据冒烟测试，上 Kaggle 前必须全过
results/     指标、日志、图件（按实验编号归档，权重不入库）
docs/        设计方案与决策记录
```

## Kaggle 执行流程

1. **N0**（`notebooks/N0_preprocess.ipynb`）：挂载 BraTS2020 数据集，
   全量预处理为 float16 缓存 + 生成 splits.json + 数据统计。
   输出保存后，后续 Notebook 把 N0 输出作为输入挂载。
2. **N1**：A2 基线全量训练（80 epoch）。
3. **N2**：A4 完整模型全量训练（80 epoch）。
4. **N3**：A1 / A3 / A5 消融依次训练（各 50 epoch）。
5. 全部完成后评估测试集（仅一次）：
   `python -m src.evaluate --config configs/a4.yaml --split test`
   配对检验：
   `python -m src.evaluate --compare results/a2/test_per_case.csv results/a4/test_per_case.csv`

每个 Notebook 用 Save & Run All 后台运行；每 epoch 保存检查点，
中断后以 `--resume` 断点续训。主线总预算约 15–25 GPU 小时。

## 本地冒烟测试

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python tests/smoke_test.py   # 30 项检查全过才上 Kaggle
```

## 数据与引用说明

BraTS 数据用于学术研究。论文中引用 BraTS 官方文献
（Menze et al. 2015；Bakas et al. 2017/2018），
不以 Kaggle 上传者标注的许可证作为依据。原始数据与模型权重不提交到本仓库。
