# 模型卡：多序列 MRI 脑肿瘤分割五组消融模型

《基于自适应融合的多序列 MRI 图像分割方法设计与实现》毕业设计模型。
五组权重发布于
[Release v1.0-weights](https://github.com/gittopthe1/brats-multimodal-fusion/releases/tag/v1.0-weights)
（`a1-best.pt` … `a6-best.pt`、`b1-best.pt` … `b3-best.pt`，验证集病例级 mean Dice 选优的检查点）。

## 共同设置

| 项 | 值 |
|---|---|
| 任务 | BraTS 脑肿瘤四类分割：背景 / NCR（坏死及非强化核心）/ ED（瘤周水肿）/ ET（强化肿瘤） |
| 输入 | FLAIR / T1 / T1ce / T2 四序列（已配准、去颅骨、1mm³），轴状切片 224×224（240 中心裁剪），逐序列逐病例非零 z-score |
| 输出 | 逐像素四类 logits；堆叠回 240×240×155 后按 WT（1+2+3）/ TC（1+3）/ ET（3）评估 |
| 骨干 | 2D U-Net，编码通道 32/64/128/256，瓶颈 256，InstanceNorm + LeakyReLU |
| 数据 | Kaggle `awsaf49/brats20-dataset-training-validation` 审计完整病例 368 例，患者级划分 train 294 / val 37 / test 37（seed 42，ET 体积三档分层） |
| 采样 | 训练阳性切片全保留 + 阴性采样至阴性:阳性约 1:2（训练切片 29,269）；验证/测试保留全部切片 |
| 训练 | Dice+CE（类权重 0.2/1.0/0.6/1.2），AdamW lr 3e-4（warmup 3 epoch，min lr 1e-6，weight decay 1e-5），batch 16，AMP，60 epoch，验证 mean Dice 早停 patience 12，Kaggle T4 |
| 评估 | 测试集 37 例仅评估一次，病例级堆叠 Dice / HD95；空区域 Dice 口径：真值与预测均空记 1、一方为空记 0，HD95 一方为空取体积对角线惩罚 |

## 五组模型

| 组别 | 结构差异 | 参数量 | 最佳 epoch | 验证 mean Dice | 测试 mean Dice（±std） | WT / TC / ET Dice | HD95 WT/TC/ET |
|---|---|---|---|---|---|---|---|
| A1 | 单序列 FLAIR，单编码器 | 5.49M | 13 | 0.6547 | 0.6556 ± 0.1272 | 0.8933 / 0.7035 / 0.3701 | 13.19 / 11.25 / 36.43 |
| A2 | 四序列通道拼接，单编码器（基线） | 5.49M | 13 | 0.8221 | 0.8135 ± 0.1448 | 0.9098 / 0.8129 / 0.7179 | 5.42 / 6.95 / 34.36 |
| A3 | 四分支 + 跨序列注意力融合（F1–F4） | 9.31M | 9 | 0.8154 | **0.8270** ± 0.1232 | 0.9114 / 0.8380 / 0.7318 | 4.02 / 5.37 / 24.75 |
| A4 | 完整模型：特征修正 + 注意力融合 + ASPP 多尺度上下文 | 10.18M | 11 | 0.8173 | 0.8218 ± 0.1303 | 0.9102 / 0.8216 / 0.7337 | 5.71 / 7.90 / 24.82 |
| A5 | 特征修正 + 等权平均融合 + 多尺度上下文 | 10.13M | 13 | 0.8177 | 0.8222 ± 0.1288 | 0.9090 / 0.8328 / 0.7248 | 5.55 / 5.48 / 25.01 |

模块定义（`src2d/models.py`）：

- **特征修正** `FeatureCorrection2d`：每序列每尺度融合前，通道重标定
  （GAP → MLP reduction=4 → sigmoid）与空间重标定（1×1 conv → sigmoid）
  串联缩放特征。
- **跨序列注意力融合** `CrossSequenceAttentionFusion2d`：各序列特征全局
  平均池化为描述向量，共享 MLP 生成通道级 logits，序列维 softmax 得
  融合权重，加权求和；F1–F4 四个尺度各一份。
- **多尺度上下文** `MultiScaleContext2d`：瓶颈层 ASPP 风格，1×1 与
  dilation 1/2/4/8 空洞卷积并行，分支通道 bottleneck//4，1×1 融合。

## 诚实结论与局限

- 多序列相对单序列增益明确（0.6556 → 0.81+），主要来自 ET 区域
  （0.3701 → 0.72+，FLAIR 对强化肿瘤不敏感）。
- 自适应融合（A3）测试均值最高，特征修正 + 等权（A5）与完整模型
  （A4）次之，均高于拼接基线（A2）；但 A4 vs A2 逐病例 Wilcoxon
  配对检验全部不显著（WT p=0.952、TC p=0.255、ET p=0.404、
  mean Dice p=0.777，n=37），**不能宣称完整模型显著优于基线**，
  更不能写「完整模型最优」。验证集排序（A2 最高）与测试集不一致，
  37 例小样本下排序波动大。
- 注意力权重均值接近均匀分布（各尺度各序列 0.21–0.29，均匀为 0.25），
  通道级全局权重未形成强序列选择性，这与 A5 等权融合不输 A4 一致；
  可视化见 `tools/plot_attention.py`。
- ET 的 HD95 均值被空预测病例的对角线惩罚拉高（24–36），解读时
  应结合逐病例 CSV（`results/test_eval/`），不能只看均值。
- 2D 切片路线无层间上下文，层间一致性弱于 3D 方法；未做测试时增强、
  模型集成与后处理（连通域清理等），与 BraTS 挑战赛获胜方案
  （WT Dice 约 0.89–0.91）不在同一口径，不可直接对比。
- 仅在 BraTS 单一数据集、单次划分上验证，未做外部数据/跨中心验证；
  **仅供学术研究与答辩演示，不可用于临床诊断**。

## 使用

```bash
# 下载权重后单病例推理（输出 mask NIfTI + 体积统计 + 对照图）
python -m src2d.infer --variant a4 --weights weights/a4-best.pt \
    --case-dir /path/to/case --out-dir outputs/demo
```

检查点格式为 `{'model': state_dict, 'optimizer': ..., 'epoch': ...,
'best_dice': ..., 'cfg': ...}`，`src2d/infer.py` 亦兼容纯 state_dict。
