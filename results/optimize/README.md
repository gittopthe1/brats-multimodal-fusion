# N7 二维限定优化结果（2026-12-29 Kaggle brats-n7，2026-12-30 核对）

- `optimize_summary.csv`：A3/A6 零训练优化（翻转 TTA + 小连通域后处理 + ET 加权，
  超参只在验证集 37 例网格选择，测试集只评估一次）与 A7（空间级跨序列门控 +
  Focal-Tversky + ET 类权重 2.0 + 强增强）优化配置的汇总。
  数字逐项与 Kaggle 日志原文核对（val baseline / val best / test optimized dict）。
- A7 训练最佳验证 mean Dice 0.8108064517150705（epoch 15，epoch 27 早停）；
  A7 测试原始 argmax mean Dice 0.8175665609595916（WT 0.9072927489049176 /
  TC 0.8087201936350393 / ET 0.7366867403388181）。
- 结论（负结果）：验证集增益主要来自 ET 真值为空/极小病例的小假阳性被后处理去除，
  未迁移至测试集——A6 优化配置测试 0.8141 低于原始 0.8216，A7 优化 0.8139 低于
  原始 0.8176 且 A7 整体低于 A6；仅 A3 优化配置 0.8281 较原始 0.8270 微升 +0.0011，
  不宣称显著增益。主模型维持 A6。
- 原始 `optimize_results.json`（含逐病例与完整验证网格）在 Kaggle
  `gugugafeng/brats-n7` Output 的 `optimize/` 下；Kaggle API token 无 kernels 权限，
  本地未下载原始 JSON，本表为日志原文核对后的转录。
