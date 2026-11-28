# DCGAN 源码教学分析作业

深度生成模型（DCGAN）课程作业：基于配套源码 `dcgan_mnist.py` 完成必做实验 1–8 与选做实验 D（隐空间线性插值），全部实验产物与本报告入仓。

## 统一实验口径

- 数据：MNIST；随机种子 42；batch 128
- 训练：10 epoch（实验5为 3 epoch 短对照），Adam(2e-4, β1=0.5)，BCEWithLogitsLoss
- 每组对比实验只改一个设计选项，其余保持不变（各实验处明确写出"改变内容"）
- 训练环境：Kaggle 免费 GPU（NVIDIA T4）
- 损失同时记录按 batch 平均与按样本加权两种口径（`results/*/metrics.json`）

## 仓库结构

- `dcgan_mnist.py` — 作业配套原始源码
- `kaggle_kernel.py` — 本次全套实验的 Kaggle kernel 脚本（[在线版本](https://www.kaggle.com/code/retgry/dcgan-homework-experiments)，公开）
- `run_dcgan.py` — 本地可复现运行入口（支持 --tag / --resume 断点续跑）
- `prep_analysis.py` — 产物后处理：多样性/质量曲线、loss 曲线、选做D 插值网格
- `DCGAN作业实验报告.docx` — 汇总报告（必做 1–8 + 选做D）
- `DCGAN_作业要求.docx` — 作业要求原文（必做 + 选做）
- `results/` — 全部实验产物
  - `baseline/`、`exp4_sig_matched/`、`exp4_sig_mismatch/`、`exp5_D_extra_sigmoid/`：每 epoch 固定噪声网格图 + `metrics.json`
  - `baseline_loss_curve.png`、`loss_curves.png`、`exp5_loss_compare.png`、`exp8_baseline_3curves.png`、`quality_curves.png`
  - `interp_pair0..2.png`、`summary.json`

## 实验一览

| 实验 | 改动内容 | 结论位置 |
| --- | --- | --- |
| 1 | 无（形状推导 + 运行验证） | 报告·实验1 |
| 2 | 无（基线复现） | 报告·实验2 |
| 3 | 无（隐式密度模型讨论） | 报告·实验3 |
| 4 | G 末层 Sigmoid × 归一化 (0,1)/(0.5,0.5) 两组 | 报告·实验4 |
| 5 | D 加多余 Sigmoid + BCEWithLogitsLoss | 报告·实验5 |
| 6 | 无（训练循环规范审查 + 修正代码） | 报告·实验6 |
| 7 | 无（固定噪声多样性检测） | 报告·实验7 |
| 8 | 无（基线 D/G loss + 质量代理三曲线解读） | 报告·实验8 |
| 选做D | 基线终态 G 隐空间线性插值 | 报告·选做D |

## 复现

```bash
python3 run_dcgan.py --tag baseline --epochs 10 --batch 128   # 本地（自动检测 CUDA/CPU）
python3 prep_analysis.py results                               # 优先复用 summary.json 重绘图表；含 PyTorch 与 --recompute 时自动训练质量分类器并重算指标
```
