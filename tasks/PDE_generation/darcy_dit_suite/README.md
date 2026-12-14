# 2D Darcy Flow — Learned Neural Basis + DiT Flow Matching & Attribution Suite

PDEBench 2D Darcy Flow（`128×128` 网格，9,000 训练 / 1,000 留出测试，`m=200` 固定传感器，`K=289` 基模式，20 抽样/场，50 步 Euler）。

## 运行顺序

按 [归档位置说明](../README.md#神经基复现实验的归档位置) 设置 `GCNF_ARCHIVE_ROOT`，准备 Darcy HDF5 和已有的 `.tools/darcy-neural-basis-20261124/pca_std_suite/`。后者需要 `mlp_289_pca.npz`、`checkpoints/mlp_289_pca_std_cnf_fm.pt` 和 `results.json`。从仓库根目录执行以下命令，已有对应中间文件时可以复用。

```bash
suite=tasks/PDE_generation/darcy_dit_suite
python "$suite/train_trans_basis.py"
python "$suite/run_ablation_2x2.py"
python "$suite/run_darcy_icml_suite.py"
python "$suite/run_darcy_attribution_audit.py"
```

前两步写入归档下的 `.tools/darcy-transformer-ablation-20261201/`，第三步写入 `.tools/darcy-icml-suite-20261201/`，归因结果位于 `experiments/icml2027_attribution_20261205/darcy/`。训练与评估使用 CUDA。绘图需要 Matplotlib，双 PDE 图还依赖 Burgers 三个版本的摘要文件。

## 代码说明

- `models_transformer.py`：传感器感知 Cross-Attention 神经基（`Trans-289`, 0.462M）与 17 能量带 AdaLN-Zero DiT（3.76M）。
- `train_trans_basis.py`：Stage 1 约束感知神经基训练 + 训练集正交 PCA 对齐。
- `run_ablation_2x2.py`：`{MLP-289-PCA, Trans-289-PCA} × {MLP-FM, DiT-FM}` 2×2 消融。
- `run_darcy_icml_suite.py`：3 种子（`211/212/213`）复现 + 训练/推理消融（`Flow-Only`、`Soft-Only`、`Hybrid Alg. 1+2`）。
- `run_darcy_attribution_audit.py`：配对复算 + 精确**硬条件高斯后验采样**（Energy Score 对比）+ 同一已训 DiT 上的 **Stepwise QR vs Terminal QR vs ECI-M1** + 10,000 次配对 bootstrap。
- `make_comparison_figure.py` / `make_dual_pde_figure.py`：可视化脚本。

## 核心审计结果（1,000 留出场）

| 方法（基底 + 生成器） | $\kappa(A_f)\downarrow$ | 未观测 MSE ($\times 10^{-4}$)$\downarrow$ | 未观测 ES $\downarrow$ | FP64 锚点残差 $\downarrow$ | Darcy 散度 / PDE $\downarrow$ |
|---|---:|---:|---:|---:|---:|
| Fourier-289 + MLP-FM（同生成器） | 85.42 | 55.23 | -- | $1.5\times 10^{-15}$ | 9.39 / 59.9 |
| POD-289 + MLP-FM（同生成器） | 578.97 | 47.53 | -- | $1.6\times 10^{-15}$ | 11.72 / 72.7 |
| MLP-289-PCA + MLP-FM | 1.95 | 5.319 | -- | $1.6\times 10^{-15}$ | 4.93 / 92.2 |
| MLP-289-PCA + Soft-Only DiT（无投影） | 1.95 | 404.22 | 0.0766 | $4.6\times 10^{-3}$ | 6.14 / 127.5 |
| MLP-289-PCA + 硬条件高斯后验 | 1.95 | 132.82 | 0.0338 | $8.7\times 10^{-17}$ | -- |
| MLP-289-PCA + Zero-Prior（确定性） | 1.95 | 4.167 | 0.0195 | $5.0\times 10^{-17}$ | 4.63 / 89.2 |
| MLP-289-PCA + DiT 终点 QR（s211） | 1.95 | 5.197 | 0.0145 | $1.2\times 10^{-16}$ | -- |
| **MLP-289-PCA + DiT 逐步 QR（3 种子）** | **1.95** | **4.054 ± 0.036** | **0.0145** | **$8.6\times 10^{-17}$** | 4.68 / 92.3 |
| **Trans-289-PCA + DiT 逐步 QR（3 种子）** | 8.83 | 4.096 ± 0.016 | 0.0164 | $8.7\times 10^{-17}$ | **4.02 / 81.5** |

关键配对结论（10k bootstrap）：
- 同 MLP-FM 下神经基较 Fourier 未观测 MSE 降 **10.4×**（1,000/1,000 胜）；
- `MLP-289-PCA + DiT` 未观测 Energy Score 比精确硬条件高斯后验低 **57.1%**（928/1,000）、比 Zero-Prior 低 **25.5%**（999/1,000）；
- 同一已训 DiT 上，逐步 FP64 QR 比终点 QR 未观测 MSE 低 **21.3%**（915/1,000）。

原始审计 JSON 见 [`darcy_icml_suite_summary.json`](../../../docs/applications/pde_generation/records/darcy_icml_suite_summary.json) 与 [`darcy_attribution_summary.json`](../../../docs/applications/pde_generation/records/darcy_attribution_summary.json)。
