# 1D+t Nonlinear Burgers — Sobolev Separable Neural Basis + Unified Tikhonov $z_w$ CNF

PDEBench 1D+$t$ Nonlinear Burgers（$\nu=0.01$，`201×1,024` 时空网格，9,000 训练 / 100 标准 + 500 扩展留出测试，`m=1,000` 锚点 = 20 均匀时刻 × 50 随机空间点，`K=65×20=1,300` 可分离基）。

## 运行顺序

按 [归档位置说明](../README.md#神经基复现实验的归档位置) 设置 `GCNF_ARCHIVE_ROOT` 并准备 Burgers HDF5。需要带 CUDA 的 PyTorch、NumPy、h5py，样条基对照还需要 SciPy。从仓库根目录执行以下命令，已有对应中间文件时可以复用。

```bash
suite=tasks/PDE_generation/burgers_sobolev_cnf
python "$suite/run_burgers_neural_cnf.py"
python "$suite/run_burgers_v2_sobolev.py"
python "$suite/run_burgers_v3_unified.py"
python "$suite/run_burgers_v3_small_control.py"
python "$suite/run_burgers_attribution.py"
```

各版本的基、权重和结果位于归档下的 `.tools/burgers-neural-basis-20261201/`。归因脚本读取这些产物并将对照模型和结果写入 `experiments/icml2027_attribution_20261205/burgers/`。下表保留原实验的残差计算口径。

## 代码说明

- `run_burgers_neural_cnf.py`：`v1` 可分离神经基（无 Sobolev 正则）与基础 Flow Matching 架构。
- `run_burgers_v2_sobolev.py`：`v2` Stage 1 加入 Sobolev $H^2$ 二阶导平滑正则，实现满秩 `1,000/1,000` 与 $\kappa(A_f)=30.20$。
- `run_burgers_v3_unified.py`：`v3` 统一 Tikhonov-Tempered 坐标空间 $z_w = (\tilde{\beta}-\bar{\beta})/\sqrt{\sigma^2+\tau^2}$（$\tau=0.10$），彻底消除 `v2` 的欧拉尺度漂移，并在 `Test100` 与 `Test500` 上评测 `DiT Hybrid`、`DiT Soft-Only` 与 `MLP Hybrid`。
- `run_burgers_v3_small_control.py`：4.24M DiT / 5.82M MLP 参数匹配对照。
- `run_burgers_attribution.py`：三项归因对照实验（500 场 × 20 抽样，10k bootstrap）：
  1. **同一已训 FM 采样策略对比**：`NoProj` / `Terminal QR` / `Stepwise QR (Ours)` / `ECI-M1 (50 NFE)` / `ECI-M2 (100 NFE)` / `PCFM-Linear (99 NFE)`；
  2. **同 $\tau=0.10$ 独立 $H^2$ 消融**：比较无 Sobolev `v1` 基与 Sobolev `v2/v3` 基；
  3. **最强满秩解析基对照**：传感器自适应 Not-a-Knot 张量立方 B-Spline（`65×20`，满秩 `1,000/1,000`，$\kappa(A_f)=30.02$）同生成器同预算训练对照。

## 核心审计结果（Test500，除首行 Test100）

| 方法 | NFE | $\kappa(A_f)\downarrow$ | 非锚点 MSE $\downarrow$ | FP64 锚点残差 $\downarrow$ | Burgers PDE 残差 $\downarrow$ |
|---|---:|---:|---:|---:|---:|
| Fourier-65⊗Leg-20 截断 SVD (r=445, T100) | 50 | $6.98\times 10^8$ | 1.009% | $8.2\times 10^{-2}$ | 47.17 |
| 自适应张量立方 B-Spline + MLP（满秩） | 50 | 30.02 | 0.923% | $6.9\times 10^{-15}$ | 17.27 |
| v1 无 $H^2$ 神经基 + MLP（同 $\tau=0.10$） | 50 | 15.07 | 0.916% | $6.9\times 10^{-15}$ | 298.43 |
| v3 Sobolev 神经基 + Zero-Prior（确定性） | 0 | 30.20 | 1.010% | $9.2\times 10^{-15}$ | 21.86 |
| v3 DiT Soft-Only（无硬投影） | 50 | 30.20 | 1.182% | $2.6\times 10^{-1}$ | 22.15 |
| v3 MLP 终点 QR / ECI-M1 | 50 | 30.20 | 0.901% / 0.895% | $7.0\times 10^{-15}$ | 25.74 / 25.70 |
| v3 MLP PCFM-Linear / ECI-M2 | 99 / 100 | 30.20 | 0.895% / 0.853% | $6.9\times 10^{-15}$ | 25.70 / 24.17 |
| **v3 DiT Hybrid + 逐步 QR（Alg. 1+2）** | 50 | 30.20 | 0.894% | **$6.9\times 10^{-15}$** | 24.69 |
| **v3 MLP Hybrid + 逐步 QR（Alg. 1+2）** | 50 | 30.20 | **0.853%** | $6.9\times 10^{-15}$ | 24.83 |

关键归因结论（10k bootstrap, n=500）：
- 同 $\tau=0.10$ 下，Sobolev $H^2$ 正则将 PDE 残差从 `298.43` 压至 `24.83`（**-91.7%，500/500 场全胜**），同时降低非锚点 MSE **7.0%**；
- 相比最强满秩自适应张量立方 B-Spline，学习 Sobolev 神经基在全部架构上非锚点 MSE 低 **5.6%–7.6%**（95% CI 严格小于 0），同时诚实记录分段 $C^2$ 样条具有更低的有限差分 PDE 残差（`17.27`，真值 `16.08`）；
- 同一已训 `v3_mlp_hybrid` 上，50 NFE 逐步 QR（`0.853%`, 3.7 s）显著优于 50 NFE 终点 QR（-5.4%, 458/500）与 ECI-M1/PCFM（-4.8%, 484/500），并以一半算力打平 100 NFE ECI-M2。

原始审计 JSON 见 [`burgers_v3_summary.json`](../../../docs/applications/pde_generation/records/burgers_v3_summary.json) 与 [`burgers_attribution_summary.json`](../../../docs/applications/pde_generation/records/burgers_attribution_summary.json)。
