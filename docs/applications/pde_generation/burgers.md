# Burgers 动态 PDE 场生成

归档日期：2026-12-01
原始实验：固定 Fourier×Legendre 基协议（任务 README）；独立重采样：2026-11-22；学习基迁移：2026-11-25
来源：`tasks/PDE_generation/README.md`、`cnf-all-apps-revalidation-20261122/pde/reports/FINAL_REPORT.md`、`cnf-learned-basis-all-apps-20261125/burgers/README.md`
代码入口：[PDE 任务 README](../../../tasks/PDE_generation/README.md)

## 1. 任务与数据

- **场**：时空场 `u(x,t)`，`1024` 空间 × `201` 时间步，粘度 `0.01`。
- **数据**：PDEBench 1D Burgers（DaRUS `10.18419/darus-3855`），文件 `1D_Burgers_Sols_Nu0.01.hdf5`；含 `tensor`（时空场）；训练 / 评估为 `9,000 / 100`（评估 100 场 × 20 样本）。
- **基**：空间 Fourier `K_x=32`，共 `65` 个空间模；时间 Legendre `K_t=20`，共 `20` 个时间模；总计 `1,300` 个系数。
- **约束**：空间 `50` 个随机点 × 时间 `20` 个均匀帧，共 `1,000` 点；系数数 `1,300`，约束数 `1,000`，欠定。
- **模型**：MLP 隐层 2048，lr `1e-4`，AdamW，余弦退火，100,000 步；投影正则化截断 SVD `rcond = 1e-3`；软约束权重 20。
- **采样点选择**：空间点随机而非均匀，以避开 Fourier 基在均匀点上的混叠；时间点用 Legendre 基，均匀取即可。

## 2. 固定基原始结果

任务 README 记录的 Soft / Hybrid 对照（越低越好）：

| 指标 | Soft | Hybrid |
|---|---:|---:|
| 约束残差 | 0.259 | 0.082 |
| 相对均方误差 | 2.00% | 1.03% |
| 物理残差 | 11.2 | 47.4 |

**解读**：硬投影把观测残差从 `0.259` 压到 `0.082`，相对 MSE 从 `2.00%` 降到 `1.03%`；但物理残差从 `11.2` 升到 `47.4`。Burgers 含激波；CNF 为了精确拟合锚点，对锚点“看不见、也约束不住”的高频部分做了盲目且较大的改动，把合理的激波改成了噪声。

## 3. 2026-11-22 独立重采样

在 `cnf-all-apps-revalidation-20261122/pde` 中，对冻结 prior 在原始协议上离线重评：fields `9000..9099`，20 draws，预算 `[5,10,50]`，arms `soft / final_only / state_projected / path_aligned / eci`。checkpoint SHA-256 `491e80ca…d9c56b`；每次 Euler 步一次前向，所有 arm 与预算共享相同 per-field 噪声。

`N=50` 均值：

| arm | rel_mse_all | rel_mse_unobs | anchor_max | solve_max | retained_max | burg_script | burg_physical |
|---|---:|---:|---:|---:|---:|---:|---:|
| `soft` | 2.0097e-02 | 2.0107e-02 | 2.6021e-01 | 8.4709e-02 | 2.9264e-14 | 10.960 | 2.425 |
| `final_only` | 1.0617e-02 | 1.0667e-02 | 8.4709e-02 | 8.4709e-02 | 2.7754e-15 | 48.353 | 15.664 |
| `state_projected` | 1.0284e-02 | 1.0332e-02 | 8.2267e-02 | 8.2267e-02 | 2.8233e-15 | 47.348 | 15.380 |
| `path_aligned` | 1.0405e-02 | 1.0454e-02 | 8.3682e-02 | 8.3682e-02 | 2.8376e-15 | 47.415 | 15.413 |
| `eci` | 1.1387e-02 | 1.1441e-02 | 8.3932e-02 | 8.3932e-02 | 2.8280e-15 | 47.612 | 15.475 |

`N=5` 与 `N=10` 的方向一致：`state_projected` 的 rel MSE 约 `1.00e-2` 到 `1.015e-2`，`soft` 约 `1.43e-2` 到 `1.70e-2`。所有投影 arm 的 anchor 约 `8.2e-2` 到 `8.47e-2`；`soft` 的 anchor 约 `0.234` 到 `0.260`。

**SVD 截断与 retained 残差**：共享 FP64 投影器 `A = H·std`，`pinv(rcond=1e-3)` 的秩为 `445/1000`，阈值 `1.8942e-2`，保留最小奇异值 `1.8976e-2`，丢弃最大 `1.8930e-2`。只有保留的左奇异方向被约束：投影后 FULL 观测残差约 `8.2e-2`，而 retained 子空间残差约 `3e-7`。丢弃的测量方向**没有**被匹配；retained residual 小不能读作 full constraint 小。

**HDF5 / 物理口径**：直接从官方文件核对：`Nu = 0.01`，时间步 `0.00999999`（202 t 条目对应 201 tensor slices），空间步 `0.0009765625`。`burg_script` 用 `dt = 1/201`、`ν = 0.01` 精确复现源数据；`burg_physical` 用核对后的 `dt = 0.01` 与 `ν = Nu/π = 0.01/π`，因为官方 PDEBench 生成器把 `Nu` 存作 `ε` 并把扩散通量乘以 `ε/π`。GT 残差：script `16.597`，physical `0.61647`。所有投影与未投影 arm 的物理残差都远高于 GT floor：**观测贴合与物理质量是两个独立结果。**

**历史验证**（冻结原 50 步）：

- `soft` 通过：res `2.6021e-1` vs `2.6021e-1`，mse `2.0097e-2` vs `2.0097e-2`，pde `1.0960e+1` vs `1.0960e+1`。
- `state_projected` 通过：res `8.2267e-2` vs `8.2267e-2`，mse `1.0284e-2` vs `1.0284e-2`，pde `4.7348e+1` vs `4.7348e+1`。

**配对 bootstrap（10,000 次；`path_aligned − comparator`）**：

| N | metric | comparator | mean diff | 95% CI |
|---|---|---|---:|---:|
| 5 | rel_mse_unobs | soft | −4.0798e-03 | [−7.3967e-03, −9.9065e-04] |
| 5 | burg_script | soft | +3.6756e+01 | [2.3826e+01, 5.1000e+01] |
| 5 | burg_physical | soft | +1.3079e+01 | [8.5216e+00, 1.8058e+01] |
| 5 | rel_mse_unobs | final_only | −1.8377e-04 | [−2.4759e-04, −1.2959e-04] |
| 5 | burg_script | final_only | −8.1154e-01 | [−1.1415e+00, −5.1701e-01] |
| 5 | burg_physical | final_only | −2.2105e-01 | [−3.0097e-01, −1.4699e-01] |
| 5 | rel_mse_unobs | state_projected | +1.3565e-04 | [7.1442e-05, 2.0678e-04] |
| 5 | burg_script | state_projected | +1.2561e-01 | [2.7269e-03, 2.6135e-01] |
| 5 | burg_physical | state_projected | +4.8530e-02 | [1.3514e-02, 8.4964e-02] |
| 50 | rel_mse_unobs | soft | −9.6531e-03 | [−1.4731e-02, −4.9201e-03] |
| 50 | burg_script | soft | +3.6455e+01 | [2.3773e+01, 5.0964e+01] |
| 50 | burg_physical | soft | +1.2988e+01 | [8.5600e+00, 1.8091e+01] |
| 50 | rel_mse_unobs | final_only | −2.1266e-04 | [−2.8311e-04, −1.4953e-04] |
| 50 | burg_script | final_only | −9.3821e-01 | [−1.3290e+00, −6.0323e-01] |
| 50 | burg_physical | final_only | −2.5044e-01 | [−3.4242e-01, −1.6749e-01] |
| 50 | rel_mse_unobs | state_projected | +1.2178e-04 | [5.0535e-05, 1.9922e-04] |
| 50 | burg_script | state_projected | +6.6805e-02 | [−4.1201e-02, 1.8758e-01] |
| 50 | burg_physical | state_projected | +3.3356e-02 | [2.3184e-03, 6.6477e-02] |
| 50 | rel_mse_unobs | eci | −9.8670e-04 | [−1.3659e-03, −6.6317e-04] |
| 50 | burg_script | eci | −1.9759e-01 | [−4.0468e-01, 3.7157e-02] |
| 50 | burg_physical | eci | −6.1410e-02 | [−1.0399e-01, −1.2738e-02] |

**结论**：所有投影 arm 的重建误差都显著低于 soft，但物理残差都显著高于 soft；`state_projected` 与 `path_aligned` 的重建差异很小，却在物理残差上 `path_aligned` 略低；`eci` 在 N=50 的 rel MSE 上反而高于 `final_only`。这些结论只限于该 split 与该 budget。

## 4. 学习基迁移（2026-11-25）：负结果

`cnf-learned-basis-all-apps-20261125/burgers` 在 Burgers 上复用 Darcy 的 `pca_std` 思路，但结论是否定/部分的。

### 4.1 协议与公平性

- `fourier`：原始 65×20 = 1,300 模式基；`pod`：训练集 POD 1,300 模式；`mlp_pca`：结构化可训练 `Φ(x)×Ψ(t)` 时空基，1,300 模式，带抖动的 FP64 KKT 约束重建损失与训练集 PCA 旋转。
- 所有基使用相同 1,300 模式预算、1,000 观测点、匹配的模型/checkpoint 预算与相同初始 seed；基拟合、POD、PCA 旋转只用训练场 `0–8999`。
- 原生 retained rank 不同（fourier 445、pod 416、mlp_pca 532）；**核心基消融把所有匹配 arm 截断到共同 retained rank 416**（最保守的匹配计数协议）。锁定原始基线保留原生 445 rank，标为参照，不算 rank-matched。另有 native arm 量化 rank 效应。
- “真实下界”是用已知 GT 场计算的约束 LS 最优，仅作诊断下界，不是测试时估计器。
- `zero_prior_std_proj` 是确定性 `z=0` 标准化投影，多样性 0，用于隔离生成器贡献。
- `burg_script` 为 legacy 源口径（`dt=1/201, ν=0.01`）；`burg_physical` 为修正后的 physical 口径（`dt=0.01, ν=Nu/π`），两者分开。

### 4.2 结果

**诊断下界（matched rank 416）**：

| 基 | True bound Full | True bound Unobs | 原生 rank | 匹配 rank |
|---|---:|---:|---:|---:|
| fourier | 6.1142e-03 | 6.1416e-03 | 445 | 416 |
| pod | 1.0246e-03 | 1.0292e-03 | 416 | 416 |
| mlp_pca | 8.7759e-03 | 8.8187e-03 | 532 | 416 |

**主对比（100 场 × 20 draws 均值）**：

| arm | anchor_max | rel_mse_all | rel_mse_unobs | retained_max_actual | diversity_unobs_rms_norm | burg_script | burg_physical |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fourier__noproj` | 3.4810e-01 | 8.8552e-02 | 8.8665e-02 | 7.8460e-01 | 2.7827e-01 | 16.671 | 5.420 |
| `fourier__std_proj` | 1.1271e-01 | 2.0264e-02 | 2.0361e-02 | 3.5234e-07 | 9.8053e-02 | 38.528 | 13.255 |
| `fourier__zero_prior_std_proj` | 1.1521e-01 | 2.7289e-02 | 2.7428e-02 | 3.8324e-07 | 0 | 43.020 | 14.785 |
| `pod__noproj` | 4.8021e-01 | 1.4191e-01 | 1.4217e-01 | 8.7637e-01 | 3.6139e-01 | 46.830 | 16.672 |
| `pod__std_proj` | 5.0018e-02 | 4.0097e-02 | 4.0299e-02 | 3.6315e-07 | 1.9016e-01 | 41.953 | 14.929 |
| `pod__zero_prior_std_proj` | 4.2289e-02 | 1.3813e-02 | 1.3885e-02 | 3.2405e-07 | 0 | 15.436 | 6.526 |
| `mlp_pca__noproj` | 4.6476e-01 | 1.0754e-01 | 1.0752e-01 | 8.4649e-01 | 2.9694e-01 | 967.16 | 111.76 |
| `mlp_pca__std_proj` | 7.8877e-02 | 2.0792e-02 | 2.0887e-02 | 3.6445e-07 | 9.6757e-02 | 562.17 | 67.496 |
| `mlp_pca__zero_prior_std_proj` | 6.4726e-02 | 1.3002e-02 | 1.3067e-02 | 3.7543e-07 | 0 | 327.78 | 41.148 |
| `original_e551b35__std_proj` | 8.2267e-02 | 1.0284e-02 | 1.0332e-02 | 3.5577e-07 | 3.0384e-02 | 47.348 | 15.380 |
| `fourier__native_std_proj` | 9.4687e-02 | 2.0552e-02 | 2.0652e-02 | 3.6563e-07 | 9.3722e-02 | 48.417 | 16.640 |
| `mlp_pca__native_std_proj` | 4.0686e-02 | 1.7812e-02 | 1.7901e-02 | 3.5610e-07 | 8.2808e-02 | 505.54 | 61.335 |

**配对 bootstrap（`mlp_pca__std_proj − fourier__std_proj`）**：

- rel_mse_unobs：`+5.2595e-04`，95% CI `[−1.008e-03, 2.179e-03]`，57/43 胜出 → **CI 跨零**。
- burg_physical：`+5.4241e+01`，CI `[4.642e+01, 6.263e+01]`，0/100 胜出 → 物理残差显著更差。
- diversity_unobs_rms_norm：`−1.2955e-03`，CI `[−4.384e-03, 1.723e-03]` → 跨零。

**结论**：

1. **H1（学习基降低诊断下界）不成立**：`mlp_pca` 的 unobs 下界 `8.8187e-03` 比 fixed Fourier `6.1416e-03` 和 train-only POD `1.0292e-03` 都差；POD 的下界最好。
2. **H2（学习基生成器优于固定基生成器）不成立**：`mlp_pca__std_proj` unobs MSE `2.0887e-02` vs `fourier__std_proj` `2.0361e-02`；配对均差 `5.2595e-04` 的 CI 跨零。POD 生成器更差（`4.0299e-02`）。
3. **生成器 vs 零先验**：在 matched learned basis 上，确定性 `z=0` arm（`1.3067e-02`）优于采样生成器（`2.0887e-02`），CI 不跨零。有限预算的 Flow Matching 采样增加了误差，只提供多样性。
4. **锁定原始基线**（native rank 445，原权重）仍是 unobs MSE 最好（`1.0332e-02`）；把它与 matched-rank arm 比较会混淆 rank、训练预算与权重，因此只作参照。
5. **物理残差是学习基的明确负结果**：physical-grid residual `67.496` vs Fourier `13.255` vs GT `0.616`。精确约束可行性不等于 PDE 可行性。

### 4.3 验证门与失败

验证门 9 项全部 PASS，包括 `all_bases_gates_pass`、`independent_baseline_validation_pass`、`aggregate_json_matches_arrays`、`paired_json_matches_recomputation`、`bounds_json_matches_arrays`、`retained_constraint_residual_below_1e_5`、`zero_prior_diversity_exactly_zero`、`all_required_metrics_finite`、`all_phases_done`。

失败与恢复共 10 项，均记录在 README，包括 POD Gram 只填对角块、MLP 输出秩不足、FP32 Gram 精度、eval loop 属性错误、native arm 投影遗漏等。最终 matrix 全部恢复并重跑，没有静默丢弃失败。

## 5. 适用范围与结论

- Burgers 的 CNF 硬投影在观测贴合与重建上仍然有效，但物理残差在所有 arm 上都远高于 GT floor；“观测满足”不能写成“PDE 满足”。
- 学习基在 Burgers 上没有复现 Darcy 的收益；POD 的诊断下界很好但生成器差，mlp_pca 的生成误差与 Fourier 持平而物理残差更差。
- retained residual 小不等于 full residual 小；SVD 截断是 Burgers 协议的固有部分。
- 结论限于该 split、该 1,300 模式预算、该 100 场评估与单训练 seed；不外推到其他 PDE、其他粘度或更大模型。

## 6. 来源与产物标识

- 固定基协议与原始表：[PDE 任务 README](../../../tasks/PDE_generation/README.md)
- 独立重采样：`cnf-all-apps-revalidation-20261122/pde/reports/FINAL_REPORT.md`、`pde/burgers_out/results.json`
- 学习基：`cnf-learned-basis-all-apps-20261125/burgers/README.md`
- 数据：公开 PDEBench（DaRUS `10.18419/darus-3855`）
- 上游 checkpoint 与数据 SHA 在 `cnf-learned-basis-all-apps-20261125/burgers/README.md` 与 provenance 中记录

以上工作区路径为文本标识；仓内只保留协议与结果摘要，不包含数据、checkpoint 或大日志。
