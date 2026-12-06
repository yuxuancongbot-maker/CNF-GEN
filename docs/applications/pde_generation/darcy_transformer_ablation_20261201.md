# 2026-12-01 Darcy transformer 2×2 消融（最终矩阵摘要）

归档日期：2026-12-01
状态：**最终矩阵摘要**。四个 cell 已跑完并留下汇总 JSON，但没有长报告、独立审阅或配对置信区间。
来源：`.tools/darcy-transformer-ablation-20261201/outputs/ablation_2x2_summary.json`
仓内记录：[records/darcy_ablation_2x2_20261201.json](records/darcy_ablation_2x2_20261201.json)
相关主文档：[darcy.md](darcy.md)

## 1. 实验问题

在 Darcy 2D 压力场协议下，分别替换“约束感知神经基”和“系数 Flow Matching 生成器”为 Transformer，观察 2×2 组合是否优于原 MLP 基 + MLP Flow Matching：

| 维度 | 取值 |
|---|---|
| 基函数 | `MLP-289-PCA`、`Trans-289-PCA` |
| 生成器 | `MLP-FM`、`Transformer-FM` |
| 评价 | 1,000 留出场 × 20 配对采样；Full / Unobserved rel MSE、PDE RMS、Darcy 散度、约束残差 |

四个 cell：

```text
mlp_basis__mlp_fm      （神经基基线）
mlp_basis__trans_fm
trans_basis__mlp_fm
trans_basis__trans_fm
```

## 2. 基函数与生成器规模

| 组件 | 参数量 | 观测矩阵条件数 | 真实约束下界 Full / Unobs |
|---|---:|---:|---:|
| `MLP-289-PCA` | 537,088 | 1.952 | 2.0829e-4 / 2.1098e-4 |
| `Trans-289-PCA` | 497,792 | 8.831 | 2.9038e-4 / 2.9413e-4 |

| 生成器 | 参数量 |
|---|---:|
| `MLP-FM` | 3,336,481 |
| `Transformer-FM` | 3,757,073 |

Transformer 基的参数略少，但观测矩阵条件数更差、真实约束下界更高；它不是“更紧的基”，而是“更松的约束几何”。

## 3. 四 cell 结果（std_proj）

Chamfer/rel MSE 越低越好；`vs_mlp_mlp` 的 `wins` 为该 cell 在 1,000 场上优于基线的场数。

| cell | Full rel MSE | Unobs rel MSE | Darcy div | PDE rel RMS | 约束残差 max | zero-prior Full | vs 基线 wins / 1000 | Full 相对变化 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mlp_basis__mlp_fm` | 5.251689e-4 | 5.319370e-4 | 4.9267 | 92.1849 | 8.637e-17 | 4.114070e-4 | — | — |
| `mlp_basis__trans_fm` | 4.036313e-4 | 4.088348e-4 | 4.6849 | 92.6298 | 8.646e-17 | 4.114070e-4 | 785 | −23.14% |
| `trans_basis__mlp_fm` | 4.388339e-4 | 4.444882e-4 | 4.0898 | 81.5385 | 8.630e-17 | 4.107092e-4 | 833 | −16.44% |
| `trans_basis__trans_fm` | 4.059143e-4 | 4.111449e-4 | 4.0229 | 81.6393 | 8.624e-17 | 4.107092e-4 | 854 | −22.71% |

**解读**：

- 三种含 Transformer 的组合在生成误差上都低于原 `mlp_basis__mlp_fm`：`−23.14%`、`−16.44%`、`−22.71%`，且在 1,000 场上胜出 `785` 到 `854` 场。
- Transformer 生成器（`mlp_basis__trans_fm`）把 Full 从 `5.2517e-4` 降到 `4.0363e-4`；Transformer 基（`trans_basis__mlp_fm`）把 Full 降到 `4.3883e-4`，同时把 PDE RMS 从 `92.18` 降到 `81.54`。
- 但 Transformer 基的真实约束下界更高（`2.9038e-4` vs `2.0829e-4`），因此“生成误差更低”不等于“约束几何更紧”；它更像优化/生成器差异，而不是下界改善。
- `zero_prior` 在 MLP 基与 Transformer 基下几乎相同（`4.1141e-4` vs `4.1071e-4`），说明两基的确定性投影质量接近，差异主要在采样生成器。
- `noproj`  arm 的误差仍远高于投影 arm（MLP 基 `2.0999`，Transformer 基 `0.0405` 到 `2.3634`），投影仍然是必需步骤。
- 所有 `std_proj` arm 的 FP64 约束残差约 `8.6e-17`，观测矩阵秩 `200/200`。

## 4. 限制与引用口径

- **只有汇总 JSON**：没有长报告、配对 bootstrap CI、逐场置信区间或独立复跑。`wins` 数量与相对变化只能作为矩阵摘要，不能支撑“显著更优”的统计结论。
- JSON 中没有 CI，因此不能把 `785/1000` 这类胜出数写成显著性。
- 1,000 留出场、289 维基预算、单训练 seed；没有多 seed 或其他 PDE。
- Transformer 基的 PDE RMS 更低，但其真实约束下界更高；“PDE 更好”与“约束下界更紧”不能混写。
- 该矩阵与 2026-11-24 Darcy 神经基使用同一协议，但没有把两个实验的 bootstrap 合并；跨实验比较只能作趋势，不能作联合统计。
- `trans_basis__trans_fm` 的 `noproj` 有一个失败样本（`fail: 1`）；四个 `std_proj` arm 均为 0 失败。

## 5. 来源与产物标识

- 汇总 JSON：`.tools/darcy-transformer-ablation-20261201/outputs/ablation_2x2_summary.json`
- 仓内便携记录：[records/darcy_ablation_2x2_20261201.json](records/darcy_ablation_2x2_20261201.json)
- 相关 Darcy 主文档：[darcy.md](darcy.md)
- 代码与运行入口：[PDE 任务 README](../../../tasks/PDE_generation/README.md) 与 [neural_basis_darcy README](../../../tasks/PDE_generation/neural_basis_darcy/README.md)

以上工作区路径为文本标识；仓内只保留汇总记录，不包含 checkpoint、数据或大日志。
