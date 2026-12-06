# 2026-12-01 形状补全 transformer 2×2 消融（最终矩阵摘要）

归档日期：2026-12-01
状态：**最终矩阵摘要（final-matrix summary）**。四个 cell 已跑完并留下汇总 JSON，但没有长报告、独立审阅或配对置信区间。引用时必须保留这一限制。
来源：`.tools/shape3d-transformer-ablation-20261201/outputs/shape3d_2x2_summary.json`
仓内记录：[records/shape_ablation_2x2_20261201.json](records/shape_ablation_2x2_20261201.json)
相关主文档：[sdfusion.md](sdfusion.md)、[hunyuan3d.md](hunyuan3d.md)

## 1. 实验问题

在 64 把留出椅子上，分别替换“基函数”和“系数 Flow Matching 生成器”为 Transformer，观察 2×2 组合是否优于原有的 MLP-512-PCA 基 + MLP Flow Matching：

| 维度 | 取值 |
|---|---|
| 基函数 | `MLP-512-PCA`、`Trans-512-PCA` |
| 生成器 | `MLP-FM`、`Transformer-FM` |
| 评价 | 同一 64 把留出椅子、同一 512 维基预算、同一 `std_proj` 硬投影；Full / Hidden Chamfer 与约束残差 |

四个 cell：

```text
mlp_basis__mlp_fm      （基线）
mlp_basis__trans_fm
trans_basis__mlp_fm
trans_basis__trans_fm
```

## 2. 基函数与生成器规模

| 组件 | 参数量 | 观测矩阵条件数中位 | Oracle Full | Oracle Hidden |
|---|---:|---:|---:|---:|
| `MLP-512-PCA` | 537,088 | 3.553 | 0.0029686 | 0.0151617 |
| `Trans-512-PCA` | 497,792 | 4.713 | 0.0024856 | 0.0156285 |

| 生成器 | 参数量 |
|---|---:|
| `MLP-FM` | 3,789,312 |
| `Transformer-FM` | 3,762,464 |

Transformer 基的 Oracle Full 略低，但 Hidden 略高、观测矩阵条件数更差；这决定了后续比较不能只看 Full。

## 3. 四 cell 结果

`std_proj` 为最终硬投影 arm；`noproj` 与 `zero_prior` 为诊断参考。Chamfer 越低越好。

| cell | Full（std_proj） | Hidden（std_proj） | Full（noproj） | Hidden（noproj） | 约束残差 max | 相对基线 Full |
|---|---:|---:|---:|---:|---:|---:|
| **`mlp_basis__mlp_fm`** | **0.0098193** | **0.0378949** | 0.0431629 | 0.0788329 | 4.29e-13 | — |
| `mlp_basis__trans_fm` | 0.0101441 | 0.0382794 | 0.0492717 | 0.0777309 | 1.09e-12 | +3.31% |
| `trans_basis__mlp_fm` | 0.0104414 | 0.0390239 | 0.0432716 | 0.0793205 | 1.27e-13 | +6.34% |
| `trans_basis__trans_fm` | 0.0108612 | 0.0405855 | 0.0390282 | 0.0639198 | 3.52e-13 | +10.61% |

与基线的逐椅子胜负（`vs_mlp_mlp`，64 把）：

| cell | 胜出数 / 64 | Full 相对变化 |
|---|---:|---:|
| `mlp_basis__trans_fm` | 28 | +3.31% |
| `trans_basis__mlp_fm` | 30 | +6.34% |
| `trans_basis__trans_fm` | 28 | +10.61% |

**结论**：MLP-512-PCA 基 + MLP-FM 仍是最好组合；三种 Transformer 变体的 Full / Hidden 都更差，且逐椅子胜出不到一半。

## 4. 零先验与诊断

同一基函数下的 `zero_prior`（确定性零先验硬投影）为：

| 基 | zero-prior Full | zero-prior Hidden |
|---|---:|---:|
| `MLP-512-PCA` | 0.0097051 | 0.0373915 |
| `Trans-512-PCA` | 0.0104789 | 0.0380491 |

在 Full 上，MLP 基的采样生成器 `0.0098193` 甚至略高于零先验 `0.0097051`；Hidden 也从 `0.0373915` 升到 `0.0378949`。在这个对照中，采样未改善平均 Chamfer；验证同条件多样性还需要单独的指标。该判断与 2026-11-24 Darcy 神经基的“生成器 vs 零先验”现象方向一致，但不能跨任务直接合并为同一结论。

`trans_basis__trans_fm` 的 `noproj` 有 1 个样本失败（`fail: 1`）；`std_proj` 四 cell 均为 0 失败。

## 5. 限制

- **只有汇总 JSON**：没有长报告、配对 bootstrap CI、逐样本置信区间或独立复跑。上表只能作为矩阵摘要，不能支撑“Transformer 显著更差”的统计结论，只能说在该矩阵中均值更差。
- 64 把椅子、单类别、单视角、单生成种子；没有多类别或多视角外推。
- 四个 cell 的 `std_proj` 使用同一投影与评价口径，但没有报告训练 seed 方差；不能把 cell 间差异全部归因于架构。
- `zero_prior` 与采样 arm 的差异同时包含“生成器贡献”和“多样性—保真度权衡”，不能单独解释为生成器好坏。
- 这是形状补全的 128³/椅子协议，不与 Darcy 2×2 或 SDFusion 六方法共享样本或统计。

## 6. 来源与复现

- 汇总 JSON：`.tools/shape3d-transformer-ablation-20261201/outputs/shape3d_2x2_summary.json`
- 仓内便携记录：[records/shape_ablation_2x2_20261201.json](records/shape_ablation_2x2_20261201.json)
- 代码与运行入口：形状补全任务 README（本归档不复制 runbook）
- 该消融是独立工作区运行，未在仓内提供 checkpoint 或数据；需要复现时按任务 README 准备 64 把椅子与外部权重。
