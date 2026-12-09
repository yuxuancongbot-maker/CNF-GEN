# PDE 场生成归档

2026-12-09 新增 Darcy 高斯后验方差审计和 Burgers 的 PDEBench 残差复算。下方 12.5 记录中的 Burgers 导数残差使用旧口径。[补充评测及逐场记录](../review_audit_20261209.md)

更新时间：2026-12-06
范围：在初边值与稀疏观测下生成物理场。Darcy 与 Burgers 是两套独立任务、独立数据、独立模型与独立指标；本文不把它们合并成一个“流体结果”。
代码与命令：[PDE 任务 README](../../../tasks/PDE_generation/README.md) · [Darcy DiT & 归因套件](../../../tasks/PDE_generation/darcy_dit_suite/README.md) · [Burgers Sobolev v3 & 归因套件](../../../tasks/PDE_generation/burgers_sobolev_cnf/README.md)

## 应用入口

| 任务 | 问题类型 | 数据与场 | 证据状态 | 文档与原始 JSON |
|---|---|---|---|---|
| Darcy（12.1–12.5 更新） | 静态椭圆型 PDE | PDEBench 2D Darcy，128×128 压力场 | 3 种子复现 + 硬条件高斯后验 ES（-57.1%）+ 逐步/终点/ECI 采样对比（1,000 场 10k bootstrap） | [darcy.md](darcy.md) · [suite JSON](records/darcy_icml_suite_summary.json) · [12.5 归因 JSON](records/darcy_attribution_summary.json) |
| Burgers（12.1–12.5 更新） | 动态含激波 PDE | PDEBench 1D Burgers，1024 空间 × 201 时间 | Sobolev $H^2$ 可分离基 + 统一 $z_w$（$\tau=0.10$），满秩 1,000/1,000；Test500 独立 $H^2$、自适应 B-Spline 与 ECI/PCFM 归因全通 | [burgers.md](burgers.md) · [v3 JSON](records/burgers_v3_summary.json) · [12.5 归因 JSON](records/burgers_attribution_summary.json) |
| Darcy transformer 2×2 | 基函数 × Flow Matching 架构消融 | 同 Darcy 协议 | 完整四 cell 矩阵摘要 | [darcy_transformer_ablation_20261201.md](darcy_transformer_ablation_20261201.md) · [JSON](records/darcy_ablation_2x2_20261201.json) |

另见[训练期投影的配对复验、零空间误差与同条件多样性](darcy_training_audit_20261123.md)。

## 方法骨架

两套任务共享同一套“基函数 + 系数 + 硬投影”结构，但基与数值条件不同：

```text
场 = Σ 系数 × 基
        ↓
Flow Matching 条件生成系数
        ↓
CNF 投影：c* = c + H†(b − Hc)
        ↓
在连续场上独立检查观测残差与 PDE 残差
```

其中 `H† = V Σ⁻¹ Uᵀ`。投影在低频方向温和，在高频方向会放大 `1/σ`；因此“观测点满足”与“全域物理质量”必须分开报告。

## 共同口径

- **约束残差**：生成场在观测点上的值与观测值的最大偏差。
- **相对均方误差**：逐点均方误差除以真实场能量；Darcy 报告 Full / Unobserved，Burgers 报告全时空 / 未观测。
- **物理残差**：把生成场代入控制方程得到的残差；Burgers 还区分 legacy script 口径与修正后的 physical 口径。
- **硬保证范围**：只保证投影所约束的有限观测方向；SVD 截断会丢弃部分测量方向，截断后“retained residual”很小不等于“full residual”很小。
- 单 seed、固定数据 split 与固定预算；没有把有限点约束写成全域 PDE 证明。

## 证据等级

- **已验证 / 复跑**：Darcy 与 Burgers 的固定基协议在 2026-11-22 重新采样；Darcy 与历史 Hybrid 复现通过，Burgers 的 SVD/物理口径被单独核对。
- **最终矩阵摘要**：2026-12-01 Darcy transformer 2×2；有完整四 cell 汇总 JSON，但没有长报告、配对 CI 或独立复跑。
- **负结果**：2026-11-25 Burgers 学习基迁移；学习基没有降低诊断下界或生成误差，物理残差显著更差。

## 与其他文档的分工

| 需要的内容 | 去哪里 |
|---|---|
| 环境、数据文件、训练/评估命令 | [PDE 任务 README](../../../tasks/PDE_generation/README.md) |
| Darcy 神经基实现与命令 | [neural_basis_darcy README](../../../tasks/PDE_generation/neural_basis_darcy/README.md) |
| 合作者整理的 PDE 相关工作总结 | [records/related_work_collaborator_20261122.md](records/related_work_collaborator_20261122.md) |
| 2026-12-01 Darcy 矩阵记录 | [records/darcy_ablation_2x2_20261201.json](records/darcy_ablation_2x2_20261201.json) |
| 独立流体应用（非 Darcy/Burgers） | [fluid_generation](../fluid_generation/README.md) |

**注意**：`fluid_generation` 是独立任务目录，不能把 Darcy/Burgers 的结果算作它的实现或验证。

## 来源与可移植性

- 本目录依据仓内任务 README、`cnf-all-apps-revalidation-20261122/pde/reports/FINAL_REPORT.md`、`cnf-learned-basis-all-apps-20261125/burgers/README.md` 与两个 2026-12-01 汇总 JSON 整理。
- 工作区报告与 run 目录用相对标识记录，例如 `cnf-all-apps-revalidation-20261122/pde/burgers_out/results.json`；不写成服务器绝对路径链接。
- 上游数据为公开 PDEBench（DaRUS，`10.18419/darus-3855`）；本归档不重新分发数据。
