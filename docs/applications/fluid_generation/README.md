# 流体场生成归档

更新时间：2026-12-01
范围：结构无散度流场与测试时观测的组合。**本应用没有独立实现或已验证结果**；本文件按来源分别报告状态，不把 Darcy/Burgers 的结果算作流体应用成果。
代码与 runbook：[流体任务 README](../../../tasks/fluid_generation/README.md)

## 1. 状态总览（按来源）

| 来源 | 日期 | 结论 |
|---|---|---|
| `tasks/fluid_generation` | 当前 | 协作骨架：`src/gcnf_fluid_generation` 为 `Implementation pending`；只有 README/TASKS/configs，无模型、数据、权重或评测 |
| 2026-11-22 独立审计 | 2026-11-22 | `deformation` 与 `fluid_generation` 均为 placeholders；没有数据、权重、模型或已验证协议；Darcy/Burgers 是仅有的可执行流体套件，且**明确排除**在流体审计之外 |
| 历史协作快照 | 2026-11-14 | 方向已定义，尚无应用实现；`FLD-001..003` 未注册/待定 |
| 任务 README | 当前 | 任务定义：在结构无散度的场上加入测试时给定的点速度/边界要求；核心指标为观测残差、结构无散度、能谱/场质量及条件多样性 |

## 2. 为什么不能复用 Darcy/Burgers

- Darcy/Burgers 属于 `tasks/PDE_generation`，是 PDE 场生成，不是“无散度速度场生成”。
- 2026-11-22 审计明确把 Darcy/Burgers 排除在流体审计之外，因为它们的方程、观测与指标与独立流体任务不同。
- 流体任务要求先固定方程、算子与结构参数化（例如 2D 流函数 `v=(∂ψ/∂y, −∂ψ/∂x)`），再接入点速度观测；当前没有这些冻结项。
- 有限采样点满足无散度或边界要求，不推出整个连续域或整条边界成立；三维向量势表示还需考虑域拓扑、边界条件与覆盖范围。

## 3. 缺失的前置条件（审计列出）

1. 明确二维/三维、域、边界与速度单位，选择可复现数据及生成先验，核对相关基线。
2. 在不破坏结构性质的前提下接入位置和数量可变的点速度观测。
3. 对不相容的速度/边界目标返回诊断；有噪声的测量不默认全部硬拟合。
4. 同时评估观测残差、无散度结构、边界误差、能谱/场质量、多样性与成本。
5. 选定并获得生成先验与数据，冻结 split、预算与 seed，记录失败。

## 4. 与 PDE 文档的关系

- Darcy 与 Burgers 的完整方法、协议与结果见 [pde_generation](../pde_generation/README.md)。
- 流体任务的未来结果应单独归档到本目录；在那之前，本文件只记录“未实现”，不写伪结果。

## 5. 来源与产物标识

- 任务定义：[流体任务 README](../../../tasks/fluid_generation/README.md)
- 审计：`.tools/cnf-all-apps-revalidation-20261122/shape-vace/audit/deformation_fluid_audit.md`
- 历史协作快照：[applications_status_collaboration.md](../../applications_status_collaboration.md) §7
- 共享契约与实验规范：[contracts.md](../../contracts.md)、[experiments.md](../../experiments.md)

以上工作区路径为文本标识；仓内不包含流体数据、模型或运行日志。
