# 形变场生成归档

更新时间：2026-12-01
范围：位移场 `u(x)` 与变形 `T(x)=x+u(x)`，要求固定 handle 或指定位移；其余区域产生不同合理形变。
代码与 runbook：[形变任务 README](../../../tasks/deformation/README.md)

## 演进关系

这条线有三个阶段，必须分开引用：

| 阶段 | 时间 | 先验 | 结论 | 文档 |
|---|---|---|---|---|
| 固定 NSDP 原型 | 2026-11-17 / 2026-11-21 | NSDP 确定性形变先验 + 固定 Gaussian RBF CNF | 可行性原型：handle 残差 ~1e-16，但没有多样性与质量证明 | [nsdp_prototype.md](nsdp_prototype.md) |
| 随机先验 DMH 配对实验 | 2026-11-23 | DeepMetaHandles 15 learned meta-handles + 固定 Gaussian RBF CNF | Hard 48/48 handle 成功 ~1e-16，soft 0/48；多样性 0.23→0.19，翻折增加 | [stochastic_prior_20261123.md](stochastic_prior_20261123.md) |
| 学习修正基对照 | 2026-11-25 | 同上先验 + 学习光滑修正基 | 负结果：学习基 non-handle RMSE 1.158 vs 固定 RBF 0.165 | [learned_basis_20261125.md](learned_basis_20261125.md) |

[合作者最初的任务定义与评测设计（11 月 22 日原稿）](records/collaborator_brief_20261122.md)保留了从动物形变先验到随机先验的选型背景。后续结果见上表。

## 共同口径

- **硬约束**：`u(p_i)=d_i` 的有限 handle 点；投影后残差约 `1e-16`。
- **Soft**：软惩罚，残差约 `1e-5` 到 `5e-5`，不满足 `1e-5`。
- **Raw prior**：未加 CNF 修正的先验形变。
- **几何描述量**：edge/area p95 因子、flip count、tangential strain、degenerate faces；这些是描述性指标，不单独证明物理有效性或感知质量。
- **保证边界**：固定 handle 采样点不等于连续区域固定；正 Jacobian、局部刚性、体积保持属于额外要求；有限点约束不推出全域有效。

## 证据等级

- **原型**：NSDP 固定原型，确定性，无同条件多样性。
- **已验证 / 配对实验**：DMH 随机先验 4 形状 × 12 draws × 4 conditions = 192 cases；handle 成功 48/48。
- **负结果**：学习修正基 3 个 official val chairs × 2 解析场 × 12 draws = 72 cases/arm；全部 7 个 hard arm 72/72 handle 成功，但几何误差与翻折更差。
- **未实现**：仓内 `tasks/deformation` 仍无模型 pipeline；2026-11-22 审计曾记录“尚无数据、先验接入或实验结果”，但随后的工作区实验已产出上述结果。归档按最新已验证结果记录，不把旧审计写成当前结论。

## 与其他文档的分工

| 需要的内容 | 去哪里 |
|---|---|
| 任务定义与认领 | [形变任务 README](../../../tasks/deformation/README.md) |
| NSDP 原型 CPU 汇总 | `tasks/deformation/analysis/prototype_delivery_v1/cat0_summary.json` |
| 历史协作快照 | [applications_status_collaboration.md](../../applications_status_collaboration.md) |
| 独立流体/PDE 审计 | [fluid_generation/README.md](../fluid_generation/README.md) |

## 来源与可移植性

- NSDP 原型：`docs/deformation_collaborator_reply_20261116.md`、`.tools/darcy-visualization-20261122/DEFORMATION_APPLICATION_BRIEF(1).md`、`tasks/deformation/analysis/prototype_delivery_v1/cat0_summary.json`。
- DMH 随机先验：`.tools/deformation-stochastic-20261123/README.md`。
- 学习基：`.tools/cnf-learned-basis-all-apps-20261125/deformation/results/results.md`。
- 仓内代码：[形变任务 README](../../../tasks/deformation/README.md)。

以上工作区路径为文本标识；仓内不包含 NSDP/DMH 权重、数据或网格。
