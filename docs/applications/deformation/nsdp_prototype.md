# 固定 NSDP 原型：确定性先验 + CNF 硬约束

归档日期：2026-12-01
原始实验：2026-11-17（TOSCA cat0）、2026-11-21（cat0 显式实验与 cat1 补充）
来源：`docs/deformation_collaborator_reply_20261116.md`、`.tools/darcy-visualization-20261122/DEFORMATION_APPLICATION_BRIEF(1).md`、`tasks/deformation/analysis/prototype_delivery_v1/cat0_summary.json`
代码：`tasks/deformation/scripts/run_nsdp_cnf_demo.py`、`tasks/deformation/src/gcnf_deformation/`

## 1. 方法与范围

链路：

```text
固定 NSDP 形变先验 T0(x)
        ↓
位移 u0(x) = T0(x) - x
        ↓
固定 Gaussian RBF 修正
        ↓
已有 CNF 硬约束求解器
        ↓
uC(x)
```

NSDP 在固定输入下是确定性输出，没有同条件随机采样入口；因此该原型证明“既有 CNF 硬约束求解器可接入固定形变先验”，**不是**可学习基函数的任务训练结果，也没有证明分布保持或多样性。

- Handle 条件：`u(p_i)=d_i`，归一化坐标下工程容差 `1e-5`。
- 先验：NSDP（NeurIPS 2022），CC BY-NC 4.0，内部非商业研究，不再分发。
- 几何指标只作描述性记录，不判整体质量通过/失败。
- 无目标真值；cat0/cat1 是不同物体/条件，不混作因果对照。

## 2. TOSCA cat0 结果

两个 handle 布局：`spread` 与 `inner50`，各 12 个 handles。方法：`raw_prior`（未修正先验）、`hard_cnf`（精确满足 handle）、`soft_lambda_*`（软惩罚）。

| 布局 | 方法 | max handle error | tangential strain p95 | edge p95 factor | area p95 factor | normal nonpositive | degenerate faces |
|---|---|---:|---:|---:|---:|---:|---:|
| spread | raw_prior | 5.96097e-2 | 0.6705 | 1.5862 | 1.9783 | 37 | 0 |
| spread | **hard_cnf** | **1.7772e-16** | 0.7021 | 1.6309 | 2.0390 | 37 | 0 |
| spread | soft λ=1e-4 | 1.4786e-3 | 0.7004 | 1.6317 | 2.0402 | 37 | 0 |
| spread | soft λ=1e-2 | 1.1100e-2 | 0.7014 | 1.6313 | 2.0557 | 36 | 0 |
| spread | soft λ=1e+0 | 1.4865e-2 | 0.6977 | 1.6247 | 2.0420 | 38 | 0 |
| inner50 | raw_prior | 3.8092e-2 | 0.6705 | 1.5862 | 1.9783 | 37 | 0 |
| inner50 | **hard_cnf** | **3.3537e-16** | 0.6952 | 1.6283 | 2.0599 | 38 | 0 |
| inner50 | soft λ=1e-4 | 2.8545e-3 | 0.6883 | 1.6158 | 2.0448 | 38 | 0 |
| inner50 | soft λ=1e-2 | 4.0594e-3 | 0.6872 | 1.6139 | 2.0328 | 38 | 0 |
| inner50 | soft λ=1e+0 | 8.7483e-3 | 0.6822 | 1.6098 | 2.0241 | 37 | 0 |

**结论**：

- Hard 在两个布局上都把 12 个 handles 的最大误差压到 `~1e-16`，低于 `1e-5`；Soft 减少 raw 误差但不满足 `1e-5`。
- Hard 的 p95 几何描述量略高于 raw；这些描述量没有质量通过/失败阈值。
- Normal sign count 与 sampled edge/area/tangent-strain descriptor 不单独建立折叠、自交、物理有效性或感知质量。
- 2026-11-21 显式 cat0 实验成功完成；cat1 的补充运行完成了科学计算并保存完整产物，Hard 最大误差 `1.20e-15`，但首次未能生成最终摘要，后依据保存产物离线重建。因此 cat1 **不能算**原计划完成或未经修补的端到端成功。

## 3. 边界与限制

- NSDP 权重与 TOSCA 样例只获准用于本项目内部非商业研究且不再分发；授权不覆盖 DeepMetaHandles、ShapeNet 或 DeformingThings4D。
- 当前没有同一物体、同一 handles 下的多样形变证据；没有目标真值；结果仍在 NSDP 归一化坐标。
- 该原型不是可采样先验，不能把确定性结果写成多样生成结果。
- 代码与数据准备见 `tasks/deformation/scripts/` 与 `tasks/deformation/analysis/prototype_delivery_v1/cat0_summary.json`；本归档不复制 runbook。

## 4. 来源与产物标识

- 协作者回复：`docs/deformation_collaborator_reply_20261116.md`
- 进度调研：`.tools/darcy-visualization-20261122/DEFORMATION_APPLICATION_BRIEF(1).md`
- CPU 汇总：`tasks/deformation/analysis/prototype_delivery_v1/cat0_summary.json`
- 任务代码：[形变任务 README](../../../tasks/deformation/README.md)

以上工作区路径为文本标识；仓内不包含 NSDP 权重、TOSCA 网格或运行日志。
