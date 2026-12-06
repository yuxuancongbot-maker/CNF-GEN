# Wan 1.3B input-level 运动场条件生成

归档日期：2026-12-01
原始实验：v2 2026-11-14；pca_std 扩展 2026-11-25
来源：`docs/applications_status_collaboration.md` §3、`docs/learned_basis_hybrid_psnr_20261114.md`、`docs/learned_basis_hybrid_acceptance_20261114.md`、`.tools/cnf-learned-basis-all-apps-20261125/motion-wan/README.md`
代码与复现：[experiments/learned_basis_hybrid_cnf/README.md](../../../experiments/learned_basis_hybrid_cnf/README.md)、[视频任务 README](../../../tasks/video_generation/README.md)

## 1. 方法与范围

- 主模型：`Wan2.1-Fun-V1.1-1.3B-Control`，256×256，17 帧。
- 生成 motion/neural-field representation，CNF 在该表示上施加有限维线性约束，render control，再以 control 条件驱动预训练视频模型。
- 约束：6 个 anchor `[0,4,8,12,13,16]`，`H = kron(B[anchors], I7)`；系数空间最小范数硬投影；每步采样投影（every-step）与 Soft 对照。
- 本轮未使用 GT 速度，未添加导数硬条件；Soft 指同一先验下关闭采样硬投影，但两组训练仍含共同的生成与辅助场损失。
- 保证只涉及适用相容条件下实际约束的表示/算子；RGB 跟随属于测得效果。

## 2. v2 结果（2026-11-14）

固定基 / 学习基 × Soft / Hybrid，16 scene × 2 motion seeds × 2 Wan seeds，共 128 条动作、256 条视频及完整评分。使用相容 v2 参考、共享安全要求与保锚点修正；两组 Hybrid 最终锚点最大误差均为 `8.882e-16 rad`。同基内 Soft/Hybrid 的 checkpoint 和实际噪声配对已核验。

| 组 | 视频 anchor EPE | PSNR |
|---|---:|---:|
| fixed soft | — | — |
| fixed hybrid | — | — |
| learned soft | — | — |
| **learned hybrid** | **4.412 → 1.947 px（−55.9%）** | **22.386 → 22.588 dB（+0.202）** |

更精确的 v2 报告值：学习基组视频锚点 EPE `4.412 → 1.947 px`（−55.9%），PSNR `22.386 → 22.588 dB`；两项场景配对区间均支持改善。固定基也有同方向收益；学习基相对固定基暂无显著额外收益。

**范围限制**：

- RGB 遵从性、模拟器域分割器校准及单训练 seed 的解释范围见原报告。
- v2 之前的历史 8 scene / 单 Wan seed / 锚点-clearance 冲突描述仅限旧协议；v2 已完成可行性修正，不应继续把那些历史前置任务列作本轮未完成工作。
- 生成域人工标注、多训练 seed 与执行证据仍需独立补充。

## 3. pca_std 扩展（2026-11-25）

在 v2 协议上新增 `pca_std` arm（Darcy `pca_std_suite` 模式），不重新生成 fixed/learned 基线；6,000 步训练，batch 64，matched init/stream seeds。

### 3.1 Motion-level（16 场，hybrid，50 步）

| 基 | non-anchor q RMSE | EE/FK RMSE | jerk | clearance | seed-pair diversity |
|---|---:|---:|---:|---:|---:|
| fixed | 0.05850 | 0.04395 | 0.1886 | 2e-6 | 0.10418 |
| learned | 0.05837 | 0.04389 | 0.1886 | 2e-6 | 0.10416 |
| **pca_std** | **0.05064** | **0.03218** | 0.1792 | 2e-6 | **0.01798** |

pca_std vs learned：non-anchor q RMSE `−0.00773 [−0.00845, −0.00703]`（16/0 场）、EE RMSE `−0.01171 [−0.01372, −0.00968]`（16/0）、jerk `−0.00940 [−0.01413, −0.00466]`（12/4）。Soft anchor error：fixed `0.0898` / learned `0.0897` / pca_std `0.0203`。

### 3.2 Video-level（Frozen evaluator，192 视频）

| Group | 6-anchor EPE (px) | fraction all ≤ 10 px | non-anchor EPE (px) |
|---|---:|---:|---:|
| H-fixed | 1.9110 | 0.9531 | 4.1803 |
| H-learned | 1.9469 | 0.9531 | 3.9327 |
| **H-pca_std** | **1.8059** | **1.0000** | **3.6716** |

Paired scene CI（H-pca_std − H-learned）：anchor EPE `−0.1410 [−0.2648, −0.0358]` px；non-anchor EPE `−0.2611 [−0.4093, −0.1076]` px；all≤10 px `+0.0469 [0.0, 0.0938]`（CI 触零，边际）。PSNR：H-fixed `22.5853`、H-learned `22.5879`、H-pca_std `23.1996` dB；H-pca_std − H-learned `+0.6118 dB [0.4671, 0.7554]`，15/16 场。

### 3.3 结论与限制

- pca_std 在 motion-level 提高 non-anchor fidelity 与 PSNR，但 seed diversity 从 `0.104` 降到 `0.018 rad`；必须写成 fidelity–diversity trade-off。
- pca_std 使用 condition-capped 标准化（`std_floor = 0.3`），不是成功的无界标准化；这是部分迁移。
- 一个训练 seed、16 eval 场、没有 GT 速度、没有导数硬条件；不能外推到其他场景或训练 seed。
- Baseline 未重新生成，41/41 检查验证 checkpoint/data hashes、6 anchor、H-fixed/H-learned 证书、64+64 视频 hash、64+64 保存 RGB array、LoRA 与 evaluator 设置；重评 exact saved videos 的 max |diff| = 0.0 over 256 metrics。

## 4. 适用范围

- 仅在适用相容条件下保证实际约束表示/算子；RGB 跟随属于测得效果。
- 当前 HSV cube 位置仅是未经独立校准的二维代理；像素 tracking 不是轨迹质量的完整证明。
- 不宣称 RGB 硬约束、全面质量优势或执行成功。
- Latent 路线（Cosmos 2B、scratch U-Net）保留为 deferred/exploratory，不进入当前主贡献。

## 5. 来源与产物标识

- 历史 v2 原报告：`docs/world_model_input_level_research_report_20261114.md`、`docs/learned_basis_hybrid_psnr_20261114.md`、`docs/learned_basis_hybrid_acceptance_20261114.md`
- v2 输出：`experiments/cnf_pickplace/outputs/learned_basis_hybrid_cnf_20261114/`
- pca_std：`.tools/cnf-learned-basis-all-apps-20261125/motion-wan/README.md`
- 仓内实验包：[experiments/learned_basis_hybrid_cnf/README.md](../../../experiments/learned_basis_hybrid_cnf/README.md)
- 任务 runbook：[视频任务 README](../../../tasks/video_generation/README.md)

以上工作区路径为文本标识；仓内只保留协议与结果摘要，不包含数据、checkpoint、视频或日志。
