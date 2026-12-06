# 视频与 world model 归档

更新时间：2026-12-01
范围：Wan 使用动作场作为输入条件；VACE 直接校正已知帧的 RGB。Wan latent-level 路线已暂停。
代码与命令：[视频任务 README](../../../tasks/video_generation/README.md)、[experiments/learned_basis_hybrid_cnf](../../../experiments/learned_basis_hybrid_cnf/README.md)

## 应用入口

| 子主题 | 底座 | 证据状态 | 文档 |
|---|---|---|---|
| Wan input-level | Wan2.1-Fun-V1.1-1.3B-Control | v2 四组、16 场、256 视频已完成；pca_std 扩展完成 | [wan_input_level.md](wan_input_level.md) |
| VACE 输出级 RGB | Wan2.1-VACE-1.3B | 单片段原型已复跑；学习基另有 16 个留出片段配对，缺失帧 PSNR 比原版高 0.426 dB | [vace_rgb.md](vace_rgb.md) |

## 共同口径

- **Input-level**：生成 motion/neural-field representation → CNF 施加有限维线性约束 → render control → 以 control 条件驱动预训练视频模型。CNF 的解析修正公式不是新贡献；RGB 跟随属于测得效果。
- **硬保证范围**：仅在适用相容条件下保证实际约束表示/算子的性质；Wan 的 RGB 跟随以像素指标评估。VACE 的硬约束直接作用于 5 个已知帧的浮点 RGB。
- **视频指标**：anchor/nonanchor EPE、漏检/失败率、运动幅度、PSNR、边界 temporal MAE；当前 HSV cube 位置仅是未经独立校准的二维代理。
- **Motion 与 video 分开**：运动证书不是视频质量证据，视频 evaluator 不是约束满足证据。

## 证据等级

- **已验证 / 复跑**：Wan v2 四组 16 场 256 视频；VACE 单片段原型于 11 月 22 日复跑，11 月 25 日另完成 16 个留出片段的学习基评测。
- **部分结果**：pca_std 扩展改善 PSNR 但降低 seed 多样性；单训练 seed。
- **Deferred**：Cosmos 2B、scratch U-Net 等 latent 探索保留历史，不进入当前主贡献或待办。

## 与其他文档的分工

| 需要的内容 | 去哪里 |
|---|---|
| 任务定义与认领 | [视频任务 README](../../../tasks/video_generation/README.md) |
| v2 迁入实验包 | [experiments/learned_basis_hybrid_cnf/README.md](../../../experiments/learned_basis_hybrid_cnf/README.md) |
| 历史协作快照 | [applications_status_collaboration.md](../../applications_status_collaboration.md) |

## 来源与可移植性

- Wan v2：`docs/applications_status_collaboration.md` §3、`docs/learned_basis_hybrid_psnr_20261114.md`、`docs/learned_basis_hybrid_acceptance_20261114.md`、`experiments/cnf_pickplace/outputs/learned_basis_hybrid_cnf_20261114/`。
- pca_std：`.tools/cnf-learned-basis-all-apps-20261125/motion-wan/README.md`。
- VACE：`.tools/vace-libero-20261120/README.md`、`.tools/vace-cnf-first-test-20261121/README.md`、`.tools/cnf-all-apps-revalidation-20261122/shape-vace/README.md`。

以上工作区路径为文本标识；仓内只保留协议与结果摘要，不包含模型、数据或视频。
