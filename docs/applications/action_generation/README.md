# 动作生成归档

2026-12-09 新增 6,000 次 Franka 仿真，覆盖十次采样与同一 H² 末端层下的 FM、PCFM-FK 对照。[结果及逐次记录](../review_audit_20261209.md#franka-全采样执行)

更新时间 2026-12-06
范围：稀疏 6D 末端位姿 / 姿态条件下的连续机械臂关节轨迹生成。主力 **Franka 6D 位姿动作场（$H^2$-Smooth FK-CNF）** 完整实现与 14 组 MuJoCo 审计代码已迁入 [`tasks/action_generation/franka_6d_fk_cnf/`](../../../tasks/action_generation/franka_6d_fk_cnf/README.md)。
代码与 runbook：[动作任务 README](../../../tasks/action_generation/README.md) · [Franka 6D 代码与说明](../../../tasks/action_generation/franka_6d_fk_cnf/README.md)

## 应用入口

| 子主题 | 协议 | 证据状态 | 文档与记录 |
|---|---|---|---|
| **Franka 6D 位姿动作场（主力，12.3）** | DROID-1.0.1 非重叠切分（1,841/90/331），4 个 6D 夹爪位姿锚点，连续 B-Spline DiT + $H^2$ 平滑 Schur 降维 FK-CNF + 500 Hz 无障碍 MuJoCo | **3 种子 14 组对照全部审计通过**：9,930/9,930 精确过点零越限，MuJoCo 通过率 11%→89%（中位饱和 0%），整臂 RMSE 降 38% 且保留多模态多样性 | [完整报告](../../../tasks/action_generation/franka_6d_fk_cnf/REPORT.md) · [审计 JSON](records/franka_6d_audited_summary.json) · [配对 CI](records/franka_6d_paired_ci.json) |
| 7DOF 离线轨迹（历史） | Panda 合成抓取搬运、DROID 真实 7DOF、pca_std 扩展 | 已完成离线实验；没有真实执行证据 | [previous_7dof.md](previous_7dof.md) |
| 点击条件运动场（历史边界） | D3IL 官方 HardFlow，固定场景，3 个点击，8 seeds × 3 clicks × 3 methods | 72 次配对仿真完成。事后 CNF 的实际到点均值 9.9 mm | [实验结果](click_results_20261201.md) · [仿真协议](click_conditioned_motion_fields_20261201.md) |
| 学习式 CNF 点击避障（不等式边界） | 连续时间基 + Flow Matching，四组点击条件，四种方法 | 256 次配对评测完成。位置精确，但非凸 6 柱避障属于不等式约束（归档为适用边界研究） | [完整实验结果](learned_cnf_d3il_20261202.md) |

完整研究提案涵盖双击搬运、可学习时间基和示范利用率。下面的 D3IL 对照使用平面点击与避障到达。见[双击搬运研究方案](click_pickplace_proposal_20261201.md)。

## 共同口径

- **硬约束**：系数空间 `A c = b` 的最小范数投影；投影后 anchor 残差约 `1e-7` 到 `2e-7`，不是 clearance 后的值。
- **Soft**：同一先验下关闭采样期硬投影，但训练仍含共同的生成与辅助损失。
- **Every-step**：每步采样都投影；**Posthoc**：只在最后投影一次。
- **离线轨迹指标**：Joint RMSE、Joint velocity error、Jerk、anchor residual；这些不是真实机器人任务成功率。
- **视频指标**：PSNR、cube/control EPE 等；渲染器是瓶颈，轨迹收益不一定转成像素收益。
- **保证边界**：目标轨迹不等于实际执行；刚性物体跟随不作为真实接触成功证据；真实数据没有标定 URDF/Jacobian 时使用 joint-space velocity，不能与 task-space velocity 混称。

## 证据等级

- **已验证 / 离线**：Panda 与 DROID 的离线轨迹实验；DROID 444 eval clips 的配对结果；pca_std 扩展的 16 场 paired 结果。
- **已完成 / 仿真**：点击条件 D3IL 对照共 72 回合，覆盖一个固定避障布局。
- **未实现**：仓内 `tasks/action_generation` 仍无模型 pipeline；Agent 可调用 action chunk 与闭环执行未评测。

## 与其他文档的分工

| 需要的内容 | 去哪里 |
|---|---|
| 任务定义与认领 | [动作任务 README](../../../tasks/action_generation/README.md) |
| 视频 input-level 结果 | [video_generation/wan_input_level.md](../video_generation/wan_input_level.md) |
| VACE 输出级 RGB 原型 | [video_generation/vace_rgb.md](../video_generation/vace_rgb.md) |
| 历史协作快照 | [applications_status_collaboration.md](../../applications_status_collaboration.md) |

## 来源与可移植性

- Panda：`experiments/cnf_pickplace/report_pickplace.md`（2026-11-06）。
- DROID：`release/docs/11_real_droid.md`（2026-11-11）。
- pca_std 扩展：`.tools/cnf-learned-basis-all-apps-20261125/motion-wan/README.md`（2026-11-25）。
- 点击条件仿真：`experiments/click_motion_d3il_20261201/method/REQUEST.md`、`geometry/REQUEST.md`、`protocol.json`（2026-12-01）；环境 handoff：`.tools/hardflow-d3il-20261201/HANDOFF.md`。

以上工作区路径为文本标识；仓内不包含这些实验的数据、模型或日志。本归档不复制 runbook，只保留方法、协议、数字与限制。
