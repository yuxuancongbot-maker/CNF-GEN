# D3IL 点击避障实验协议

归档日期：2026-12-01
72 次配对仿真已完成。[实验结果与逐回合数据](click_results_20261201.md)
来源：`experiments/click_motion_d3il_20261201/method/REQUEST.md`、`experiments/click_motion_d3il_20261201/geometry/REQUEST.md`、`experiments/click_motion_d3il_20261201/protocol.json`、`.tools/hardflow-d3il-20261201/HANDOFF.md`
关联已有结果：[previous_7dof.md](previous_7dof.md)
代码与环境：`.tools/hardflow-d3il-20261201`（HardFlow d3il，官方 `hardflow_new`）

## 1. 这是什么

在官方 D3IL “Avoiding” 环境中，用同一固定场景与同一官方先验/约束，比较三种处理“点击 waypoint”的方式：

- **Soft**：在官方求解器代价中加入二次点击惩罚。
- **HardFlow**：在同一官方优化中把点击作为显式等式约束。
- **Post-CNF**：先做无点击的 common solve，再在平滑连续时域基上做解析修正，强制局部当前起点与点击时刻。

点击不是直接给关节目标，而是通过相机几何投影到机器人工作平面，得到 Cartesian XY 目标；在主动窗口中，目标由观测到的期望位置与前 `k` 个可执行动作增量积分得到。规划参考与实际 XY 分开测量，并报告实际动作裁剪的影响。

本实验评估平面末端 XY 动作的定时到点与避障执行。双击搬运与可学习基属于[完整研究提案](click_pickplace_proposal_20261201.md)。已有 7DOF 结果见 [previous_7dof.md](previous_7dof.md)。

## 2. 已冻结的协议

`protocol.json`（2026-12-01）固定了以下内容：

| 项 | 值 |
|---|---|
| 参考图像 | `avoiding_reset_bp_cam.png`（SHA-256 `cd426a1a…574b85`） |
| 相机 | `bp_cam`，`1024×1024`，像素约定 top-left（column,row）中心 |
| 点击 | A `[305,548]`、B `[301,600]`、C `[305,652]`（像素） |
| 点击时刻 | reset 后第 12 步 |
| 到达容差 | `0.010 m` |
| 最大 episode 长度 | 200 |
| Seeds | 0–7（8 个） |
| 方法 | `soft`、`hardflow`、`post_cnf` |
| 成功定义 | 第 12 步实际仿真 XY 在点击 10 mm 内，到达官方 goal line，无碰撞或官方约束违反 |
| 路径统计 | 原始 first-row left/right 编码，仅在 joint-success episodes 中报告；同时报告唯一完整编码 |
| 选择方式 | 预先在一张仿真初始画面上人工式选点；本试验没有人类受试计时 |

矩阵规模：`8 seeds × 3 clicks × 3 methods = 72` 个完整模拟 episode；官方 horizon 16、replan 8、ODE 10、max 200；保留 novel barrier 与 failure 语义；三臂共享同一官方先验/设置/约束，只改变点击处理方式。

## 3. 三种方法

- **Soft**：官方求解器代价中的二次点击惩罚，尺度预先固定（使用 (‖e‖ / 0.01 m)²，偏差 1 cm 时惩罚为 1）。
- **HardFlow**：官方优化中的显式等式约束，使用同一目标。
- **Post-CNF**：共用的无点击优化 之后，在平滑连续时域基上做解析修正，强制局部当前起点与点击时刻；位置与有限差分用于执行；记录基函数、度量与实际动作裁剪的影响。

三臂都匹配到官方 `hardflow_new` 作为共同基础（相同模型与障碍/动力学引导求解器），只改变点击处理。在主动窗口中，目标 Cartesian XY 由观测到的期望位置与前 `k` 个可执行动作增量（米）积分得到；规划参考与实际 XY 分开测量。

## 4. 相机标定与工作平面

使用仿真相机 `bp_cam` 的内外参，把点击射线与初始机械臂末端所在的水平面相交，平面高度为 0.12236 m。按场景图中六根立柱的中心验证，最大重投影偏差为 0.33 像素。

| 点击 | 平面 XY（m） |
| --- | --- |
| A | (0.46954, −0.20440) |
| B | (0.52661, −0.20350) |
| C | (0.58109, −0.19508) |

工作区 `.tools/hardflow-d3il-20261201` 保存官方 HardFlow 环境和依赖记录。`experiments/click_motion_d3il_20261201/protocol.json` 和 `geometry/clicks.json` 保存完整协议及标定参数。[配对结果](click_results_20261201.md)
