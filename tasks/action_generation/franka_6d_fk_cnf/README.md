# Franka 7-DoF 6D End-Effector Pose-Constrained Motion Field ($H^2$-Smooth FK-CNF)

给定 Franka Panda 7 自由度机械臂起始关节姿态 $q_0 \in \mathbb{R}^7$ 与 4 个稀疏时刻（第 16、32、48、64 帧，总时长 $64/15 \approx 4.27\text{ s}$，15 Hz）的夹爪 6D $SE(3)$ 目标位姿 $\{(p_i, R_i)\}_{i=1}^4$，在连续三次 B-Spline 动作场空间生成平滑、物理可执行且多模态的 7 关节整臂轨迹，严格满足非线性正运动学约束 $\mathrm{FK}(q(t_i)) = (p_i, R_i)$ 与 65 帧物理关节限位。

## 输入快照与运行目录

使用解压后的可信快照，默认根目录为仓库内的 `datasets/cvpr2027/`。若另有存放位置，在运行前将 `GCNF_ARCHIVE_ROOT` 设为同时包含 `experiments/` 和 `.tools/` 的目录，推荐使用绝对路径。脚本从当前源码目录导入模型、训练器和投影器。

| 快照内的相对目录 | 用途 |
|---|---|
| `experiments/motion_field_fk_full_20261203/` | `data/pose_dataset_eval.npz`、预训练权重和已生成轨迹 |
| `experiments/motion_field_fk_cnf_20261203/` | 旧版数据与权重、经典 IK 的 `baselines.py` |
| `experiments/motion_field_icml_20261202/sim/` | 场景 XML 与 `mujoco_eval.py` 控制器 |
| `.tools/` | XML 引用的 Panda 网格及可选的 OSMesa 运行库 |

`franka_paths.py` 优先查找本任务目录下的数据与权重，再依次查找上表前两处。输出路径与原命令行参数保持不变。场景加载时只在内存中更新 XML 网格目录。回放使用 MuJoCo 2.3.7，训练和生成另需 PyTorch，投影需要 NumPy 与 SciPy。

在本目录内可先检查输入位置，无需 GPU。

```bash
python3 -c 'from franka_paths import POSE_DATASET, SCENE; print(POSE_DATASET, POSE_DATASET.is_file(), SCENE, SCENE.is_file())'
```

`project_smooth.py project` 默认使用 `--derivative-order 2` 惩罚加速度。传入 `--derivative-order 1` 改用速度惩罚。两者共享约束与求解器，权重扫描和配对回放见 [ICML 实验说明](../../../experiments/icml2027/README.md#franka)。

## 代码结构

- `model.py`：6 层条件 DiT 速度场网络（23 个 B-Spline 自由控制 token，43 维仅含起始关节与 4×6D 位姿的条件输入）。
- `kinematics.py`：可微 Franka Panda 7-DoF 正运动学与 $SE(3)$ 6D 位姿残差。
- `train.py` / `sample.py`：DROID-1.0.1 非重叠数据集（1,841 训练 / 90 验证 / 331 测试）Flow Matching 训练与 50 步 Euler 采样。
- `project_smooth.py`：**核心 $H^2$ 平滑非线性 FK-CNF 投影器**——将 $161$ 维控制点经精确 Schur 补约简为 $28$ 维锚点关节变量，在正定度量 $M = I + \lambda D^\top Q D$（验证集选定 $\lambda=0.10$）下用有界 FP64 SLSQP 求解 FK 约束，闭式恢复完整 `24×7` 样条，并对 65 帧限位越界样本做保锚点凸二次规划（QP）修复。
- `projection.py` / `reference_projection.py`：无平滑欧氏 FK-CNF 基线投影。
- `ift_projector.py` / `finetune_smooth.py`：1-Step IFT 可微 $H^2$ 投影与同预算投影前微调对照（含先验速度蒸馏）。
- `pcfm_fk.py`：NeurIPS 2025 PCFM 算法移植到 6D FK 任务的受控对照（250 NFE）。
- `run_classic_baselines.py`：经典逆运动学基线（`Continuous IK`、`Anchor IK + Spline Single / Multi-Init`）。
- `evaluation.py` / `eval_common.py` / `assemble_paired.py` / `audit_final.py` / `independent_audit.py`：500 Hz 无障碍 MuJoCo 物理评测、独立复跑审计与 10,000 次按 episode 重采样配对 bootstrap。
- `REPORT.md`：完整 14 组对照实验报告；可视化见 `artifacts/fig_mujoco_showcase.png`。

## 核心审计结果（331 测例 × 10 抽样，100 个独立 MuJoCo 回合）

| 方法 | 规划达标 | 非锚点 RMSE $\downarrow$ | Energy Score $\downarrow$ | 末端路径 / 锚点肘部多样性 | MuJoCo 通过 $\uparrow$ | 中位力矩饱和 $\downarrow$ |
|---|---:|---:|---:|---:|---:|---:|
| Continuous IK | 319/331 | 0.07596 rad | 1.5567 | 0 / 0 mm | 92/100 | 0.37% |
| Anchor IK + Spline (Multi-Init) | 1,272/3,310 | 0.07200 rad | 0.8453 | 1.99 / 13.59 mm | 90/100 | 1.10% |
| Zero-Prior + $H^2$ | 331/331 | 0.07642 rad | 1.5662 | 0 / 0 mm | 92/100 | 0.00% |
| Raw FM (3 seeds) | 0/9,930 | 0.1234 rad | 1.491 | 71 / 43（均未达标） | 0/100 | 99.6% |
| FM + Euclidean FK-CNF | 3,310/3,310 | 0.09919 rad | 1.1933 | 57.87 / 6.57 mm | 11/100 | 99.65% |
| PCFM-FK (250 NFE) | 3,310/3,310 | 0.10647 rad | 0.9331 | 85.14 / 10.74 mm | 3/100 | 99.91% |
| **FM + $H^2$（本文，3 种子）** | **9,930/9,930** | **0.04758 ± 0.00026 rad** | **0.6290** | **16.4–17.1 / 6.0–6.2 mm** | **86–89/100** | **0.00%** |
| 1-Step IFT 微调 + $H^2$ (seed 211) | 3,310/3,310 | 0.04579 rad | 0.6165 | 15.81 / 5.90 mm | 86/100 | 0.00% |

核心归因与诚实定位：
1. **平滑投影度量的决定性收益**：同 FM 先验下加入 $H^2$ 将 MuJoCo 通过率从 **11% 升至 89%**（+78 pp, 95% CI `[+70, +86]`），中位力矩饱和从 **99.65% 降至 0%**，且 65 帧限位违规为 **0/9,930**；
2. **生成先验的整臂质量与多模态收益**：同一 $H^2$ 求解器下，DROID FM 先验比 `Zero-Prior` 整臂 RMSE 低 **38%**、Energy Score 好 **2.5×**，同时保留多模态中间路径与锚点肘部零空间多样性；
3. **诚实边界**：主方法为终端 $H^2$ 平滑硬投影；1-Step IFT 微调（单种子 211）较仅推理再降 RMSE 3.0%，较同预算投影前微调仅降 0.7%（CI 上界接近零），执行率 86 vs 89/100。

完整审计 JSON 见 [`franka_6d_audited_summary.json`](../../../docs/applications/action_generation/records/franka_6d_audited_summary.json)、[`franka_6d_paired_ci.json`](../../../docs/applications/action_generation/records/franka_6d_paired_ci.json) 与 [`franka_6d_lambda_selection.json`](../../../docs/applications/action_generation/records/franka_6d_lambda_selection.json)。
