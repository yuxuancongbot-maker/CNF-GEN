# 7DOF 离线轨迹实验（Panda、DROID、pca_std）

归档日期：2026-12-01
来源：`experiments/cnf_pickplace/report_pickplace.md`（2026-11-06）、`release/docs/11_real_droid.md`（2026-11-11）、`.tools/cnf-learned-basis-all-apps-20261125/motion-wan/README.md`（2026-11-25）
代码与数据：`experiments/cnf_pickplace/`、`experiments/real/`、`.tools/cnf-learned-basis-all-apps-20261125/motion-wan/`（均不在本仓库内）

## 1. Panda 合成抓取搬运（2026-11-06）

### 1.1 场景与数据

- Franka Panda 7-DOF（6-DOF 臂 + 夹爪），5 cm 橙色方块，桌面高 0.30 m。
- 任务：抓取 → 抬起 → 搬运 → 放置 → 撤离；视频 256×256，17 帧，8 fps；control 为语义分割视频。
- 训练 128 条、held-out 16 条；每条随机化方块初始位置、目标位置、抓取朝向（0°/90°）。
- 轨迹由 Cartesian keyframe + minimum-jerk 插值 + PyBullet IK 生成；抓取期间方块刚性跟随夹爪。
- 关节轨迹用 10 阶归一化 Legendre 基，7 关节 × 10 系数 = 70 维；运动先验 `PandaFlowModel` 条件为 `q0`；6,000 步 flow matching。

### 1.2 约束与对照

- 位置 waypoint：第 `0/3/4/6/10/13/16` 帧关节角（GT IK 给出）。
- 速度：第 8 帧关节速度（oracle 速度）。
- 对比 every-step、velocity、posthoc；投影在关节系数空间做最小范数硬投影；生成后检查关节限位、最大关节步长、桌面穿透。

### 1.3 轨迹级结果（16 held-out）

| 方法 | Joint RMSE | Jerk | 桌面穿透 | 方块最终误差 |
|---|---:|---:|---:|---:|
| waypoint（every-step） | **0.0509** | **0.1559** | 0 | ~0 |
| velocity（every-step） | 0.0668 | 0.1988 | 0 | ~0 |
| posthoc | 0.0632 | 0.1861 | 0 | ~0 |

速度约束在第 8 帧的基函数速度误差为 0（16/16），但全轨迹 Joint RMSE 比 waypoint 差 `+0.016`（0/16 更好），jerk 高 `+0.043`（0/16 更好）。解释：密集 waypoint 下位置约束已几乎决定整条轨迹；额外强制 oracle 速度与全局多项式基冲突，产生 ringing。

every-step vs posthoc：every-step RMSE `0.0509` vs `0.0632`、jerk `0.1559` vs `0.1861`，15/16 样本上 RMSE 更好、15/16 jerk 更低。

### 1.4 稀疏 waypoint + 任务空间速度（正结果）

针对密集 anchor 下 velocity 无收益的问题，改为稀疏 anchor `[0,4,8,12,13,16]`、第 8 帧末端 3D 速度、桌面安全投影。

轨迹级（16 held-out）：

| 方法 | Joint RMSE | End RMSE | End velocity error | Jerk |
|---|---:|---:|---:|---:|
| sparse waypoint | 0.0618 | 0.0376 | 0.533 | **0.1442** |
| **sparse velocity** | **0.0559** | **0.0334** | **0.116** | 0.1597 |
| sparse posthoc | 0.0624 | 0.0467 | 0.6225 | 0.1997 |

配对（sparse velocity − sparse waypoint）：Joint RMSE `−0.0059 ± 0.0009`（16/16 更好）；End RMSE `−0.0042 ± 0.0010`（14/16）；End velocity error `−0.417 ± 0.034`（16/16）；Jerk `+0.015 ± 0.003`（1/16 更好）。

像素级（24 条稀疏视频，8 held-out）：

| 方法 | PSNR | cube track EPE | control EPE | final error | cube jerk |
|---|---:|---:|---:|---:|---:|
| sparse waypoint | 22.22 | **5.29** | **7.07** | 3.39 | 26.35 |
| sparse velocity | **22.38** | 5.49 | 7.18 | **3.19** | **24.15** |
| sparse posthoc | 21.86 | 6.93 | 7.59 | 3.38 | 26.94 |

配对（sparse velocity − sparse waypoint）：PSNR `+0.16 ± 0.07 dB`（8/8 更好）；cube track EPE `+0.20 ± 0.36 px`（3/8，不显著）；control EPE `+0.11 ± 0.19 px`（3/8，不显著）；final error `−0.20 ± 0.54 px`（4/8，不显著）。

**结论**：稀疏 waypoint + 任务空间速度在轨迹级是 velocity 最干净的正结果，但轨迹级 16/16 收益没有干净转成像素级 tracking 收益；渲染器仍是瓶颈。

### 1.5 像素级结果（8 held-out，密集 anchor）

| 方法 | PSNR | cube track EPE | control EPE | final cube error | cube jerk |
|---|---:|---:|---:|---:|---:|
| base（无 LoRA） | 22.99 | 24.80 | 24.85 | 14.74 | 71.81 |
| gt + LoRA | 24.32 | 6.28 | 6.65 | 2.92 | 28.50 |
| waypoint | 23.08 | 8.07 | 8.56 | 5.48 | 29.62 |
| velocity | 23.32 | 6.94 | 7.32 | 3.62 | 30.66 |
| posthoc | 22.53 | 7.97 | 8.43 | 3.20 | 30.38 |

velocity 相对 waypoint：PSNR `+0.24 ± 0.05 dB`（8/8）、cube track `−1.13 ± 0.37 px`（7/8）、control EPE `−1.24 ± 0.41 px`（7/8）；但同批轨迹 Joint RMSE `0.0668 vs 0.0509`（0/16 更好）、末端 Cartesian 误差 `0.0256 vs 0.0225 m`（0/8）、jerk `0.1988 vs 0.1559`。像素优势不能解释为运动更准。

## 2. DROID 真实 7DOF（2026-11-11）

### 2.1 数据与模型

- DROID-1.0.1 子集，`exterior_1_left`，video shard 0；episodes `326`（length ≥ 17）；clips 17 帧、15 fps、128×128；train/eval `1804 / 444` clips（按 episode 划分，无泄漏）；7-DOF `observation.state[:7]`；过滤 max joint delta `< 0.05 rad` 的静态窗口。
- Hard prior 742K，Soft prior 950K（6 anchor，soft weight 20），Action WM 12.88M 3D U-Net（q-conditioned；control = 首帧重复）。
- 约束：6 个 sparse anchor + 第 8 帧 joint velocity；投影 every-step；anchor-only 与 +velocity 两档；50 步 Euler。
- 真实机器人没有标定 URDF/Jacobian，因此使用 **joint-space velocity**，不是 task-space velocity。

### 2.2 主表（444 eval clips，均值）

| 方法 | Anchor ↓ | Joint RMSE ↓ | Joint Vel ↓ | Jerk ↓ | Constraint residual ↓ |
|---|---:|---:|---:|---:|---:|
| GT | 0 | 0 | 0 | 0.00542 | 0 |
| Unconstrained | 0.45029 | 0.15485 | 0.86202 | 0.05677 | 0.45029 |
| Every-step anchor-only | **0** | 0.04656 | 0.56697 | 0.11851 | **0** |
| Every-step（+velocity） | **0** | 0.04463 | **0.02280** | 0.11025 | **0** |
| Soft | 0.16203 | 0.04612 | 0.87969 | 0.11214 | 0.16203 |
| Hybrid anchor-only | **0** | 0.02631 | 0.82810 | 0.08901 | **0** |
| **Hybrid（+velocity）** | **0** | **0.02304** | 0.03151 | **0.07084** | **0** |

Anchor / residual 到机器精度（约 `2e-7`），不是 clearance 后的值。

### 2.3 配对结果

- Every-step − unconstrained：Anchor `−0.4503 ± 0.0098`（444/444）、Joint RMSE `−0.1102 ± 0.0032`（444/444）、Joint velocity `−0.8392 ± 0.0170`（444/444）、Jerk `+0.0535 ± 0.0012`（4/444）。
- Hybrid − soft：Anchor `−0.1620 ± 0.0018`（444/444）、Joint RMSE `−0.0231 ± 0.0002`（444/444）、Joint velocity `−0.8482 ± 0.0114`（444/444）、Jerk `−0.0413 ± 0.0007`（444/444）。Hybrid 全面优于 soft。
- Hybrid − every-step：Joint RMSE `−0.0216 ± 0.0005`（439/444）、Joint velocity `+0.0087 ± 0.0005`（83/444）、Jerk `−0.0394 ± 0.0012`（416/444）。Hybrid 赢 joint/jerk；every-step 赢 velocity。
- Every-step anchor-only − unconstrained：Joint RMSE `−0.1083 ± 0.0032`（444/444）、Joint velocity `−0.2951 ± 0.0153`（372/444）、Jerk `+0.0617 ± 0.0012`（3/444）。

### 2.4 视频 WM 结果（444 eval clips）

旧 `droid_clips_m05` 在过滤 `length < 17` 的 episode 后没有跳过其视频帧，导致其后 401 train / 128 eval clips 的视频比 q 提前 6 帧；修复版 `droid_clips_m05_fixed`。旧视频 PSNR 结果作废，q-only 轨迹指标不受影响。

| 方法 | PSNR | 相对 static |
|---|---:|---:|
| GT | 24.523 | +0.126 |
| Unconstrained | 24.505 | +0.108 |
| Every-step anchor-only | 24.515 | +0.118 |
| Every-step | 24.515 | +0.118 |
| Soft | 24.523 | +0.126 |
| Hybrid anchor-only | 24.523 | +0.126 |
| Hybrid | 24.523 | +0.126 |

12.88M WM：PSNR `24.523` vs static `24.397`；时间差分相关性 `0.963`（中位数 `0.982`）；323/444 clips 正增益。50M WM：PSNR `24.532`，相关性 `0.963`，只比 12.88M 高 `0.009 dB`。所有方法 PSNR 差 `< 0.01 dB`，PSNR 被静态背景主导，不能区分 motion layer。

### 2.5 结论

- 真实 7DOF 数据上硬投影 work：anchor/residual 到 `~2e-7`；Joint RMSE 从 `0.155` 降到 `0.0446`（every-step）或 `0.0230`（hybrid）。
- Hybrid 是真实数据上最好的 motion layer：Joint RMSE `0.0230`、Jerk `0.0708`，比 soft 全面更好（444/444）。
- Every-step 仍是最佳 velocity 跟踪：velocity error `0.0228` vs hybrid `0.0315`。
- 视频 WM：修复后 12.88M 能预测运动，PSNR 高于 static `0.126 dB`，但 PSNR 仍不区分 motion layer。
- 限制：一个 camera shard（326 episodes）、17 帧 clip、joint-space velocity、单 seed、444 eval clips；没有 CoTracker/FVD/真机 success。

## 3. pca_std 扩展（2026-11-25）

在 Wan input-level v2 的 16 场协议上，把 Darcy `pca_std` 思路迁移到 7 关节 × 10 时域模（70 系数），并新增 Wan 生成与 PSNR 评测。

### 3.1 设计

- 继承 10 时域模 × 7 关节（70 系数）、17 帧、6 个 anchor `[0,4,8,12,13,16]`、`H = kron(B[anchors], I7)`、FP64 QR 最小范数投影、原始 `u0 ~ N(0,1)·0.5` 噪声、SLSQP clearance/joint-limit 修复。
- `pca_std` 新增：训练集 per-joint PCA 对齐（70 维全局 PCA 会混关节）；per-coordinate 标准化投影；匹配系数先验。基参数冻结，6,000 更新全部给生成器。
- **数值偏差**：Darcy 式无界 per-coordinate std（`1e-6` floor）在 FP32 标准化坐标采样时发散；最终 run 使用 condition cap `std_floor = 0.3`（63/70 坐标被 clamp，std 范围 `0.3–3.17`）。这是部分迁移，不是成功的无界标准化。
- Checkpoint SHA-256 `7380efa8…370e3a`；PCA 对齐误差 `H_rotation` max `1.1e-16`，物理场 max `1.8e-15`，约束下界不变。

### 3.2 Motion-level 结果（16 场，hybrid，50 步）

| 基 | non-anchor q RMSE | EE/FK RMSE | jerk | clearance | seed-pair diversity |
|---|---:|---:|---:|---:|---:|
| fixed | 0.05850 | 0.04395 | 0.1886 | 2e-6 | 0.10418 |
| learned | 0.05837 | 0.04389 | 0.1886 | 2e-6 | 0.10416 |
| **pca_std** | **0.05064** | **0.03218** | 0.1792 | 2e-6 | **0.01798** |

Soft anchor error：fixed `0.0898` / learned `0.0897` / pca_std `0.0203`。pca_std vs learned：non-anchor q RMSE `−0.00773 [−0.00845, −0.00703]`（16/0 场）、EE RMSE `−0.01171 [−0.01372, −0.00968]`（16/0）、jerk `−0.00940 [−0.01413, −0.00466]`（12/4）。Deterministic zero-prior hard control：zero-prior non-anchor RMSE 为 `0.521`（fixed）、`0.521`（learned）、`0.203`（pca_std），说明 fidelity 来自生成器而非投影器。

**权衡**：pca_std 的 seed-pair diversity `0.018 rad` 约为 fixed/learned 的 `0.104 rad` 的 1/6。以两个 matched seeds 估计，信号弱，但方向一致；必须写成 fidelity–diversity trade-off，不能写成全面改进。

### 3.3 Video-level 结果（Frozen evaluator，192 视频）

| Group | 6-anchor EPE (px) | fraction all ≤ 10 px | non-anchor EPE (px) |
|---|---:|---:|---:|
| H-fixed | 1.9110 | 0.9531 | 4.1803 |
| H-learned | 1.9469 | 0.9531 | 3.9327 |
| **H-pca_std** | **1.8059** | **1.0000** | **3.6716** |

Paired scene CI（H-pca_std − H-learned）：anchor EPE `−0.1410 [−0.2648, −0.0358]` px；non-anchor EPE `−0.2611 [−0.4093, −0.1076]` px；all≤10 px `+0.0469 [0.0, 0.0938]`（CI 触零，边际）。PSNR：H-fixed `22.5853`、H-learned `22.5879`、H-pca_std `23.1996` dB；H-pca_std − H-learned `+0.6118 dB [0.4671, 0.7554]`，15/16 场。

**边界**：motion-level 与 video-level 分开报告；frozen evaluator 与 PSNR 不是约束满足证据，motion certificates 也不是视频质量证据。pca_std 的多样性下降与标准化偏差是显式限制。

## 4. 适用范围与限制

- 所有结果限于离线轨迹/视频，没有真实机器人执行、接触动力学或真机成功率。
- Panda 密集 anchor 下 velocity 无收益，但稀疏 task-space velocity 有收益；DROID 使用 joint-space velocity；两种速度不能混称。
- 单 seed、n=8–16（Panda）或 444 clips（DROID）；没有多 seed 置信区间。
- pca_std 只有一个训练 seed 与一个 condition-capped 标准化选择；不能外推到其他标准化方案。
- 像素指标不等于轨迹质量；渲染器仍是瓶颈。
- `tasks/action_generation` 仍为协作骨架，本归档不声明仓内可运行 pipeline。
