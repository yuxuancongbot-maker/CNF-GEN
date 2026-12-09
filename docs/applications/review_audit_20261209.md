# ICML 2027 补充评测记录

本页汇总 2026 年 12 月 9 日修订使用的 Darcy 方差复算、Franka 全采样仿真和 Burgers 残差复算。记录按应用归档，JSON 和 CSV 可以直接在另一台服务器上读取。

## Darcy 高斯后验方差

在 1,000 个留出场上，使用 200 个压力观测和 289 维基。缩放后的约束矩阵秩为 200，剩余 89 个自由方向。逐样本未观测区相对 MSE 的解析期望等于确定性条件均值误差加后验方差贡献。

| 未观测区相对 MSE | 数值（×10⁻⁴） |
| --- | ---: |
| 确定性条件均值 | 4.167 |
| 后验方差贡献 | 128.456 |
| 逐样本解析期望 | 132.623 |
| 逐样本实测均值 | 132.821 |
| 20 次采样均值的解析期望 | 10.590 |
| 20 次采样均值的实测误差 | 10.778 |

同一先前评测中，生成先验相对确定性条件均值的相对 Energy Score 下降 25.5%，未归一化分数下降 19.6%。[方差复算 JSON](pde_generation/records/icml2027_review_20261209/variance_audit.json) · [Energy Score 原记录](pde_generation/records/darcy_attribution_summary.json)

## Franka 全采样执行

六组各在同一批 100 个无障碍 MuJoCo 回合上执行 10 次采样，共 6,000 次。成功要求所有末端锚点平移误差 ≤10 mm、旋转误差 ≤5°，同时满足关节限位与数值检查。离线关节 RMSE 在 331 个测试片段各 10 次采样上计算，排除锚点帧。

| 采样器与末端度量 | 种子 | 执行通过 / 1,000 | 关节 RMSE（rad） |
| --- | ---: | ---: | ---: |
| FM + 欧氏 | 211 | 153 | 0.09919 |
| FM + H² | 211 | 882 | 0.04721 |
| PCFM-FK + 欧氏 | 211 | 61 | 0.10647 |
| PCFM-FK + H² | 211 | 877 | 0.05591 |
| FM + H² | 212 | 889 | 0.04773 |
| FM + H² | 213 | 886 | 0.04780 |

在相同采样器内切换到 H²，FM 提高 72.9 个百分点（95% CI [67.2, 78.3]），PCFM-FK 提高 81.6 个百分点（[76.2, 86.6]）。共享 H² 末端层时，PCFM-FK 与 FM 的执行率差为 −0.5 个百分点（[−2.1, 1.1]）。FM 和 PCFM-FK 分别使用 50 和 250 次模型评估。区间按回合配对重采样，每次保留该回合的全部十个样本。

两种 H² 方法分别有 94/100 和 96/100 个回合达到至少两次成功。多样性记录统计这些成功执行所对应的**规划**路径与肘部路径。逐次执行和逐片段多样性用 *arm* 列区分方法。[汇总 JSON](action_generation/records/icml2027_review_20261209/franka_summary.json) · [逐次执行 CSV](action_generation/records/icml2027_review_20261209/franka_replay_ledger.csv) · [逐片段多样性 CSV](action_generation/records/icml2027_review_20261209/franka_diversity_per_clip.csv)

## Burgers 物理残差

复用两组同预算 MLP 权重和配对噪声，评估 500 个留出场 × 20 次采样，50 步逐步 QR 校正，训练种子为 211。修正口径使用数据的时间步长 0.01、周期空间差分和 PDEBench 的扩散系数 ν/π。真值的均方残差为 0.457。

| 基函数 | 相对场 MSE | 旧口径残差 | 修正口径残差 | 真值梯度最高 10% 的残差 |
| --- | ---: | ---: | ---: | ---: |
| Sobolev 神经基 | 0.848% | 24.834 | 7.286 | 39.031 |
| 自适应 B 样条 | 0.918% | 17.268 | 7.220 | 40.166 |

神经基的相对场 MSE 降低 7.6%。修正口径下，均方残差差值为 +0.066（神经基减样条，95% CI [−0.159, +0.268]）。JSON 中每组的 *per_field* 有 500 行，列顺序见 *comparison.ordered_metrics*，两组按同一测试场顺序排列。[两组逐场复算 JSON](pde_generation/records/icml2027_review_20261209/paired_gpu_review_summary.json)

## 3D 补全的引用

修订稿沿用先前 64 把 ShapeNet 椅子的归因实验。法向 Matérn 相对正则化 TPS 的隐藏区 Chamfer 平均降低 13.1%。隐式场锚点残差和采样表面距离在稿件中分开报告。[3D 归因 JSON](shape_completion/records/shape3d_attribution_summary.json)
