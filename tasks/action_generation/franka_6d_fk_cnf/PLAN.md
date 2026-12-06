# 正式 6D EE-Pose Smooth FK-CNF 协议

使用旧实验的 DROID 数据、Franka 模型、四个锚点、工具坐标系、物理控制器与固定 100 episode。训练和验证固定 1,841 / 90 个窗口，测试固定 331 个窗口。源数据在 ../motion_field_fk_cnf_20261203/data/pose_dataset_eval.npz，spline 模型和旧评测均可只读复用。旧预测目录当前为空，本轮重新生成。所有新产物只写本目录。

## 矩阵和文件接口

原 B-Spline FM，seed 211/212/213，各 2,500 步、batch 64、同架构。211 号沿用同协议训练的原检查点。原始抽样固定 50 个 Euler 步，每条件 10 个独立高斯初值，同种子跨方法配对。raw input 为 predictions/raw_fm_seed{211,212,213}.npz，验证为 predictions/raw_val_seed211.npz。通用 NPZ 字段为 q(N,10,65,7)、controls(N,10,24,7)（物理弧度）、episode_id(N)、start_frame(N)。另外记录站立性、FK 等式、失败、回退与样本噪声标识。完整元数据文件最后原子落盘。确定性对照兼容 NPZ 的画面重复需在元数据标注 distinct_draws=1。

求解组输出 euclidean_seed211、zero_prior_seed211、smooth_seed{211,212,213}，以及从匹配微调的 raw_ift_seed211、raw_pre_seed211 输入生成 ift_seed211、pre_seed211。PCFM 采样组存 raw_pcfm_seed211 并用同一边界终点求解生成 pcfm_seed211。传统对照为 continuous_ik_seed211、anchor_ik_seed211、anchor_ik_multi_seed211。每种方法在固定 100 物理 episode 执行 draw0，保留全部失败和同样的时刻。原模型标签未作为推理输入。

## 有界 SLSQP 与样条恢复

新目录内的 project_smooth.py 复用上一轮 28 维锚点关节空间降维。SLSQP 直接施加物理 jnt_range，候选点用 FP64 MuJoCo 重算，位置和旋转均以向量范数检查。锚点残差超过 1e-6 或非有限时按固定顺序用 q0 常值和已知目标位姿的多初值 IK 热启动重试。记录所用初值、重试次数、保真性和失败。旧的无界 refinement 不得把样本带回限位之外。

锚点角度有界仍可能出现样条过冲。先以降维闭式解恢复控制点，再检查 65 帧范围。若越界，保持同一组锚点关节角并求带线性等式和边界的平滑凸 QP。将所有 B 样条控制点限制在关节范围是一个可用的充分条件（凸包包含整个曲线），优先保留无需修复的原解。固定 q0，计算 QR／KKT 残差，独立重算结果。仍失败的样本必须留在分母、记录原因，禁止静默裁剪或更换随机样本。全量审计检查有界方法的 3,310 个样本、每个时刻/关节并给出最大值和最小值。

Zero-Prior 使用相同 q0 常值参考、相同 \(\lambda\)、相同非线性求解和约束，保证求解器控制一致。欧氏组用 \(\lambda=0\)。验证候选为 0.03、0.1、0.3、1.0，在 90 个验证窗口 10 个真实抽样与各窗口的 draw0 物理表现上测量。选择合格姿态、RMSE、物理成功率和有效样本多样性，参考 \(\lambda=0.1\) 的多样性。两项多样性至少保留参考的 80%，优先选验证执行成功率距离最佳 2 个回合内的内点，再按均值 RMSE 排序。若内点未满足条件，则据表报告边界选择。选择产物 results/lambda_selection.json，顶层 selected_lambda 数值。测试不参与调参。

## 训练期和 PCFM

PCFM-FK 参照作者 Algorithm 1，使用同一冻结先验和配对噪声，估计终点后施加单步 Gauss–Newton，按原初噪声 OT 回传，并做松弛校正后更新，必要时用相同有界欧氏终点层。记录实际 NFE、采样时长、Jacobian 次数和移植细节。单步 Euler shooting 可用，简化差异在报告写明。[PCFM Algorithm 1](https://arxiv.org/html/2506.04171v2)

两组 1,000 步微调均从同一原始 seed 211 先验出发，使用相同 minibatch、时间、噪声和非锚点 60 帧关节 MSE、FM 速度损失及冻结先验蒸馏。before 组对校正前轨迹计算 MSE，IFT 组在相同 H² 投影后计算。保持前向返回有界求解结果，在局部满秩、严格可行且驻点通过验收的样本上执行 KKT IFT。明确记录活跃边界与不收敛样本的处理、实际应用梯度的比例、方向有限差分误差。主测 IFT 与未训练投影以及等预算投影前微调。所有测试使用相同的最终有界 H² 求解器。

## 验收

逐抽样和逐回合统计，计划成功、条件均值 joint RMSE、逐样本平均 RMSE、Best-of-10、Energy Score、非锚点末端路径配对 RMS（mm）、锚点处 panda_link4 配对 RMS（mm）。分别报全部样本与同时达标样本的可用比例，多样性定义和分母与统计同行，避免不可行样本人为放大。100 物理回合的实际成功、最大锚点误差、力矩饱和率、峰值加速度，同状态同初速。Bootstrap 10,000 次，按 episode 配对重采样，先求每 seed 对应均值，三种子报告离散程度。ICML 展示图使用真实 MuJoCo 机械臂渲染，同一条件显示 3 到 5 个已存样本，展示实际工具轨迹、肘部轨迹和公平基线，保留所选 episode、抽样 id 和公开选择规则。输出至少 300 DPI PNG 与 PDF。

OpenCode 执行。绝对 Python 路径为 /home/gcp-vm-new/workspace/cvpr2027/.tools/hardflow-d3il-20261201/.venv/bin/python。GPU 命令必须使用 flock -x /home/gcp-vm-new/workspace/cvpr2027/.tools/cnf-all-apps-revalidation-20261122/a100.lock。环境保持原样，无安装。长任务用持久日志和退出记录。CPUs 12，CPU 主工作阶段合计约 10 workers，限制 BLAS 单线程。
