# Generative CNF

本项目研究如何用 Constrained Neural Fields（CNF）修正生成模型的样本，并检查硬约束满足后，未观测区域的精度、样本差异和下游执行效果如何变化。

## 研究代码入口

| 应用 | 实现与运行说明 | 对照实验 |
|---|---|---|
| 2D Darcy 流 | [神经基](tasks/PDE_generation/neural_basis_darcy/README.md) · [DiT](tasks/PDE_generation/darcy_dit_suite/README.md) | 修正传播、核长度与条件先验 |
| 1D + 时间 Burgers 方程 | [Sobolev 基与样条](tasks/PDE_generation/burgers_sobolev_cnf/README.md) | 投影调度、集合评分与物理残差 |
| ShapeNet 形状补全 | [Hunyuan3D 坐标形变](tasks/shape_completion/hunyuan3d_cnf_warp/README.md) · [LoRA](tasks/shape_completion/hunyuan3d_dit_lora_cnf/README.md) | 隐藏表面误差与两次采样差异 |
| Franka 机械臂 | [6D 位姿约束](tasks/action_generation/franka_6d_fk_cnf/README.md) | 速度与加速度惩罚、避障筛选及闭环回放 |

复现实验从 [ICML 运行指南](experiments/icml2027/README.md) 开始。指南列出快照结构、各阶段依赖、三种子评测和绘图命令。历史结果可在 [12 月 9 日复核记录](docs/applications/review_audit_20261209.md) 和 [各应用实验文档](docs/applications/README.md) 中查阅。数据、模型权重和仿真资源需单独准备。

## 仓库分工

```text
src/gcnf/                 共享方法：场接口、算子、求解器、采样接入、通用评测
tasks/
  shape_completion/      3D 点/法线约束下的多样形状补全
  action_generation/     waypoint/导数约束下的动作生成
  video_generation/      受约束中间场驱动的视频/world model
  deformation/           handle/Jacobian 约束下的形变生成
  fluid_generation/      无散度结构与测试时观测的组合
  PDE_generation/        初边值约束下的物理场生成
experiments/icml2027/    跨应用实验、固定协议、汇总和绘图
schemas/                 任务元数据和实验结果格式
tests/                   共享核心与仓库契约测试
scripts/                 仓库检查、任务状态等轻量工具
docs/                    接口、分工、实验规范、历史代码迁移
assets/                  小型架构图和示意图
data/                    数据获取说明；实际数据置于忽略目录
external/                第三方仓库/权重的来源与版本记录
.github/                 Issue、PR、CODEOWNERS 模板与 CPU CI
```

每个任务拥有独立的 `src/`、`tests/`、`configs/`、`scripts/`、`pyproject.toml`、`README.md`、`TASKS.md`、`module.json`。不把六个任务的模型依赖装进同一个环境。

## 开始工作

先看 [协作任务与认领](docs/workstreams.md)，再看 [接口契约](docs/contracts.md) 和自己任务的 `TASKS.md`。

各应用的方法、对照实验和复现入口见[实验文档总索引](docs/applications/README.md)。早期任务分工见[Applications 协作记录](docs/applications_status_collaboration.md)。

仓库元数据检查仅需 Python 3.10+：

```bash
python3 scripts/check_repository.py
```

开发环境与默认检查：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/check_repository.py
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
python -m build
```

任务开发使用自己的环境，例如：

```bash
python3 -m venv .venv-action
source .venv-action/bin/activate
python -m pip install -e '.[dev]' -e tasks/action_generation
```

各研究任务使用独立的依赖和外部资源。安装共享包不会下载 PyTorch、数据集或模型权重。请按上面的任务说明配置环境。

## 已迁入的 faithful 实验代码

Wan 1.3B action-conditioned world-model **input-level v2** 实验（learned-basis Hybrid-CNF，
16-scene，2026-11-14）已作为独立实验模块迁入，仅把硬编码绝对路径收敛到配置，数值代码逐字保留：

```text
src/cnf_motion/                          共享运动代码（随根包 pip install -e '.[motion]' 安装）
experiments/learned_basis_hybrid_cnf/    v2 实验包 + 入口 + 数据准备/评测器/PSNR 脚本
```

这不是六个任务通用 `gcnf_*` adapter 的实现，而是可独立安装、按
`CNF_V2_*` 环境变量/JSON 配置复现的实验包。安装、配置、命令、缺失资源与验证范围见
[experiments/learned_basis_hybrid_cnf/README.md](experiments/learned_basis_hybrid_cnf/README.md)、
[reproduction.md](experiments/learned_basis_hybrid_cnf/docs/reproduction.md) 与
[迁移清单](docs/migration.md)。

**SDFusion + 硬约束 CNF 形状补全**已迁入通用任务模块
[tasks/shape_completion/](tasks/shape_completion/)：`src/gcnf_shape_completion/` 提供连续场、
Hermite-Gaussian CNF、数据/掩码条件、三训练分支与六方法评测；`scripts/train.py` 与
`scripts/evaluate.py` 为薄入口，外部官方 SDFusion 与权重通过
`GCNF_SDFUSION_ROOT` / `GCNF_SDFUSION_WEIGHTS` 配置并校验固定 revision。已通过离线 CPU
回归和 A100 预检。 [运行说明](tasks/shape_completion/README.md)

## 开发规则

开始开发前阅读 [AGENT.md：开发者注意事项](AGENT.md)，其中集中说明模块边界、实验口径、多人共用服务器与交付要求。

- 任务代码可以依赖 `gcnf`；共享核心不依赖任务；任务之间不导入对方内部实现。
- 动作到视频通过版本化产物格式连接，视频开发者不必运行动作训练器。
- 先认领一个工作项，再开一个范围明确的 PR；共享接口变更单独提 PR。
- 每次完整实验同时交付配置、版本、种子、结果、失败与产物索引。

详见 [CONTRIBUTING.md](CONTRIBUTING.md)、[实验规范](docs/experiments.md)、[GitHub 配置](docs/github_setup.md)。

现有工作区的 `release/` 与 `experiments/` 按 [迁移清单](docs/migration.md) 逐项接入。本仓库不复制历史会话、第三方整个仓库、数据和 checkpoint。发布前由维护者确定代码许可证，各外部资源保留自己的授权要求。
