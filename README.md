# Generative CNF

为生成神经场提供测试时点值与微分硬约束；在满足要求的同时，评估生成质量和可行多样性。

**当前状态（2026-12-06 更新）：四大核心应用的代码实现与审稿级归因审计均已迁入本仓库（2D Darcy Flow、1D+$t$ Burgers、3D ShapeNet 形状补全、Franka 7-DoF 6D 动作场），外加 Wan 1.3B input-level v2 与 SDFusion 历史基线。** 其余探索分支（`fluid_generation` 等）状态与待办以其 `module.json`、`TASKS.md` 为准。

## 四大主力应用代码入口（ICML 2027 封板状态）

| 应用 | 硬约束范式 | 代码目录 | 最新审计结果（截至 2026-12-06） |
|---|---|---|---|
| **2D Darcy Flow** | 值空间线性硬约束 | [`tasks/PDE_generation/darcy_dit_suite/`](tasks/PDE_generation/darcy_dit_suite/README.md) · [`neural_basis_darcy/`](tasks/PDE_generation/neural_basis_darcy/README.md) | 128×128，3 种子未观测 MSE `4.054±0.036×10⁻⁴`（较解析基降 10×+），FP64 残差 `8.6×10⁻¹⁷`，未观测 Energy Score 胜硬条件高斯后验 **-57.1%**（928/1000） |
| **1D+$t$ Burgers** | 值空间高密度时空硬约束 | [`tasks/PDE_generation/burgers_sobolev_cnf/`](tasks/PDE_generation/burgers_sobolev_cnf/README.md) | 1,000 锚点满秩（残差 `6.9×10⁻¹⁵`），Test500 非锚点 MSE **0.853%**，同 $\tau=0.10$ 下 $H^2$ 降 PDE 残差 **91.7%**（500/500），胜最强自适应立方 B-Spline **-7.6%** |
| **3D ShapeNet 补全** | 定义域微分同胚 + 1-Step IFT | [`tasks/shape_completion/hunyuan3d_cnf_warp/`](tasks/shape_completion/hunyuan3d_cnf_warp/README.md) · [`hunyuan3d_dit_lora_cnf/`](tasks/shape_completion/hunyuan3d_dit_lora_cnf/README.md) | 64 把零交集椅同底模 Hidden CD 显著胜刚性/CPD/3D TPS/全向 P2P（**-13.1%~-61.2%**），0/64 折叠，全三维证书 `CNF-LoRA v2` 达 **64/64**（最差体积 $\min\det J$ 翻倍至 `0.154`） |
| **Franka 6D 动作场** | 值空间非线性 FK + $H^2$ 平滑 | [`tasks/action_generation/franka_6d_fk_cnf/`](tasks/action_generation/franka_6d_fk_cnf/README.md) | 3 种子 **9,930/9,930** 精确过 4 个 6D 夹爪位姿且 65 帧零越限，500 Hz MuJoCo 通过率 **11%→89%**（压倒 PCFM-FK 3/100），整臂 RMSE 比无先验降 **38%** 且保多模态 |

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

多数任务包仍只含骨架；`tasks/shape_completion/` 已实现训练/评测入口并通过离线测试与 preflight，其外部 SDFusion 与权重须显式配置，安装本身不会下载 PyTorch、数据或权重。其他任务的配置模板仍未执行，不能当成可运行 pipeline。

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
