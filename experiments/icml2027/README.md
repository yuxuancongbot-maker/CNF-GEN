# ICML 跨应用实验

[任务代码](../../tasks/) 中保留模型、基函数、投影器和各应用的训练入口。这里沿用原实验的日期和阶段目录，收录配对评测、补充训练、协议与绘图。先按任务准备输入，再运行所需的分支。

## 运行方式

在仓库根目录运行以下命令。列出入口和创建工作目录只需 Python 3.10+ 标准库。

```bash
export GCNF_ARCHIVE_ROOT="$PWD/datasets/cvpr2027"
runner=experiments/icml2027/run.py
python3 "$runner" list
python3 "$runner" prepare
```

`prepare` 把脚本与协议复制到 Git 忽略的 `runs/icml2027/`，保留相对目录，并拒绝覆盖已有工作目录。每次执行会进入工作副本中的脚本目录，加载本仓库的任务实现。已有中间结果可被复用。更新脚本或切换配置时建议使用新目录，同一轮所有命令都加相同的 `--work` 参数。

```bash
python3 "$runner" --work runs/replica2 prepare
python3 "$runner" --work runs/replica2 dec12/learn/darcy_make.py
```

下文默认使用第一组命令的工作目录。GPU 作业需通过 `CUDA_VISIBLE_DEVICES` 只暴露一张可用卡。每条命令启动一个作业，耗时较长的训练与仿真请按需执行。只使用可信的输入快照，部分脚本加载完整的 PyTorch 检查点和外部仿真代码。

## 所需输入

`GCNF_ARCHIVE_ROOT` 指向解压后同时包含 `.tools/` 和 `experiments/` 的目录。若复用旧实验目录，选择原来的 `dec12/input/cvpr2027/`。不要把快照、生成物或密钥放进源码目录。各任务的独立训练入口有自己的输出规则，部分旧脚本会向快照写入结果，请为这些入口准备工作副本。

| 任务 | 相对快照根目录的必要资源 | 依赖 |
|---|---|---|
| [Darcy 与 Burgers](../../tasks/PDE_generation/README.md) | `.tools/pde-repro-e551b35/datasets/pde/` 中的 `darcy.h5` 和 `burgers.nu0.01.h5`。同级工具目录下保留 `darcy-neural-basis-20261124/pca_std_suite`、`darcy-icml-suite-20261201`、`darcy-transformer-ablation-20261201`、`burgers-neural-basis-20261201` 的基、权重和输出，以及 `experiments/icml2027_attribution_20261205/` | NumPy、SciPy、h5py、PyTorch 与 CUDA |
| [Franka](../../tasks/action_generation/franka_6d_fk_cnf/README.md) | `experiments/` 内的 `motion_field_fk_full_20261203/`、`motion_field_fk_cnf_20261203/` 和 `motion_field_icml_20261202/sim/`，含轨迹、权重、场景及控制器。保留 `.tools/` 中 XML 引用的网格 | NumPy、SciPy、MuJoCo 2.3.7，生成提案另需 CUDA 版 PyTorch |
| [ShapeNet](../../tasks/shape_completion/hunyuan3d_cnf_warp/README.md) | `.tools/hunyuan3d-cnf-20261125/` 内的 `resources/Hunyuan3D-2` 与 `weights`，以及 `.tools/hunyuan3d-cnf-v2-20261125/artifacts/inputs` 和 `.tools/sdfusion-pretrain/overnight-20261118/data` | Hunyuan3D 推理环境、PyTorch、SciPy 与网格处理依赖 |

## Darcy 与 Burgers

以下命令按依赖顺序执行。仅复现 Darcy 的残差传播时，可在第一组结束后停止。

```bash
python3 "$runner" dec12/learn/darcy_make.py
python3 "$runner" dec12/phase2/evaluate.py
python3 "$runner" dec12/phase2/verify.py
```

```bash
python3 "$runner" dec12/learn/burg_make.py
for task in darcy burgers; do
    python3 "$runner" dec12/phase3/evaluate.py "$task"
    python3 "$runner" dec12/phase4/fields.py "$task"
done
python3 "$runner" dec12/phase3/verify.py
python3 "$runner" dec12/review_neon/schedules.py
```

[第二阶段](dec12/phase2/protocol.md) 比较同一提案的修正方式，[第三阶段](dec12/phase3/protocol.md) 比较核尺度，[第四阶段](dec12/phase4/protocol.md) 对照生成先验和条件高斯。`schedules.py` 读取第四阶段的 Burgers 记录。以下[第五阶段](dec12/phase5/protocol.md) 复用种子 211 的权重，重新训练 212 与 213。单独的 `spread.py` 处理种子 211，其余种子的调幅分析在评测中完成。

```bash
python3 "$runner" dec12/darcy/rerun/01_darcy_audit.py
python3 "$runner" dec12/phase5/cv.py
python3 "$runner" dec12/phase5/evaluate.py 211
python3 "$runner" dec12/phase5/spread.py
python3 "$runner" dec12/phase5/extra.py
for seed in 212 213; do
    python3 "$runner" dec12/phase5/train.py "$seed"
    python3 "$runner" dec12/phase5/evaluate.py "$seed"
done
for job in stats verify tables report; do
    python3 "$runner" "dec12/phase5/$job.py"
done
python3 "$runner" dec13/plan_a/burgers_audit.py
python3 "$runner" dec13/plan_a/plot_burgers_trilemma.py
```

第五阶段生成 `results.json`、`tables.md` 和 `evidence.pdf`。12 月 13 日的[补充实验](dec13/plan_a/protocol.md) 读取三组结果，比较投影前后的散布、两种 Energy Score 估计和 PDE 残差。绘图需要 Matplotlib。

## Franka

先回放已有预测，再用同一批提案比较导数惩罚。无障碍扫描读取 `confirm/` 的记录，净空筛选读取 `phase4/episodes/`。这两条路径可以分开执行。

```bash
python3 "$runner" dec12/confirm/replay.py
for seed in 211 212 213; do
    python3 "$runner" dec12/confirm/robot.py "$seed"
    python3 "$runner" dec12/confirm/shared.py "$seed"
done
python3 "$runner" dec12/confirm/paired.py
python3 "$runner" dec12/confirm/plan.py
python3 "$runner" dec13/plan_a/franka_pareto.py
```

```bash
python3 "$runner" dec12/phase4/motion.py
python3 "$runner" dec12/review_neon/screening.py
python3 "$runner" dec13/plan_a/franka_clearance.py
python3 "$runner" dec13/plan_a/plot_franka_plan_a.py
```

最后一条绘图命令需两个分支都已完成。缺少 `proposals.npz` 时，`motion.py` 会调用 GPU 生成提案，然后启动 CPU 回放。完成 PDE 与 Franka 两部分后，依次运行 `dec12/phase4/sensitivity.py`、`dec12/phase4/verify.py` 和 `dec12/review_neon/verify.py` 做联合检查。

## ShapeNet

两次生成实验按椅子序号的奇偶拆分。汇总前需完成两半。共用的 Hunyuan3D 接口记录整体生成耗时，未单独记录 DiT 耗时。两次采样用于比较样本间几何差异与表面采样噪声。

```bash
python3 "$runner" dec12/next/shape.py
python3 "$runner" dec12/next/costshape.py
python3 "$runner" dec12/next/sampling.py
```

## 其他分析和绘图

- Darcy 方差与密度复核见 `dec12/darcy/rerun/variance_audit.py` 和 `dec12/density/corrected.py`。Burgers 残差诊断见 `dec12/burgers/`。
- 观测布局对照见 `dec12/transfer/` 和 `dec12/confirm/local.py`。后者分别传入 `local`、`random`，再运行 `dec12/confirm/stats.py`。
- `dec12/next/cost.py` 写入 `cost.json`。完成 Franka 三种子回放后，`dec12/next/aggregate.py` 将计时与配对结果合并为 `aggregate.json`。
- 论文图表脚本直接读取对应阶段的汇总文件，无需加载模型。以下命令从仓库根目录执行。

```bash
plots=experiments/icml2027/plots
reports=runs/icml2027/dec12
out=runs/icml2027/paper
mkdir -p "$out/figures" "$out/text"
python3 "$plots/plot_darcy.py" "$reports/phase2/results.json" "$out/figures/darcy.pdf"
python3 "$plots/plot_selection.py" "$reports/phase3" "$out/figures/selection.pdf"
python3 "$plots/table_selection.py" "$reports/phase3" > "$out/text/selection_tables.tex"
python3 "$plots/prior_results.py" "$reports/phase4" "$out"
python3 "$plots/plot_franka.py" "$reports" "$out/figures/franka.pdf"
```
