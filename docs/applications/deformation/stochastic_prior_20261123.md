# 随机先验 DMH 配对实验（2026-11-23）

归档日期：2026-12-01
原始实验：2026-11-23
来源：`.tools/deformation-stochastic-20261123/README.md`
代码：`.tools/deformation-stochastic-20261123/run_experiment.py` 等（不在本仓库内）

## 1. 方法与范围

- **先验**：DeepMetaHandles 15 learned meta-handles。每个 draw 独立采样 `u_i ~ Uniform(2·lo_i, 2·hi_i)`，其中 `[lo_i,hi_i]` 为模型自身 `coef_range[0,i]`；这是官方 demo 约定，是真正的 learned stochastic prior，不是单个形变的随机扰动。
- **DeepMetaHandles**：CVPR 2021 Oral，GitHub `license: None`，无 LICENSE 文件；paper CC BY 4.0（仅论文）。资产为作者通过官方 README 公开发布；本项目内部非商业研究使用，署名，不重新分发或提交。
- **条件**：同一 source mesh、同一 deterministic target-driven reference（source → chair `300740`）、12 个 handles（seeded FPS over 50 official biharmonic control points）与对应 target displacements **固定 across all draws**。Handle targets 来自同一 learned model 的 deterministic target-driven mode，因此这是 **self-consistency test**，不是独立/user-authored edit。
- **范围披露**：官方 `data/chair/{train,val,all}.txt` 与 20 demo chairs 交叉核对：19/20 demo chairs 在 `train.txt`；`f2dd3b` 不在 train/val。Selected sources：`104256`、`33c4f9`、`b6b426`、`f2dd3b`；target reference chair `300740`。**这些不是 heldout chairs**；范围严格限于 official demo scope，不作 heldout claim。
- **条件（4）**：
  1. `raw_prior`：未修正 learned prior。
  2. `soft_fixed_gaussian_ridge`：matched soft ridge λ=1e-4。
  3. `hard_fixed_gaussian`：固定 Gaussian RBF projector（`correct_with_fixed_gaussian_rbf` + `hard_project_H`，tol 1e-5）。
  4. `anchor_only_gaussian_geometry`：同一 projector，零先验（纯 Gaussian 插值 anchors）。
- ℓ = 0.1（归一化 RBF 长度尺度）；tolerance = 1e-5；`12 draws × 4 shapes × 4 conditions = 192 cases`。
- Moving region = top-10% reference displacement norm；non-handle region = >0.05 normalized units from every handle。

## 2. 结果（canonical run）

Handle residual 为 12 handles 上的最大 Euclidean error（归一化坐标）；success = ≤1e-5。Diversity = 66 draw pairs 的 mean pairwise RMS vertex distance（描述性，不是质量 verdict）。Edge/area = p95 factor `exp(p95|log ratio|)`；flip = deformed normal 与 source normal 点积非正的面数；tan = p95 |log σ| of piecewise-linear face map。所有几何值为该 cell 12 cases 的均值。

| Shape | Condition | max handle err | succ | div all / moving / non-handle | edge p95 | area p95 | flips | degen |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 104256 | raw | 4.07e-1 | 0/12 | .237/.306/.237 | 1.615 | 2.524 | 111 | 0 |
| 104256 | soft 1e-4 | 4.07e-5 | 0/12 | .202/.275/.205 | 1.693 | 2.274 | 139 | 0 |
| 104256 | hard | 1.69e-16 | 12/12 | .202/.275/.205 | 1.693 | 2.274 | 139 | 0 |
| 104256 | anchor-only | 3.15e-17 | 12/12 | 0/0/0 | 1.152 | 1.244 | 0 | 0 |
| 33c4f9 | raw | 4.66e-1 | 0/12 | .260/.263/.260 | 1.611 | 2.248 | 29 | 0 |
| 33c4f9 | soft 1e-4 | 4.66e-5 | 0/12 | .222/.249/.225 | 1.742 | 2.275 | 109 | 0 |
| 33c4f9 | hard | 2.28e-16 | 12/12 | .222/.249/.225 | 1.742 | 2.275 | 109 | 0 |
| 33c4f9 | anchor-only | 2.15e-17 | 12/12 | 0/0/0 | 1.183 | 1.286 | 0 | 0 |
| b6b426 | raw | 5.21e-1 | 0/12 | .208/.204/.207 | 1.603 | 2.050 | 20 | 0 |
| b6b426 | soft 1e-4 | 5.21e-5 | 0/12 | .178/.175/.181 | 1.737 | 2.297 | 180 | 0 |
| b6b426 | hard | 2.52e-16 | 12/12 | .178/.175/.181 | 1.737 | 2.297 | 180 | 0 |
| b6b426 | anchor-only | 9.21e-17 | 12/12 | 0/0/0 | 1.359 | 1.547 | 108 | 0 |
| f2dd3b | raw | 5.46e-1 | 0/12 | .213/.277/.213 | 1.608 | 2.184 | 6 | 0 |
| f2dd3b | soft 1e-4 | 5.46e-5 | 0/12 | .172/.202/.175 | 2.018 | 2.665 | 187 | 0 |
| f2dd3b | hard | 1.67e-16 | 12/12 | .172/.202/.175 | 2.018 | 2.666 | 187 | 0 |
| f2dd3b | anchor-only | 5.72e-17 | 12/12 | 0/0/0 | 1.681 | 1.898 | 14 | 0 |

**Pooled（48 cases/condition）**：

| condition | success | max residual | div all/moving/non-handle | mean edge p95 | mean area p95 | mean flips | degen |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw | 0/48 | 5.46e-1 | .230/.263/.229 | 1.609 | 2.252 | 41 | 0 |
| soft λ=1e-4 | 0/48 | 5.46e-5 | .193/.225/.197 | 1.798 | 2.378 | 154 | 0 |
| hard | 48/48 | 2.52e-16 | .193/.225/.197 | 1.798 | 2.378 | 154 | 0 |
| anchor-only | 48/48 | 3.15e-17 | 0/0/0 | 1.344 | 1.494 | 31 | 0 |

**Runtime**：prior model load ~1 s；raw prior eval ~0 s（map lookup）；soft solve ~6.6 ms/case；hard solve ~4.9 ms/case；anchor solve ~4.8 ms/case；whole run 26.3 s incl. contact-sheet rendering（A100-40GB，float64 solver）。

## 3. 解读与边界

1. Learned stochastic prior **确实**产生 substantial same-condition diversity（mean pairwise RMS ≈ 0.23 normalized units）；hard projector modestly reduces it（≈0.19）同时满足全部 48/48 handle 约束到 ~1e-16。Matched soft ridge **不**满足 1e-5（≈5e-5），但把 raw 误差降低约 4 个数量级。
2. **Diversity is not quality.** Hard/soft 修正略增 edge/area p95 distortion，并显著增加 flip counts；descriptor counts 不建立 folds、self-intersections、physical validity 或 perceptual plausibility。Anchor-only control 显示 handle targets alone 诱导的 edge/area distortion 远小于 stochastic prior；额外 distortion 来自 learned field，而不是 enforcing handles。不对任何方法主张 overall quality superiority。
3. **Self-intersection unavailable**：installed `trimesh 5.2.2` no longer exposes `is_self_intersecting`（16 exemplar attempts recorded in `self_intersection.json`）。Degeneracy 与 normal-flip diagnostics 可用并报告。Rendered exemplars 在 `contact_sheet.png`（every 4th face for visibility；draw 0 of each cell）。

## 4. 产物与复现

Top level：`status.json`、`README.md`、`metrics.json`、`artifact_index.json`、`per_case_artifact_index.json`（192 case pointers，48 with exemplar meshes）、`experiment.log`、`config/frozen_experiment.json`、`prep_conditions.json`、`download_assets.py`、`run_experiment.py`、`overrides/losses.py`、`resources/`、`runs/`（3 preserved runs）。

Canonical run：`runs/20261123T144932Z-dmh-stochastic-paired/`（status succeeded，0 failures）。

```bash
flock ../cnf-all-apps-revalidation-20261122/a100.lock \
  .venv/bin/python run_experiment.py
```

错误与恢复（全部保留在 live log）：legacy checkpoint 需 `weights_only=False`；numpy 1-D × 3-D matmul 需 `einsum`；`torch.percentile` 不存在（用 NumPy）；`np.linalg.norm` 需 `keepdims`；official `losses.py` 需 pytorch3d（stubbed）。每个 fix 最小，未改变 frozen scientific protocol 或 learned weights。

## 5. 来源与产物标识

- 完整报告：`.tools/deformation-stochastic-20261123/README.md`
- Canonical run：`runs/20261123T144932Z-dmh-stochastic-paired/`
- 资源与许可证：DeepMetaHandles official Drive folder；NSDP CC BY-NC 4.0；NSDP 未用作 stochastic prior，documented as authorized but unsuitable alternative（deterministic forward，no inference-time noise；conflicts with same source/fixed handles/target diversity）。

以上工作区路径为文本标识；仓内不包含 DMH/NSDP 权重、数据或网格。
