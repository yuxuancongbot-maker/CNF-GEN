# VACE 已知帧补全：单片段复验与 16 段学习基评测

归档日期：2026-12-01
原始实验：基线 2026-11-20；matched CNF 原型 2026-11-21；独立复跑 2026-11-22
来源：`.tools/vace-libero-20261120/README.md`、`.tools/vace-cnf-first-test-20261121/README.md`、`.tools/cnf-all-apps-revalidation-20261122/shape-vace/README.md`
代码：`.tools/vace-libero-20261120/`、`.tools/vace-cnf-first-test-20261121/`（不在本仓库内）

## 1. 基线（VACE）

- 模型：`Wan-AI/Wan2.1-VACE-1.3B-diffusers`，pinned snapshot `ec4d2cb0…02a1`；`WanVACEPipeline`，25 steps，guidance 5.0，seed 42。
- 数据：LIBERO 模拟演示，`libero_spatial` episode 0，17 帧（indices `20,22,...,52`，10 Hz），256×256，prompt “pick up the black bowl next to the cookie box and place it on the plate”。
- Mask：known `[0,1,2,3,11]`，missing `4-10` 与 `12-16`；有效 latent mask `[0,1,1,0,1]`（history + isolated future keyframe）。
- 推理：model load 84.34 s，pipeline → latents 15.60 s，总 wall 101.37 s，peak 15.551 GiB。输出 finite，shape `[1,3,17,256,256]`。
- 基线没有训练、微调或 CNF；它是未来输出级 CNF 的挂载点：在 `vae.decode()` 之后、`/2+0.5` clamp 与 8-bit 编码之前施加修正。

## 2. Matched output-level CNF 原型

### 2.1 方法

- 全帧 mask 校验：known `[0,1,2,3,11]`，missing 12 帧。
- `V0` 为生成 RGB `[0,1]`；anchors/eval 时刻为整数帧，所以 `V0(t)=V0[t]`。
- 只在 5 个 known indices 计算残差（`[0,1]`）。
- 5 个 Gaussian 基 `B(t,j)=exp(-0.5*((t-A_j)/1.5)^2)`，固定 sigma 1.5，`A=B[known]`。
- 在 FP64 中求解 `W`，`delta = W @ resid`，`V1 = clip(V0 + delta, 0, 1)`。Anchors 由求解重建，不复制或特判；reference missing frames 只用于评估。

### 2.2 数值结果（全部在 `[0,1]`）

| 指标 | 值 |
|---|---|
| Algebra rank | 5 |
| condition number | 138.89 |
| det | 0.0118 |
| known RGB max abs error | 6.1e-16（unclipped 与 clipped 后） |
| clipping | 1.555% missing RGB entries（0.778% high / 0.778% low）；0.001% known entries |

| Arm | Missing PSNR (dB) | Missing MAE | Known MAE / max | Boundary temporal MAE |
|---|---:|---:|---:|---:|
| VACE raw | 14.1129 | 0.116745 | 0.02661 / 0.8667 | 0.038795 |
| Backfill (known only) | 14.1129 | 0.116745 | 0 / 0 | 0.053485 |
| **VACE+CNF** | **14.1412** | **0.112437** | 3.7e-18 / 6.1e-16 | 0.042455 |

- Missing PSNR：CNF 相对 raw/backfill `+0.0283 dB`。
- Boundary metric（edges 3→4, 10→11, 11→12 的均值）：CNF 相对 backfill 改善（`0.0535 → 0.0425`，`+0.0110`），但相对 raw 略差（`0.0388 → 0.0425`，`−0.0037`）。
- Per-frame missing PSNR 显示修正局部化：CNF 帮助 anchor 11 附近的帧（10: `20.96 → 22.55` dB；12: `18.45 → 19.13`；9: `19.12 → 19.83`），但伤及 dense history anchors 附近的帧 4–6（4: `19.39 → 17.79`；5: `16.68 → 15.96`；6: `16.57 → 16.45`）。帧 13–16 在所有 arm 中仍严重损坏（~10.5 dB），CNF 的 delta 仅 `0.0002–0.006`，既不造成也不修复尾部漂移。
- Timing：idle A100，输入 tensor 常驻，CUDA events + synchronize，5 warmup + 12 timed repeats；first warmed repeat `0.487 ms`，median `0.462 ms`（min 0.437, max 0.487）。

### 2.3 视觉检查

Columns：Reference | VACE raw | Backfill | VACE+CNF；rows 0–16（green = known，amber = missing）。

- Known rows（0–3, 11）：Backfill 与 CNF 视觉上与 Reference 一致；raw 略软/不同，与 ~6e-16 anchor error 一致。
- Raw/backfill missing rows 显示 purple color drift 与 blur（frames ~4–10）及 frames 13–16 的严重高频噪声/颜色损坏，是真实 VACE 输出漂移。
- CNF 减少 mid frames（~7–10）purple haze、清理 frames 9–12，但 frames 4–5 的机器人上引入 speckled/over-sharpened ghosting（dense/correlated history anchors 通过 Gaussian Gram solve 放大残差）。Anchor 11 附近（10–12）运动边界更干净。尾部损坏（13–16）在所有 arm 中不变。

## 3. 独立复跑（2026-11-22）

在 `cnf-all-apps-revalidation-20261122/shape-vace` 中用原始 VACE inference 与 isolated CNF 重新执行；stage 4 的 diff 只有 `ART`/`OUT` 两行路径变化，`ART` 指向 fresh VACE 输出。

复跑结果：

| arm | max observed RGB residual | missing PSNR (dB) | boundary temporal MAE |
|---|---:|---:|---:|
| VACE raw | 0.8667 | 14.1129 | 0.038795 |
| backfill | 0 | 14.1129 | 0.053485 |
| VACE+CNF sigma=1.5 | 6.1e-16 | 14.1412 | 0.042455 |

CNF gains `+0.0283 dB` missing PSNR over raw/backfill；boundary error improves over backfill（`0.0535 → 0.0425`）but is slightly worse than raw（`0.0388 → 0.0425`）。`1.555%` missing RGB entries clipped。Qualitative ghosts：frames 4–6 robot speckle/over-sharpening；frames 7–10 purple haze reduced；anchor 11 附近 boundary cleaner；frames 13–16 severe end-of-clip corruption unchanged in all arms.

复现检查：fresh 3D aggregates、paired diffs、checkpoint hashes 与 64/64 counts match handoff（`repro_3d_eval64.json`: 18/18）；learned-basis 10/10；VACE meta + CNF metrics 12/12；fresh float artifacts 与 contact sheet byte-identical（`repro_vace_float_artifacts.json`）；saved-artifact-only checks 40/40。

## 4. 单片段原型的适用范围

- `n=1` clip、one seed、fixed sigma；没有 sweep，没有多场景 claim。
- anchor guarantee 精确到浮点（~6e-16），但实际增益边际：missing PSNR 只改善 `+0.028 dB`，boundary metric 相对 raw 略退。
- frames 4–6 引入新 artifact；frames 13–16 的尾部漂移是 VACE 生成问题，输出级残差基 with 这些 anchors 无法修复。
- 单 clip 不能支持“鲁棒质量改善”；这是 matched mechanism 的 verified prototype，不是质量优势证据。
- VACE 的硬约束检查浮点输出中 5 个已知帧的 RGB；缺失帧的 PSNR、边界误差和重影单独评测。

## 5. 可学习时间基的留出对照（2026-11-25）

冻结生成器，使用 16 段训练、4 段验证来拟合和选择输出校正的时间基。在同一批 16 个 LIBERO 留出片段上，分别以原始输出、直接回填、固定高斯基和学习时间基评测。每段共 17 帧，第 0、1、2、3、11 帧已知，其余 12 帧用于缺失帧指标。

| 方法 | 缺失帧 PSNR ↑（dB） | 交界时序 MAE ↓ | 已知帧最大 RGB 残差 |
|---|---:|---:|---:|
| 原始 VACE | 15.728 | 0.02732 | 0.788 |
| 直接回填 | 15.728 | 0.04398 | 0 |
| 固定时间基 CNF | 15.764 | 0.03186 | 6.68 × 10⁻¹⁶ |
| 可学习时间基 CNF | 16.154 | 0.02760 | 4.22 × 10⁻¹⁶ |

学习基比原版的配对 PSNR 平均高 0.426 dB（95% CI [0.364, 0.497]），比固定基高 0.391 dB（95% CI [0.324, 0.462]）。两组对照均为 16/16 片段改善。交界时序 MAE 优于固定基，仍略高于原版。上述区间按片段重采样；结论限定于该数据划分和已知帧布局。

来源为工作区 `.tools/cnf-learned-basis-all-apps-20261125/shape-vace/results_vace/eval/summary.json`。仓内保存了原汇总的指标、配置和配对统计。[留出集结果 JSON](records/vace_rgb_heldout_20261125.json)

## 6. 来源与产物标识

- 基线：`.tools/vace-libero-20261120/README.md`、`outputs/inference_meta.json`
- CNF 原型：`.tools/vace-cnf-first-test-20261121/README.md`、`results.json`
- 复跑：`.tools/cnf-all-apps-revalidation-20261122/shape-vace/README.md`、`results/vace_cnf/comparison.json`
- 仓内实验包（Wan input-level）：[experiments/learned_basis_hybrid_cnf/README.md](../../../experiments/learned_basis_hybrid_cnf/README.md)
- 任务 runbook：[视频任务 README](../../../tasks/video_generation/README.md)

以上工作区路径为文本标识；仓内不包含 VACE checkpoint、数据或视频。
