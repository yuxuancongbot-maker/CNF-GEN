# 学习修正基对照（2026-11-25）：负结果

归档日期：2026-12-01
原始实验：2026-11-25
来源：`.tools/cnf-learned-basis-all-apps-20261125/deformation/results/results.md`
代码：`.tools/cnf-learned-basis-all-apps-20261125/deformation/`（不在本仓库内）

## 1. 底线（负/部分结果）

在 3 个 **official val-split chairs**（indices 6, 12, 47）上，使用 independently prescribed analytic handle targets 与 unchanged DeepMetaHandles stochastic prior，学习光滑修正基 **没有**改善 full-correspondence reconstruction 或 geometric validity，相对仓内固定 Gaussian-RBF hard projector 更差：

- Matched-span learned basis（K=12；36 correction DOF，与 12 handles × 3 相同）的 mean non-handle vertex RMSE **1.158** vs fixed RBF **0.165**（paired case mean diff `+0.993`，95% CI `[0.837, 1.162]`；field-level `+0.993`，CI `[0.688, 1.298]`）。Edge p95 factor `15.92` vs `1.80`，mean flipped faces `6583` vs `210`。三把椅子与两个 analytic field 上方向一致。
- Over-span learned basis（K=24；72 DOF，reported dimension，not matched）把误差降到 `0.361`，仍比 fixed RBF 差（`+0.195`，CI `[0.153, 0.242]`），distortion 更高（edge p95 `4.40`，mean flips `3218`）。更多基方向有帮助，但没有追平。
- Self-consistency learned basis fit to sampled DMH prior fields（K=12）的 non-handle RMSE `0.631`，比 GT-fit K=12 arm 好，但仍比 fixed RBF 差（`+0.466`，CI `[0.395, 0.539]`）。此前 GT-fitted basis 的表观优势是 projecting onto raw dictionary 的 artifact；修正实现后消失（见 Failures）。
- 六个 hard-constrained arms 全部 `72/72` 满足 1e-5 handle tolerance（max residual `1.4e-17` 到 `3.7e-15`）；FP64 post-projection residual 全部 `< 1e-8`。Feasibility、rank、conditioning 在训练对象上先检查。

**No quality claim from diversity.** Learned K=12 arm 有最大 same-condition diversity（mean pairwise RMS `1.444` vs fixed RBF `0.194`、raw prior `0.231`），同时 distortion 与 GT error 最差。Diversity 在此只衡量 spread，不是 plausibility。

## 2. Arm-level summary

72 cases/arm = 3 chairs × 2 fields × 12 draws。

| Arm | max handle err | non-handle RMSE | full RMSE | edge p95 | area p95 | mean flips | diversity all |
|---|---:|---:|---:|---:|---:|---:|---:|
| `raw_prior` | 4.84e-1 | 0.193 | 0.193 | 1.740 | 2.694 | 61 | 0.231 |
| `fixed_rbf_hard` | 2.75e-16 | 0.165 | 0.163 | 1.798 | 2.549 | 210 | 0.194 |
| `learned_gt_hard_k12`（36 DOF，matched） | 3.66e-15 | 1.158 | 1.138 | 15.921 | 33.702 | 6583 | 1.444 |
| `learned_gt_hard_k24`（72 DOF，over-span） | 1.71e-15 | 0.361 | 0.354 | 4.402 | 7.337 | 3218 | 0.440 |
| `learned_prior_hard_k12`（self-consistency） | 2.13e-15 | 0.631 | 0.621 | 6.957 | 11.814 | 4972 | 0.648 |
| `pure_handle_interpolation`（zero prior，hard） | 1.70e-17 | 0.035 | 0.034 | 1.113 | 1.145 | 0 | 0 |
| `learned_gt_zero_prior_k12`（deterministic） | 1.39e-17 | 0.001 | 0.001 | 1.065 | 1.119 | 0 | 0 |
| `oracle_ls_learned_gt_k24`（**diagnostic only**） | 2.39e-1 | 0.063 | 0.063 | 1.590 | 2.068 | 99 | 0.076 |

**说明**：

- `oracle_ls_learned_gt_k24` 是 **true constrained-style LS on known GT field over all vertices**，**不是** test-time estimator：它使用 hidden full field，**不** enforce handle constraints（max residual `0.239`），只用于展示 privileged information 下的更低误差。不能作为方法比较。
- `learned_gt_zero_prior_k12` 与 `pure_handle_interpolation` 是 deterministic zero-diversity controls。前者在训练 chairs 的 analytic GT fields 上训练，因此其极低 GT error 是 by construction；actual generator-outcome arm（`learned_gt_hard_k12`/`k24`）差得多。这是 clear generator-vs-zero-prior gap：`+1.157` non-handle RMSE，95% CI `[1.002, 1.331]`。
- Fixed-RBF hard correction 把 raw-prior handle error 降低约 15 个数量级，并略微降低 non-handle RMSE（`−0.027`，CI `[−0.029, −0.025]`），但增加 flips（`+149`，CI `[94, 213]`）。Handle feasibility 不 imply geometric validity。

## 3. Paired CIs

Case-level（72 paired cases；bootstrap unit = object × field × draw）与 field-level（6 paired units = object × analytic field，每个 averaged over 12 matched draws）均使用 10,000 resamples，seed 20261125。负值有利于 arm `a`。完整表见 `results/results.json` → `paired_bootstrap`。

| Comparison (a − b) | non-handle RMSE | 95% CI (field-level) | edge p95 | flips |
|---|---:|---:|---:|---:|
| learned k12 vs fixed RBF | +0.993 | [+0.688, +1.298] | +14.12 | +6372 |
| learned k24 vs fixed RBF | +0.195 | [+0.110, +0.281] | +2.60 | +3008 |
| learned(prior-fit) k12 vs fixed RBF | +0.466 | [+0.323, +0.608] | +5.16 | +4762 |
| fixed RBF vs pure interpolation | +0.131 | [+0.125, +0.137] | +0.69 | +210 |
| fixed RBF vs raw prior | −0.027 | [−0.030, −0.025] | +0.06 | +149 |
| learned k12 vs zero-prior | +1.157 | [+0.863, +1.451] | +14.86 | +6582 |
| learned k24 vs oracle (diagnostic) | +0.298 | [+0.216, +0.380] | +2.81 | +3119 |

方向在三把椅子与两个 analytic fields 上一致（例如 non-handle RMSE：1022fe fixed `0.165`、learned k12 `1.234`、learned k24 `0.318`；114b56 fixed `0.150`、learned k12 `1.562`、learned k24 `0.495`）。这是该协议内的 consistent negative result，不是对其他 bases/models/real edits 的推断。

## 4. Provenance 与范围

- Prior：official `chair_15.pth`（SHA-256 `aca18ddb...`），15 learned meta-handles，uniform coefficients in official 2x `coef_range`。Prior 未训练；`raw_prior` unchanged。
- Data：official DMH demo train objects `{104256, 33c4f9, 64e440}` 仅用于 basis fitting；official **val** chairs（indices 6, 12, 47；完整 IDs 在 `results/protocol_freeze.json`）仅用于 evaluation。Asset hashes 与 official folder listing 在 `results/resource_audit.json`；selective full-array hashes 在 `cache/full_chair/manifest.json`。
- Constraints：每 source mesh 12 FPS handles；targets 来自 independently prescribed analytic fields with identity correspondence。这些是 synthetic controls，不是 real registered shape pairs 或 perceptual-quality evidence。No claim of pretrained-unseen generalization beyond these official val chairs，也不 claim lower distortion alone establishes ground truth.
- Compute：DMH forward 跑在 CPU，因为 shared A100 lock 被 sibling jobs 占用。`overrides/network_cpu.py` 只改两个 `.cuda()` literals，用于此处不消费的 outputs；checkpoint weights 与 consumed outputs（`basis`, `coef_range`）unchanged，所有 arms 共享同一 extraction。Legacy DataParallel `module.` prefix 在 CPU path stripped。Solvers 与后续 phases 为 CPU FP64。
- Self-intersection：48 exemplar meshes 上尝试；`trimesh 5.2.2` 无 `is_self_intersecting`，48 attempts recorded as unavailable（`self_intersection.json`）。Degeneracy、normal-flip、tangential singular value diagnostics 可用并报告。

## 5. Failures 与恢复

实现中遇到的 bug（包括 GT-fit basis 的 artifact）均记录在 `results/results.json` 与 README；最终 matrix 11/11 gates pass，0 failures。Frozen protocol SHA-256 `ac7703852eadd9edfb8799b9c10ce1455e811c51437493f166837c08ec2e9260`。

## 6. 来源与产物标识

- 完整结果：`.tools/cnf-learned-basis-all-apps-20261125/deformation/results/results.md`
- 机器可读：`results/results.json`
- Frozen run：`runs/20261125T042915Z-dmh-learned-basis-paired/`
- 仓内代码：[形变任务 README](../../../tasks/deformation/README.md)

以上工作区路径为文本标识；仓内不包含 DMH 权重、数据或网格。
