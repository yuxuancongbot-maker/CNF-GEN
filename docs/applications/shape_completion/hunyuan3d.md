# Hunyuan3D-2mini：法向坐标 warp 与 DiT LoRA

归档日期：2026-12-01
原始实验目录：`.tools/hunyuan3d-cnf-warp-20261127`、`.tools/hunyuan3d-dit-lora-cnf-20261128`
来源：[warp README](../../../tasks/shape_completion/hunyuan3d_cnf_warp/README.md)、[DiT LoRA README](../../../tasks/shape_completion/hunyuan3d_dit_lora_cnf/README.md)
代码入口：[形状补全任务 README](../../../tasks/shape_completion/README.md)

## 1. 为什么从 SDFusion 换到 Hunyuan3D

SDFusion 的 64³ 网格与加性场修正容易在薄壁椅子上出现 32 颗表面凸起麻点、穿孔或锯齿腐蚀。Hunyuan3D 这条线改在 128³ 上做两件事：

1. **坐标空间形变**，通过采样点的雅可比行列式检查折叠；
2. **只施加法向方程**，释放切向滑移，避免点对点 warp 把平面和拐角拉出凹坑与尖嘴。

核心形式：

```text
f_CNF(x) = f_0(x + u(x)),    u(x) = Σ_j k(x, p_j) w_j
```

核函数为严格正定 `C²` 的 Matérn-5/2 + 弱惩罚仿射核：

```text
k(x,y) = (1 + s + s²/3) e^{-s} + γ_tr + γ_lin (xᵀy),
s = √5 ||x − y|| / ℓ
```

默认 `ℓ = 0.65, γ_tr = 1.0, γ_lin = 0.15`。每个可见锚点只施加 1 条标量法向方程 `g_iᵀ u(p_i) = rhs_i`，得到 `32×32` 严格正定系统；采用列向量梯度、雅可比元素 (Du)ᵢⱼ = ∂uᵢ/∂xⱼ 时，链式法则给出：

```text
∇f_CNF(p_i) = (I + Du(p_i))ᵀ ∇f_0(p_i + u(p_i))
```

## 2. 数据与协议

- 64 把 ShapeNet 留出椅子，128³；四个 Arm 共享同一组 Hunyuan3D-2mini 生成 `tokens`、同一套双向正立可见对齐和同一套 `|q| > 1.01 → +1.0` canonical-box 掩码。
- 零隐藏几何泄漏、零微调、零静默回退；锚点连续残差在冻结连续 FP64 神经场上独立检查。
- 对齐只用可见深度首击点与 32 个可见锚点法向，限制纯绕 `+Y` 偏航，并采用双向配对消除单向 ICP 的约 30% 缩水。
- 单把 Normal-Only Warp 求解均值约 `0.91 s`，无网络微调。

## 3. 64 把留出椅子：4-Arm 结果

Chamfer 越低越好；`min det J` 越高越好；折叠数越低越好。

| 方法 | Full Chamfer 均值 / 中位 | Hidden Chamfer 均值 / 中位 | FP64 max\|f(p_i)\| 中位 / 最大 | 表面 min det J 中位 / 最小 | 折叠椅数 | 二面角均值 / p95 |
|---|---:|---:|---:|---:|---:|---:|
| *SDFusion original（64³ 历史基线）* | 0.04753 / — | 0.09569 / — | — | — | — | — |
| *SDFusion learned-basis CNF（64³ 基线）* | 0.01915 / — | 0.05702 / — | — | — | — | — |
| *V2 `hy3d_raw`（旧 24 轴对齐参考）* | 0.02495 / 0.00279 | 0.04886 / 0.02066 | — | — | — | — |
| `hy3d_raw`（双向正立可见对齐） | 0.00425 / 0.00231 | 0.02540 / 0.01782 | 1.00 / 1.04 | — | — | 6.46 / 31.25 |
| `hy3d_cnf_gaussian_patch`（128 方程局部补丁） | 0.00424 / 0.00228 | 0.02605 / 0.01919 | 2.22e-16 / 4.44e-16 | — | — | 7.63 / 33.90 |
| `hy3d_cnf_warp_p2p`（96 方程点对点 Matérn 消融） | 0.00240 / 0.00145 | 0.01671 / 0.01189 | 2.85e-13 / 1.57e-12 | 0.656 / −0.020 | 1/64 | 7.13 / 31.13 |
| **`hy3d_cnf_normal_warp`（32 方程法向 Matérn）** | **0.00186 / 0.00100** | **0.01348 / 0.01051** | **2.25e-14 / 1.53e-13** | **0.872 / +0.080** | **0/64** | **6.59 / 31.07** |

10,000 次配对 bootstrap（seed 111）的关键对照：

- 对比同对齐 `hy3d_raw`：Full `−56.2%`，95% CI `[−0.00340, −0.00145]`，53/64 胜；Hidden `−46.9%`，CI `[−0.01651, −0.00775]`，52/64 胜。
- 对比 96 方程点对点 `hy3d_cnf_warp_p2p`（同一 Matérn-5/2 核）：Full `−22.3%`（53/64）、Hidden `−19.3%`（43/64）、`min det J +35.1%`（64/64，0 折叠 vs 1 折叠）、二面角 `−7.6%`（55/64）。
- 对比 `hy3d_cnf_gaussian_patch`：Full `−56.1%`（54/64）、Hidden `−48.2%`（54/64）、二面角 `−13.7%`（57/64）。

**解读**：法向-only 相对点对点不是单纯“更准”，而是用更少的方程换到更低二面角和 64 把椅子采样点上零次检出的折叠；这也是后续所有 Hunyuan 实验共用同一测试时 CNF 的原因。

## 4. 保先验 DiT LoRA + 1-step IFT CNF

### 4.1 方法

- **冻结 ShapeVAE + rank-8 DiT LoRA**：保留 ShapeVAE 的光滑解码表面；LoRA 只加在 `double_blocks` / `single_blocks` 的 `qkv`、`proj`、`linear1`、`linear2`，约 `2.62M` 参数。
- **1 步隐函数定理（IFT）可微 CNF**：先做 4 步 detached GPU 法向 Matérn-5/2 Newton 求解到平衡 `f_0(p_i + u_det(p_i)) ≈ 0`；再用一次可微 `32×32` SPD 线性求解把几何损失梯度回传到 LoRA。与有限差分全非线性重解的相对误差为 `2.386e-7`。
- **保先验速度锚定 + 10% CFG dropout**：公开 `hunyuan3d-vae-v2-mini` 缺 `encoder.*` 权重，因此不做噪声潜变量反演；改为采样干净预训练 DiT 先验 `x1_prior`、对齐每把椅子的 canonical `32³` bbox，并把 LoRA 速度锚定到冻结预训练 DiT。该做法避免了早期 v1 反演导致的“瑞士奶酪”表面孔洞。

### 4.2 结果（同一 FP64 测试时 CNF）

| 方法 | Raw Full / Hidden CD | +CNF Full CD | +CNF Hidden CD | min det J 中位 / 最小 | 折叠 | FP64 max\|f0\| | 平均二面角 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero-Shot + CNF | 0.00425 / 0.02540 | 0.00186 | 0.01348 | 0.872 / 0.080 | 0/64 | 1.53e-13 | 6.59° |
| Plain LoRA v2 + CNF | 0.00389 / 0.02456 | 0.00167（−10.0%） | **0.01311（−2.8%）** | **0.882** / 0.082 | 0/64 | 1.21e-13 | 6.47° |
| CNF-Aware LoRA v2 + CNF | 0.00398 / 0.02435 | **0.00165（−11.3%）** | 0.01338（−0.8%） | 0.880 / **0.155** | 0/64 | **1.20e-13** | 6.49° |

配对 bootstrap（10,000 次；`cnf_lora_v2` vs `plain_lora_v2`）：

- **Hidden Chamfer**：`0.01338` vs `0.01311`，`+2.1%`，95% CI `[−0.00041, +0.00109]`，**统计打平**；`cnf_lora_v2` 在 35/64 把椅子上胜出。
- **Full Chamfer**：`0.00165` vs `0.00167`，`−1.4%`，95% CI `[−0.00013, +0.00008]`，统计打平；相对 Zero-Shot 为 `−11.3%`。
- **最差雅可比安全**：`cnf_lora_v2` 的最差 `min det J` 从 `0.082` / `0.080` 提升到 `0.155`，并救回最难的 Zero-Shot 失败样本 `59fd3d1409`：Hidden CD `0.03611 → 0.00300`（约 12×），`minJ 0.08 → 0.77`。

**结论**：在 64 把留出椅子上，把 CNF 梯度接进 LoRA 训练没有带来统计显著的遮挡区 Chamfer 改善，但明显改善最差雅可比安全；Full Chamfer 的小幅领先也不显著。不能把这条线写成“可微 CNF 训练普遍优于 Plain LoRA”。

## 5. 适用范围与限制

- 一个类别（椅子）、固定单视角输入、64 把留出样本；没有多类别、真实扫描或多视角证据。
- `hy3d_raw` 与 SDFusion 的 64³ 结果不是同一分辨率/同一先验，表内只作上下文，不作因果比较。
- 在近正方形极对称立方体沙发上（`59fd3d1409`），单视角可见点对齐可能选到旋转 90° 的朝向，强行形变会造成局部扭曲；该样本仍保持无折叠并把 Full Chamfer 从 `0.0280` 减半到 `0.0133`，但 `min_detJ = 0.080`。
- 该方法精确强制 32 个锚点的连续隐式场值为 0（FP64 残差 ≤ `1.53e-13`），但**没有**额外强制一阶法向等于粗糙 64³ GT 有限差分法向，以避免加性偶极波纹；因此不能把它解读为“法线也精确匹配 GT”。
- DiT LoRA 的 `2.386e-7` 是 IFT 梯度与有限差分重解的相对误差，不是最终几何误差。
- 折叠与二面角是描述性几何量，不单独构成物理有效性或感知质量证明。

## 6. 来源与产物标识

- 坐标 warp 代码与结果：[`tasks/shape_completion/hunyuan3d_cnf_warp/README.md`](../../../tasks/shape_completion/hunyuan3d_cnf_warp/README.md)
- DiT LoRA 代码与结果：[`tasks/shape_completion/hunyuan3d_dit_lora_cnf/README.md`](../../../tasks/shape_completion/hunyuan3d_dit_lora_cnf/README.md)
- 工作区运行：`.tools/hunyuan3d-cnf-warp-20261127`、`.tools/hunyuan3d-dit-lora-cnf-20261128`
- 上游资源（Hunyuan3D-2 源码与 `tencent/Hunyuan3D-2mini` 权重）不入库；按子目录 README 的配置指向外部只读资源。
