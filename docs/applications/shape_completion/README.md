# 3D 形状补全归档

更新时间：2026-12-06
范围：部分观测点与法线条件下的多样完整形状生成。本文归档方法、协议、结果和限制；安装、训练、评测命令仍以 [任务 README](../../../tasks/shape_completion/README.md) 为准。

## 这条线在做什么

可见表面点用于约束生成的隐式场。SDFusion 实验同时给定锚点与朝外单位法线，在这些点要求

```text
f(p_i) = 0,    ∇f(p_i) = n_i
```

Hunyuan3D 实验根据单视图生成原始场，再用坐标形变使零等值面穿过 32 个可见锚点；法向用于构造形变方向。两种接入分别评估全表面与遮挡区域的几何质量。

| 工作 | 底座 | 约束对象 | 证据状态 | 文档与记录 |
|---|---|---|---|---|
| SDFusion + Hermite-Gaussian CNF | 官方 SDFusion，64³ SDF | 连续解码场的 32 点值与梯度，共 128 条等式 | 64 把留出椅子完整六方法评测；2026-11-22 独立复跑一致 | [sdfusion.md](sdfusion.md) |
| Hunyuan3D-2mini 法向坐标 warp + 12.5 同底模归因 | 冻结 ShapeVAE + DiT，128³ | 32 条表面点值等式，法向坐标形变 | 64 椅同底模显著胜刚性/值空间补丁/CPD/3D TPS/全向 P2P（-13.1%~-61.2%），FP64 残差 ≤1.53e-13，0/64 折叠 | [hunyuan3d.md](hunyuan3d.md) · [12.5 归因 JSON](records/shape3d_attribution_summary.json) |
| Hunyuan3D DiT LoRA + IFT CNF | 冻结 ShapeVAE + rank-8 DiT LoRA | 同一套测试时 Matérn-5/2 法向 warp | 64 椅双臂严格对照；全三维 $[-1,1]^3$ 收缩证书 64/64 通过、最差体积 $\min\det J$ 翻倍至 0.154 | [hunyuan3d.md](hunyuan3d.md) · [12.5 证书审计](records/shape3d_attribution_summary.json) |
| 2026-12-01 Regime I 2×2 消融 | MLP/Transformer 基 × MLP/Transformer Flow Matching | 同一 512 维基预算与 64 把留出椅子 | 完整四 cell 矩阵摘要 | [transformer_ablation_20261201.md](transformer_ablation_20261201.md) · [JSON](records/shape_ablation_2x2_20261201.json) |

## 阅读顺序与共同口径

1. 先看 [sdfusion.md](sdfusion.md)，了解 64³ SDFusion 主对照、Plain+事后 CNF 与训练时 CNF 的区别。
2. 再看 [hunyuan3d.md](hunyuan3d.md)，了解 128³ 上为什么从“加性场修正”改为“坐标空间法向 warp”，以及 DiT LoRA 是否值得。
3. 如果关心新基/新生成器，读 [transformer_ablation_20261201.md](transformer_ablation_20261201.md)；它只提供最终矩阵摘要，不能当作完整报告引用。

共同评价口径：

- **Chamfer** 为双向平均平方最近邻距离之和，数值越低越好；**Full** 覆盖整把椅子，**Hidden** 只取重新投影后首交深度带以外的未观测点。
- **连续场残差**在 FP64 连续校正场上检查；**网格残差**在重新采样到 64³ 后再插值检查，两者不能混用。
- SDFusion 检查点值和一阶梯度。Hunyuan3D 法向形变检查锚点场值，另在采样位置检查雅可比行列式和折叠。全域拓扑与网格提取质量需要独立评估。
- 单类别（ShapeNet 椅子 `03001627`）、单模拟相机、单生成种子是多数结果的范围；跨类别、真实扫描和多视角尚未验证。

## 证据等级

- **已验证 / 复跑**：SDFusion 六方法 64 把留出评测，以及 2026-11-22 的独立全量复跑；Hunyuan3D warp 与 DiT LoRA 的 64 把留出结果。
- **最终矩阵摘要**：2026-12-01 transformer 2×2。JSON 保留了四个 cell、三种 arm 和相对基线变化，但没有长报告、独立审阅或配对 bootstrap CI。
- **原型外推**：学习基宽度、不同底座之间的 Chamfer 只作同协议内比较，不能直接跨 64³/128³ 或不同先验下结论。

## 来源与可移植性

- 本目录文档依据仓内任务 README、工作区报告与结果文件整理；数字保留原报告精度。
- 服务器/工作区产物用工作区相对标识或 run ID 标注，例如 `sdfusion-pretrain/overnight-20261118/logs/heldout-64.json`、`cnf-all-apps-revalidation-20261122/shape-vace/results/3d_eval64/summary.json`，不写成会失效的绝对路径链接。
- 仓内可复核的汇总记录：[shape_ablation_2x2_20261201.json](records/shape_ablation_2x2_20261201.json)。
- 代码、权重获取和运行入口见 [任务 README](../../../tasks/shape_completion/README.md)；本归档不复制 runbook。
