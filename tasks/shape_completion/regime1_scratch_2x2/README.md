# 3D Shape Completion — Regime I Scratch 2×2 Ablation (`64³` TSDF, `K=512`)

在 1,024 把 ShapeNet 椅子上从零训练 $64^3$ TSDF 值空间 CNF（`K=512` 基模式，32 个锚点，64 把严格零交集测试椅），用于对照分析 3D 数据受限场景下从零训练值空间模型与预训练基础模型 + 定义域 CNF（Regime II）的边界。

## 代码说明

- `run_shape3d_2x2.py`：`{MLP-512-PCA, Trans-512-PCA} × {MLP-FM, DiT-FM}` 2×2 从零训练与评测。
- `make_shape3d_figure.py`：对比图生成脚本。

## 摘要结论

- Stage 1 `Trans-512-PCA` 取得最佳理论受约束下界（Full CD `2.49×10⁻³`，优于 `MLP-512-PCA` 的 `2.97×10⁻³` 及 `Fourier-512` 的 `5.06×10⁻³`）。
- 受限于 1,024 把椅子的训练规模，从零训练生成模型在留出测试集停留在 Full CD `9.82–10.86×10⁻³` / Hidden CD `37.89–40.59×10⁻³`，显著弱于预训练 Hunyuan3D-2mini + 定义域法向 Matérn-5/2 CNF（Full CD `1.65–1.86×10⁻³` / Hidden CD `13.11–13.48×10⁻³`）。

详见汇总 JSON [`shape_ablation_2x2_20261201.json`](../../../docs/applications/shape_completion/records/shape_ablation_2x2_20261201.json)。
