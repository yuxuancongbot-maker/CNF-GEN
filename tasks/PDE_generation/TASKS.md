# PDE 物理场生成工作项

以下是 2D Darcy Flow 与 1D+$t$ Burgers 硬约束神经场实验的验收清单。 [运行说明](README.md)

| ID | 交付 | 依赖 | 验收与状态 |
|---|---|---|---|
| PDE-001 | 2D Darcy 约束感知神经基 + 正交 PCA + 3 种子 DiT 逐步 FP64 QR 投影 | CORE-001 | ✅ 已验证（128×128，未观测 MSE `4.054±0.036×10⁻⁴`，锚点残差 `8.6×10⁻¹⁷`） |
| PDE-002 | 2D Darcy 归因对照：硬条件高斯后验 Energy Score（-57.1%）与逐步/终点/ECI 采样对比 | PDE-001 | ✅ 已验证（`darcy_dit_suite/run_darcy_attribution_audit.py`） |
| PDE-003 | 1D+$t$ Burgers Sobolev $H^2$ 可分离神经基（1,000 锚点满秩）+ 独立 $H^2$、自适应样条与 ECI/PCFM 对照 | CORE-002 | ✅ 已验证（`burgers_sobolev_cnf/run_burgers_attribution.py`，Test500 MSE `0.853%`） |
