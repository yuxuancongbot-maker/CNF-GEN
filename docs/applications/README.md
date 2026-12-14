# 按应用查找 CNF 实验

12 月 12 日和 13 日的跨任务对照、复现顺序及绘图入口见 [ICML 实验目录](../../experiments/icml2027/README.md)。

2026-12-09 论文修订新增 Darcy 方差复算、Franka 全采样仿真和 Burgers 物理残差复算。[补充评测汇总与原始记录](review_audit_20261209.md)

更新于 2026-12-06。每个应用目录收录任务定义、实验协议、主要结果和适用范围。安装与运行命令从对应任务或实验包的 README 进入。

| 应用 | 先读哪份实验与代码 | 证据范围（截至 2026-12-06） |
| --- | --- | --- |
| [3D 形状补全](shape_completion/README.md) | [Hunyuan3D 法向形变与 LoRA](shape_completion/hunyuan3d.md) · [12.5 同底模归因 JSON](shape_completion/records/shape3d_attribution_summary.json) · [SDFusion](shape_completion/sdfusion.md) · [512 维 Regime I 消融](shape_completion/transformer_ablation_20261201.md) | 64 把零交集椅子。法向 Matérn-5/2 在同底模下显著胜刚性/CPD/3D TPS/全向 P2P（-13.1%~-61.2%），全三维体积证书 `CNF-LoRA v2` 达 64/64。 |
| [PDE 场生成](pde_generation/README.md) | [Darcy DiT & 归因代码](../../tasks/PDE_generation/darcy_dit_suite/README.md) · [Burgers Sobolev v3 & 归因代码](../../tasks/PDE_generation/burgers_sobolev_cnf/README.md) · [Darcy](pde_generation/darcy.md) · [Burgers](pde_generation/burgers.md) | Darcy 1,000 场 3 种子 + 硬条件高斯后验 ES（-57.1%）与逐步/终点对比；Burgers Test500 独立 $H^2$ 消融（PDE -91.7%）、自适应 B-Spline（-7.6%）与 ECI/PCFM 对比。 |
| [动作生成](action_generation/README.md) | [Franka 6D 位姿动作场（主力）](../../tasks/action_generation/franka_6d_fk_cnf/README.md) · [14 组实验报告](../../tasks/action_generation/franka_6d_fk_cnf/REPORT.md) · [D3IL 学习式避障边界](action_generation/learned_cnf_d3il_20261202.md) · [七关节历史离线](action_generation/previous_7dof.md) | Franka 6D 动作场 3 种子 9,930/9,930 精确过点零越限，1,400 次 500 Hz MuJoCo 仿真通过率 11%→89%（整臂 RMSE 降 38%）；D3IL 归档为非凸障碍不等式边界研究。 |
| [视频／世界模型](video_generation/README.md) | [Wan 动作条件](video_generation/wan_input_level.md) · [VACE 直接校正 RGB](video_generation/vace_rgb.md) | Wan 硬约束上游动作场。VACE 直接约束已知帧的浮点 RGB，有单片段复验和 16 个留出片段的学习基对照。 |
| [形变场生成](deformation/README.md) | [NSDP 原型](deformation/nsdp_prototype.md) · [DeepMetaHandles 随机先验](deformation/stochastic_prior_20261123.md) · [学习校正基](deformation/learned_basis_20261125.md) | 动物原型与椅子随机形变使用不同先验。报告分别保留 handle 精度、几何质量、多样性和翻折。 |
| [独立流体场生成](fluid_generation/README.md) | [无散度速度场的任务定义与待验证项](fluid_generation/README.md) | 已定义速度观测与结构约束，尚无独立实验结果。 |

最新两份 2×2 架构消融附有原始汇总 JSON；结果表列出均值，配对置信区间尚未提供。形变协作者的原始设计和 PDE 相关工作也保留在相应应用下。[形变设计原稿](deformation/records/collaborator_brief_20261122.md) · [PDE 相关工作](pde_generation/records/related_work_collaborator_20261122.md)

新增结果时，请在所属应用下记录数据划分、对照、指标、失败样本和源文件，再从该应用的 README 链接。跨应用的约束定义、复现规范和历史任务分工集中维护。[接口契约](../contracts.md) · [实验规范](../experiments.md) · [早期协作记录](../applications_status_collaboration.md) · [任务代码目录](../../tasks/README.md)
