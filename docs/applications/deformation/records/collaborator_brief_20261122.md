# CNF 形状 / 形变生成应用：调研与进度

更新截至：2026-11-22。

## 我们要做什么

给定一个已有三维物体、少量 handle 位置 \(p_i\) 和指定位移 \(d_i\)，生成连续位移场 \(u(x)\)，使变形后的位置为 \(T(x)=x+u(x)\)，并满足 \(u(p_i)=d_i\)。CNF（Constrained Neural Fields，约束神经场）负责把指定条件变成硬约束；形变先验负责决定其他位置如何变化。完整应用目标是：同一物体和同一组 handles 下，可以生成多个满足约束、且形变仍有意义的结果。

这条线是“形变生成”，不是 3D 形状补全。形变保留源物体及其点对应，生成的是 \(u(x)\)；补全从不完整观测生成完整几何场 \(f(x)\)。形状补全模型生成完整形状，不能直接当成形变先验。

项目已有 CNF 核心方法和求解代码；本应用应把它接入合适的形变生成先验，不另造一套 CNF 核心。项目方向图将形变列为候选应用，后续需要接入与目标物体领域匹配的生成先验。

## 调研结论

- 原 CNF 研究的是神经场上的线性函数 / 导数约束，以及用基函数表示和求解系数来精确满足条件。项目 PPT 的应用思路是把 CNF 表示与硬约束求解接入生成过程，尽量保留生成能力。原论文与项目 idea 还讨论可学习基和任务损失；PPT 本身没有单独规定形变应用必须采用哪种训练方案。
- 形变论文按任务采用不同的评价：有可靠目标和点对应时，可比较目标误差；没有目标真值的 handle 形变，常报告约束残差、局部几何量、基线对照和可视结果。ARAP（尽量刚性变形）、Jacobian（局部变换）、法线、边长 / 面积变化和自交各回答不同问题；论文中的数值不是本项目通用门槛，也没有找到通用的拉伸 / 压缩或自交容忍值。
- 当前接入的是 Neural Shape Deformation Priors（NSDP，神经形状形变先验），固定输入下是确定性输出，没有同条件随机采样入口。后续先验候选包括：DeepMetaHandles（可采样的物体形变表示，论文主要做椅子、桌子、汽车类别，用户任意 handles 不保证精确满足）和 DeformingThings4D（动物逐帧对应网格，可形成经验形变样本，但需申请数据且连续帧相关）。两者都不是当前已取得并获准使用的项目资源。
- 负责人已确认：第一阶段只验收选定 handles 的数值满足，沿用归一化坐标下 \(1e-5\) 工程容差；几何指标只作描述性记录，不判整体质量通过 / 失败。法线翻转不能单独证明折叠或物理无效，95%分位数也没有经独立参考或用途标准校准。

定向调研覆盖 CNF、NSDP、handle 形变、ARAP / Jacobian / injective deformation、自交检测和带对应关系的形状数据。代表性工作包括 CNF（NeurIPS 2023）、NSDP（NeurIPS 2022）、DeepMetaHandles（CVPR 2021）和 Implicit-ARAP（NeurIPS 2025）。现有领域综述列出论文评估方式、适用范围和原始来源；它是定向综述，不是穷尽式系统综述。

## 项目 application 整体执行顺序

1. **明确任务变量和输出。** 输入是源物体及少量 handle 位置和位移；输出是同一源物体上的连续位移场。形状补全输出完整几何，不替代这项任务。**状态：已明确。**
2. **选定形变领域和数据来源。** 选择与目标物体域匹配、保留源物体点对应的形变先验；核实数据、代码、权重的来源与使用条款。动物域可评估 DeformingThings4D，类别形状可评估 DeepMetaHandles / ShapeNet。**状态：路线待选，候选资源尚未取得并获准使用。**
3. **把既有 CNF 接入该先验。** 生成先验提出形变候选，CNF 处理用户指定的 handle 条件，再输出连续形变。按负责人选择采用现有固定 Gaussian 基做第一版，还是把可学习基函数及任务损失训练纳入当前目标；沿用已有 CNF 核心，不另起一套。
4. **冻结可比较的生成实验。** 对同一源物体、同一组 handles 和目标位移，配对采样种子，比较未修正先验、软约束和硬约束结果。预先写明样本单位、约束误差、有效多样性的判定、描述性几何指标、预算和停止条件；有可靠目标形变及点对应时再评估目标误差。
5. **执行并分析生成结果。** 记录所有样本与失败；分别报告 handle 是否满足、先验形变质量是否保留、同条件输出是否有有效变化和推理成本。几何量按当前约定作描述记录；若未来要把它们用于通过 / 失败判定，须另有独立参考或用途标准。
6. **依据结果决定扩展。** 只有在当前路线和证据清楚后，再考虑局部 Jacobian / 导数条件、更多物体类别或新的几何质量合同。每轮实验先冻结方案并遵守项目执行分工；这些后续项不自动扩大本轮范围。

**当前落点：** 第 1 步已明确；固定 NSDP + CNF Hard 原型为第 3 步的有限条件数值验证；第 2 步的可采样形变先验及第 3 步的应用接入深度仍需负责人确定。第 4–6 步尚未针对可采样形变先验执行。

## 当前进度

当前实现链路为：固定 NSDP 形变先验 \(T_0(x)\) → 位移 \(u_0(x)=T_0(x)-x\) → 固定 Gaussian RBF（高斯径向基函数）修正 → 调用已有 CNF 硬约束求解器 → 输出 \(u_C(x)\)。这证明既有 CNF 硬约束求解器可接入固定形变先验；它不是可学习基函数的任务训练结果，也没有证明分布保持或多样性。

- 合成数值验证、真实 NSDP 点查询校验、TOSCA 动物网格样例 cat0 的固定条件探索和 raw / Hard / Soft 对照均已完成。raw 是未加 CNF 修正的先验；Hard 是精确满足 handle 约束的修正；Soft 是软惩罚修正。已有产物还完成了全网格与移动区域分开的几何描述比较；按负责人决定，这些结果没有几何通过 / 失败结论。
- 2026-11-21 的显式 cat0 实验成功完成；12 个 handles 的 Hard 最大误差为 `1.78e-16`，低于 `1e-5`。这只是该物体、该条件、该实现路径的数值结果。
- TOSCA 动物网格样例 cat1 的原复现计划仍未完成。补充运行完成了科学计算并保存完整产物，Hard 最大误差为 `1.20e-15`；程序错误导致首次未能生成最终摘要，之后依据保存产物离线重建。因此它不能算原计划完成或未经修补的端到端成功。cat0 与 cat1 是不同物体 / 条件，不混作因果对照。
- 当前没有同一物体、同一 handles 下的多样形变证据；没有目标形变真值来判定 cat1 是否符合预期；当前结果仍在 NSDP 归一化坐标中。
- NSDP 权重和 TOSCA 样例只获准用于本项目内部非商业研究且不再分发。该授权不覆盖 DeepMetaHandles、ShapeNet 或 DeformingThings4D；不修改或复制 NSDP 权重。

## 需要负责人决定

1. 下一阶段优先哪个形变域和先验：动物域的 DeformingThings4D，还是类别形状的 DeepMetaHandles + ShapeNet？谁负责申请并确认对应数据、代码和权重的使用权限？
2. 下一阶段的 CNF application 目标采用哪条范围：先用现有固定基和硬约束求解器处理可采样先验，还是把可学习基函数及任务损失训练也列为当前交付目标？

已明确的部分无需重议：完整应用属于形变生成；第一阶段只验 handles 数值，几何结果作描述性记录；同条件多样生成是后续生成能力目标，而不是当前原型已经证明的性质。

## 公开参考

- CNF，NeurIPS 2023：[论文](https://proceedings.neurips.cc/paper_files/paper/2023/hash/47547ee84e3fbbcbbbbad7c1fd9a973b-Abstract-Conference.html)。
- NSDP，NeurIPS 2022：[论文](https://papers.neurips.cc/paper_files/paper/2022/file/6d09ef61aeb76be676b358f6f87b3484-Paper-Conference.pdf)。
- DeepMetaHandles，CVPR 2021：[论文](https://openaccess.thecvf.com/content/CVPR2021/papers/Liu_DeepMetaHandles_Learning_Deformation_Meta-Handles_of_3D_Meshes_With_Biharmonic_Coordinates_CVPR_2021_paper.pdf)、[作者代码与资源说明](https://github.com/Colin97/DeepMetaHandles)。
- Implicit-ARAP，NeurIPS 2025：[论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/b4c5bb69e44575cb70c8245b6e816b78-Abstract-Conference.html)。
- DeformingThings4D：[作者数据说明](https://github.com/rabbityl/DeformingThings4D)；ShapeNetCore：[数据访问与条款](https://huggingface.co/datasets/ShapeNet/ShapeNetCore)。
- SDFusion 补全代码：[公开项目提交](https://github.com/yuxuancongbot-maker/CNF-GEN/commit/e551b3515365784a14bb3ddb0bcf58379e6b76e3)。
