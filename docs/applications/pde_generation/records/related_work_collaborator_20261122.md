# 生成式 PDE 相关工作总结与设计指导

---

## 一、调研的 8 篇文章（分三类）

| 类别 | 论文 | 核心做法 |
|---|---|---|
| **① 物理约束生成**（最相关） | PBFM | 物理残差进训练 loss（软约束） |
| | PCFM | 推理时迭代 Gauss-Newton 投影（硬，非线性） |
| | HardFlow | 轨迹优化，终端硬约束 |
| **② 函数空间/几何生成** | FunDiff | 函数空间生成 + 稀疏重建 |
| | PointNetFlowMatching | 不规则几何上的流场 |
| **③ 扩散模型做流体** | DivFreeDiffusion | 自回归湍流预测（无散度） |
| | ObstacleFlowDiffusion | 绕流（几何条件） |
| | GuidingDiffusionSparseFlow | 稀疏观测重建（和我们任务最像） |

---

## 二、这些文章如何指导我们的设计

### 1. FM 框架直接照搬（PBFM / PCFM / HardFlow）

三篇的 FM 设置高度一致，我们直接采用：

| 设计 | 取值 | 来源 |
|---|---|---|
| 目标函数 | OT-CFM，v-prediction，L = ‖u_θ − (x₁−x₀)‖² | PBFM / PCFM / HardFlow |
| 采样 | Euler，50 步 | 主流 10–200 步 |
| σ_min | 0（物理任务约定） | PBFM |

### 2. 对比基线 = plain FM（每篇都有）

8 篇几乎每篇都拿 plain FM 当 baseline。所以我们把实验设计成：

> **Soft（plain 条件 FM）vs Hybrid（FM + CNF 投影）**——即"同 prior、同噪声、只差投影"的干净对照。

### 3. 数据 benchmark（没有统一标准，选最通用的）

调研发现没有统一生成 benchmark，最接近标准的是 Darcy + Kolmogorov，其次 Burgers。所以我们选：

> **PDEBench（公开标准数据集）的 Darcy + Burgers。**

### 4. 差异化定位：空白点（最关键）

调研明确指出一个空白：

> **没有任何工作用"基函数 × 系数 + 线性方程组闭式解"来做流体的硬约束。**

| | 他们 | 我们（CNF） |
|---|---|---|
| PBFM | 软 loss（近似，残差 ~0.6） | — |
| PCFM | 迭代 Gauss-Newton 投影（慢、非线性） | — |
| HardFlow | 轨迹优化 | — |
| **CNF** | — | 闭式解 c* = c + H†(b−Hc)，一次线性解，机器精度 1e-15 |

---

## 三、总结

> 调研给我们的定位是：FM 部分（OT-CFM + v-prediction + Euler）全部照搬主流；对比基线用 plain FM；数据用公开的 Darcy + Burgers；而我们的差异化落在"线性约束的闭式投影"这个没人占的空白点上——这正是 CNF 的核心卖点：比软约束精确、比迭代投影快。
