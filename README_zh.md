<div align="center">

<h1>ReMatch</h1>

<h3>Relaxed Bipartite Matching with Structural Inertia for Efficient Diffusion</h3>

<p>基于松弛二分匹配与结构惯性的高效扩散模型推理</p>

<p><b>KDD 2026</b> &nbsp;·&nbsp; 韩国济州岛</p>

<p>
  <a href="https://jerrymaxxx8.github.io/ReMatch/"><img src="https://img.shields.io/badge/Project-Page-0a7d5a?style=flat-square&logo=githubpages&logoColor=white" alt="Project Page"></a>
  <a href="https://crabwq.github.io/pdf/2026%20ReMatch.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b?style=flat-square&logo=adobeacrobatreader&logoColor=white" alt="Paper"></a>
  <a href="https://doi.org/10.1145/3770855.3817743"><img src="https://img.shields.io/badge/DOI-10.1145%2F3770855.3817743-1f6feb?style=flat-square" alt="DOI"></a>
  <img src="https://img.shields.io/badge/KDD-2026-0b5394?style=flat-square" alt="KDD 2026">
  <img src="https://img.shields.io/badge/Training--free-plug--and--play-6f42c1?style=flat-square" alt="Training-free">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square" alt="MIT License"></a>
  <br>
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.8-ee4c2c?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Diffusers-0.35-ffcc4d?style=flat-square&logo=huggingface&logoColor=black" alt="Diffusers">
  <a href="README.md"><img src="https://img.shields.io/badge/README-English-555555?style=flat-square" alt="English"></a>
</p>

<p>
  <a href="https://jerrymaxxx8.github.io/ReMatch/"><b>项目主页</b></a> &nbsp;|&nbsp;
  <a href="#方法"><b>方法</b></a> &nbsp;|&nbsp;
  <a href="#实验结果"><b>实验结果</b></a> &nbsp;|&nbsp;
  <a href="#安装"><b>安装</b></a> &nbsp;|&nbsp;
  <a href="#快速开始"><b>快速开始</b></a> &nbsp;|&nbsp;
  <a href="#复现-flux-基准测试"><b>基准测试</b></a> &nbsp;|&nbsp;
  <a href="#引用"><b>引用</b></a> &nbsp;|&nbsp;
  <a href="README.md"><b>English</b></a>
</p>

</div>

<p align="center">
  <img src="assets/overview.png" width="100%" alt="ReMatch 方法总览">
</p>
<p align="center"><sub><em>
ReMatch 方法总览。在关键帧块上，级联两次相互独立的二分划分，并合成为一个合并拓扑（核心思想 1）；后续的块直接复用这份缓存拓扑（核心思想 2）。紧凑的簇映射（cluster map）在块计算前合并图像 token，计算后再还原为原始 token 布局。文本 token 始终不参与合并。
</em></sub></p>

<p align="center">
  <b>ReMatch 缩小了单次二分匹配的"盲区"</b>：级联两次独立的随机划分，并让相邻的 Transformer 块共享同一份缓存的合并拓扑。无需任何训练，就能在 U-Net 和 DiT 扩散模型上取得更好的速度–质量权衡。
</p>

---

## 动态

- **[2026/12]** 代码发布：重写后的 `rematch` 包，支持 FLUX.1-dev 与 Stable Diffusion v1.5，并附带 FLUX 基准测试脚本。
- **[2026/08]** ReMatch 发表于 **KDD 2026**（韩国济州岛）。

## 亮点

<table>
<tr>
<td width="33%" valign="top">
<b>松弛匹配</b><br>
单次二分匹配无法合并落在同一集合里的两个 token。级联两次<i>相互独立</i>的随机划分，可以把期望候选召回率从 <b>50% 提升到 75%</b>。
</td>
<td width="33%" valign="top">
<b>结构惯性</b><br>
相邻 Transformer 块偏好的合并拓扑几乎相同：在 FLUX.1-dev 上，间隔不超过 4 个块时 Pearson ρ 的中位数大于 0.9。因此 ReMatch 每 <b>k = 4</b> 个块才重算一次拓扑，中间的块直接复用。
</td>
<td width="33%" valign="top">
<b>免训练，一行调用</b><br>
<code>rematch.apply_patch(pipe)</code> 原地修改 Diffusers 管线，<code>remove_patch</code> 可一键还原，全程不改动模型权重。支持 <b>SDv1.5</b> 的 U-Net 和 <b>FLUX.1-dev</b> 的 DiT。
</td>
</tr>
</table>

| 设置（数据来自论文） | 加速比 | 质量 |
| :-- | :-: | :-- |
| FLUX.1-dev，1024²，r = 0.40 | **1.218×**（18.36 s → 15.08 s） | COCO FID 28.77，在对比的各 token 削减方法中最优 |
| FLUX.1-dev，3072²，r = 0.70 | **1.572×** | CLIP 22.42 / IR −0.85（SiTo：20.17 / −1.38） |
| SDv1.5，512²，不开 SDPA，Config A | **1.202×** | FID 27.29，低于原始模型（27.89） |

---

## 动机：二分匹配的"盲区"

Token 合并方法（ToMe、ToMeSD）把相似的 token 取平均，从而缩短注意力序列。为了让合并在一步之内并行完成，它们把 token 分成**源集合 S** 和**目标集合 D**，每个源 token 只能并入某个目标 token。

这种划分带来了**连通性约束**：落在同一集合里的两个 token，无论多么相似，这一轮都不可能被合并。在均匀随机划分下，一对本应合并的 token 恰好分到两侧的概率只有 ¼ + ¼ = ½。也就是说，平均有**一半本应发生的合并对匹配器根本不可见**。论文把由此产生的误差称为**划分噪声（partition noise）**：本来连贯的区域，仅仅因为划分方式就被拆开了。步长采样、局部随机划分等启发式方法只是把盲区挪了位置，并没有消除它。

## 方法

ReMatch 保留了二分匹配的速度优势，但换了一种分配算力的方式：不再每个块都重建一次拓扑，而是**用更少的次数，算出更好的拓扑**。

### 1. 松弛二分匹配

1. **阶段 I：初始粗化。** 把 token 随机划分为 S₁ / D₁。每个源 token 按余弦相似度找到最相似的目标 token，得分最高的若干对按平均合并，得到残差集合 V′（更新后的目标 token 加上未被合并的源 token）。
2. **阶段 II：正交松弛。** 对 V′ 做一次**独立的**随机再划分 S₂ / D₂，然后再匹配一次。第一次被划分挡住的 token 对，此时有机会成为候选。
3. **拓扑合成。** `Compose(π₁, π₂)` 把第二轮匹配映射回原始 token。最终的合并方案由一张覆盖全部 N 个 token 的簇映射表示。

在相互独立的随机划分下，期望**候选召回率**（一对本应合并的 token 被暴露为合法候选的概率）为：

```math
\mathcal{R}_M = 1 - 2^{-M}
```

| 匹配轮数 M | 期望候选召回率 | 最大削减比例 r |
| :-: | :-: | :-: |
| 1（单次二分匹配） | 50% | 0.50 |
| **2（ReMatch 默认）** | **75%** | **0.75** |
| 3 | 87.5% | 0.875 |
| 4 | 93.75% | 0.9375 |

> [!NOTE]
> 候选召回率衡量的是哪些 token 对**可达**。这是合并质量好的必要条件，而非充分条件，因为最终选中哪些候选仍由匹配器决定。每多一轮带来的收益迅速递减，实践中 M = 2 的速度–质量权衡最好（表 5）。每轮最多移除当前一半的 token，所以 M 轮时削减比例 r 不能超过 1 − 2⁻ᴹ。

### 2. 结构惯性：摊销拓扑更新

<p align="center">
  <img src="assets/fig1_structural_inertia.png" width="72%" alt="结构惯性">
</p>
<p align="center"><sub><em>
图 1：FLUX.1-dev 上，相隔 Δℓ 个块的二分匹配矩阵之间的 Pearson 相关系数分布。Δℓ ≤ 4 时中位数 ρ 均大于 0.9，说明相邻块的合并拓扑很稳定。
</em></sub></p>

如果每个块都跑第二轮匹配，就会多花时间。ReMatch 利用结构惯性，采用周期为 k 的**关键帧调度**：

- **关键帧块：** 完整执行松弛匹配（阶段 I + II），并缓存合成后的拓扑 T★。
- **惯性块：** 跳过相似度计算、排序和划分，直接用 T★ 合并。

**为什么复用是安全的？** 误差有两种来源：

- **拓扑误差 γ。** 错误地合并了不同物体的 token，比如把"狗"的 token 和"背景"的 token 合并，两者都会被替换成 (x + z)/2。这是 O(1) 量级的偏差，会造成结构伪影和边界混叠。
- **度量误差 ε。** 使用 k 个块之前算出的拓扑，问题要小得多。扩散特征在相邻块之间变化很小，偏差只有 O(δ) 量级。

因此，ReMatch 把算力花在降低 γ 上（松弛匹配），而容忍 ε（摊销复用）。

<details>
<summary><b>算法 1</b>（点击展开）</summary>
<p align="center">
  <img src="assets/algorithm1.png" width="60%" alt="算法 1">
</p>
</details>

### 论文符号与代码参数对照

| 符号 | 含义 | `apply_patch` 参数（默认值） |
| :-: | :-- | :-- |
| r | 每个合并位置移除的 token 比例 | `ratio`（0.4） |
| M | 松弛匹配的轮数 | `passes`（2） |
| k | 共享同一份合并拓扑的块数 | `interval`（4） |

---

## 实验结果

延迟均在单张 **NVIDIA RTX A6000** 上测得，取 100 次运行的平均值。除特别说明外，FLUX.1-dev 在 1024 × 1024 分辨率下评测。以下图表均取自论文。

### FLUX.1-dev（DiT）

<p align="center">
  <img src="assets/table1_flux.png" width="100%" alt="表 1：FLUX.1-dev">
</p>
<p align="center"><sub><em>表 1：FLUX.1-dev 上各 token 削减方法的对比（COCO、ImageNet、Aesthetic-4K）。ToMA 按论文原样以灰色显示。</em></sub></p>

- **r = 0.40：** ReMatch 延迟最低（15.08 s，1.218×），COCO / ImageNet FID 也最优（28.77 / 36.50）。
- **r = 0.74：** SiTo 的 ImageNet FID 升到 61.61，而 ReMatch 保持在 45.68。
- **并非所有指标都最优。** 在 r = 0.40 时，ToMA（139.81）和 ToMeSD（140.61）的 Aesthetic-4K FID 低于 ReMatch（141.41）。

### Stable Diffusion v1.5（U-Net，512²，ImageNet）

<table>
<tr>
<td valign="top" width="50%">

**表 2：开启 SDPA**

| 配置 | 方法 | 耗时 (s) ↓ | 加速 ↑ | FID ↓ |
| :-: | :-- | :-: | :-: | :-: |
| – | SDv1.5 | 1.757 | – | 29.138 |
| A | ToMeSD | 1.594 | 1.102× | 29.119 |
| A | SiTo | 1.660 | 1.058× | 28.968 |
| A | **ReMatch** | **1.582** | **1.111×** | **28.839** |
| B | ToMeSD | 1.501 | 1.171× | 29.518 |
| B | SiTo | 1.584 | 1.109× | 29.119 |
| B | **ReMatch** | **1.468** | **1.197×** | **29.002** |

</td>
<td valign="top" width="50%">

**表 3：不开 SDPA**

| 配置 | 方法 | 耗时 (s) ↓ | 加速 ↑ | FID ↓ |
| :-: | :-- | :-: | :-: | :-: |
| – | SDv1.5 | 3.018 | – | 27.888 |
| A | ToMeSD | 2.580 | 1.170× | 28.057 |
| A | SiTo | 2.732 | 1.105× | 27.842 |
| A | **ReMatch** | **2.511** | **1.202×** | **27.289** |
| B | ToMeSD | 2.144 | 1.408× | 28.708 |
| B | SiTo | 2.195 | 1.375× | 29.877 |
| B | **ReMatch** | **2.103** | **1.435×** | **28.391** |
| C | ToMeSD | 2.048 | 1.474× | 29.563 |
| C | SiTo | 2.125 | 1.420× | 33.153 |
| C | **ReMatch** | **2.039** | **1.480×** | **29.549** |

</td>
</tr>
</table>

各配置是**等速**设置，即在延迟相当的前提下比较生成质量：

- **开启 SDPA** 时，Config A / B 中 ToMeSD / SiTo / ReMatch 的比例分别为 0.15 / 0.25 / 0.20 和 0.45 / 0.62 / 0.64。
- **不开 SDPA** 时，Config A / B / C 按相同顺序分别为 0.30 / 0.30 / 0.40、0.60 / 0.65 / 0.55 和 0.70 / 0.70 / 0.65。

不开 SDPA 时，ReMatch 在 Config A 下提速 1.20×，FID 还**低于原始模型**（27.29 vs. 27.89），论文将其解释为一种结构正则化效应。开启 SDPA 后，算法层面的加速空间变小，但 ReMatch 在两种配置下仍然领先。

### 高分辨率生成（2K–3K，DrawBench）

<p align="center">
  <img src="assets/table4_high_resolution.png" width="100%" alt="表 4：高分辨率生成">
</p>
<p align="center"><sub><em>表 4：FLUX.1-dev 借助 DyPE 位置外推，从 2048² 扩展到 3072²（DrawBench 提示词）。加速比相对于同分辨率下未加速的模型。</em></sub></p>

在 3072²、r = 0.7 时，SiTo 明显崩溃（CLIP 20.17，ImageReward −1.38）。ReMatch 的 CLIP 保持在 22.42，ImageReward 最高（−0.85），速度也高于 ToMeSD（1.572× vs. 1.520×）：ToMeSD 每次都要重建二分图，而 ReMatch 借助结构惯性，把匹配开销摊销到 k 个块上。

### 保真度–效率 Pareto 前沿

<p align="center">
  <img src="assets/fig2_pareto_frontier.png" width="100%" alt="Pareto 前沿">
</p>
<p align="center"><sub><em>图 2：横轴为加速比，纵轴为质量（(a)(b) 的 FID 轴已倒置），越靠右上越好。(a) SDv1.5，ImageNet，512²；(b) FLUX.1-dev，Aesthetic-4K，1024²；(c)–(e) FLUX.1-dev，DrawBench，2048²、3072 × 2048、3072²。</em></sub></p>

### 定性结果

<p align="center">
  <img src="assets/fig4_qualitative.jpg" width="100%" alt="定性对比">
</p>
<p align="center"><sub><em>图 4：FLUX.1-dev 上的视觉对比。注意现代建筑连续的线条，以及小耳廓狐的毛发纹理。</em></sub></p>

<table>
<tr>
<td width="50%" align="center" valign="top">
<img src="assets/fig5_high_resolution.jpg" width="100%" alt="高分辨率对比"><br>
<sub><em>图 5：r = 0.3 时，单个芭蕾舞者从 2048² 到 3072² 的生成结果。在 3072² 下，ToMeSD 和 SiTo 出现主体重复或多余肢体，ReMatch 始终只生成一个完整的舞者。</em></sub>
</td>
<td width="50%" align="center" valign="top">
<img src="assets/fig3_reduction_ratios.jpg" width="100%" alt="不同削减比例"><br>
<sub><em>图 3：ReMatch 在 10%–70% 削减比例下的结果，最左列为未加速的基线（0%）。</em></sub>
</td>
</tr>
</table>

### 消融与分析

**表 5：松弛匹配（M）与结构惯性（k）的联合消融。** FLUX.1-dev，COCO，r = 0.4。每格为 耗时 / FID，加粗为默认配置。

| M | k = 1 | k = 2 | k = 3 | k = 4 |
| :-: | :-: | :-: | :-: | :-: |
| 1 | 15.64 s / 32.20 | 15.39 s / 31.82 | 15.12 s / 31.07 | 15.12 s / 29.59 |
| 2 | 15.79 s / 28.71 | 15.52 s / 28.63 | 15.12 s / 28.81 | **15.12 s / 28.77** |
| 3 | 16.12 s / 28.95 | 15.71 s / 29.41 | 15.53 s / 28.74 | 15.31 s / 28.69 |
| 4 | 16.60 s / 28.88 | 16.27 s / 28.99 | 15.95 s / 29.06 | 15.83 s / 28.37 |

- **两个机制相互配合。** k = 4 时，M 从 1 增加到 2，耗时仍为 15.12 s，FID 从 29.59 降到 28.77。
- **继续增加轮数收益有限。** M = 4 的 FID 最低（28.37），但耗时升到 15.83 s。

<table>
<tr>
<td valign="top" width="34%">

**表 6：第二轮划分策略**<br><sub>FLUX.1-dev，COCO，r = 0.4</sub>

| 策略 | FID ↓ |
| :-- | :-: |
| 确定性网格平移 | 29.65 |
| 独立随机划分 | **28.77** |

</td>
<td valign="top" width="33%">

**表 7：与稀疏注意力结合**<br><sub>FLUX.1-dev，ImageNet</sub>

| 方法 | 耗时 (s) ↓ | FID ↓ |
| :-- | :-: | :-: |
| Baseline | 18.36 | 38.14 |
| SpargeAttention (top-k 0.5) | 15.97 | 38.34 |
| ReMatch (r = 0.4) | 15.08 | **36.50** |
| ReMatch + SpargeAttention | **14.58** | 38.28 |

</td>
<td valign="top" width="33%">

**表 8：与 K-Means 聚类对比**<br><sub>FLUX.1-dev，ImageNet，r = 0.6</sub>

| 方法 | 耗时 (s) ↓ | 加速 ↑ | FID ↓ |
| :-- | :-: | :-: | :-: |
| Baseline | 18.36 | 1.000× | **38.14** |
| K-Means (iter 5) | 13.90 | 1.321× | 41.85 |
| K-Means (iter 10) | 14.20 | 1.293× | 41.76 |
| ReMatch | **13.45** | **1.365×** | **38.71** |

</td>
</tr>
</table>

- **独立随机再划分**比确定性的网格平移更能暴露被挡住的 token 对。
- **Token 合并与稀疏注意力在速度上互补。** 两者叠加最快（14.58 s），FID 则是 ReMatch 单独使用时最好。
- **K-Means** 需要迭代更新，把 token 聚成 (1 − r)N 个中心。在该设置下，它比 ReMatch 更慢，FID 也更差。

---

## 安装

```bash
git clone https://github.com/jerrymaxxx8/ReMatch.git
cd ReMatch

conda env create -f environment.yml      # Python 3.9、PyTorch 2.8、Diffusers 0.35.2
conda activate rematch
pip install -e .
```

也可以使用 `pip install -r requirements.txt && pip install -e .`。

- `environment-full.yml` 和 `requirements-full.txt` 是实验环境的完整快照。
- 补丁中的 forward 代码对应 **Diffusers 0.35**，因此 `pyproject.toml` 固定了 `diffusers>=0.35,<0.36`。

> [!IMPORTANT]
> FLUX.1-dev 在 Hugging Face 上是受限模型：请先在[模型页面](https://huggingface.co/black-forest-labs/FLUX.1-dev)同意许可协议，再运行一次 `hf auth login` 登录。

## 快速开始

**FLUX.1-dev**（论文主设置）：

```python
import torch
from diffusers import FluxPipeline
import rematch

pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16).to("cuda")
rematch.apply_patch(pipe, ratio=0.4)          # 默认 M = 2 轮，k = 4

image = pipe("A high-quality photo of a corgi wearing sunglasses on a beach.",
             height=1024, width=1024, num_inference_steps=20, guidance_scale=3.5).images[0]
image.save("rematch_flux.png")

rematch.remove_patch(pipe)                    # 还原为原始管线
```

**Stable Diffusion v1.5：**

```python
import torch
from diffusers import StableDiffusionPipeline
import rematch

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16).to("cuda")
rematch.apply_patch(pipe, ratio=0.4)
image = pipe("A photo of a golden retriever sitting on green grass, sunny day.").images[0]
```

可直接运行的版本见 [`examples/`](examples)。

## API

### `rematch.apply_patch(pipe, ratio=0.4, passes=2, interval=4, **options)`

原地修改 Diffusers 管线，并返回该管线。

| 参数 | 默认值 | 说明 |
| :-- | :-: | :-- |
| `ratio` | `0.4` | 削减比例 r，即每个合并位置移除的 token 比例，不能超过 1 − 2⁻ᴹ（M = 2 时为 0.75） |
| `passes` | `2` | 松弛匹配轮数 M；`1` 即普通的单次二分匹配 |
| `interval` | `4` | 结构惯性间隔 k，即共享同一份拓扑的合并位置数 |
| `use_inertia` | `True` | 在关键帧之间复用拓扑；设为 `False` 则每个位置都重算 |
| `use_rand` | `True` | 使用随机划分；设为 `False` 则使用固定的奇偶划分 |
| `merge_attn` | `True` | 在自注意力前后合并 token；在 FLUX 上覆盖整个单流块 |
| `merge_mlp` | `False` | 仅 U-Net：额外在前馈网络前后合并 |
| `max_downsample` | `1` | 仅 U-Net：只在下采样倍数不超过该值的层合并（1 = 最高分辨率层） |
| `layer_ratios` | `None` | 可选的逐块比例，按模型顺序为每个被修改的块各给一个值 |
| `mlp_layer_ratios` | `None` | 可选的 `merge_mlp` 逐块比例 |
| `flux_skip_last` | `8` | 仅 FLUX：未给出 `layer_ratios` 时，最后这么多个单流块保留全部 token |

### `rematch.remove_patch(pipe)`

还原原始类并移除所有 hook。对未修改的管线调用时不做任何事。

### 底层组件

```python
import torch, rematch

x = torch.randn(1, 4096, 64)                                # [batch, tokens, channels]
labels, k = rematch.relaxed_cluster_map(x, ratio=0.4, passes=2)
merged = rematch.merge_tokens(x, labels, k)                 # [1, 2458, 64]
restored = rematch.unmerge_tokens(merged, labels)           # [1, 4096, 64]
```

`labels` 是形状为 `[B, N]` 的簇映射：token *i* 属于第 `labels[:, i]` 个簇。合并时对每个簇取均值，还原时把簇的值复制回它的每个成员。

## 实现说明

- **FLUX.1-dev**
  - 修改 38 个单流块（`FluxSingleTransformerBlock`），19 个双流块保持不变。
  - 默认前 30 个单流块做合并，最后 8 个保留全部 token。
  - 只合并图像 token，文本 token 原样通过。
  - 旋转位置编码（RoPE）用同一张簇映射合并，保证每个合并后的 token 位置一致。
  - 注意力分支和 MLP 分支都在缩短后的序列上计算。输出投影之后再还原，残差流始终保留全部 token。
  - 由于 RoPE 在整个 batch 内共享，FLUX 每次调用的 batch size 为 1。
- **Stable Diffusion v1.5**
  - 修改 `BasicTransformerBlock`，只在最高分辨率层（`max_downsample=1`）的自注意力（`attn1`）前后合并。
  - 交叉注意力始终看到全部 token。
- **关键帧调度**
  - 用一个计数器统计合并位置：缓存拓扑被复用满 `interval` 次后重新计算。每次调用管线时计数器都会重置。
  - 在 FLUX.1-dev 上，每个去噪步都从关键帧开始（第 0、4、…、28 个合并块）。
  - U-Net 每步只有少数几个合并位置，所以缓存的拓扑可能延续到下一个去噪步。
- **随机性**
  - 划分使用 ReMatch 自己的生成器，它在第一次合并时从 PyTorch 全局随机状态派生。
  - 若要让划分可复现，先调用 `torch.manual_seed(...)`，再调用 `apply_patch`。

本仓库是对该方法的整洁重写。与最初的研究版代码相比：

- 簇数改为解析计算，去掉了每次合并时的 GPU 同步。
- 比例超过可达上限时直接报错，不再静默截断。
- 对 SD3 等不支持的管线给出明确报错，不再静默不生效。
- token 数很少时不再导致匹配崩溃。

## 复现 FLUX 基准测试

`scripts/benchmark_flux.py` 为 COCO val2017 的每张图取最长的一条描述作为提示词，按图像 id 排序。随后生成图像，并把结果写入 `metrics.json`，内容包括单张延迟、显存峰值，以及可选的 FID（用 [clean-fid](https://github.com/GaParmar/clean-fid) 计算）。

**1. 下载 COCO val2017**（约 1 GB）：

```bash
mkdir -p coco && cd coco
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip
wget http://images.cocodataset.org/zips/val2017.zip
unzip -q annotations_trainval2017.zip    # -> annotations/captions_val2017.json
unzip -q val2017.zip                     # -> val2017/（5,000 张图，作为 FID 参考集）
cd ..
```

**2. 运行基准测试。** 脚本只从本地的 Hugging Face 缓存读取 FLUX.1-dev，默认不会自动下载。如果模型还没缓存过（例如还没跑过快速开始），第一次运行时需要加 `--allow-download`。

```bash
# 快速冒烟测试；模型未缓存时，--allow-download 会自动下载 FLUX.1-dev
NUM_SAMPLES=20 bash scripts/run_flux_main.sh --allow-download

# ReMatch（r = 0.4，M = 2，k = 4），并计算相对 COCO val2017 的 FID
bash scripts/run_flux_main.sh --fid-reference coco/val2017

# 未加速的基线
OUTPUT_DIR=outputs/flux_baseline bash scripts/run_flux_main.sh --disable-rematch --fid-reference coco/val2017
```

<details>
<summary><b>环境变量与选项</b></summary>

| 变量 | 默认值 | 含义 |
| :-- | :-- | :-- |
| `MODEL_NAME` | `black-forest-labs/FLUX.1-dev` | 模型 id 或本地路径 |
| `CAPTION_JSON` | `coco/annotations/captions_val2017.json` | COCO 描述文件 |
| `OUTPUT_DIR` | `outputs/flux_rematch` | 图像与 `metrics.json` 的输出目录 |
| `NUM_SAMPLES` | `5000` | 提示词数量 |
| `STEPS` / `GUIDANCE_SCALE` | `20` / `3.5` | 采样步数 / guidance scale |
| `RATIO` / `PASSES` / `INTERVAL` | `0.4` / `2` / `4` | r / M / k |
| `SEED` | `42` | 基础种子，第 *i* 张图使用 `SEED + i` |
| `HF_HOME` / `CUDA_VISIBLE_DEVICES` | Hugging Face 默认目录 / `0` | 模型缓存与登录凭证目录 / GPU 编号 |

其余参数会原样传给 `benchmark_flux.py`，例如 `--no-inertia`、`--dtype fp16`、`--allow-download`（允许 Diffusers 下载模型）、`--show-progress`。完整列表见 `python scripts/benchmark_flux.py -h`。
</details>

**复现说明：**

- 论文中的延迟在单张 NVIDIA RTX A6000 上测得，取 100 次运行的平均值。绝对耗时与 GPU、驱动和注意力后端都有关，建议比较同一台机器上测得的加速比。
- 高分辨率结果（表 4）使用 [DyPE](https://noamissachar.github.io/DyPE/) 做位置外推，提示词来自 DrawBench。DyPE 不包含在本仓库中。

## 仓库结构

```
ReMatch
├── rematch/
│   ├── matching.py        # 松弛二分匹配 -> 簇映射（4.1 节）
│   ├── merging.py         # 基于簇映射的合并 / 还原
│   ├── inertia.py         # 关键帧调度与拓扑缓存（4.2 节）
│   ├── patch/
│   │   ├── __init__.py    # apply_patch / remove_patch
│   │   ├── flux.py        # FLUX 单流块
│   │   └── unet.py        # U-Net BasicTransformerBlock
│   └── utils.py
├── examples/              # flux_minimal.py、sd15_minimal.py
├── scripts/               # benchmark_flux.py、run_flux_main.sh
├── assets/                # 本页使用的图片
├── environment.yml / requirements.txt            # 最小环境
└── environment-full.yml / requirements-full.txt  # 完整实验环境快照
```

## 常见问题

<details>
<summary><b>ReMatch 需要训练吗？会修改模型权重吗？</b></summary>

都不需要。ReMatch 只在推理时改变 token 的分组方式，`remove_patch` 可以还原原始管线。
</details>

<details>
<summary><b>这不就是把 ToMe 跑两遍吗？</b></summary>

不完全是。第二轮在合并后的残差集合上进行，使用的是<b>独立的</b>随机划分；两轮结果会合成为一个覆盖原始 token 的拓扑。借助结构惯性，这次匹配每 k 个块才执行一次。表 5 显示，k = 4 时第二轮没有带来额外耗时（M = 1 和 M = 2 都是 15.12 s）。
</details>

<details>
<summary><b>结构惯性就是跨时间步缓存吗？</b></summary>

不是。ReMatch 是在同一个去噪步内的<b>相邻块</b>之间复用拓扑（空间深度方向）；ToMA 等方法则是在<b>时间步</b>之间复用。在 FLUX.1-dev 上，每个去噪步都从新的关键帧开始。
</details>

<details>
<summary><b>为什么端到端加速比 token 削减比例看起来小很多？</b></summary>

只有被修改的块在更少的 token 上计算。双流块、最后 8 个单流块、文本编码器、VAE 解码以及匹配本身都没有变化。此外，SDPA 等高效注意力算子在低分辨率下已经让注意力很便宜，进一步压缩了收益（对比表 2 和表 3）。
</details>

<details>
<summary><b>比例该怎么选？</b></summary>

M = 2 时 r 不能超过 0.75。论文在 FLUX.1-dev 1024² 下使用 r = 0.40 / 0.60 / 0.74，在 2K–3K 下使用 0.3 / 0.5 / 0.7。比例越高越快，质量会逐渐下降（图 3）。
</details>

<details>
<summary><b>能和稀疏注意力一起用吗？</b></summary>

可以。两者从不同角度降低开销：一个减少 token 数，一个让注意力更稀疏。表 7 显示 ReMatch + SpargeAttention 是最快的组合。
</details>

<details>
<summary><b>支持哪些管线？</b></summary>

- 基于 `BasicTransformerBlock` 的 U-Net 管线（论文评测的是 SDv1.5）。
- FLUX 管线，通过其单流块实现。
- 使用其他 Transformer 块的管线（如 SD3）会直接报错，不会静默地不生效。
</details>

## 引用

如果 ReMatch 对你有帮助，欢迎引用：

```bibtex
@inproceedings{zhou2026rematch,
  title     = {Relaxed Bipartite Matching with Structural Inertia for Efficient Diffusion},
  author    = {Zhou, Qing and Gong, Xiyao and Wu, Weiming and Jia, Yuyu and Gao, Junyu and Wang, Qi},
  booktitle = {Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2},
  series    = {KDD '26},
  year      = {2026},
  location  = {Jeju Island, Republic of Korea},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  doi       = {10.1145/3770855.3817743}
}
```

## 许可证

- 代码以 [MIT License](LICENSE) 发布。
- `rematch/patch/flux.py` 与 `rematch/patch/unet.py` 改编自 [Diffusers](https://github.com/huggingface/diffusers) 的 forward 代码（Apache-2.0），文件内已注明。
- `assets/` 中的图表取自论文，论文以 CC BY 4.0 发布。`assets/overview.png` 取自 KDD 2026 海报。

## 致谢

- ReMatch 建立在 [ToMe](https://github.com/facebookresearch/ToMe) 和 [ToMeSD](https://github.com/dbolya/tomesd) 的基础上。
- 实验中对比了 [SiTo](https://github.com/YuweiZhang2002/SiTo) 和 ToMA。
- 高分辨率生成使用了 [DyPE](https://noamissachar.github.io/DyPE/)，表 7 使用了 [SpargeAttention](https://github.com/thu-ml/SpargeAttn)。
- 实现基于 [Diffusers](https://github.com/huggingface/diffusers)，评测模型为 [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) 和 Stable Diffusion v1.5。
- 本工作得到国家自然科学基金（62471394、62306241、62576284）资助。
