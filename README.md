<div align="center">

<h1>ReMatch</h1>

<h3>Relaxed Bipartite Matching with Structural Inertia for Efficient Diffusion</h3>

<p><b>KDD 2026</b> &nbsp;·&nbsp; Jeju Island, Republic of Korea</p>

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
  <a href="README_zh.md"><img src="https://img.shields.io/badge/README-%E4%B8%AD%E6%96%87-c0392b?style=flat-square" alt="中文"></a>
</p>

<p>
  <a href="https://jerrymaxxx8.github.io/ReMatch/"><b>Project Page</b></a> &nbsp;|&nbsp;
  <a href="#method"><b>Method</b></a> &nbsp;|&nbsp;
  <a href="#results"><b>Results</b></a> &nbsp;|&nbsp;
  <a href="#installation"><b>Installation</b></a> &nbsp;|&nbsp;
  <a href="#quick-start"><b>Quick Start</b></a> &nbsp;|&nbsp;
  <a href="#reproducing-the-flux-benchmark"><b>Benchmark</b></a> &nbsp;|&nbsp;
  <a href="#citation"><b>Citation</b></a> &nbsp;|&nbsp;
  <a href="README_zh.md"><b>中文</b></a>
</p>

</div>

<p align="center">
  <img src="assets/overview.png" width="100%" alt="ReMatch overview">
</p>
<p align="center"><sub><em>
Overview of ReMatch. At keyframe blocks, two independent bipartite partitions are cascaded and composed into one merge topology (Key Idea 1). The following blocks reuse this cached topology (Key Idea 2). A compact cluster map merges the image tokens before the block computation and restores the original token layout afterwards. Text tokens are never merged.
</em></sub></p>

<p align="center">
  <b>ReMatch shrinks the blind spot of single-pass bipartite token merging.</b> Two independent random partitions are cascaded, and nearby transformer blocks share one cached merge topology. The result is a better speed–fidelity trade-off on U-Net and DiT diffusion models, with no training required.
</p>

---

## News

- **[2026/12]** Code released: a clean, rewritten `rematch` package with FLUX.1-dev and Stable Diffusion v1.5 support, plus the FLUX benchmark script.
- **[2026/08]** ReMatch is published at **KDD 2026** (Jeju Island, Republic of Korea).

## Highlights

<table>
<tr>
<td width="33%" valign="top">
<b>Relaxed matching</b><br>
Single-pass bipartite matching cannot merge two tokens that land in the same set. Cascading two <i>independent</i> random partitions raises the expected candidate recall from <b>50% to 75%</b>.
</td>
<td width="33%" valign="top">
<b>Structural inertia</b><br>
Nearby transformer blocks prefer almost the same merge topology (median Pearson ρ &gt; 0.9 for blocks up to 4 apart on FLUX.1-dev). ReMatch computes the topology once every <b>k = 4</b> blocks and reuses it in between.
</td>
<td width="33%" valign="top">
<b>Training-free, one call</b><br>
<code>rematch.apply_patch(pipe)</code> patches a Diffusers pipeline in place, and <code>remove_patch</code> undoes it. Model weights are never touched. Works on the U-Net of <b>SDv1.5</b> and the DiT of <b>FLUX.1-dev</b>.
</td>
</tr>
</table>

| Setting (from the paper) | Speed-up | Quality |
| :-- | :-: | :-- |
| FLUX.1-dev, 1024², r = 0.40 | **1.218×** (18.36 s → 15.08 s) | COCO FID 28.77, the best among the compared reduction methods |
| FLUX.1-dev, 3072², r = 0.70 | **1.572×** | CLIP 22.42 / IR −0.85 (SiTo: 20.17 / −1.38) |
| SDv1.5, 512², w/o SDPA, Config A | **1.202×** | FID 27.29, lower than the unaccelerated model (27.89) |

---

## Motivation: the blind spot of bipartite matching

Token merging (ToMe, ToMeSD) shortens the attention sequence by averaging similar tokens. To keep this a single parallel step, it splits the tokens into a **source set S** and a **destination set D**, and lets each source token merge only into a destination token.

This split creates a **connectivity constraint**. Two tokens that fall into the same set can never be merged in that pass, however similar they are. Under a uniform random split, a desirable pair ends up on opposite sides with probability ¼ + ¼ = ½. So, in expectation, **half of all desirable merges are invisible to the matcher**. The paper calls the resulting errors **partition noise**: coherent regions are separated only because of how the tokens were split. Strided or local-random partitions move these blind spots around, but they do not remove them.

## Method

ReMatch keeps the speed of bipartite matching but spends its budget differently. Rather than rebuilding a topology at every block, it builds a **better topology less often**.

### 1. Relaxed bipartite matching

1. **Phase I: initial coarsening.** Randomly partition the tokens into S₁ / D₁. Each source token finds its most similar destination by cosine similarity, and the best-scoring pairs are merged by averaging. This yields a residual set V′, made of the updated destinations plus the surviving sources.
2. **Phase II: orthogonal relaxation.** Re-partition V′ with an **independent** random split S₂ / D₂ and match again. Pairs that the first split blocked can now become candidates.
3. **Topology composition.** `Compose(π₁, π₂)` maps the second-pass matching back to the original tokens. The final merge is described by a single cluster map over all N tokens.

Under independent random partitions, the expected **candidate recall** (the probability that a desirable pair is exposed as a valid candidate) is

```math
\mathcal{R}_M = 1 - 2^{-M}
```

| Passes M | Expected candidate recall | Maximum reduction ratio r |
| :-: | :-: | :-: |
| 1 (single-pass bipartite) | 50% | 0.50 |
| **2 (ReMatch default)** | **75%** | **0.75** |
| 3 | 87.5% | 0.875 |
| 4 | 93.75% | 0.9375 |

> [!NOTE]
> Candidate recall measures which pairs are **reachable**. This is a necessary but not sufficient condition for a good merge, because the matcher still decides which exposed candidates are selected. The gain per extra pass shrinks quickly. M = 2 gives the best speed–fidelity trade-off in practice (Table 5). Each pass removes at most half of its tokens, so with M passes the reduction ratio r is at most 1 − 2⁻ᴹ.

### 2. Structural inertia: amortized topology updates

<p align="center">
  <img src="assets/fig1_structural_inertia.png" width="72%" alt="Structural inertia">
</p>
<p align="center"><sub><em>
Figure 1. Pearson correlation between the bipartite matching matrices of blocks Δℓ apart on FLUX.1-dev. The median ρ stays above 0.9 for Δℓ ≤ 4, so merge topologies are stable across nearby blocks.
</em></sub></p>

A second pass would cost extra time if it ran at every block. ReMatch exploits structural inertia with a **keyframe schedule** of period k:

- **Keyframe block:** run the full relaxed matching (Phase I + II) and cache the composed topology T★.
- **Inertial block:** skip similarity computation, sorting and partitioning, and merge with T★ directly.

**Why reuse is safe.** Two kinds of error can arise:

- **Topological error γ.** Merging tokens from different objects, for example a "dog" token with a "background" token, replaces both with (x + z)/2. This is an O(1) deviation that produces structural artifacts and boundary aliasing.
- **Metric error ε.** Using a topology computed k blocks earlier is a smaller problem. Diffusion features drift little between nearby blocks, so the deviation is only O(δ).

ReMatch therefore spends its compute on reducing γ (relaxed matching) and tolerates ε (amortization).

<details>
<summary><b>Algorithm 1</b> (click to expand)</summary>
<p align="center">
  <img src="assets/algorithm1.png" width="60%" alt="Algorithm 1">
</p>
</details>

### Paper symbols and code arguments

| Symbol | Meaning | `apply_patch` argument (default) |
| :-: | :-- | :-- |
| r | fraction of tokens removed at a merge site | `ratio` (0.4) |
| M | number of relaxed matching passes | `passes` (2) |
| k | number of blocks sharing one merge topology | `interval` (4) |

---

## Results

Latencies were measured on a single **NVIDIA RTX A6000** and averaged over 100 runs. FLUX.1-dev is evaluated at 1024 × 1024 unless otherwise noted. All tables and figures below are taken from the paper.

### FLUX.1-dev (DiT)

<p align="center">
  <img src="assets/table1_flux.png" width="100%" alt="Table 1: FLUX.1-dev">
</p>
<p align="center"><sub><em>Table 1. Token reduction methods on FLUX.1-dev (COCO, ImageNet, Aesthetic-4K). ToMA rows are greyed out as in the paper.</em></sub></p>

- **r = 0.40:** ReMatch has the lowest latency (15.08 s, 1.218×) and the best COCO / ImageNet FID (28.77 / 36.50).
- **r = 0.74:** SiTo's ImageNet FID rises to 61.61, while ReMatch stays at 45.68.
- **Not every metric is best.** At r = 0.40, ToMA (139.81) and ToMeSD (140.61) have a lower Aesthetic-4K FID than ReMatch (141.41).

### Stable Diffusion v1.5 (U-Net, 512², ImageNet)

<table>
<tr>
<td valign="top" width="50%">

**Table 2. With SDPA**

| Config | Method | Time (s) ↓ | Speed ↑ | FID ↓ |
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

**Table 3. Without SDPA**

| Config | Method | Time (s) ↓ | Speed ↑ | FID ↓ |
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

Configs are **iso-speed** settings: quality is compared at matched latency.

- **With SDPA**, Configs A / B use r = 0.15 / 0.25 / 0.20 and 0.45 / 0.62 / 0.64 for ToMeSD / SiTo / ReMatch.
- **Without SDPA**, Configs A / B / C use 0.30 / 0.30 / 0.40, 0.60 / 0.65 / 0.55 and 0.70 / 0.70 / 0.65, in the same order.

Without SDPA, ReMatch in Config A is 1.20× faster and has a **lower FID than the original model** (27.29 vs. 27.89). The paper reads this as a form of structural regularization. SDPA leaves less room for algorithmic speed-ups, but ReMatch still leads in both configurations.

### High-resolution generation (2K–3K, DrawBench)

<p align="center">
  <img src="assets/table4_high_resolution.png" width="100%" alt="Table 4: high-resolution generation">
</p>
<p align="center"><sub><em>Table 4. FLUX.1-dev with DyPE position extrapolation from 2048² to 3072² (DrawBench prompts). Speed is relative to the unaccelerated model at the same resolution.</em></sub></p>

At 3072² and r = 0.7, SiTo breaks down (CLIP 20.17, ImageReward −1.38). ReMatch keeps CLIP at 22.42 and has the highest ImageReward (−0.85). It is also faster than ToMeSD (1.572× vs. 1.520×). ToMeSD rebuilds its bipartite graph every time, whereas ReMatch amortizes the matching cost over k blocks through structural inertia.

### Fidelity–efficiency Pareto frontier

<p align="center">
  <img src="assets/fig2_pareto_frontier.png" width="100%" alt="Pareto frontier">
</p>
<p align="center"><sub><em>Figure 2. Speed-up (x-axis) vs. quality (y-axis; the FID axes in (a) and (b) are inverted), so curves closer to the top-right are better. (a) SDv1.5 on ImageNet, 512². (b) FLUX.1-dev on Aesthetic-4K, 1024². (c)–(e) FLUX.1-dev on DrawBench at 2048², 3072 × 2048 and 3072².</em></sub></p>

### Qualitative results

<p align="center">
  <img src="assets/fig4_qualitative.jpg" width="100%" alt="Qualitative comparison">
</p>
<p align="center"><sub><em>Figure 4. Visual comparison on FLUX.1-dev. Note the continuous architectural lines of the modern building and the fur texture of the baby fennec.</em></sub></p>

<table>
<tr>
<td width="50%" align="center" valign="top">
<img src="assets/fig5_high_resolution.jpg" width="100%" alt="High-resolution comparison"><br>
<sub><em>Figure 5. A single ballerina from 2048² to 3072² at r = 0.3. At 3072², ToMeSD and SiTo duplicate the subject or add limbs. ReMatch keeps one coherent dancer.</em></sub>
</td>
<td width="50%" align="center" valign="top">
<img src="assets/fig3_reduction_ratios.jpg" width="100%" alt="Reduction ratios"><br>
<sub><em>Figure 3. ReMatch at reduction ratios from 10% to 70%, next to the unaccelerated baseline (0%).</em></sub>
</td>
</tr>
</table>

### Ablations and analyses

**Table 5. Joint ablation of relaxed matching (M) and structural inertia (k).** FLUX.1-dev, COCO, r = 0.4. Each cell is time / FID. Bold marks the default configuration.

| M | k = 1 | k = 2 | k = 3 | k = 4 |
| :-: | :-: | :-: | :-: | :-: |
| 1 | 15.64 s / 32.20 | 15.39 s / 31.82 | 15.12 s / 31.07 | 15.12 s / 29.59 |
| 2 | 15.79 s / 28.71 | 15.52 s / 28.63 | 15.12 s / 28.81 | **15.12 s / 28.77** |
| 3 | 16.12 s / 28.95 | 15.71 s / 29.41 | 15.53 s / 28.74 | 15.31 s / 28.69 |
| 4 | 16.60 s / 28.88 | 16.27 s / 28.99 | 15.95 s / 29.06 | 15.83 s / 28.37 |

- **The two mechanisms work together.** At k = 4, going from M = 1 to M = 2 keeps the time at 15.12 s while FID drops from 29.59 to 28.77.
- **More passes help little.** M = 4 reaches the lowest FID (28.37) but takes 15.83 s.

<table>
<tr>
<td valign="top" width="34%">

**Table 6. Second-pass partition**<br><sub>FLUX.1-dev, COCO, r = 0.4</sub>

| Strategy | FID ↓ |
| :-- | :-: |
| Deterministic grid-shift | 29.65 |
| Independent random | **28.77** |

</td>
<td valign="top" width="33%">

**Table 7. With sparse attention**<br><sub>FLUX.1-dev, ImageNet</sub>

| Method | Time (s) ↓ | FID ↓ |
| :-- | :-: | :-: |
| Baseline | 18.36 | 38.14 |
| SpargeAttention (top-k 0.5) | 15.97 | 38.34 |
| ReMatch (r = 0.4) | 15.08 | **36.50** |
| ReMatch + SpargeAttention | **14.58** | 38.28 |

</td>
<td valign="top" width="33%">

**Table 8. vs. K-Means clustering**<br><sub>FLUX.1-dev, ImageNet, r = 0.6</sub>

| Method | Time (s) ↓ | Speed ↑ | FID ↓ |
| :-- | :-: | :-: | :-: |
| Baseline | 18.36 | 1.000× | **38.14** |
| K-Means (iter 5) | 13.90 | 1.321× | 41.85 |
| K-Means (iter 10) | 14.20 | 1.293× | 41.76 |
| ReMatch | **13.45** | **1.365×** | **38.71** |

</td>
</tr>
</table>

- **Independent random re-partitioning** exposes blocked pairs better than a deterministic grid shift.
- **Token merging and sparse attention are complementary in speed.** Combined, they are the fastest (14.58 s). ReMatch alone has the best FID.
- **K-Means** clusters tokens into (1 − r)N centroids with iterative updates. In this setting it is both slower and worse in FID than ReMatch.

---

## Installation

```bash
git clone https://github.com/jerrymaxxx8/ReMatch.git
cd ReMatch

conda env create -f environment.yml      # Python 3.9, PyTorch 2.8, Diffusers 0.35.2
conda activate rematch
pip install -e .
```

`pip install -r requirements.txt && pip install -e .` works as well.

- `environment-full.yml` and `requirements-full.txt` are a complete snapshot of the experiment environment.
- The patched blocks follow the forward code of **Diffusers 0.35**, so `pyproject.toml` pins `diffusers>=0.35,<0.36`.

> [!IMPORTANT]
> FLUX.1-dev is a gated model on Hugging Face. Accept its license on the [model page](https://huggingface.co/black-forest-labs/FLUX.1-dev), then log in once with `hf auth login`.

## Quick Start

**FLUX.1-dev**, the main setting of the paper:

```python
import torch
from diffusers import FluxPipeline
import rematch

pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16).to("cuda")
rematch.apply_patch(pipe, ratio=0.4)          # M = 2 passes, k = 4 by default

image = pipe("A high-quality photo of a corgi wearing sunglasses on a beach.",
             height=1024, width=1024, num_inference_steps=20, guidance_scale=3.5).images[0]
image.save("rematch_flux.png")

rematch.remove_patch(pipe)                    # back to the original pipeline
```

**Stable Diffusion v1.5:**

```python
import torch
from diffusers import StableDiffusionPipeline
import rematch

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16).to("cuda")
rematch.apply_patch(pipe, ratio=0.4)
image = pipe("A photo of a golden retriever sitting on green grass, sunny day.").images[0]
```

Runnable versions are in [`examples/`](examples).

## API

### `rematch.apply_patch(pipe, ratio=0.4, passes=2, interval=4, **options)`

Patches a Diffusers pipeline in place and returns it.

| Argument | Default | Description |
| :-- | :-: | :-- |
| `ratio` | `0.4` | Reduction ratio r: the fraction of tokens removed at each merge site. Must be at most 1 − 2⁻ᴹ (0.75 for M = 2). |
| `passes` | `2` | Relaxed matching passes M. `1` is plain single-pass bipartite matching. |
| `interval` | `4` | Structural inertia interval k: the number of merge sites that share one topology. |
| `use_inertia` | `True` | Reuse topologies between keyframes. `False` recomputes the topology at every site. |
| `use_rand` | `True` | Random partitions. `False` uses a fixed even/odd split. |
| `merge_attn` | `True` | Merge tokens around self-attention. On FLUX this covers the whole single-stream block. |
| `merge_mlp` | `False` | U-Net only: also merge around the feed-forward network. |
| `max_downsample` | `1` | U-Net only: merge only in layers downsampled at most this much (1 = highest resolution). |
| `layer_ratios` | `None` | Optional per-block ratios, one per patched block in model order. |
| `mlp_layer_ratios` | `None` | Optional per-block ratios for `merge_mlp`. |
| `flux_skip_last` | `8` | FLUX only: the last single-stream blocks that keep every token when `layer_ratios` is not given. |

### `rematch.remove_patch(pipe)`

Restores the original classes and removes all hooks. Calling it on an unpatched pipeline does nothing.

### Low-level building blocks

```python
import torch, rematch

x = torch.randn(1, 4096, 64)                                # [batch, tokens, channels]
labels, k = rematch.relaxed_cluster_map(x, ratio=0.4, passes=2)
merged = rematch.merge_tokens(x, labels, k)                 # [1, 2458, 64]
restored = rematch.unmerge_tokens(merged, labels)           # [1, 4096, 64]
```

`labels` is a cluster map of shape `[B, N]`: token *i* belongs to cluster `labels[:, i]`. Merging takes the mean over each cluster, and unmerging copies each cluster's value back to its members.

## How ReMatch is applied

- **FLUX.1-dev.**
  - ReMatch patches the 38 single-stream blocks (`FluxSingleTransformerBlock`). The 19 double-stream blocks are unchanged.
  - By default the first 30 single-stream blocks merge and the last 8 keep every token.
  - Only image tokens are merged. The text tokens pass through unchanged.
  - The rotary position embeddings are merged with the same cluster map, so every merged token keeps a consistent position.
  - Attention and the MLP branch both run on the shortened sequence. Tokens are unmerged after the output projection, so the residual stream always keeps every token.
  - FLUX runs with batch size 1 per call, because the rotary embedding is shared across the batch.
- **Stable Diffusion v1.5.**
  - ReMatch patches `BasicTransformerBlock` and merges around self-attention (`attn1`) in the highest-resolution layers only (`max_downsample=1`).
  - Cross-attention always sees every token.
- **Keyframe schedule.**
  - A counter over merge sites triggers a new topology once `interval` sites have reused the cached one. The counter is reset at the start of every pipeline call.
  - On FLUX.1-dev, every denoising step starts with a keyframe (merged blocks 0, 4, …, 28).
  - On the U-Net there are only a few merge sites per step, so a cached topology can carry over to the next denoising step.
- **Randomness.** Partitions are drawn from ReMatch's own generator, forked from PyTorch's global RNG state the first time it merges. Call `torch.manual_seed(...)` and then `apply_patch` to make the partitions repeatable.

This repository is a clean rewrite of the method. Compared with the first research release:

- The analytic cluster count avoids a GPU sync at every merge.
- Ratios above the reachable maximum raise an error instead of being silently capped.
- Unsupported pipelines, such as SD3, are rejected with a clear message instead of being left unpatched.
- Very small token counts no longer crash the matcher.

## Reproducing the FLUX benchmark

`scripts/benchmark_flux.py` builds one prompt per COCO val2017 image: the image's longest caption, in image-id order. It then generates images and writes `metrics.json`, which contains the per-image latency, the peak GPU memory and, optionally, the FID computed with [clean-fid](https://github.com/GaParmar/clean-fid).

**1. Download COCO val2017** (about 1 GB):

```bash
mkdir -p coco && cd coco
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip
wget http://images.cocodataset.org/zips/val2017.zip
unzip -q annotations_trainval2017.zip    # -> annotations/captions_val2017.json
unzip -q val2017.zip                     # -> val2017/ (5,000 images, the FID reference)
cd ..
```

**2. Run the benchmark.** The script only loads FLUX.1-dev from the local Hugging Face cache and downloads nothing unless asked. If the model is not cached yet (for example, by running the Quick Start), add `--allow-download` on the first run.

```bash
# Quick smoke test; --allow-download fetches FLUX.1-dev if it is not cached yet
NUM_SAMPLES=20 bash scripts/run_flux_main.sh --allow-download

# ReMatch (r = 0.4, M = 2, k = 4) with FID against COCO val2017
bash scripts/run_flux_main.sh --fid-reference coco/val2017

# Unaccelerated baseline
OUTPUT_DIR=outputs/flux_baseline bash scripts/run_flux_main.sh --disable-rematch --fid-reference coco/val2017
```

<details>
<summary><b>Environment variables and options</b></summary>

| Variable | Default | Meaning |
| :-- | :-- | :-- |
| `MODEL_NAME` | `black-forest-labs/FLUX.1-dev` | Model id or local path |
| `CAPTION_JSON` | `coco/annotations/captions_val2017.json` | COCO caption file |
| `OUTPUT_DIR` | `outputs/flux_rematch` | Images and `metrics.json` |
| `NUM_SAMPLES` | `5000` | Number of prompts |
| `STEPS` / `GUIDANCE_SCALE` | `20` / `3.5` | Sampling steps / guidance scale |
| `RATIO` / `PASSES` / `INTERVAL` | `0.4` / `2` / `4` | r / M / k |
| `SEED` | `42` | Base seed. Image *i* uses `SEED + i`. |
| `HF_HOME` / `CUDA_VISIBLE_DEVICES` | Hugging Face default / `0` | Model cache and login token / GPU |

Further flags are passed through to `benchmark_flux.py`, for example `--no-inertia`, `--dtype fp16`, `--allow-download` (let Diffusers download the model) or `--show-progress`. Run `python scripts/benchmark_flux.py -h` for the full list.
</details>

**Notes on reproduction.**

- The latencies in the paper come from a single NVIDIA RTX A6000, averaged over 100 runs. Absolute times depend on the GPU, the drivers and the attention backend, so compare speed-ups measured on the same machine.
- The high-resolution results (Table 4) use [DyPE](https://noamissachar.github.io/DyPE/) for position extrapolation, with DrawBench prompts. DyPE is not part of this repository.

## Repository structure

```
ReMatch
├── rematch/
│   ├── matching.py        # relaxed bipartite matching -> cluster map (Sec. 4.1)
│   ├── merging.py         # merge / unmerge with a cluster map
│   ├── inertia.py         # keyframe schedule and topology cache (Sec. 4.2)
│   ├── patch/
│   │   ├── __init__.py    # apply_patch / remove_patch
│   │   ├── flux.py        # FLUX single-stream block
│   │   └── unet.py        # U-Net BasicTransformerBlock
│   └── utils.py
├── examples/              # flux_minimal.py, sd15_minimal.py
├── scripts/               # benchmark_flux.py, run_flux_main.sh
├── assets/                # figures for this page
├── environment.yml / requirements.txt            # minimal environment
└── environment-full.yml / requirements-full.txt  # full experiment snapshot
```

## FAQ

<details>
<summary><b>Does ReMatch need training or change the model weights?</b></summary>

No. ReMatch only changes how tokens are grouped at inference time, and `remove_patch` restores the original pipeline.
</details>

<details>
<summary><b>Isn't this just running ToMe twice?</b></summary>

Not quite. The second pass runs on the merged residual set with an <b>independent</b> random partition, and the two passes are composed into one topology over the original tokens. Because of structural inertia, this matching runs only once every k blocks. Table 5 shows that at k = 4 the second pass costs no extra time (15.12 s for both M = 1 and M = 2).
</details>

<details>
<summary><b>Is structural inertia the same as caching across timesteps?</b></summary>

No. ReMatch reuses a topology across <b>nearby blocks</b> within a denoising step (spatial depth). Methods such as ToMA instead reuse patterns across <b>timesteps</b>. On FLUX.1-dev, every denoising step starts with a fresh keyframe.
</details>

<details>
<summary><b>Why is the end-to-end speed-up smaller than the token reduction suggests?</b></summary>

Only the patched blocks run on fewer tokens. The double-stream blocks, the last 8 single-stream blocks, the text encoders, VAE decoding and the matching itself are unchanged. Fast attention kernels such as SDPA also make attention cheap at low resolution, which narrows the gains (compare Tables 2 and 3).
</details>

<details>
<summary><b>How should I choose the ratio?</b></summary>

With M = 2, r must be at most 0.75. The paper uses r = 0.40 / 0.60 / 0.74 on FLUX.1-dev at 1024², and 0.3 / 0.5 / 0.7 from 2K to 3K. Higher ratios are faster, and quality degrades gradually (Figure 3).
</details>

<details>
<summary><b>Can I combine ReMatch with sparse attention?</b></summary>

Yes. They reduce cost in different ways: fewer tokens versus sparser attention. Table 7 shows that ReMatch + SpargeAttention is the fastest configuration.
</details>

<details>
<summary><b>Which pipelines are supported?</b></summary>

- U-Net pipelines built on `BasicTransformerBlock` are supported. The paper evaluates SDv1.5.
- FLUX pipelines are supported through their single-stream blocks.
- Pipelines with other transformer blocks, such as SD3, are rejected with an error instead of being silently left unpatched.
</details>

## Citation

If you find ReMatch useful, please cite:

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

## License

- The code is released under the [MIT License](LICENSE).
- `rematch/patch/flux.py` and `rematch/patch/unet.py` adapt forward code from [Diffusers](https://github.com/huggingface/diffusers) (Apache-2.0), as noted in those files.
- The figures and tables in `assets/` are reproduced from the paper, which is published under CC BY 4.0. `assets/overview.png` is from the KDD 2026 poster.

## Acknowledgements

- ReMatch builds on [ToMe](https://github.com/facebookresearch/ToMe) and [ToMeSD](https://github.com/dbolya/tomesd).
- It is compared with [SiTo](https://github.com/YuweiZhang2002/SiTo) and ToMA.
- High-resolution generation uses [DyPE](https://noamissachar.github.io/DyPE/), and Table 7 uses [SpargeAttention](https://github.com/thu-ml/SpargeAttn).
- The implementation is built on [Diffusers](https://github.com/huggingface/diffusers) and evaluated on [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) and Stable Diffusion v1.5.
- This work was supported by the National Natural Science Foundation of China under Grants 62471394, 62306241 and 62576284.
