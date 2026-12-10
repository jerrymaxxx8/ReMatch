"""Structural inertia: amortized topology updates (Section 4.2 of the paper).

Nearby transformer blocks of a diffusion backbone prefer almost the same merge topology
(median Pearson correlation > 0.9 for blocks up to 4 apart on FLUX.1-dev). ReMatch therefore
computes the full relaxed matching only at *keyframe* blocks and lets the following blocks
reuse the cached topology, skipping similarity computation, sorting and partitioning.

Keyframes are scheduled with a counter over merge sites: a new topology is computed once
``interval`` sites have reused the cached one, and the counter is reset at the start of every
pipeline call so that each generation starts with a fresh keyframe.
"""

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import torch

from .matching import relaxed_cluster_map
from .merging import merge_tokens, unmerge_tokens
from .utils import fork_generator

TokenFn = Callable[[torch.Tensor], torch.Tensor]


def identity(x: torch.Tensor) -> torch.Tensor:
    return x


@dataclass
class ReMatchConfig:
    ratio: float            # r: fraction of tokens removed at a merge site
    passes: int             # M: number of relaxed matching passes
    interval: int           # k: blocks sharing one cached topology
    use_inertia: bool       # reuse topologies between keyframes
    use_rand: bool          # random (True) or fixed even/odd partitions
    merge_attn: bool        # merge around self-attention
    merge_mlp: bool         # merge around the feed-forward network (U-Net blocks only)
    max_downsample: int     # U-Net: only merge at layers downsampled at most this much
    is_unet: bool


@dataclass
class ReMatchState:
    """Runtime state shared by the pipeline, the backbone and every patched block."""

    config: ReMatchConfig
    counter: int = 0
    topology: Optional[Tuple[torch.Tensor, int]] = None
    generator: Optional[torch.Generator] = None
    latent_hw: Optional[Tuple[int, int]] = None
    hooks: List = field(default_factory=list)

    def __post_init__(self):
        self.begin_generation()

    def begin_generation(self) -> None:
        """Called at the start of each pipeline call: the next merge site is a keyframe."""
        self.counter = self.config.interval

    def _eligible(self, num_tokens: int) -> bool:
        if not self.config.is_unet or self.latent_hw is None:
            return True
        height, width = self.latent_hw
        downsample = int(math.ceil(math.sqrt((height * width) // num_tokens)))
        return downsample <= self.config.max_downsample

    def merge_fns(self, x: torch.Tensor, ratio: Optional[float] = None) -> Tuple[TokenFn, TokenFn]:
        """Return ``(merge, unmerge)`` for the tokens ``x`` ``[B, N, C]`` at one merge site.

        ``ratio`` overrides the global reduction ratio for this site (per-layer schedules).
        """
        cfg = self.config
        if not self._eligible(x.shape[1]):
            return identity, identity

        self.counter += 1  # every eligible site advances the schedule, even with ratio 0
        if self.generator is None:
            self.generator = fork_generator(x.device)
        elif self.generator.device != x.device:
            self.generator = fork_generator(x.device, fallback=self.generator)

        ratio = cfg.ratio if ratio is None else ratio
        if ratio == 0:
            return identity, identity

        reusable = self.topology is not None and self.topology[0].shape == x.shape[:2]
        if cfg.use_inertia and self.counter < cfg.interval and reusable:
            labels, num_clusters = self.topology            # inertial block: reuse
        else:                                               # keyframe block: recompute
            labels, num_clusters = relaxed_cluster_map(
                x, ratio, cfg.passes, randomized=cfg.use_rand, generator=self.generator)
            self.topology = (labels, num_clusters)
            self.counter = 0

        def merge(t: torch.Tensor) -> torch.Tensor:
            return merge_tokens(t, labels, num_clusters)

        def unmerge(t: torch.Tensor) -> torch.Tensor:
            return unmerge_tokens(t, labels)

        return merge, unmerge
