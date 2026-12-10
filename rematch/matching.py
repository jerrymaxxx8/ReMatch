"""Relaxed bipartite matching (Section 4.1 of the paper).

Single-pass bipartite matching splits the N tokens into a source set and a destination set
and lets every source token merge into its most similar destination. Two tokens that land
in the same set can never be merged in that pass (the *connectivity constraint*), so under a
uniform random split only half of all desirable token pairs are even visible to the matcher.

ReMatch cascades ``M`` passes with *independent* random partitions: tokens blocked by the
first split get a fresh chance in the second one, raising the expected candidate recall to
``1 - 2^-M`` (0.75 for the default ``M = 2``). The per-pass cluster maps are composed into a
single topology over the original tokens.
"""

import math
from typing import Optional, Tuple

import torch

from .merging import merge_tokens


def candidate_recall(passes: int) -> float:
    """Expected fraction of desirable pairs exposed by ``passes`` independent random splits."""
    return 1.0 - 0.5 ** passes


def max_ratio(passes: int) -> float:
    """Largest reachable reduction ratio: each pass can remove at most half of its tokens."""
    return 1.0 - 0.5 ** passes


def per_pass_ratio(ratio: float, passes: int) -> float:
    """Ratio removed by each pass so that ``passes`` passes remove ``ratio`` of the tokens."""
    return 1.0 - math.pow(1.0 - ratio, 1.0 / passes)


def _partition(num_tokens: int, device: torch.device, randomized: bool,
               generator: Optional[torch.Generator]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split token indices into (source, destination)."""
    if not randomized:
        return (torch.arange(0, num_tokens, 2, device=device),
                torch.arange(1, num_tokens, 2, device=device))
    rng_device = generator.device if generator is not None else device
    perm = torch.randperm(num_tokens, device=rng_device, generator=generator).to(device)
    return perm[: num_tokens // 2], perm[num_tokens // 2:]


@torch.no_grad()
def bipartite_cluster_map(metric: torch.Tensor, num_remove: int, *, randomized: bool = True,
                          generator: Optional[torch.Generator] = None) -> Tuple[torch.Tensor, int]:
    """One bipartite matching pass.

    Args:
        metric: token features ``[B, N, C]`` used for cosine similarity.
        num_remove: number of tokens to remove (source tokens merged into destinations).
        randomized: random partition (default) or a fixed even/odd split.
        generator: RNG for the random partition.

    Returns:
        ``(labels, num_clusters)`` where ``labels`` is a ``[B, N]`` cluster map. Destination
        tokens keep their own clusters ``0 .. |D|-1``; a merged source token joins the cluster of
        its best destination; unmerged source tokens get new clusters after the destinations,
        ordered by decreasing similarity. ``num_clusters == N - num_remove``.
    """
    batch, num_tokens, _ = metric.shape
    device = metric.device
    if num_remove <= 0:  # nothing to merge: identity topology, no random numbers consumed
        return torch.arange(num_tokens, device=device).repeat(batch, 1), num_tokens
    src, dst = _partition(num_tokens, device, randomized, generator)
    num_src, num_dst = src.numel(), dst.numel()
    num_remove = min(num_remove, num_src)

    metric = metric / metric.norm(dim=-1, keepdim=True)
    scores = metric[:, src] @ metric[:, dst].transpose(-1, -2)          # [B, |S|, |D|]
    best_score, best_dst = scores.max(dim=-1)                            # [B, |S|]
    order = best_score.argsort(dim=-1, descending=True)                  # most similar first
    merged, kept = order[:, :num_remove], order[:, num_remove:]

    src_labels = torch.empty_like(order)
    src_labels.scatter_(1, merged, best_dst.gather(1, merged))
    new_ids = torch.arange(num_dst, num_dst + kept.shape[1], device=device)
    src_labels.scatter_(1, kept, new_ids.expand(batch, -1))

    labels = torch.empty(batch, num_tokens, dtype=torch.long, device=device)
    labels[:, dst] = torch.arange(num_dst, device=device)
    labels[:, src] = src_labels
    return labels, num_tokens - num_remove


@torch.no_grad()
def relaxed_cluster_map(x: torch.Tensor, ratio: float, passes: int = 2, *, randomized: bool = True,
                        generator: Optional[torch.Generator] = None) -> Tuple[torch.Tensor, int]:
    """Cascaded relaxed matching: ``passes`` independent bipartite passes, composed.

    Phase I matches the original tokens. Every following pass re-partitions the *residual*
    token set (merged destinations plus surviving sources) independently and matches again.
    The returned cluster map is expressed over the original ``N`` tokens.
    """
    step_ratio = per_pass_ratio(ratio, passes)
    composed, num_clusters = None, x.shape[1]
    for i in range(passes):
        labels, num_clusters = bipartite_cluster_map(
            x, int(x.shape[1] * step_ratio), randomized=randomized, generator=generator)
        composed = labels if composed is None else labels.gather(1, composed)
        if i + 1 < passes:  # the residual set is only needed by the next pass
            x = merge_tokens(x, labels, num_clusters)
    return composed, num_clusters
