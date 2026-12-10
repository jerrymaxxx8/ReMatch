"""Applying a merge topology: pool tokens into clusters and broadcast them back.

A merge topology is a *cluster map* ``labels`` of shape ``[B, N]``: ``labels[b, i]`` is the
cluster that token ``i`` belongs to, with clusters numbered ``0 .. num_clusters - 1``.
Merging averages every cluster's members; unmerging copies each cluster's value back to
all of its members, restoring the original token layout for the residual stream.
"""

import torch


def merge_tokens(x: torch.Tensor, labels: torch.Tensor, num_clusters: int) -> torch.Tensor:
    """Average ``x`` ``[B, N, C]`` over the clusters in ``labels`` -> ``[B, num_clusters, C]``.

    ``num_clusters`` is known from the matching step, so no device-to-host sync is needed.
    """
    batch, _, channels = x.shape
    index = labels.unsqueeze(-1).expand(-1, -1, channels)
    out = x.new_zeros(batch, num_clusters, channels)
    return out.scatter_reduce_(1, index, x, reduce="mean", include_self=False)


def unmerge_tokens(x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Broadcast cluster values ``x`` ``[B, K, C]`` back to the token layout ``[B, N, C]``."""
    index = labels.unsqueeze(-1).expand(-1, -1, x.shape[-1])
    return torch.gather(x, 1, index)
