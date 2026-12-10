"""ReMatch: Relaxed Bipartite Matching with Structural Inertia for Efficient Diffusion (KDD 2026).

Training-free token merging for diffusion backbones::

    import rematch
    rematch.apply_patch(pipe, ratio=0.4)   # M = 2 passes, k = 4 by default
    image = pipe(prompt).images[0]
    rematch.remove_patch(pipe)
"""

from .matching import bipartite_cluster_map, candidate_recall, max_ratio, relaxed_cluster_map
from .merging import merge_tokens, unmerge_tokens
from .patch import apply_patch, remove_patch

__version__ = "1.0.0"

__all__ = [
    "apply_patch",
    "remove_patch",
    "relaxed_cluster_map",
    "bipartite_cluster_map",
    "merge_tokens",
    "unmerge_tokens",
    "candidate_recall",
    "max_ratio",
]
