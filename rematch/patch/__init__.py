"""Patch a Diffusers pipeline in place with ReMatch, and undo it."""

from typing import Optional, Sequence

from ..inertia import ReMatchConfig, ReMatchState
from ..matching import max_ratio
from ..utils import isinstance_str
from .flux import make_rematch_flux_single_block
from .unet import make_rematch_basic_block

__all__ = ["apply_patch", "remove_patch"]


def _make_pipeline_class(base):
    class ReMatchPipeline(base):
        _rematch_parent = base

        def __call__(self, *args, **kwargs):
            self._rematch.begin_generation()
            return super().__call__(*args, **kwargs)

    ReMatchPipeline.__name__ = base.__name__
    ReMatchPipeline.__qualname__ = base.__qualname__
    return ReMatchPipeline


def _is_patched(obj) -> bool:
    return "_rematch_parent" in type(obj).__dict__


def _check_ratio(value: float, passes: int, name: str) -> None:
    limit = max_ratio(passes)
    if not 0.0 <= value <= limit + 1e-9:
        raise ValueError(
            f"{name}={value} is out of range: with passes={passes} each pass removes at most half of "
            f"its tokens, so the reduction ratio must lie in [0, {limit:g}]."
        )


def _record_latent_size(module, args, kwargs):
    sample = args[0] if args else kwargs.get("sample")
    module._rematch.latent_hw = tuple(sample.shape[-2:])


def apply_patch(
    pipe,
    ratio: float = 0.4,
    passes: int = 2,
    interval: int = 4,
    *,
    use_inertia: bool = True,
    use_rand: bool = True,
    merge_attn: bool = True,
    merge_mlp: bool = False,
    max_downsample: int = 1,
    layer_ratios: Optional[Sequence[float]] = None,
    mlp_layer_ratios: Optional[Sequence[float]] = None,
    flux_skip_last: int = 8,
):
    """Patch a Diffusers pipeline in place with ReMatch.

    Args:
        pipe: a ``DiffusionPipeline`` whose backbone is a ``unet`` with ``BasicTransformerBlock``
            modules (e.g. Stable Diffusion v1.5) or a ``transformer`` with
            ``FluxSingleTransformerBlock`` modules (FLUX.1).
        ratio: reduction ratio ``r``, the fraction of tokens removed at each merge site.
            Must not exceed ``1 - 2**-passes`` (0.75 for two passes).
        passes: number of relaxed matching passes ``M``. ``1`` is plain bipartite matching.
        interval: structural inertia interval ``k``; one topology is shared by ``k`` sites.
        use_inertia: reuse topologies between keyframes. ``False`` recomputes at every site.
        use_rand: random partitions (recommended). ``False`` uses a fixed even/odd split.
        merge_attn: merge tokens around self-attention.
        merge_mlp: U-Net only: also merge around the feed-forward network.
        max_downsample: U-Net only: merge at layers downsampled at most this much (1 = highest
            resolution only).
        layer_ratios: optional per-block ratios, one per patched block in model order.
            FLUX default: ``ratio`` for all single-stream blocks except the last
            ``flux_skip_last`` ones, which keep every token.
        mlp_layer_ratios: optional per-block ratios for ``merge_mlp``.
        flux_skip_last: FLUX only: number of trailing single-stream blocks left unmerged when
            ``layer_ratios`` is not given.

    Returns:
        The same ``pipe``, patched. Undo with :func:`remove_patch`.
    """
    remove_patch(pipe)

    if not isinstance_str(pipe, "DiffusionPipeline"):
        raise TypeError("apply_patch expects a Diffusers DiffusionPipeline.")
    if passes < 1 or interval < 1:
        raise ValueError("passes and interval must both be >= 1.")
    _check_ratio(ratio, passes, "ratio")
    for name, ratios in (("layer_ratios", layer_ratios), ("mlp_layer_ratios", mlp_layer_ratios)):
        for value in ratios or ():
            _check_ratio(value, passes, name)

    is_unet = hasattr(pipe, "unet")
    if not is_unet and not hasattr(pipe, "transformer"):
        raise TypeError("The pipeline has neither a `unet` nor a `transformer` backbone.")
    backbone = pipe.unet if is_unet else pipe.transformer

    block_name = "BasicTransformerBlock" if is_unet else "FluxSingleTransformerBlock"
    blocks = [m for m in backbone.modules() if isinstance_str(m, block_name)]
    if not blocks:
        raise RuntimeError(
            f"No `{block_name}` modules found in {type(backbone).__name__}. ReMatch supports U-Net "
            "pipelines with BasicTransformerBlock (e.g. Stable Diffusion v1.5) and FLUX pipelines."
        )
    if layer_ratios is None and not is_unet:
        keep = min(flux_skip_last, len(blocks))
        layer_ratios = [ratio] * (len(blocks) - keep) + [0.0] * keep
    for name, ratios in (("layer_ratios", layer_ratios), ("mlp_layer_ratios", mlp_layer_ratios)):
        if ratios is not None and len(ratios) != len(blocks):
            raise ValueError(f"{name} has {len(ratios)} entries but {len(blocks)} blocks were found.")

    state = ReMatchState(ReMatchConfig(
        ratio=ratio, passes=passes, interval=interval, use_inertia=use_inertia, use_rand=use_rand,
        merge_attn=merge_attn, merge_mlp=merge_mlp, max_downsample=max_downsample, is_unet=is_unet,
    ))

    pipe.__class__ = _make_pipeline_class(pipe.__class__)
    pipe._rematch = state
    backbone._rematch = state
    if is_unet:
        state.hooks.append(backbone.register_forward_pre_hook(_record_latent_size, with_kwargs=True))

    make_block = make_rematch_basic_block if is_unet else make_rematch_flux_single_block
    for i, block in enumerate(blocks):
        block.__class__ = make_block(block.__class__)
        block._rematch = state
        block._rematch_ratio = None if layer_ratios is None else layer_ratios[i]
        block._rematch_mlp_ratio = None if mlp_layer_ratios is None else mlp_layer_ratios[i]
    return pipe


def remove_patch(pipe):
    """Restore a pipeline patched by :func:`apply_patch`. A no-op on unpatched pipelines."""
    if not _is_patched(pipe):
        return pipe
    state = pipe._rematch
    for hook in state.hooks:
        hook.remove()
    state.hooks.clear()

    backbone = pipe.unet if hasattr(pipe, "unet") else pipe.transformer
    for module in backbone.modules():  # includes the backbone itself
        if _is_patched(module):
            module.__class__ = module._rematch_parent
        for attr in ("_rematch", "_rematch_ratio", "_rematch_mlp_ratio"):
            if attr in module.__dict__:
                delattr(module, attr)

    pipe.__class__ = pipe._rematch_parent
    del pipe._rematch
    return pipe

