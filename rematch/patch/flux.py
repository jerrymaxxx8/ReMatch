"""ReMatch for FLUX single-stream transformer blocks.

A FLUX single-stream block processes the concatenation ``[text tokens; image tokens]`` with a
parallel attention + MLP branch. ReMatch merges **only the image tokens** (the prompt tokens
are few and carry the conditioning), merges the rotary position embeddings with the same
topology so every merged token keeps a consistent position, and unmerges after the output
projection. Both branches therefore run on the shortened sequence.

The patched ``forward`` is adapted from ``FluxSingleTransformerBlock.forward`` in Diffusers 0.35
(https://github.com/huggingface/diffusers), Copyright The HuggingFace Team, licensed under the
Apache License, Version 2.0. Modifications: token merging of the image tokens and the rotary
embedding, and unmerging after the output projection.
"""

from functools import lru_cache
from typing import Any, Callable, Dict, Optional, Tuple, Type

import torch

from ..inertia import identity


def _on_image_tokens(x: torch.Tensor, text_len: int, fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    """Apply ``fn`` to the image part of a ``[text; image]`` sequence, keep text untouched."""
    return torch.cat([x[:, :text_len], fn(x[:, text_len:])], dim=1)


@lru_cache(maxsize=None)
def make_rematch_flux_single_block(base: Type[torch.nn.Module]) -> Type[torch.nn.Module]:
    class ReMatchFluxSingleTransformerBlock(base):
        _rematch_parent = base

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            temb: torch.Tensor,
            image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            state = self._rematch
            text_len = encoder_hidden_states.shape[1]
            hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)

            residual = hidden_states
            norm_hidden_states, gate = self.norm(hidden_states, emb=temb)

            merge, unmerge = identity, identity
            if state.config.merge_attn:
                merge, unmerge = state.merge_fns(norm_hidden_states[:, text_len:], self._rematch_ratio)
            if merge is not identity:
                if norm_hidden_states.shape[0] != 1:
                    raise NotImplementedError(
                        "ReMatch on FLUX supports batch size 1: the rotary embedding is shared across "
                        "the batch, while each sample gets its own merge topology."
                    )
                norm_hidden_states = _on_image_tokens(norm_hidden_states, text_len, merge)
                cos, sin = image_rotary_emb
                image_rotary_emb = (
                    _on_image_tokens(cos.unsqueeze(0), text_len, merge).squeeze(0),
                    _on_image_tokens(sin.unsqueeze(0), text_len, merge).squeeze(0),
                )

            mlp_hidden_states = self.act_mlp(self.proj_mlp(norm_hidden_states))
            joint_attention_kwargs = joint_attention_kwargs or {}
            attn_output = self.attn(
                hidden_states=norm_hidden_states,
                image_rotary_emb=image_rotary_emb,
                **joint_attention_kwargs,
            )

            hidden_states = torch.cat([attn_output, mlp_hidden_states], dim=2)
            hidden_states = gate.unsqueeze(1) * self.proj_out(hidden_states)
            hidden_states = _on_image_tokens(hidden_states, text_len, unmerge)

            hidden_states = residual + hidden_states
            if hidden_states.dtype == torch.float16:
                hidden_states = hidden_states.clip(-65504, 65504)

            encoder_hidden_states, hidden_states = hidden_states[:, :text_len], hidden_states[:, text_len:]
            return encoder_hidden_states, hidden_states

    ReMatchFluxSingleTransformerBlock.__name__ = base.__name__
    ReMatchFluxSingleTransformerBlock.__qualname__ = base.__qualname__
    return ReMatchFluxSingleTransformerBlock
