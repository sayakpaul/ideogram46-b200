"""BF16 inference optimizations for the Diffusers Ideogram 4.6 dev pipeline on B200."""

from functools import lru_cache

import torch
from diffusers import Ideogram46Pipeline
from diffusers.models.transformers.transformer_ideogram4_6 import Ideogram46AttnProcessor, _rotate_half
from kernels import get_kernel
from torch.nn import functional as F


@lru_cache
def get_fa4():
    return get_kernel("kernels-community/flash-attn4", revision="5b43f33de6ddb7eb8f9da0fdbb451ded39420379")


# Keep FA4 inside the compiled block without tracing through its Python dispatcher.
@torch.library.custom_op("ideogram46::flash", mutates_args=())
def flash(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, offsets: torch.Tensor | None) -> torch.Tensor:
    fa4 = get_fa4()
    if offsets is None:
        return fa4.flash_attn_func(query, key, value)[0]

    length = query.shape[1]
    output = fa4.flash_attn_varlen_func(
        query.flatten(0, 1),
        key.flatten(0, 1),
        value.flatten(0, 1),
        cu_seqlens_q=offsets,
        cu_seqlens_k=offsets,
        max_seqlen_q=length,
        max_seqlen_k=length,
    )[0]
    return output.view(query.shape)


@flash.register_fake
def _(query, key, value, offsets):
    return torch.empty_like(query, memory_format=torch.contiguous_format)


class Ideogram46FlashProcessor(Ideogram46AttnProcessor):
    """Handle the left-padded sequences produced by Ideogram46Pipeline."""

    def __call__(self, attn, hidden_states, attention_mask, image_rotary_emb):
        offsets = None
        if attention_mask is not None:
            # The final image token sees all valid tokens. Keep each left pad in a separate segment.
            valid = attention_mask[:, 0, -1, :].sum(dim=1, dtype=torch.int32)
            lengths = torch.stack((hidden_states.shape[1] - valid, valid), dim=1)
            offsets = F.pad(lengths.flatten().cumsum(0, dtype=torch.int32), (1, 0))

        heads = (attn.num_heads, attn.head_dim)
        query = attn.norm_q(attn.to_q(hidden_states).unflatten(-1, heads))
        key = attn.norm_k(attn.to_k(hidden_states).unflatten(-1, heads))
        value = attn.to_v(hidden_states).unflatten(-1, heads)
        cos, sin = image_rotary_emb
        cos, sin = cos.unsqueeze(2), sin.unsqueeze(2)
        query = query * cos + _rotate_half(query) * sin
        key = key * cos + _rotate_half(key) * sin
        output = flash(query, key, value, offsets)
        return attn.to_out[0](output.flatten(2))


@torch.compile(fullgraph=True, dynamic=True)
def grouped_norm(groups, weight, bias, eps):
    variance, mean = torch.var_mean(groups.float(), dim=(1, 2), correction=0, keepdim=True)
    normalized = (groups.float() - mean) * torch.rsqrt(variance + eps)
    output = normalized * weight.unsqueeze(-1) + bias.unsqueeze(-1)
    return output.to(groups.dtype)


def decoder_group_norm(layer, hidden_states):
    # Present both the attention and spatial tensors to Inductor as [batch * groups, channels per group, pixels].
    batch, channels = hidden_states.shape[:2]
    group_size = channels // layer.num_groups
    groups = hidden_states.contiguous().view(batch * layer.num_groups, group_size, -1)
    weight = layer.weight.view(layer.num_groups, group_size)
    bias = layer.bias.view(layer.num_groups, group_size)
    if batch > 1:
        weight = weight.repeat(batch, 1)
        bias = bias.repeat(batch, 1)
    return grouped_norm(groups, weight, bias, layer.eps).view_as(hidden_states)


def optimize_pipeline(pipe: Ideogram46Pipeline) -> Ideogram46Pipeline:
    """Apply once to a BF16 pipeline on CUDA. Compilation happens on the first call."""
    # The pinned FA4 kernel's 256-wide heads need more shared memory than SM120 provides.
    if torch.cuda.get_device_capability()[0] == 12:
        print("Using PyTorch SDPA on SM120 with compiled transformer blocks and decoder GroupNorm.")
    else:
        get_fa4()
        for block in pipe.transformer.layers:
            block.attention.set_processor(Ideogram46FlashProcessor())

    pipe.transformer.compile_repeated_blocks(
        fullgraph=True,
        dynamic=True,
        options={"emulate_precision_casts": True, "triton.autotune_pointwise": False},
    )

    # Convert layout once before upsampling so the decoder norms share one compiled graph.
    decoder = pipe.vae.decoder
    decoder.mid_block.attentions[0].register_forward_hook(lambda module, args, output: output.contiguous())
    for layer in decoder.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            layer.forward = decoder_group_norm.__get__(layer)
    return pipe
