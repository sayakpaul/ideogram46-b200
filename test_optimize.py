"""B200 correctness checks using random inputs. No Ideogram checkpoint needed."""

import pytest
import torch
from diffusers.models.transformers.transformer_ideogram4_6 import Ideogram46Attention
from torch.nn import functional as F

from optimize import Ideogram46FlashProcessor, decoder_group_norm


@pytest.mark.parametrize("padded", [False, True], ids=["dense", "left-padded"])
@torch.inference_mode()
def test_attention(padded):
    torch.manual_seed(17)
    attn = Ideogram46Attention(hidden_size=512, num_heads=2).to("cuda", torch.bfloat16).eval()
    hidden = torch.randn(3, 257, 512, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(3, 257, 256, device="cuda")
    rotary = (angles.cos().bfloat16(), angles.sin().bfloat16())
    mask = None
    if padded:
        padding = torch.arange(257, device="cuda") < torch.tensor([[15], [0], [2]], device="cuda")
        mask = padding[:, None, :, None] == padding[:, None, None, :]

    reference = attn(hidden, mask, rotary)
    attn.set_processor(Ideogram46FlashProcessor())
    actual = attn(hidden, mask, rotary)
    similarity = F.cosine_similarity(actual.float(), reference.float(), dim=-1)
    assert similarity.min().item() > 0.999

    if padded:
        # Neither another sample nor left padding should influence the first prompt.
        hidden[1].zero_()
        hidden[0, :15].zero_()
        changed = attn(hidden, mask, rotary)
        torch.testing.assert_close(actual[0, 15:], changed[0, 15:], atol=0, rtol=0)


@torch.inference_mode()
def test_decoder_group_norm():
    torch.manual_seed(9)
    torch.compiler.reset()
    with (
        torch._inductor.utils.fresh_inductor_cache(),
        torch._dynamo.config.patch(error_on_recompile=True),
        torch.fx.experimental._config.patch(use_duck_shape=False),
    ):
        # Run all shapes together to catch recompilation between calls.
        for shape in ((1, 512, 4096), (1, 512, 64, 64), (2, 256, 96, 128)):
            layer = torch.nn.GroupNorm(32, shape[1], eps=1e-6, device="cuda", dtype=torch.bfloat16)
            layer.weight.normal_()
            layer.bias.normal_()
            x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            if x.ndim == 4:
                x = x.contiguous(memory_format=torch.channels_last)
            expected = F.group_norm(x.float(), 32, layer.weight.float(), layer.bias.float(), layer.eps)
            torch.testing.assert_close(decoder_group_norm(layer, x).float(), expected, atol=0.002, rtol=0.005)
