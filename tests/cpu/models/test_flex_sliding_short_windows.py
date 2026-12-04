"""A sliding layer over no more keys than its window attends plain causally, and ``sdpa_flex_sliding``'s mask
function passes such a row no mask, where transformers keeps one from ``kv_length == window`` on."""

import pytest
import torch
from transformers import Gemma4TextConfig
from transformers.masking_utils import (
    causal_mask_function,
    create_sliding_window_causal_mask,
    sdpa_mask,
    sliding_window_causal_mask_function,
)

from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.sdpa_flex_sliding import register_flex_sliding_attention
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG

# Gemma 4's window, and the lengths either side of it.
WINDOW = 1024
LENGTHS = (WINDOW - 1, WINDOW, WINDOW + 1)


def _dense(length: int, mask_function, **kwargs) -> torch.Tensor:
    return sdpa_mask(
        batch_size=1,
        q_length=length,
        kv_length=length,
        mask_function=mask_function,
        allow_is_causal_skip=False,
        **kwargs,
    )


def test_the_window_masks_a_key_only_past_its_length():
    """The window allows ``q - window < k <= q``: plain causal up to ``window`` keys, key 0 hidden from query
    ``window`` one key later."""
    for length in LENGTHS:
        sliding = _dense(length, sliding_window_causal_mask_function(WINDOW))
        causal = _dense(length, causal_mask_function)
        if length <= WINDOW:
            assert torch.equal(sliding, causal), length
        else:
            hidden = (causal & ~sliding)[0, 0].nonzero().tolist()
            assert hidden == [[WINDOW, 0]], hidden


def test_transformers_keeps_the_mask_from_the_window_on():
    """The premise: stock ``sdpa_mask`` skips the mask below the window only."""
    function = sliding_window_causal_mask_function(WINDOW)
    built = {
        n: sdpa_mask(batch_size=1, q_length=n, kv_length=n, mask_function=function, local_size=WINDOW) for n in LENGTHS
    }
    assert built[WINDOW - 1] is None
    assert built[WINDOW] is not None and built[WINDOW + 1] is not None


def test_the_registered_mask_drops_a_window_no_longer_than_the_row():
    function = sliding_window_causal_mask_function(WINDOW)

    def masks(length, **kwargs):
        common = {"batch_size": 2, "q_length": length, "kv_length": length, "mask_function": function}
        return (
            sdpa_flex_sliding._sdpa_mask_within_window(**common, local_size=WINDOW, **kwargs),
            sdpa_mask(**common, local_size=WINDOW, **kwargs),
        )

    for length in (WINDOW - 1, WINDOW):
        ours, _ = masks(length)
        assert ours is None, length
        ones = torch.ones(2, length, dtype=torch.long)
        assert masks(length, attention_mask=ones)[0] is None, f"{length}: an all-ones padding mask"
    ours, stock = masks(WINDOW + 1)
    assert ours is not None and torch.equal(ours, stock)
    padded = torch.ones(2, WINDOW, dtype=torch.long)
    padded[1, -3:] = 0
    ours, stock = masks(WINDOW, attention_mask=padded)
    assert ours is not None and torch.equal(ours, stock), "a padded row keeps its mask"
    # A row continuing a cache keeps transformers' decision, where a chunk boundary could fall inside it.
    common = {"batch_size": 1, "q_length": 8, "kv_length": WINDOW, "mask_function": function, "local_size": WINDOW}
    kept = sdpa_flex_sliding._sdpa_mask_within_window(**common, q_offset=WINDOW - 8)
    assert torch.equal(kept, sdpa_mask(**common, q_offset=WINDOW - 8))


def test_a_gemma4_row_as_long_as_the_window_gets_no_sliding_mask():
    """Through transformers' own mask builder, on the config ``sdpa_flex_sliding`` serves."""
    config = Gemma4TextConfig(**{**TINY_GEMMA4_WIDE_HEAD_CONFIG, "sliding_window": WINDOW})
    config._attn_implementation = register_flex_sliding_attention()
    for length in LENGTHS:
        for batch in (1, 4):
            mask = create_sliding_window_causal_mask(
                config=config,
                inputs_embeds=torch.zeros(batch, length, 8),
                attention_mask=torch.ones(batch, length, dtype=torch.long),
                cache=None,
            )
            assert (mask is None) == (length <= WINDOW), (length, batch)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
