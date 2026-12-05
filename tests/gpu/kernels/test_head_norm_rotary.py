#!/usr/bin/env python
"""The fused head-norm rotary kernels against upstream's ops over Halo's Liger norm (torch's fused ``F.rms_norm``), bit
for bit: every output, input gradient and weight gradient at Gemma 4 26B-A4B's head geometries and its own rotary
tables, in each dtype pair a run reaches and at every row count torch's weight-gradient kernel switches on; one binary
per flag set whatever the batch or length; a tiny Gemma 4 through the installed patch, frozen norms and recompute
included, against upstream's forward; and the warm-up's self-check passing every form on this GPU."""

import contextlib
import copy
from unittest.mock import patch

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from halo.kernels import head_norm_rotary as hnr
from halo.kernels.head_norm_rotary import (
    HeadNormLaunch,
    head_rms_norm_rotary,
    key_value_rms_norm_rotary,
    warm_head_norm_rotary_kernels,
)
from halo.kernels.raw_bits import same_bits
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.families import gemma4
from halo.models.families.gemma4 import apply_gemma4_patches, warm_gemma4_attention_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG

EPS = 1e-6
# Gemma 4 26B-A4B: hidden 2816, sliding layers 16 query / 8 key-value heads of 256, global layers 16 / 2 heads of 512
# with keys reused as values, and the release's rotary parameters.
RELEASE_TEXT_CONFIG = {
    "hidden_size": 2816,
    "head_dim": 256,
    "global_head_dim": 512,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "num_global_key_value_heads": 2,
    "attention_k_eq_v": True,
    "num_hidden_layers": 2,
    "layer_types": ["sliding_attention", "full_attention"],
    "rope_parameters": {
        "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
        "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
    },
}
# (name, layer type, heads, head_dim, weighted, rotated, keys emit values); the unrotated weighted norm isolates the
# norm's own arithmetic from the rotary's.
GEOMETRIES = (
    ("sliding_query", "sliding_attention", 16, 256, True, True, False),
    ("sliding_key", "sliding_attention", 8, 256, True, True, False),
    ("sliding_value", "sliding_attention", 8, 256, False, False, False),
    ("global_query", "full_attention", 16, 512, True, True, False),
    ("global_key_value", "full_attention", 2, 512, True, True, True),
    ("weighted_norm_alone", "sliding_attention", 4, 128, True, False, False),
)
# Batch and length, on and off the edges of every program's tile; the query rows of the last two cross torch's
# weight-gradient switch at 65,536 rows.
TOKEN_SHAPES = ((1, 1), (1, 33), (3, 77), (2, 1000), (1, 4096), (1, 8192))
# (projection, norm weight, rotary tables): bf16 throughout as a bf16 load runs, fp32 weights and tables beside bf16
# activations as autocast over fp32 parameters runs, fp16, and fp32.
DTYPES = (
    (torch.bfloat16, torch.bfloat16, torch.bfloat16),
    (torch.bfloat16, torch.float32, torch.float32),
    (torch.float16, torch.float16, torch.float16),
    (torch.float32, torch.float32, torch.float32),
)
# Activations as a random normal, and with per-channel scales spread over about two decades as real projections carry.
DISTRIBUTIONS = ("normal", "channel_scaled")
_LIGER_SPEC = next(spec for spec in LIGER_FAMILY_SPECS if "gemma4_text" in spec.model_types)


def _generator(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed)


def _native(norm: torch.nn.Module) -> torch.nn.Module:
    """``norm`` (or every norm under it) on Halo's Liger norm, as ``use_liger_kernel`` installs it."""
    apply_fused_modules_to_model(norm, _LIGER_SPEC, {"rms_norm": True})
    return norm


def _rotary_tables(layer_type: str, batch: int, seq: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    rotary = gemma4_modeling.Gemma4TextRotaryEmbedding(Gemma4TextConfig(**RELEASE_TEXT_CONFIG)).cuda()
    positions = torch.arange(seq, device="cuda")[None].expand(batch, seq)
    return rotary(torch.zeros(1, device="cuda", dtype=dtype), positions, layer_type)


class _Case:
    """One projection, its norms on Halo's Liger norm, its rotary tables and the attention's upstream gradients."""

    def __init__(self, geometry, batch, seq, dtypes=DTYPES[0], distribution="normal", seed=0):
        self.name, layer_type, heads, self.head_dim, weighted, rotated, self.emit_values = geometry
        dtype, weight_dtype, table_dtype = dtypes
        generator = _generator(seed)
        x = torch.randn(batch, seq, heads * self.head_dim, device="cuda", generator=generator)
        if distribution == "channel_scaled":
            x = x * 10 ** (0.5 * torch.randn(heads * self.head_dim, device="cuda", generator=generator))
        self.x = (3 * x).to(dtype)
        self.norm = _native(gemma4_modeling.Gemma4RMSNorm(self.head_dim, eps=EPS, with_scale=weighted)).cuda()
        if weighted:
            with torch.no_grad():
                self.norm.weight.copy_(1 + 0.3 * torch.randn(self.head_dim, device="cuda", generator=generator))
            self.norm.to(weight_dtype)
        self.values_norm = _native(gemma4_modeling.Gemma4RMSNorm(self.head_dim, eps=EPS, with_scale=False))
        self.cos, self.sin = _rotary_tables(layer_type, batch, seq, table_dtype) if rotated else (None, None)
        out_dtype = torch.promote_types(dtype, table_dtype) if rotated else dtype
        self.cotangents = [
            (1e-3 * torch.randn(batch, heads, seq, self.head_dim, device="cuda", generator=generator)).to(out_dtype),
            (1e-3 * torch.randn(batch, heads, seq, self.head_dim, device="cuda", generator=generator)).to(dtype),
        ]
        if distribution == "zero_rows":
            # Tokens of zero input, and tokens whose gradient is all -0.0 or +0.0 as a padded token's is.
            self.x[:, 2::5] = 0.0
            for cotangent in self.cotangents:
                cotangent[:, :, ::4], cotangent[:, :, 1::4] = -0.0, 0.0

    @property
    def weight(self) -> torch.Tensor | None:
        return self.norm.weight if self.norm.with_scale else None

    def upstream(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        heads = x.view(*x.shape[:-1], -1, self.head_dim)
        keys = self.norm(heads)
        if self.cos is not None:
            keys = gemma4_modeling.apply_rotary_pos_emb(keys, self.cos, self.sin, unsqueeze_dim=2)
        if self.emit_values:
            return keys.transpose(1, 2), self.values_norm(heads).transpose(1, 2)
        return (keys.transpose(1, 2),)

    def fused(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if self.emit_values:
            return key_value_rms_norm_rotary(x, self.head_dim, EPS, self.weight, self.cos, self.sin, EPS)
        return (head_rms_norm_rotary(x, self.head_dim, EPS, self.weight, self.cos, self.sin),)

    def results(self, path: str) -> list[torch.Tensor]:
        """Outputs, then the gradients of the projection and the norm weight."""
        x = self.x.detach().clone().requires_grad_(True)
        leaves = [x] if self.weight is None else [x, self.weight]
        outs = getattr(self, path)(x)
        return [*outs, *torch.autograd.grad(outs, leaves, self.cotangents[: len(outs)])]


_STAGES = ("keys or heads", "values", "projection gradient", "weight gradient")


def _mismatches(case: _Case) -> list[str]:
    """Each result that differs from upstream's, with its count of differing elements and largest difference."""
    got, want = case.results("fused"), case.results("upstream")
    stages = [
        s
        for s in _STAGES
        if (s != "values" or case.emit_values) and (s != "weight gradient" or case.weight is not None)
    ]
    findings = []
    for stage, a, b in zip(stages, got, want, strict=True):
        if (a.dtype, a.shape) != (b.dtype, b.shape):
            findings.append(f"{stage}: {a.dtype} {tuple(a.shape)} against {b.dtype} {tuple(b.shape)}")
        elif not same_bits(a, b):
            differ = _bits(a) != _bits(b)
            findings.append(
                f"{stage}: {int(differ.sum())} of {a.numel()} differ, largest by "
                f"{(a.double() - b.double()).abs().max().item():.3e}"
            )
    return findings


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.int16 if tensor.element_size() == 2 else torch.int32)


def _check(cases) -> None:
    failures = []
    for label, case in cases:
        failures += [f"{label}: {finding}" for finding in _mismatches(case)]
    assert not failures, "\n".join(failures[:40])


def test_bf16_is_upstreams_bit_for_bit():
    _check(
        (f"{geometry[0]} {batch}x{seq} {distribution}", _Case(geometry, batch, seq, distribution=distribution))
        for geometry in GEOMETRIES
        for batch, seq in TOKEN_SHAPES
        for distribution in DISTRIBUTIONS
    )


def test_every_dtype_pair_is_upstreams_bit_for_bit():
    _check(
        (
            f"{geometry[0]} {batch}x{seq} {dtypes}",
            _Case(geometry, batch, seq, dtypes=dtypes, distribution="channel_scaled"),
        )
        for dtypes in DTYPES[1:]
        for geometry in GEOMETRIES
        for batch, seq in ((1, 33), (2, 1000))
    )


def test_zero_rows_keep_torchs_signed_zeros():
    """Tokens of zero input and of -0.0 or +0.0 gradient give torch's signed zeros, which value equality cannot tell
    apart, at every geometry and dtype pair."""
    _check(
        (f"{geometry[0]} 2x77 {dtypes}", _Case(geometry, 2, 77, dtypes=dtypes, distribution="zero_rows"))
        for dtypes in DTYPES
        for geometry in GEOMETRIES
    )


def test_the_norm_matches_torchs_fused_rms_norm_and_its_rstd():
    """The unrotated norm against ``torch._fused_rms_norm`` itself, and the rstd the backward hands torch's
    weight-gradient kernel against the forward's."""
    case = _Case(GEOMETRIES[5], 2, 1000, distribution="channel_scaled")
    rows = case.x.view(-1, case.head_dim)
    expected, rstd = torch._fused_rms_norm(rows, [case.head_dim], case.weight, EPS)
    got = head_rms_norm_rotary(case.x, case.head_dim, EPS, case.weight)
    assert torch.equal(got.transpose(1, 2).reshape(rows.shape), expected)
    seen = {}
    real = hnr.rms_norm_weight_grad

    def recorded(normed_grad, x, rstd_buffer, weight, head_dim):
        seen["rstd"] = rstd_buffer.clone()
        return real(normed_grad, x, rstd_buffer, weight, head_dim)

    with patch.object(hnr, "rms_norm_weight_grad", recorded):
        case.results("fused")
    assert torch.equal(seen["rstd"].view(-1), rstd.view(-1)), int((seen["rstd"].view(-1) != rstd.view(-1)).sum())


def test_outputs_are_head_major_and_take_strided_cotangents():
    """The attention call reads ``[B, H, S, D]``; a cotangent in upstream's transposed layout gives the same
    gradients as a contiguous one."""
    case = _Case(GEOMETRIES[0], 2, 77)
    x = case.x.detach().requires_grad_(True)
    out = head_rms_norm_rotary(x, case.head_dim, EPS, case.weight, case.cos, case.sin)
    assert out.is_contiguous() and out.shape == (2, 16, 77, case.head_dim), (out.shape, out.stride())
    cotangent = case.cotangents[0]
    transposed = cotangent.transpose(1, 2).contiguous().transpose(1, 2)
    (strided,) = torch.autograd.grad(out, x, transposed, retain_graph=True)
    (plain,) = torch.autograd.grad(out, x, cotangent.contiguous())
    assert torch.equal(strided, plain)


def test_a_frozen_weight_takes_no_gradient():
    case = _Case(GEOMETRIES[3], 1, 33)
    case.norm.weight.requires_grad_(False)
    x = case.x.detach().requires_grad_(True)
    head_rms_norm_rotary(x, case.head_dim, EPS, case.weight, case.cos, case.sin).backward(case.cotangents[0])
    assert case.norm.weight.grad is None and x.grad is not None


class _Altered:
    """A kernel launcher whose argument ``index`` passes through ``alter``."""

    def __init__(self, kernel, index: int, alter):
        self.kernel, self.index, self.alter = kernel, index, alter

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            args = list(args)
            args[self.index] = self.alter(args[self.index])
            return self.kernel[grid](*args, **kwargs)

        return launch


def test_a_wrong_kernel_fails():
    """Each comparison must see its bug class: unrotated keys, a dropped weight, a gradient off the wrong rows."""
    wrong = (
        ("_forward_kernel", 3, torch.zeros_like, GEOMETRIES[4]),  # sin
        ("_forward_kernel", 1, torch.ones_like, GEOMETRIES[0]),  # weight
        ("_backward_kernel", 3, torch.zeros_like, GEOMETRIES[3]),  # sin
        ("_backward_kernel", 5, torch.zeros_like, GEOMETRIES[4]),  # the values' gradient
    )
    for name, index, alter, geometry in wrong:
        with patch.object(hnr, name, _Altered(getattr(hnr, name), index, alter)):
            assert _mismatches(_Case(geometry, 2, 77)), (name, index, geometry[0])


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


def test_the_warm_up_compiles_every_binary_a_step_runs():
    """No batch, length, cotangent layout or frozen weight may select a binary the warm-up did not build, as an unseen
    one would stall one rank mid-step."""
    kernels = (hnr._forward_kernel, hnr._backward_kernel)
    for kernel in kernels:
        kernel.device_caches.clear()
    for _name, _layer_type, _heads, head_dim, weighted, rotated, emit_values in GEOMETRIES:
        warm_head_norm_rotary_kernels(
            torch.device("cuda"),
            HeadNormLaunch(
                torch.bfloat16,
                torch.bfloat16 if weighted else None,
                torch.bfloat16 if rotated else None,
                head_dim,
                emit_values,
            ),
        )
    warm = [_compiled_binaries(kernel) for kernel in kernels]
    for geometry in GEOMETRIES:
        for batch, seq in TOKEN_SHAPES[:5]:
            for frozen in (False, True):
                case = _Case(geometry, batch, seq)
                if case.weight is not None:
                    case.norm.weight.requires_grad_(not frozen)
                x = case.x.detach().requires_grad_(True)
                outs = case.fused(x)
                strided = [c.transpose(1, 2).contiguous().transpose(1, 2) for c in case.cotangents]
                torch.autograd.grad(outs, x, strided[: len(outs)])
    assert [_compiled_binaries(kernel) for kernel in kernels] == warm, "a shape compiled a new binary"


def _tiny_model(dtype: torch.dtype, seed: int = 0) -> Gemma4ForCausalLM:
    """Gemma 4 at its release head widths, a sliding layer and a global one with keys as values, on Halo's Liger norm."""
    torch.manual_seed(seed)
    config = Gemma4TextConfig(
        **TINY_GEMMA4_WIDE_HEAD_CONFIG,
        layer_types=["sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        attn_implementation="eager",
    )
    return _native(Gemma4ForCausalLM(config).to(device="cuda", dtype=dtype).train())


_EAGER_ATTENTION = gemma4_modeling.eager_attention_forward


def _layout_blind_attention(module, query, key, value, *args, **kwargs):
    """Upstream's eager attention on contiguous copies: its matmuls may pick another kernel for upstream's transposed
    views than for the kernels' head-major outputs, which is the attention's arithmetic, not the norms'."""
    return _EAGER_ATTENTION(module, query.contiguous(), key.contiguous(), value.contiguous(), *args, **kwargs)


def _loss_and_grads(model, *, upstream: bool) -> list[torch.Tensor]:
    """One training step's loss and every gradient, through upstream's attention forward or the installed patch."""
    model.zero_grad(set_to_none=True)
    ids = torch.randint(0, model.config.vocab_size, (2, 96), device="cuda", generator=_generator(5))
    stock = patch.object(gemma4_modeling.Gemma4TextAttention, "forward", gemma4.UPSTREAM_ATTENTION_FORWARD)
    with (
        stock if upstream else contextlib.nullcontext(),
        patch.object(gemma4_modeling, "eager_attention_forward", _layout_blind_attention),
    ):
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
    return [loss.detach(), *(p.grad for p in model.parameters() if p.grad is not None)]


def _counting_kernel_calls():
    calls = []
    real = gemma4.head_rms_norm_rotary
    return calls, patch.object(gemma4, "head_rms_norm_rotary", lambda *a, **k: calls.append(1) or real(*a, **k))


def _assert_identical(got: list[torch.Tensor], want: list[torch.Tensor]) -> None:
    assert len(got) == len(want), (len(got), len(want))
    differing = [i for i, (a, b) in enumerate(zip(got, want, strict=True)) if not same_bits(a, b)]
    assert not differing, f"{len(differing)} of {len(want)} tensors differ (index 0 is the loss): {differing[:10]}"


def test_model_is_upstreams_bit_for_bit():
    for dtype in (torch.bfloat16, torch.float32):
        model = _tiny_model(dtype)
        want = _loss_and_grads(model, upstream=True)
        calls, counted = _counting_kernel_calls()
        with counted:
            got = _loss_and_grads(model, upstream=False)
        assert calls, "the installed forward never reached the kernel"
        _assert_identical(got, want)


def test_frozen_norms_and_recompute_are_upstreams_bit_for_bit():
    """Frozen q/k norms take no gradient, and a reentrant recompute of each decoder layer reproduces upstream's step."""
    model = _tiny_model(torch.bfloat16)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not name.endswith(("q_norm.weight", "k_norm.weight")))
    want = _loss_and_grads(model, upstream=True)
    _assert_identical(_loss_and_grads(model, upstream=False), want)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    _assert_identical(_loss_and_grads(model, upstream=False), want)


def test_the_model_warm_up_covers_its_attention():
    model = _tiny_model(torch.bfloat16)
    for kernel in (hnr._forward_kernel, hnr._backward_kernel):
        kernel.device_caches.clear()
    warm_gemma4_attention_kernels(model)
    warm = [_compiled_binaries(kernel) for kernel in (hnr._forward_kernel, hnr._backward_kernel)]
    _loss_and_grads(model, upstream=False)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_("norm" not in name)
    _loss_and_grads(model, upstream=False)
    assert [_compiled_binaries(kernel) for kernel in (hnr._forward_kernel, hnr._backward_kernel)] == warm


def test_the_model_warm_up_covers_fp32_parameters_under_autocast():
    """fp32 parameters reach the kernels in bf16 and fp16, the weights and tables kept fp32 under autocast and cast
    with the projections under a mixed-precision policy, here a cast copy of the model."""
    model = _tiny_model(torch.float32)
    for kernel in (hnr._forward_kernel, hnr._backward_kernel):
        kernel.device_caches.clear()
    warm_gemma4_attention_kernels(model)
    warm = [_compiled_binaries(kernel) for kernel in (hnr._forward_kernel, hnr._backward_kernel)]
    _loss_and_grads(model, upstream=False)
    for dtype in (torch.bfloat16, torch.float16):
        with torch.autocast("cuda", dtype=dtype):
            _loss_and_grads(model, upstream=False)
        _loss_and_grads(copy.deepcopy(model).to(dtype), upstream=False)
    assert [_compiled_binaries(kernel) for kernel in (hnr._forward_kernel, hnr._backward_kernel)] == warm


def test_autocast_over_fp32_parameters_is_upstreams_bit_for_bit():
    model = _tiny_model(torch.float32)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        want = _loss_and_grads(model, upstream=True)
        _assert_identical(_loss_and_grads(model, upstream=False), want)


def test_the_self_check_passes_every_form_on_this_gpu():
    """The warm-up's probe finds every form upstream's bit for bit at the release's head widths and on a warmed model,
    so no layer leaves the kernels: a false alarm would keep training exact but drop the fused kernels' speed."""
    model = _tiny_model(torch.float32)
    forms = {}
    for module in model.modules():
        if isinstance(module, gemma4_modeling.Gemma4TextAttention):
            for name, launch in gemma4._named_kernel_launches(module):
                forms.setdefault(launch, (module, name))
    for launch, (module, name) in sorted(forms.items(), key=lambda item: str(item[0])):
        for head_dim in (256, 512):
            form = launch._replace(head_dim=head_dim)
            assert gemma4._kernel_mismatch(module, name, torch.device("cuda"), form) is None, form
    for dtype in (torch.bfloat16, torch.float32):
        warmed = _tiny_model(dtype)
        warm_gemma4_attention_kernels(warmed)
        marked = [getattr(m, gemma4._MISMATCH_ATTR) for m in warmed.modules() if hasattr(m, gemma4._MISMATCH_ATTR)]
        assert not marked, marked


@gpu_test_main(exact_world_size=1, prefix="head_norm_rotary", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    apply_gemma4_patches()
    record_check(
        checks,
        "the_norm_matches_torchs_fused_rms_norm_and_its_rstd",
        test_the_norm_matches_torchs_fused_rms_norm_and_its_rstd,
    )
    record_check(checks, "bf16_is_upstreams_bit_for_bit", test_bf16_is_upstreams_bit_for_bit)
    record_check(checks, "every_dtype_pair_is_upstreams_bit_for_bit", test_every_dtype_pair_is_upstreams_bit_for_bit)
    record_check(checks, "zero_rows_keep_torchs_signed_zeros", test_zero_rows_keep_torchs_signed_zeros)
    record_check(
        checks,
        "outputs_are_head_major_and_take_strided_cotangents",
        test_outputs_are_head_major_and_take_strided_cotangents,
    )
    record_check(checks, "a_frozen_weight_takes_no_gradient", test_a_frozen_weight_takes_no_gradient)
    record_check(checks, "a_wrong_kernel_fails", test_a_wrong_kernel_fails)
    record_check(
        checks, "the_warm_up_compiles_every_binary_a_step_runs", test_the_warm_up_compiles_every_binary_a_step_runs
    )
    record_check(checks, "model_is_upstreams_bit_for_bit", test_model_is_upstreams_bit_for_bit)
    record_check(
        checks,
        "frozen_norms_and_recompute_are_upstreams_bit_for_bit",
        test_frozen_norms_and_recompute_are_upstreams_bit_for_bit,
    )
    record_check(
        checks,
        "autocast_over_fp32_parameters_is_upstreams_bit_for_bit",
        test_autocast_over_fp32_parameters_is_upstreams_bit_for_bit,
    )
    record_check(checks, "the_model_warm_up_covers_its_attention", test_the_model_warm_up_covers_its_attention)
    record_check(
        checks, "the_self_check_passes_every_form_on_this_gpu", test_the_self_check_passes_every_form_on_this_gpu
    )
    record_check(
        checks,
        "the_model_warm_up_covers_fp32_parameters_under_autocast",
        test_the_model_warm_up_covers_fp32_parameters_under_autocast,
    )
    return {"checks": checks, "metrics": {}}


if __name__ == "__main__":
    run()
