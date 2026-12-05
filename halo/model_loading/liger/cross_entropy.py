"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, the fused head loss a caller scoring hidden states itself runs, and the softcapped
head a model whose own head softcaps its logits under that cross-entropy runs instead."""

from __future__ import annotations

import functools
import inspect
import logging
from collections.abc import Callable
from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.kernels.softcapped_cross_entropy import is_softcapped_cross_entropy_input, softcapped_cross_entropy
from halo.models.forward_capture import capturing_forward_outputs
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field, text_config
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

logger = logging.getLogger(__name__)


# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform; checked before the backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    if skip_logits and (transform.softcap is not None or transform.vocab_size is not None):
        raise ValueError(
            f"Liger fused_linear_cross_entropy cannot reproduce the head of {type(model).__name__} "
            f"({transform}): the fused loss contracts the hidden states with lm_head.weight directly, "
            f"so a softcap or a vocabulary cut would be dropped. Set fused_linear_cross_entropy: false "
            f"in liger_kernel_config."
        )
    return skip_logits, transform


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


def _fused_causal_lm_loss(
    model: nn.Module, transform, hidden_states: torch.Tensor, labels, shift_labels, kwargs: dict
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, the logit scale folded onto them."""
    if getattr(model.lm_head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    # LigerForCausalLMLoss applies the shift, the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean
    # would normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under
    # use_liger_kernel.
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    result = LigerForCausalLMLoss(
        hidden_states=fused_hidden_states,
        lm_head_weight=model.lm_head.weight,
        labels=labels,
        shift_labels=shift_labels,
        # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
        hidden_size=model.lm_head.weight.shape[-1],
        **kwargs,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def build_lce_forward(router_aux_loss_in_head: bool = False, fp32_logits: bool = False) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform. A logit scale folds onto the hidden states
    (``(s·h) @ Wᵀ == s·(h @ Wᵀ)``), bit-exact in bf16 for power-of-two scales; a softcap or vocabulary cut is refused.
    ``router_aux_loss_in_head`` refuses ``output_router_logits``, since nothing would add that term to the
    objective. ``fp32_logits`` casts the logits of a forward that returns them, as the family's own head does. The
    backbone takes and returns the cache under the name its forward declares, since remote code keeps the legacy one."""

    @takes_legacy_cache_names
    def lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ) -> LigerMoeCausalLMOutputWithPast:
        shift_labels = kwargs.pop("shift_labels", None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag

        cache_name = resolve_cache_name(self.model.forward)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **{cache_name: cache},
            **kwargs,
        )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        logits = loss = token_accuracy = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(
                self, transform, kept_hidden_states, labels, shift_labels, kwargs
            )
        else:
            logits = transform.project(self.lm_head, kept_hidden_states)
            if fp32_logits:
                logits = logits.float()
            if labels is not None or shift_labels is not None:
                loss = self.loss_function(
                    logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **kwargs
                )

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    return lce_forward


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored), through Liger's fused linear cross-entropy: a loop over row chunks,
    each a head GEMM and a Triton cross-entropy kernel that writes the gradients in the forward, so no ``[N, V]`` logits
    plane exists. A logit scale needs a bias-free head; the softcap runs in the cross-entropy kernel. ``frozen_head``
    leaves the head out of the graph, as Liger keys the weight gradient on the weight's ``requires_grad``."""
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    fused_hidden = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    result = liger_fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
    )
    return result.loss, result.predicted_tokens


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if any(getattr(module, "base_layer", None) is head for module in base.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(base).__name__}'s output embedding, whose delta the kernel would drop"
        )
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    return functools.partial(fused_head_ce_sum, head, transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit-for-bit equality, so a signed zero or a NaN payload counts, unlike ``torch.equal``."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if not a.is_floating_point():
        return torch.equal(a, b)
    integer = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    return torch.equal(a.contiguous().view(integer), b.contiguous().view(integer))


def _softcapped_head_case_mismatch(raw: torch.Tensor, targets: torch.Tensor, softcap: float, num_items) -> str | None:
    """Which of the loss, the raw logits' gradient and the accuracy the kernel computes off the stock head over
    ``raw`` ``[R, V]``: upstream's three softcap ops in bf16, then ``ForCausalLMLoss`` through the scoped CE patch."""
    vocab = raw.shape[-1]
    stock_raw = raw.clone().requires_grad_()
    logits = stock_raw.clone()
    logits = logits / softcap
    logits = torch.tanh(logits)
    logits = logits * softcap
    stock_loss = loss_utils.ForCausalLMLoss(
        logits[None], None, vocab, num_items_in_batch=num_items, shift_labels=targets[None]
    )
    stock_loss.backward()
    supervised = targets != LABEL_IGNORE_INDEX
    stock_accuracy = ((logits.argmax(-1) == targets) & supervised).sum() / max(int(supervised.sum()), 1)

    fused_raw = raw.clone().requires_grad_()
    fused_loss, fused_accuracy, _ = softcapped_cross_entropy(fused_raw.clone(), targets, softcap, num_items)
    fused_loss.backward()
    for name, fused, stock in (
        ("loss", fused_loss, stock_loss),
        ("raw logits' gradient", fused_raw.grad, stock_raw.grad),
        ("token accuracy", fused_accuracy, stock_accuracy),
    ):
        if not _same_bits(fused, stock):
            return name
    return None


def _softcapped_head_mismatch(device: torch.device, vocab_size: int, softcap: float) -> str | None:
    """``None`` when :func:`softcapped_cross_entropy` matches the stock head bit for bit on ``device``, else what
    differs first. Rows carry every finite bf16 value and saturated and linear spans; each reduction runs at each
    supervised count Triton specializes (one, a multiple of 16, any other), the sum under a loss gradient off 1.0, so
    the probe also compiles every binary a step launches."""
    generator = torch.Generator().manual_seed(0)
    rows = 20
    every_value = torch.arange(-(2**15), 2**15, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    every_value = every_value[~every_value.isnan()]
    tiled = every_value[torch.randperm(every_value.numel(), generator=generator)].repeat(
        -(-vocab_size // every_value.numel())
    )
    scales = torch.logspace(-1.0, 2.0, rows - 1)[:, None]
    raw = torch.cat(
        (tiled[None, :vocab_size], (torch.randn(rows - 1, vocab_size, generator=generator) * scales).bfloat16())
    )
    for supervised in (rows - 1, 16, 1):
        targets = torch.randint(0, vocab_size, (rows,), generator=generator)
        targets[1] = raw[1].float().argmax()
        targets[supervised:] = LABEL_IGNORE_INDEX
        for num_items in (None, torch.tensor(supervised + 5)):
            mismatch = _softcapped_head_case_mismatch(
                raw.to(device), targets.to(device), softcap, None if num_items is None else num_items.to(device)
            )
            if mismatch is not None:
                reduction = "a mean" if num_items is None else "a sum"
                return f"the {mismatch}, under {reduction} over {supervised} supervised target(s)"
    return None


def _softcapped_head_forward(wrapped: Callable, backbone: nn.Module, softcap: float) -> Callable:
    """A forward running ``wrapped`` over no logits position and scoring the backbone's last hidden state through the
    model's ``lm_head`` and :func:`softcapped_cross_entropy`, when ``skip_logits`` says so (unset: a training forward
    with labels) and ``logits_to_keep`` keeps every position. Logits the kernel does not take go through the stock
    softcap and loss; any other forward is ``wrapped``'s."""

    def softcapped_head_forward(self, *args, labels=None, skip_logits=None, logits_to_keep=0, **kwargs):
        shift_labels = kwargs.pop("shift_labels", None)
        has_labels = labels is not None or shift_labels is not None
        if skip_logits and not has_labels:
            raise ValueError("skip_logits is True, but labels and shift_labels are None")
        fused = (self.training and has_labels) if skip_logits is None else skip_logits
        if not fused or not isinstance(logits_to_keep, int) or logits_to_keep != 0:
            if shift_labels is not None:
                kwargs["shift_labels"] = shift_labels
            return wrapped(self, *args, labels=labels, logits_to_keep=logits_to_keep, **kwargs)

        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        # An empty position index: the model's own head projects nothing, and a tensor, unlike an int, never narrows
        # the decoder (Gemma 4 slices its KV-shared layers to an int `logits_to_keep`).
        no_positions = torch.empty(0, dtype=torch.long, device=(labels if labels is not None else shift_labels).device)
        with capturing_forward_outputs(backbone, lambda output: output.last_hidden_state) as captured:
            outputs = wrapped(self, *args, labels=None, logits_to_keep=no_positions, **kwargs)
        if len(captured) != 1:
            raise RuntimeError(
                f"The softcapped head expects {type(self).__name__}'s backbone to run once per forward; it ran "
                f"{len(captured)} times."
            )
        if getattr(outputs, "aux_loss", None) is not None:
            raise ValueError(
                f"{type(self).__name__} returned a router aux loss, which the softcapped head does not add. Set "
                f"HALO_SOFTCAPPED_HEAD=0 to keep the model's own head and loss."
            )
        raw = self.lm_head(captured[0])
        vocab = raw.shape[-1]
        shifted = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:] if shift_labels is None else shift_labels
        targets = shifted.contiguous().view(-1).to(raw.device)
        if is_softcapped_cross_entropy_input(raw.view(-1, vocab)):
            loss, accuracy, entropy = softcapped_cross_entropy(
                raw.view(-1, vocab), targets, softcap, num_items_in_batch
            )
            outputs["token_accuracy"], outputs["token_entropy"] = accuracy, entropy
            outputs["logits"] = None
        else:
            logits = raw / softcap
            logits = torch.tanh(logits)
            logits = logits * softcap
            loss = self.loss_function(
                logits, labels, vocab, num_items_in_batch=num_items_in_batch, shift_labels=shift_labels
            )
            outputs["logits"] = logits
        outputs["loss"] = loss
        return outputs

    softcapped_head_forward.__signature__ = _with_keyword(inspect.signature(wrapped), "skip_logits", None)
    return softcapped_head_forward


def _with_keyword(signature: inspect.Signature, name: str, default) -> inspect.Signature:
    """``signature`` with a keyword-only ``name`` before its ``**kwargs``, so a probe of the forward's inputs finds it."""
    parameters = list(signature.parameters.values())
    split = next((i for i, p in enumerate(parameters) if p.kind is inspect.Parameter.VAR_KEYWORD), len(parameters))
    added = inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=default)
    return signature.replace(parameters=parameters[:split] + [added] + parameters[split:])


def bind_softcapped_head(model: nn.Module) -> bool:
    """Bind the softcapped head as the forward of ``model``, whose own forward softcaps its ``lm_head`` logits with
    ``final_logit_softcapping`` (``/ cap``, ``tanh``, ``* cap``) and scores them with ``ForCausalLMLoss`` under the
    scoped Liger CE patch: a training forward with labels then returns that loss bit for bit, every gradient included,
    with ``logits=None``, ``token_accuracy`` and ``token_entropy`` (:func:`softcapped_cross_entropy`). Probes the
    kernel against the stock head on the current GPU first, which compiles every binary a step launches; returns
    whether it bound, warning on a mismatch."""
    model = base_transformers_model(model)
    wrapped = type(model).forward
    missing = [name for name in ("labels", "logits_to_keep") if name not in inspect.signature(wrapped).parameters]
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    vocab_size = get_config_field(text_config(model.config), "vocab_size")
    head = model.get_output_embeddings()
    if missing or transform.softcap is None or transform != HeadTransform(softcap=transform.softcap):
        raise ValueError(
            f"The softcapped head reproduces a forward that takes labels and logits_to_keep and only softcaps its "
            f"logits; {type(model).__name__} (forward without {missing}, head transform {transform}) does not."
        )
    if getattr(head, "out_features", None) != vocab_size:
        raise ValueError(
            f"The softcapped head scores the {vocab_size}-token vocabulary {type(model).__name__}'s loss views its "
            f"logits as, but its output embedding has {getattr(head, 'out_features', None)} columns."
        )
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    device = torch.device("cuda", torch.cuda.current_device())
    mismatch = _softcapped_head_mismatch(device, vocab_size, float(transform.softcap))
    if mismatch is not None:
        logger.warning(
            f"The softcapped head differs from {type(model).__name__}'s own head on {torch.cuda.get_device_name(device)} "
            f"in {mismatch}, so the model keeps its own head and loss."
        )
        return False
    model.forward = MethodType(
        _softcapped_head_forward(wrapped, hidden_state_backbone(model), float(transform.softcap)), model
    )
    return True
