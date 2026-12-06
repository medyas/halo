# Gemma 4 MoE

`Gemma4ForConditionalGeneration` is Google's MoE with the router outside the EP-wrapped module, plus KV-shared layers and `attention_k_eq_v` patterns. EP and ETP (pure at `ep_size=1`, or with EP) are supported; TP / CP wrappers are not implemented because of the attention quirks described below.

Per-axis support: [Compatibility matrix](README.md#compatibility-matrix).

## EP layer

`EPGemma4MoELayer` (`halo/distributed/expert_parallel/families/gemma4.py`) replaces `Gemma4TextExperts`.

- The router is a sibling of the experts, not a child: `Gemma4TextRouter` lives in `Gemma4TextDecoderLayer` next to them. The wrapper only replaces the experts; the router stays FSDP-managed.
- Routing input: pre-normalized weights from the sibling router (per-expert-scaled, not raw logits).
- Activation: tanh-GeGLU (fused gate_up), run through the fused Triton kernel (`halo/kernels/fused_glu.py`) when the activation is the genuine `gelu_pytorch_tanh`; logged as `glu_combine=gelu_tanh`.
- Norms: `Gemma4RMSNorm` (scaled and weightless) runs torch's fused `F.rms_norm`, which normalizes and multiplies the weight in fp32 and casts once, in Gemma's own order. The Liger spec takes the norm role from upstream with `rms_norm_kernel="native"` and `rms_norm_casting_mode="gemma"`.
- Liger: every decoder layer keeps a dense `Gemma4TextMLP` beside its experts, which the EP layer never touches. Halo's delegating spec fuses it (`geglu`, probing the activation the same way) so it stays fused under EP, and takes the norms as above; upstream's `gemma4_text` applier serves the fused loss.

    The fused loss is forced off for `Gemma4ForConditionalGeneration` checkpoints, whose own head runs ([Liger Kernels](../optimization/liger-kernels.md#fused-loss-under-a-multimodal-wrapper)).

- Storage: `gate_up_proj [E, H, 2M]`, `down_proj [E, M, H]` (matmul convention; the HF checkpoint is `[E, 2M, H]` / `[E, H, M]`, transposed on load). Compute via Grouped GEMM.

### Precision flags

Gemma 4's router sitting outside the EP layer changes how the precision flags behave:

- `fp32_router` is a no-op, because it controls the EP layer's internal router and Gemma 4's lives outside it. The shipped configs leave it unset.
- `fp32_experts: true` upcasts the precision-sensitive expert weights; the SFT recipe and the full-weight ep4 RL recipe set it.
- `fp32_non_ep_params: true` is **refused at model load** under EP, off `config.json` and before the process groups (`reject_unsupported_model` in `halo/model_loading/parallel/load_rules.py`, driven by the family spec's `supports_fp32_non_ep_params`). Train Gemma 4 experts-distributed in plain bf16.

    Gemma 4's norms re-emit activations at weight dtype, so the upcast feeds fp32 tokens into DeepEP's 2-byte transport. Without the gate it surfaces as a raw C++ assert at the first dispatch, after the whole multi-GPU load. See [Precision control](../parallelism/expert-parallelism.md#precision-control).

Gemma 4's softmax router has no native aux-loss term (no `router_aux_loss_coef` field, no aux term in the loss) and the EP layer has no bias-update path, so no load balancing is available. `auto` resolves to `none` with a warning; set `moe_balancing: none` explicitly to state that deliberately. An explicit `aux_loss` finds no coefficient, stays off, and stamps the config so `MoEMetricsCallback` declines to wire itself.

Under `none` nothing is stamped, but `output_router_logits: true` in `model_init_kwargs` cannot bring the `moe/*` load metrics back either: no Gemma 4 config level declares that field, so `apply_config_overrides` rejects the override at load. See [Gemma 4 has no balancing path](../training-methods/callbacks.md#gemma-4-has-no-balancing-path).

The router's top-k field is spelled `top_k_experts` (not `num_experts_per_tok`) and lives on the text sub-config, along with `num_experts`. Halo's shared detection reads both, so `moe/*` metrics and the S-MFU sparsity factor use the real top-k.

## Fused head norms and rotary

Each attention layer normalizes its query and key heads (`q_norm`, `k_norm`, fp32 with a weight), rotates them, normalizes its values without a weight, and transposes all three head-major. Upstream runs that chain as some twenty elementwise kernels per layer, each reading and writing the projection again.

`apply_gemma4_patches` (`halo/models/families/gemma4.py`) replaces `Gemma4TextAttention.forward` through `patch_layer_forward` with a copy that hands each projection to one Triton kernel per direction (`halo/kernels/head_norm_rotary.py`):

- The kernel reads the projection once and writes the `[B, H, S, D]` layout attention consumes, contiguous, bit for bit what upstream's ops compute over Halo's Liger norm (torch's fused `F.rms_norm` in Gemma's casting): the norm's row sum in torch's reduction order, its weight multiplied in fp32 and one rounding, then the rotary's own roundings of `q * cos`, `rotate_half(q) * sin` and their sum. Queries and keys come out in the projection's dtype promoted with the rotary tables', as upstream's rotary promotes (fp32 under autocast over fp32 parameters), and values in the projection's. A global layer's keys-as-values (`attention_k_eq_v`) come out of the same read: rotated keys and weightless-normed values.
- The partial rotary of the global layers runs exactly: the identity half of the table (cos 1, sin 0) is applied, not skipped.
- The backward recomputes the norm from the saved projection, rotates the gradient back with autograd's roundings, and writes torch's input gradient in one pass; keys-as-values round each norm's input gradient before their sum, as autograd does. The weight gradient takes the norm's output gradient and rstd the pass writes, through [Norm weight gradients](#norm-weight-gradients).
- Sizes and strides are runtime arguments, so one compile per head width, dtype and flag set serves every batch and length. `finalize_loaded_model` compiles, forward and backward, every form the layers reach: each layer's calls (which norms carry a scale, a separate value projection or keys as values, the head width) at each compute dtype its stored one admits. fp32 parameters also compute in bf16 and fp16, with the norm weights and rotary tables cast along by a mixed-precision policy or left fp32 under autocast.

The replacement keeps upstream's KV-shared, cache and `store_full_length_kv` branches; a tensor off CUDA, or in fp64, runs upstream's forward. So does a layer whose norms are upstream's own `Gemma4RMSNorm` (`use_liger_kernel: false`), whose mean and rounding differ from torch's fused norm, with one warning. So does a layer whose norm weight the kernels cannot read as a full `[head_dim]` tensor on the projection's device, with one warning per cause: a norm wrapped as its own FSDP2 unit holds a DTensor shard until its own forward's all-gather, which the kernels bypass. Upstream builds `v_norm` without a scale; a scaled one beside keys as values, which the kernel writes unweighted, runs upstream's forward too. After compiling them, the warm-up runs each form once on a seeded probe against upstream's chain over the layer's own norm, and compares output, input gradient and weight gradient in raw bits, on a token of zeros and tokens of `-0.0` and `+0.0` gradient as well: another GPU's code generation could contract a multiply-add the kernels emulate otherwise. Each input gradient negates by a multiply, since Triton's unary minus is `0 - x`, which turns `-0.0` positive and would lose torch's signed zero on such a row; the rotary's gradient adds the `+0.0` that autograd sums in from the zero-filled half of each `rotate_half` slice gradient, as upstream's does. A layer reaching a form that differs runs upstream's forward, with a warning naming the form and the first differing stage. The probe takes no collective; its verdict depends on the GPU model, the build and the seeded inputs alone. A changed upstream signature raises at load. `HALO_GEMMA4_HEAD_NORM_ROTARY=0` leaves upstream's forward ([Configuration Reference](../reference/configuration-reference.md#environment-variables)).

`tests/gpu/kernels/test_head_norm_rotary.py` holds outputs and input gradients to upstream's modules in raw bits, zero rows included, over Halo's Liger norm, and the weight gradient with torch's fused backward, and checks that the self-check passes every form at head widths 256 and 512. On one H200 at 4,096 tokens, batch 1, the q/k/v chain's forward and backward take about 0.69 ms per layer against 1.3 to 1.6 ms unfused, before the weight-gradient kernel below; torch's weight-gradient kernel was most of that backward.

## Fused sandwich norms

A MoE decoder layer wraps each branch in RMSNorms at the hidden width (2,816 on 26B-A4B): after attention a post norm and the residual add, then a pre norm for the dense MLP and another for the experts over the same sum; after the feed-forward a post norm on each branch, their sum, an outer post norm, the residual add and the layer scalar. Upstream runs those as ten norm and elementwise kernels forward, each reading and writing a `[tokens, 2816]` tensor.

`apply_gemma4_patches` also replaces `Gemma4TextDecoderLayer.forward` through `patch_layer_forward` with a copy that hands each side to one Triton kernel per direction (`halo/kernels/sandwich_norms.py`); the attention, dense MLP, router and experts still run through their own calls, so their hooks fire:

- The attention side reads the attention output and the residual once and writes the new residual, the router's `[rows, width]` view of it, and both pre norms' outputs. The feed-forward side reads both branch outputs and the residual and writes the layer's output.
- Each norm reproduces torch 2.11's vectorized fused RMSNorm in Gemma's casting at this width: 128 threads per row, four elements per load, each thread's fused multiply-add chain, the warp shuffle tree, an IEEE division by the width and `rsqrt`, then `weight * (rstd * x)` with one rounding. Each add and the scalar product round where upstream's ops do.
- The backward recomputes the norms from the saved inputs and writes each input gradient as torch's vectorized backward does, nvcc's contraction included. The residual's gradient is summed in autograd's order: the residual add's, then the router view's (its own gradient plus the expert pre norm's), then the pre norm's, each rounded. The post-attention norm's input gradient comes from torch's own fused RMSNorm backward, and every weight gradient through [Norm weight gradients](#norm-weight-gradients).

Only a layer the kernels match exactly takes them: a MoE layer without per-layer inputs, every sandwich norm on Halo's Liger norm with a weight, every weight a plain full `[hidden]` Parameter in the hidden states' dtype and device, a layer scalar without a gradient, and no autocast. Anything else runs upstream's forward, with one warning per cause. Under FSDP2 a norm weight is a DTensor outside its unit's forward; the per-layer units the decoder wrap builds hold plain weights inside it. An activation torch's norm would read unvectorized (misaligned) runs upstream's ops from that point. The warm-up compiles both kernels at each compute dtype the layers reach and runs a seeded probe against upstream's ops over the layer's own norms, as the head-norm check does; a form that differs sends its layers to upstream's forward with a warning naming the side and stage. A changed upstream signature raises at load. `HALO_GEMMA4_SANDWICH_NORMS=0` leaves upstream's forward ([Configuration Reference](../reference/configuration-reference.md#environment-variables)).

`tests/gpu/kernels/test_sandwich_norms.py` holds a release-width layer's output, input gradient and every parameter gradient to upstream's in raw bits at 1k x1, 4k x1 and 1k x4, in fp32, with frozen norms and with a padded tail of zero-gradient rows, and checks that a wrong kernel argument fails both the layer comparison and the probe. On one H200 the replaced ops take 0.34 ms of GPU time per layer, forward and backward, against 0.52 ms unfused at 4,096 tokens, batch 1 or 4 by 1,024: about 5 ms per step over 30 layers.

## Norm weight gradients

Both fused norm kernels hand each weight gradient, the sum over rows of the norm's output gradient times its input times rstd, to `rms_norm_weight_grad` (`halo/kernels/rms_norm_weight_grad.py`), bit for bit what torch's fused RMSNorm backward writes. Below 256 rows, and past 65,536 rows of a norm narrower than half the GPU's SMs times 32 columns, torch splits the rows or shrinks its tile, and its own kernel runs. Everywhere else torch runs one block of 32 by 32 threads per 32 columns: each thread chains a fused multiply-add over 8 consecutive rows of every 256-row tile, and an xor shuffle sums each column's 32 chains. That is 8 blocks for a 256-wide head norm, whatever the rows; at 4,096 tokens the sliding query norm's 65,536 rows took about 0.15 to 0.3 ms per call.

There a Triton kernel runs the same chains in the same row order and sums them in the same tree. A head norm gives each chain its own program, 256 or 512 programs of one warp each, and the last program of each 32-column tile to finish sums the tile's columns, through an arrival counter per stream that it resets. The sandwich norms' 88 tiles at width 2,816 already fill the GPU, so each program holds all 32 chains of its tile. A row past the end adds `+0.0` as torch's bounds-checked tile does, which can turn a `-0.0` sum positive.

The warm-up compiles the kernel for each compute dtype and width the layers reach and holds it to torch's kernel on a seeded probe of 4,389 rows, in raw bits, at the compute dtype and in fp32: bf16 rounding hides most order differences, fp32 does not. A form that differs keeps torch's kernel with a warning, as does a row base off 16-byte alignment and any width off a multiple of 32. `HALO_NORM_WEIGHT_GRAD_KERNEL=0` keeps torch's kernel ([Configuration Reference](../reference/configuration-reference.md#environment-variables)).

`tests/gpu/kernels/test_rms_norm_weight_grad.py` holds it to torch in raw bits at the 26B-A4B row's shapes at 1k, 4k and 16k tokens, on partial tiles, signed zeros and non-finite values, in bf16, fp16 and fp32, and through both callers. On one B300 the sliding query norm at 4,096 tokens takes about 49 µs against torch's 150 to 190 µs, and the global query norm about 120 µs against 300 µs. Each call costs about 6 µs more host time than torch's.

## Router kernels

The patched `Gemma4TextRouter.forward` (`HALO_GEMMA4_ROUTER_KERNELS=0` leaves upstream's, [Configuration Reference](../reference/configuration-reference.md#environment-variables)) runs two of upstream's steps on kernels, bit for bit; a changed upstream signature raises at load.

**Input norm, scale and scalar.** Upstream normalizes the router's input with a weightless norm, multiplies by `scale`, then by `scalar_root_size`: three kernels forward and five backward, each rounding to the input's dtype. `router_input_norm` (`halo/kernels/sandwich_norms.py`) runs them as one kernel per direction in torch's fused norm arithmetic and the same roundings, and leaves the scale's gradient to autograd's own row sum of the rounded per-element products. On one B300 the forward and backward together take about 46 µs against 117 µs at 4,096 tokens, 2.1 ms a step over 30 layers. Only a router whose norm is Halo's Liger norm (torch's fused RMSNorm), with a plain `scale` Parameter in the input's dtype, off autocast, on rows torch's norm reads vectorized, takes it; anything else runs upstream's ops, with one warning per cause. The warm-up compiles each compute dtype of each router's scale and checks it against upstream's ops on a seeded probe, in raw bits, with rows of zeros, of zero gradient and of squares past fp32; a form that differs sends its routers to upstream's ops with a warning. Its input gradient negates by a multiply, as the head-norm kernels' does.

**Per-expert scale gradient.** The router scales each token's top-k weights by `per_expert_scale[top_k_index]`. torch computes that gather's backward with its sorted index-put kernel: a stable sort of the indices, then one warp per run of an expert's slots, in which lane `L` sums slots `L`, `L + 32`, ... of the whole 32-slot passes, a shuffle tree sums the lanes, lane 0 adds the remaining slots in order, and the zeroed gradient adds the total. One warp scans each expert's whole run, so the step waits on the most-routed expert: at 4,096 tokens and top 8 on one B300 the backward took 180 to 360 µs per layer. The router gathers through `index_gather` (`halo/kernels/index_gather.py`), whose backward sorts the indices as narrow keys and runs a Triton program per expert over the same lanes, tree and tail, about 35 to 40 µs per layer at 4,096 tokens. The warm-up checks each compute dtype of each router's scale against torch's backward on a seeded probe with runs shorter than a warp, of whole passes and with tails, in raw bits at that dtype and in fp32, then loads torch's sort for each size class. A form that differs keeps torch's backward with a warning, as does a scale held as a tensor subclass.

`tests/gpu/kernels/test_router_input_norm.py` and `tests/gpu/kernels/test_index_gather.py` hold both to torch in raw bits at the 26B-A4B router's shape at 1k, 4k and 16k tokens (uniform, skewed and single-expert routing for the gather), on signed zeros and extreme values, in bf16, fp16 and fp32, and through the whole router against upstream's.

## Why TP and CP aren't supported

Gemma 4 attention uses two patterns that need bespoke wrappers:

- The trailing `num_kv_shared_layers` decoder layers (KV-shared layers) reuse an earlier layer's K/V. Naive TP would clone the cache; a CP wrapper would have to track the shared-from layer's sequence slice.
- With `attention_k_eq_v` set, the K projection is reused as V (one linear), which the standard colwise Q/K/V plan cannot shard.

No Gemma 4 attention class appears in `TP_SHARDABLE_ATTENTION_CLASSES` (`halo/distributed/tensor_parallel/parallelize_attention.py`) or in the CP wrapper registry (`halo/distributed/context_parallel/families.py`), so neither mode patches Gemma 4 attention.

Pipeline parallelism refuses Gemma 4 (`GEMMA4_PP`): the per-layer embeddings are sliced by enumerate position, which a sliced layer list re-bases, and the KV-shared layers read an earlier layer's K/V through a forward-threaded dict a stage boundary breaks ([Pipeline Parallelism](../parallelism/pipeline-parallelism.md#model-support)).

ETP only shards the expert FFN weights (gate/up/down), leaving attention untouched and the sibling `Gemma4TextRouter` FSDP-managed and replicated across ETP ranks. The fused-GLU `gate_up_proj` is split into separate `gate_proj`/`up_proj` shards at init so each rank holds matching gate/up positions on the intermediate dim. See [Expert Tensor Parallelism](../parallelism/expert-tensor-parallelism.md).

## Softcapped head

Gemma 4's head divides its logits by `final_logit_softcapping` (30), takes `tanh` and multiplies back, three bf16 ops that each write a `[tokens, vocab]` plane, before `ForCausalLMLoss` upcasts them to fp32 for Liger's cross-entropy. Under the scoped CE (`cross_entropy` on, the default; FLCE off) the family's Liger spec declares `softcapped_head`, and a direct load binds a forward (`bind_softcapped_head`, `halo/model_loading/liger/cross_entropy.py`) that runs the model over no logits position and scores the last hidden state through `lm_head` and one Triton kernel each way (`halo/kernels/softcapped_cross_entropy.py`). The forward pass reads the raw logits once, softcapping in registers, and writes each row's loss, max and sum; the backward recomputes the softmax from those and overwrites the raw logits with their gradient. Neither the softcapped logits nor the fp32 copy is ever built.

The kernels are bit for bit with the stock head, the loss and every gradient, signed zeros included. Each softcap op rounds to bf16 where torch rounds: the division by a scalar is torch's multiply by its fp32 reciprocal, and `tanh` is `tanh.approx.f32` on the upcast value, which torch's CUDA `tanh` equals on every bf16 input once rounded (libdevice's `tanhf` runs flush-to-zero under Triton and zeroes subnormals). The backward runs autograd's nodes in the dtype's operators and compiles without fp contraction, which would fold `1 - t * t` into one rounding. The row reductions run Liger's loop at Liger's block, warps and four-element thread layout, so they sum in its order. The loss is torch's sum over every row, and a row labeled -100 writes Liger's zeros. Only a training forward with labels that keeps every position takes it; an eval forward, a forward without labels, `skip_logits=False` or a nonzero `logits_to_keep` runs the model's own forward. Such a forward returns `logits=None` with `token_accuracy` (an argmax hit rate, exact) and `token_entropy` (the softmax entropy in fp32), which SFT logs as `mean_token_accuracy` and `entropy`.

At bind the kernel runs a seeded probe against the stock head on the current GPU: every finite bf16 value and saturated and linear rows, under a mean and a sum, at each supervised count Triton specializes; the targets' alignment is not keyed, so the shifted labels of a batch-1 row, eight bytes past an aligned start, reach the binary the probe built. The loss, the raw logits' gradient and the accuracy are compared bit for bit; a difference keeps the model's own head with a warning naming it. No CUDA, ROCm (the tanh is inline PTX), TP, CP or PP (CE is off there), or `HALO_SOFTCAPPED_HEAD=0` binds nothing ([Configuration Reference](../reference/configuration-reference.md#environment-variables)). A model returning a router aux loss raises. `tests/gpu/kernels/test_softcapped_cross_entropy.py` holds the loss and the logits, hidden and embedding gradients to the stock head's bits at the release width and vocabulary, 1k x1, 4k x1 and 1k x4, and tiny bound models to their own forward.

## Buffer fixes

`finalize_loaded_model()` (`halo/model_loading/finalization.py`), run by every load path, restores two buffers that meta-device init drops. A `_NON_PERSISTENT_FIXERS` fixer (`halo/model_loading/buffer_repair.py`) restores `embed_scale`, the `sqrt(hidden_dim)` scaled-word-embedding factor, from the `scalar_embed_scale` the embedding keeps beside it. The `_ROTARY_FIXERS` chain recomputes the per-layer-type RoPE `inv_freq` buffers, `full_attention_inv_freq` and `sliding_attention_inv_freq`, in FP32.

## Export

An exported `config.json` states the full-attention layers' geometry as transformers 5.24's
`per_layer_config` rather than the hub's flat `global_head_dim` / `num_global_key_value_heads`; both
pinned engines read it ([Exported `config.json`](../reference/checkpoints.md#exported-configjson)).

Both pinned engines read the fused expert pair the gather emits, so RL weight sync runs on either
`rollout_backend`. On SGLang it needs this repo's image: the router folds `scale` into its norm once
behind a latch, so a synced router weight would never reach routing, and `Dockerfile.sglang` patches
that (`docker/sglang/patches/`). Gemma 4 has no routing replay on either engine
([Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves)).

## Configs

Gemma-4 26B-A4B (30 EP layers, `Gemma4ForConditionalGeneration`) trains text-only under EP=8 at 32,768 max length. Example: `examples/sft/gemma4/gemma4-26b-a4b-ultrachat-ep.yaml`. The multimodal class loads either way, but a text-only dataset takes the **text** data path, which is what makes `packing` legal here ([SFT — VLMs](../training-methods/sft.md#vision-language-models)).

`text_only_model` is refused for `gemma4`: transformers' CausalLM mapping names `Gemma4ForConditionalGeneration` itself, so no text-only sibling exists to drop the vision tower into (`resolve_auto_model_class`).

The DPO and SMPO configs (`examples/preference/gemma4/`, EP=8 at 4,096 tokens) keep gradient checkpointing and reserved 47 and 62 GiB per GPU over three steps at a full-length chosen/rejected pair; without it they reserved 98 and 111 GiB. The reward config (`examples/reward/gemma4/`) trains without it, reserved 96 GiB and so needs B200/B300; on 80 GB parts pass `--gradient_checkpointing=true`. The 32k SFT config keeps it.

Online GRPO: `examples/grpo/online/gemma4/online-grpo-gemma4-26b-a4b-dapo-math.yaml`. Async GRPO with Environments: `examples/grpo/environmental/gemma4/vllm/` plus the `sglang/` ep1 siblings; both need `use_chunked_grpo_logprobs` for the 262k vocabulary, and the chunked sweep applies the head's `final_logit_softcapping` ([Memory and Throughput](../training-methods/async-grpo/performance.md#chunked-log-probs)). Either `rollout_backend` takes the weight sync ([Export](#export)).

Gemma 4's bf16 log-probs carry several nats of noise at low-probability tokens on every bf16 path, the engines and the trainer alike, while fp32 agrees to 0.001. That noise enters the importance ratios, so the engine startup probe compares only the positions the model scores confidently ([Engine reference](../training-methods/async-grpo/objective.md#engine-reference)). Router logits sit near 0.02 to 0.06, so top-k margins are thin and exact ties common. vLLM keeps fp32 router logits where the trainer and SGLang round to bf16, so routing differs on about half of the (layer, token) pairs of fixed text (48.9%, stock bf16 against fp32). The family has no routing replay, and forcing routing alone would not close the gap: on CPU kernels against fp32 it moves 0.68 nats to 0.62, attention at fp32 to 0.59, and both to 0.21.

Attention LoRA (the `-lora-` recipes) adapts the language model alone. The vision tower's
projections carry the same `q_proj`…`o_proj` names but are `Gemma4ClippableLinear`, a wrapper holding
its weight in a child `nn.Linear` that PEFT cannot decompose, so they are excluded from injection with
a warning naming the count ([PEFT](../optimization/peft.md#targets-peft-cannot-adapt)); the vision
MLP spells `gate_proj`/`up_proj`/`down_proj` the same way, so those names collect exclusions there too
(under EP the expert peel takes them first). `all-linear` resolves to the inner `nn.Linear` and adapts
the tower too.

Gemma 4's full-attention layers run at `global_head_dim=512`, which every FlashAttention kernel and cuDNN SDPA reject (FA2 caps at 256; FA4's SM100 kernel overflows tensor memory).

`load_distributed_model` redirects any FlashAttention impl to SDPA for Gemma 4, then `patch_sdpa_for_wide_heads()` forces the mem-efficient SDPA kernel, the only backend handling this head dim, with manual KV repeat (`use_gqa_in_sdpa → False`). That avoids the math kernel's `[B, heads, S, S]` score matrix, which OOMs at seq 32k. Set `attn_implementation: sdpa` to skip the warning.

On CUDA the model is then built with the attention implementation `sdpa_flex_sliding`, which the frozen reference and teacher loader picks too; how it works is in [Flash Attention](../optimization/flash-attention.md#sliding-window-and-wide-head-layers-on-sdpa). On Gemma 4 26B-A4B (one B300, `tests/gpu/profiling/benchmark_gemma4_attention.py`, fwd+bwd per layer, Blackwell image):

- Sliding layers (head_dim 256, window 1,024) run compiled FlexAttention: 0.55 / 1.91 / 7.86 ms at 2,048 / 8,192 / 32,768 tokens, against 4.65 / 61.8 / 941 ms for mem-efficient SDPA with its dense mask. A row of at most 1,024 tokens keeps base's call, mem-efficient SDPA under transformers' dense mask; `HALO_SHORT_SLIDING_ATTENTION=1` drops that mask and runs them on FA3 on Hopper, FlexAttention elsewhere ([Sliding layers no longer than their window](../optimization/flash-attention.md#sliding-window-and-wide-head-layers-on-sdpa)), which changes the bf16 arithmetic. It stays opt-in: on `gemma4-26b-a4b-sft-ep2` on 2× B300 (2 repeats a side) it fails the kit's loss checks at 1,024 tokens, `loss_mean` at batch 1 (-0.99% against about 0.6% allowed) and step 2 at batch 16 (-7.4%).
- Global layers (head_dim 512) run matmul attention within the 2 GiB score budget (rows up to 4,729 tokens at batch 1, 1,024 x16 included): 2.43 / 9.58 ms at 2,048 / 4,096 tokens on one H200 (Hopper image), against 8.24 / 24.3 ms for mem-efficient SDPA. The passes between its two GEMMs run as [fused score-softmax kernels](../optimization/flash-attention.md#sliding-window-and-wide-head-layers-on-sdpa) that keep torch's bits (`HALO_FUSED_GLOBAL_SOFTMAX=0` turns them off).
- Past the budget an unpadded row's global layers run tiled causal attention, which saves no scores: 12.5 / 44.6 / 166 ms at 8,192 / 16,384 / 32,768 tokens, against 81.5 / 291 / 1,116 ms for mem-efficient SDPA, the kernel they would run there otherwise. It changes the bf16 arithmetic. On `gemma4-26b-a4b-sft-ep2` on 2× B300 it passed every kit check, the step-2 band included, at each point measured past the budget (4,096 x4, 8,192 x1, 16,384 x1). Run on every causal call, within the budget too, it bought no time at 1,024 x1 and 4,096 x1 and failed the step-2 band at 1,024 x1 and 2,048 x1, so it runs only past the budget. `HALO_TILED_GLOBAL_ATTENTION=0` keeps mem-efficient SDPA there. A packed row's global layers past the budget run mem-efficient attention over each document's own tiles, and a padded row's mem-efficient SDPA. FlexAttention only fits shared memory at head_dim 512 with its smallest tiles, and those are slower than SDPA.
- The vision tower (bidirectional) keeps SDPA. `HALO_FLEX_SLIDING=0` keeps plain SDPA for every layer.

End to end, Gemma 4 26B-A4B full SFT at EP2 on 2× B300 without gradient checkpointing runs 14,980 cluster tok/s at 2,048 tokens and 16,204 at 16,384 in the [framework comparison](../optimization/throughput-benchmarks.md#full-parameter-sft-framework-comparison). Plain SDPA, measured in a separate run set, runs 11,152 and 4,124 (1.34× and 3.93× across the two sets), at 237.6 against 225.0 GiB peak at 16,384.

The KV-repeat override is not what makes the global layers legal, since transformers 5.24 disables GQA above head_dim 256 itself. It stays because the patch pins mem-efficient as the *only* enabled backend process-wide, where native `enable_gqa` for the 256-dim sliding layers is unverified; the manual repeat is the one measured path. See [Flash Attention](../optimization/flash-attention.md#model-specific-handling).

Gemma 4 never reaches a varlen kernel, so `select_data_collator` rejects `padding_free` for it. The gate is the resolved `_attn_implementation`, and only `flash_attention_2/_3/_4` qualify. `packing: true` (what the example config uses) still isolates documents through per-document `position_ids`, at the cost of a dense mask over the flattened batch (side up to `per_device_train_batch_size * max_length`) instead of `cu_seqlens` ([Collators](../data/collators.md)).

## Tool-call rows

Gemma 4's `generation_config.json` lists `<|tool_response>` beside `<eos>` and `<turn|>`, so a served turn
stops right after a call, and training ends a call's span there: a row ending on a call trains
`<|tool_call>…<tool_call|><|tool_response>` with no `<eos>` after it. Both the hub template and
`gemma4-reasoning-effort.jinja` write the tool's reply inside the same model turn and the answer after it
with no new `<|turn>model`, so the span restarts after `<tool_response|>`: a tool round trains the call and
its stop, then the answer and `<turn|>`, never the reply
([Collators](../data/collators.md#eos-pad-and-the-response-template)).

## RL chat template

The async GRPO recipes pin `jinja-templates/gemma4/gemma4-reasoning-effort.jinja` with `force_chat_template: true`,
and the servers run the same file (`VLLM_CHAT_TEMPLATE` / `SGLANG_CHAT_TEMPLATE` in the compose files). It
is the hub template reduced to text-only tool use, with the media placeholders and the Gemma-native
`tool_responses` branch dropped and an assistant turn rendering whatever reasoning it carries. It adds a
system-turn line stating the episode's `reasoning_effort`, which the hub template has no variable for
([Effort templates](../training-methods/async-grpo/reasoning.md#effort-templates)).

- Thinking is on unless `enable_thinking` is `false`. The hub defaults it off; the vLLM server sets it from
  `reasoning_effort` where the request does not, and the trainer's renders set it only to turn it off, so this
  default keeps the two prompts identical.
- `false` renders the hub's thinking-off form: no `<|think|>` marker, a model turn opened with an empty, closed
  `<|channel>thought\n<channel|>`, nothing after a tool response, and no system turn with nothing to say
  ([Thinking off](../training-methods/async-grpo/reasoning.md#thinking-off)).
- A turn carrying no reasoning renders no thought channel, as in the hub template, so a history without carried
  reasoning holds no empty block and `preserve_thinking` changes nothing.

`tests/cpu/config/test_gemma4_effort_template.py` holds each switch value to the hub render.
