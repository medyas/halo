# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep2
- Best-use tracks: modal, nebius, firecrawl
- Team lead: @medyas
- Branch of the public fork that holds the final code: opt-gemma-final

## What changed and why

Gemma 4's per-layer elementwise work runs as fused Triton kernels that reproduce upstream transformers bit for bit: the q/k/v head RMSNorms with rotary, the sandwich norms with their residual adds, the router's input norm and scale, the RMSNorm weight gradients, the score softmax of the head_dim-512 global layers inside base's own matmul attention, and the logit-softcapped head with its cross-entropy (`halo/kernels/`, hooked from the Gemma 4 family). The gradient clip's per-tensor norms run as one kernel per dtype group, and the MoE routing sort and the permute's row copy are retiled Triton kernels with integer-exact outputs. Each kernel reproduces torch's reduction order and rounding, checks itself at load and falls back to stock code on a mismatch, and every binary is built at load, so no step compiles mid-run. On the host, AdamWBF16 folds a single EP group's power-of-two expert gradient divide into its step, the FSDP2 gradient sweep classifies its parameters once per wrap, and the trainer unwraps its model once per wrapped model instead of twice a step. Where base itself leaves matmul attention for memory-efficient SDPA (past 2 GiB of saved scores), the causal global layers run a tiled causal matmul attention, 5 to 7x faster per layer. That route is not bitwise with SDPA; below the budget the arithmetic is base's, and step 1 matches base bit for bit at 1k x1, 1k x16, 2k x1 and 4k x1.

## Result

Geometric mean over the reference row's 9 points both sides fit: 9,423.5 tokens/s/GPU without the change, 14,185.0 with it (+50.5%). 2x B300, google/gemma-4-26B-A4B-it, row `gemma4-26b-a4b-sft-ep2`, seed 42, 25 steps, 3 interleaved repeats per side, every kit check passed on every repeat.

| Point | Base | With the change |
|---|---|---|
| seq 1k, batch 1 | 3,505.2 | 3,737.0 (within noise) |
| seq 1k, largest batch that fits (16) | 16,194.4 | 20,510.7 |
| seq 2k, batch 1 | 6,416.4 | 6,327.4 (within noise) |
| seq 2k, largest batch that fits (8) | 16,560.3 | 19,692.9 |
| seq 4k, batch 1 | 10,495.9 | 12,935.9 |
| seq 4k, largest batch that fits (5) | 10,300.2 | 23,151.8 |
| seq 8k, batch 1 | 9,895.2 | 17,761.7 |
| seq 8k, largest batch that fits (2) | 11,326.4 | 22,588.5 |
| seq 16k, batch 1 (also its largest batch) | 8,018.7 | 21,301.9 |
| seq 32k, batch 1 | does not fit | does not fit |

The kit run took two jobs. The first was stopped by its own time limit during the 4k, batch 1 point. The second reran the same command on the identical in-job commit, read back the first job's finished launches and measured the rest. The manifest's `notes` say what that changes, and an earlier run of commit cc82208f on another node is kept beside it. The logs are in `competition/artifacts/opt-gemma-final/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 16384x1 --root /tmp/halo-ref
```

Run it in the Halo 1.3.0 image, `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (`whitehalo==1.3.0`), the release `base_commit` is on; the branch does not move to 1.3.1. 2 GPUs, measured on B300; about 2 minutes per launch with the model already downloaded.

## What it builds on

Nothing beyond Halo itself.

## Limits

At 1k x1 and 2k x1 the change is within noise, and 32k x1 fits on neither side. The tiled global route changes the bf16 arithmetic at the points past base's matmul budget (2k x8, 4k x5, 8k, 16k); every kit check passed there on every repeat. At 4k x5 the base peaks at 261.9 GiB of about 268, so a rerun may find a different largest batch for the base. It was measured on B300 only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @medyas, 2026-12-02
