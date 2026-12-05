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
- Branch of the public fork that holds the final code: opt-gemma-floor

## What changed and why

Gemma 4's per-layer elementwise work runs as fused Triton kernels that reproduce upstream transformers bit for bit: the q/k/v head RMSNorms with rotary, the sandwich norms with their residual adds, the score softmax of the head_dim-512 global layers inside base's own matmul attention, and the logit-softcapped head with its cross-entropy (`halo/kernels/`, hooked from the Gemma 4 family). Each kernel reproduces torch's reduction order and rounding, checks itself at load and falls back to stock code on a mismatch, and every binary is built at load, so no step compiles mid-run. AdamWBF16 folds a single EP group's power-of-two expert gradient divide into its step, and the FSDP2 gradient sweep classifies its parameters once per wrap. Where base itself leaves matmul attention for memory-efficient SDPA (past 2 GiB of saved scores), the causal global layers run a tiled causal matmul attention, 5 to 7x faster per layer. That route is not bitwise with SDPA; below the budget the arithmetic is base's, and step 1 matches base bit for bit at 1k x1, 1k x16, 2k x1 and 4k x1.

## Result

Geometric mean over the reference row's 9 points both sides fit: 10,274.9 tokens/s/GPU without the change, 15,412.7 with it (+50.0%). 2x B300, google/gemma-4-26B-A4B-it, row `gemma4-26b-a4b-sft-ep2`, seed 42, 25 steps, 3 interleaved repeats per side, every kit check passed on every repeat.

| Point | Base | With the change |
|---|---|---|
| seq 1k, batch 1 | 4,485.1 | 4,987.7 |
| seq 1k, largest batch that fits (16) | 16,457.7 | 19,764.9 |
| seq 2k, batch 1 | 8,425.1 | 8,813.5 (within noise) |
| seq 2k, largest batch that fits (8) | 17,000.4 | 21,367.8 |
| seq 4k, batch 1 | 12,074.2 | 13,683.0 |
| seq 4k, largest batch that fits (5) | 10,369.1 | 23,527.5 |
| seq 8k, batch 1 | 10,278.3 | 18,871.4 |
| seq 8k, largest batch that fits (2) | 11,537.1 | 22,191.9 |
| seq 16k, batch 1 (also its largest batch) | 8,132.2 | 20,512.1 |
| seq 32k, batch 1 | does not fit | does not fit |

Logs: `competition/artifacts/opt-gemma-final/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 16384x1 --root /tmp/halo-ref
```

2 GPUs, measured on B300; about 2 minutes per launch with the model already downloaded.

## What it builds on

Nothing beyond Halo itself.

## Limits

seq 2k x1 is within noise, and 32k x1 fits on neither side. The tiled global route changes the bf16 arithmetic at the points past base's matmul budget (2k x8, 4k x5, 8k, 16k); every kit check passed there on every repeat. At 4k x5 the base peaks at 261.9 GiB of about 268, so a rerun may find a different largest batch for the base. Measured on B300 only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @medyas, 2026-12-02
