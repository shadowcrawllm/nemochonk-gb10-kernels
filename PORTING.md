# Porting to other hardware or models

The kernels here are tuned for one GPU (GB10) and one model. The ideas are not. This page separates the two.

## What carries over

| Idea | Helps when | Look at |
|---|---|---|
| Output sieve | decoding is limited by memory bandwidth and the vocabulary is large | `kernels/output_sieve/` |
| Skip zero inputs | the activation between two tables produces many exact zeros (ReLU family) | `kernels/zero_skip/` |
| 2-bit scales | group-wise 4-bit weights whose scales lie close together within a row | `kernels/zero_skip/gx_experten_dicht.py` |
| Lazy state | recurrent or linear-attention layers write a large state per token | `kernels/parts/gx_delta.py` |
| Search kernel for few heads | the library kernel pads the number of heads | `kernels/search_head/` |
| Side stream | two parts of a layer do not depend on each other and the bus is idle in between | patch 0009 |

First check that you have the same bottleneck. Bytes read per step divided by memory bandwidth should be close to the measured step time. On a card with much more bandwidth the arithmetic is often the limit, and then most of this brings little.

## What is specific here

| Where | Value | Change it for |
|---|---|---|
| `ARCH` in `kernels/output_sieve/build.sh` | `121a` | another GPU generation |
| `mma...` instructions in the kernels | tensor core instructions of recent NVIDIA GPUs | older generations; other vendors need a rewrite |
| number of blocks (`GENAU_BLOECKE` = 144, launch grids) | three blocks for each of 48 compute units | the number of SMs of your GPU |
| `D`, `VOK`, `H_`, `I_` | 3,072 hidden size, 262,144 tokens, experts 768 x 4,096 | another model |
| `GX_K`, `GX_M` | 32 directions, 1,536 signs | tune again: more signs read more, fewer let more rows through |
| weight layout of the expert tables | Humming 0.1.20 with compiler 13.0 | another version or library: write a new conversion |
| `patches/` | one commit of Mistral's vLLM fork | another engine: use them as a description of what to change |

## How to go about it

1. Measure a baseline: time per step at 1, 2, 4 and 8 users, several server starts.
2. Port one idea at a time, starting with the largest table that is read in every step.
3. Compare the new kernel with a plain reference on real weights before you time it. `checks/` shows how we do it, and `GX_AUSGABE=pruefe`, `GX_KOPF=pruefe` and `GX_DELTA=pruefe` recompute every step in the running server.
4. Time it in the whole model with nothing else running. Kernel tests promise more than arrives.
5. Check quality with the feature really active. Requests with logprobs, for example, bypass the output sieve.

## Porting with an AI assistant

Most of this is well suited to a coding agent such as Claude: the kernels are small, and every step can be checked against a reference. A prompt to start with:

```text
Read README.md, PORTING.md and kernels/output_sieve/ in this repository.
I want to use the output sieve with <model> on <GPU> in <engine>.

1. List every constant and assumption in the kernel that depends on the
   GPU, the model or the engine, with file and line.
2. Write a slow, plain reference in PyTorch that picks the same token.
3. Port the kernel, looking up instructions in the vendor's
   documentation instead of relying on memory.
4. Compare both on real weights and real hidden states. Report every
   difference. Only then measure time.
```

Ask for the comparison before the speed. Our own first version was fast and wrong, because two registers were swapped.
