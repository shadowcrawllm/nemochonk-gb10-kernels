# nemochonk-gb10-kernels

Patches and GPU kernels that make **Mistral 5 Nano** (NemoChonk-Nano-95B-A7B-Preview) faster on one **NVIDIA GB10** machine (DGX Spark,
ASUS Ascent GX10 and relatives), with a full account of what differs from Mistral's original.

**Read this first: [What we changed in the model and the server, and why](CHANGES-FROM-STOCK.md)**
([deutsch](AENDERUNGEN-GEGENUEBER-ORIGINAL.md)). Short version: the weights are rounded to 4 and 8 bit at load, which is measurably less
faithful than stock. The kernels on top compute the same up to rounding.

Built on other people's work: Mistral's [vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview), the
[E32 recipe by tonyd2wild](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) and the Delta layer kernels of
[0x666c6f](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview). Details in [NOTICE](NOTICE).

## Results in brief

| | value | measured |
|---|---|---|
| decoding step, 1 user | 22.25 ms | mean of 2 starts |
| 8 users together | 244.8 tokens/s | mean of 2 starts |
| reading 82,000 tokens cold | 22.7 s | 2 starts, other programs active in one |
| KL to stock | 0.0276 (stock against itself: 0.0047) | E32 weights, before our kernels |

There is no single series that compares stock with the final state. All numbers with range and origin: [CHANGES-FROM-STOCK.md](CHANGES-FROM-STOCK.md),
raw summaries in [results/](results/README.md).

## Contents

| Path | What |
|---|---|
| `patches/` | one patch per change, applied in order; most have a switch, the others are left out by not applying them ([list](patches/README.md)) |
| `patches/pending/` | measured, not yet in our daily use |
| `kernels/zero_skip/` | expert kernel that skips zero inputs (0006) |
| `kernels/search_head/` | search kernel with 4 heads (0008) |
| `config/` | the switches and server flags we run |
| `checks/` | comparisons of new against old computation, to run inside the container (`search_scoring.py` expects `kernels/search_head` at `/s`; `write_vs_read.py` talks to a running server on port 8002) |
| `tools/make_draft_ids.py` | builds the token list for the short draft head from your own texts |

Comments inside the kernels and checks are in German, as are most switch names. The patch list translates the switches.

## Use

Tested with the container image `vllm/vllm-omni:nightly-f6e0087788a977e906200deb77e2605f5a9ca5d1` and Humming 0.1.20 on one GB10.

1. Install the fork with the [E32 recipe](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) (it already applies 0001).
2. In the fork's directory: `for p in /path/to/this/repo/patches/000[2-9]*.diff /path/to/this/repo/patches/0010*.diff; do git apply "$p"; done`
3. Build a token list with `tools/make_draft_ids.py`, or remove the two `GX_MTP_DRAFT_VOCAB` lines from `config/deployed.env`.
4. Start the container with `--env-file config/deployed.env`, the flags in `config/serve-args.txt`, and these mounts:
   `kernels` → `/kernels`, `config` → `/config`, your token list → `/draft-ids.json`.

What has been checked: the patches apply cleanly to the fork, and the patched tree has the same code as the tree we run, apart from a
diagnostic log, the ineffective router switch and translated texts. **The steps above have not been run from this repository as a whole.**

**Do not carry this over to other versions.** The kernels read Humming's internal weight layout. From CUDA 13.2 on, Humming stores both expert
tables differently, and these kernels must then stay off until they have been checked again.

## Licence

Code: Apache License 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)), parts under MIT ([LICENSES/](LICENSES)).

**No weights are included.** The weights are under Mistral's own
[Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md). It covers the
4-bit version built in memory as well. Read it before you offer the model to others: running it as a service for third parties needs a separate
agreement with Mistral.

Unofficial community work. Not affiliated with or endorsed by Mistral AI, NVIDIA or the vLLM project.
