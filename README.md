# nemochonk-gb10-kernels: faster Mistral 5 Nano on DGX Spark (GB10) with vLLM

CUDA kernels and vLLM patches that make **Mistral 5 Nano** (NemoChonk-Nano-95B-A7B-Preview) fast on one **NVIDIA GB10** machine
(DGX Spark, ASUS Ascent GX10 and relatives): mixture-of-experts, sparse attention, Delta linear attention, speculative decoding (MTP), INT4 weights.
[Deutsch](README.de.md)

## What we achieved

| Tokens per second | Stock¹ | 4-bit recipe alone¹ | Round 7² | **Today²** |
|---|---|---|---|---|
| 1 user | 18.0 | 49.7 | 91.1 | **103.8** |
| 2 users | – | – | 150.9 | **166.6** |
| 4 users | – | – | 198.3 | **211.8** |
| 8 users | 103.3 | 158.6 | 283.4 | **295.2** |

¹ one series on 28 December, three starts each. ² another series on 29 December, two starts each, in alternating order; two more follow as a check. Both on an idle machine, means over starts.
Tokens per second depend on the text, so compare exactly only within one series.

### What it costs: yes, we run the 4-bit version

Everything in the "Today" column runs on it. The [E32 recipe](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) rounds the large tables to 4 bit while loading; the files on disk stay Mistral's originals.
The routed experts are 4 bit in Mistral's own release already and stay as shipped. Attention keeps its 8 bit.

| Stock against the 4-bit recipe | Stock | 4 bit |
|---|---|---|
| Mean distance to stock (KL per token, 9,725 positions; 0 = identical) | 0.0047 (stock against itself) | 0.0276 |
| Same first choice as stock | 97.7 % | 95.1 % |
| GSM-Hard, 400 tasks | 336 right | 337 right |
| MGSM German, 250 tasks | 232 right | 234 right |
| Own arithmetic tasks, 240 | 238 right | 234 right |

So about 1 token in 20 would have been a different first choice, against 1 in 43 for stock with itself. In these tasks that made no clear difference. One run each, two starts for our own tasks.
Since the output sieve, the last table decides with the original 16-bit weights again, so that part of the loss is gone; the numbers above are from before. Every deviation: [CHANGES-FROM-STOCK.md](CHANGES-FROM-STOCK.md).

## How we did it, and why

**The starting point.** GB10 has plenty of computing power but a narrow memory bus: about 240 GB/s in practice (measured). In a decoding step the model reads several GB of weights to produce about two tokens, and the arithmetic waits for the bus.
So there are three ways to be faster: read fewer bytes per step, get more tokens out of each step, or stop waiting between two reads. Everything below is one of the three.

"Step" is one decoding step with one user unless stated otherwise. Each gain was measured in the whole model against the state before it. Gains overlap and must not be added.

### 1. Smaller weights: the 4-bit recipe

- **Why:** the large tables are shipped in 16 or 8 bit. Half the bits are half the bytes on the bus.
- **What:** while loading, the Delta projections, shared experts, dense layers and the output layer are rounded to 4 bit in groups of 32 with one scale each. This is the E32 recipe by tonyd2wild, not our work.
- **Result:** 1 user 20.0 → 49.7 tokens/s, 8 users 114.2 → 158.6. It is the only step that makes the model measurably less faithful (see above).
- **Code:** patch 0001

### 2. Skip the zeros in the experts

- **Why:** each expert is two tables with an activation in between that sets negative values to zero. 74 to 91 % of the inputs to the second table are exactly zero (counted in six layers). Multiplying by zero gives zero, but the library still read those columns.
- **What:** our kernel first looks which inputs are not zero and reads only their columns. While writing, a second version also drops the multiplications: eight small groups per row collect the non-zero inputs and sum only over them.
- **Result:** 8 users +21.2 %, 1 user +11.5 % tokens/s; the second version took the step from 22.06 to 21.28 ms and 8 users from 249.4 to 263.2 tokens/s.
- **Code:** patch 0006, `kernels/zero_skip/`

### 3. Find the next token without reading the whole output table: the output sieve

- **Why:** to pick one token the server multiplied its result with a table of 262,144 rows, about 0.45 GB per step. All but one row are thrown away.
- **What:** for every token we keep a small sketch: 32 main directions in 4 bit and 1,536 signs. From the sketch follows an upper bound: how good can this token be at best? A token whose bound is below the best exact score so far cannot win, and its row is never read. About 100 rows remain, and those are computed exactly with the original 16-bit weights.
- **The trick for sampling:** at temperature 1 any token could be drawn, so at first sight all rows are needed. But the randomness can be drawn first, one number per token, and added to the score. Then there is one fixed winner, and the sieve can look for it. The result has the same distribution as ordinary sampling.
- **Drafts too:** the draft layer picks its proposals with the same sieve.
- **Result:** 1 user: step 20.2 → 18.1 ms, 91.1 → 103.8 tokens/s; 8 users 283.4 → 295.2 tokens/s. Two starts per side; two more are running to confirm it.
- **Is it right?** In the running model 0 of 2,394 tokens differed from the exact computation. The 4-bit table it replaces would have chosen 70 of them differently, so this step is faster and more faithful at once. Own arithmetic tasks 119 → 120 of 120, tool calls 96 of 96 on both sides.
- **Limits:** the bound allows five standard deviations. That makes a lost winner very rare, but it is not a proof; in 3,740 recorded positions none was lost. Steps with `min_p`, `top_p`, `top_k`, penalties or logprobs still read the whole table.
- **Code:** `kernels/output_sieve/`, `kernels/parts/gx_ausgabe.py`, `kernels/parts/gx_kopf.py`

### 4. Keep the bus busy: experts on a side stream

- **Why:** attention and experts ran one after the other. While one kernel computed or started up, the bus was idle.
- **What:** the experts run on a second GPU stream beside attention.
- **Result:** step 24.56 → 22.39 ms, 1 user +11 % tokens/s.
- **Code:** patch 0009, `config/overlap.json`

### 5. The router in its own precision

- **Why:** the router chooses 10 of 512 experts in 28 layers. Its weights are stored in 16 bit, but on GB10 the server blew them up to 32 bit and used a slow general kernel: twice the bytes for the same information.
- **What:** the weights stay in 16 bit, and a small vLLM kernel that was only enabled for other GPUs does the sum in 32 bit.
- **Result:** step 22.02 → 21.06 ms.
- **Code:** patch 0013

### 6. The Delta layers: fewer kernels, fewer writes

- **Why:** the 32 Delta layers carry a memory of the conversation. After every token the server wrote this full state back, 786 KB per layer, and it prepared each step with many small kernels and copies.
- **What:** merged kernels without copies (by 0x666c6f). On top, our lazy state: the full state is written only every few tokens; in between a log of 37 KB is kept, and the next step replays it with the same instructions.
- **Result:** reading 82,000 tokens 25.57 → 23.22 s. The replayed states were compared with the ordinary ones in the running model: 69,485,568 tiles, 0 wrong numbers.
- **Code:** patches 0002 and 0014, `kernels/parts/gx_delta.py`

### 7. Smaller scales in the expert tables

- **Why:** every group of 4-bit weights has a scale. The scales took a full byte each, although within one row they lie close together.
- **What:** we store a base and 2 bit per scale, with an exception for the few that do not fit. Every table is unpacked and compared while loading, so nothing is lost.
- **Result:** together with the lazy Delta state and the text tape: 4 users +6.7 %, 8 users +5.2 % tokens/s; the step with 1 user 20.4 → 20.2 ms.
- **Code:** patch 0015, `kernels/zero_skip/gx_experten_dicht.py`

### 8. A search kernel that fits the model

- **Why:** sparse attention searches all earlier tokens and keeps the best 2,048. The model has 4 search heads, the library kernel exists only for 32 or more, so 28 heads were computed for nothing. In long conversations this dominated the time.
- **What:** our own kernel for 4 heads. It estimates a threshold per row from a sample of the keys and keeps only hits above it instead of writing the full table to memory.
- **Result:** reading 410,000 tokens 166.4–169.9 → 132.8–135.4 s, with identical values.
- **Code:** patches 0007 and 0008, `kernels/search_head/`

### 9. More tokens per step: better drafts

- **Why:** a small extra layer guesses the next tokens, the full model checks them in one go. Wrong guesses cost time, right ones are free tokens.
- **What:** two drafts instead of three, and one from 6 requests on, because more were rejected too often; drafts choose among 49,152 frequent tokens only; and a bug fix: the draft layer read the state after attention instead of before.
- **Result:** 1 user +10.7 %, +9.9 % and +4.5 % tokens/s; 8 users 219.1 → 233.4 tokens/s with one draft. The full model checks every draft, so the answers keep their distribution.
- **Code:** patches 0005, 0010 and 0011, `config/serve-args.txt`, `tools/make_draft_ids.py`

### 10. Server code before the first token

- **Why:** before the GPU does anything, the server rebuilt its parser tables for every request, wrote out the whole conversation for a grammar that never reads it, and tokenized the same text again and again.
- **What:** tables are built once, the grammar gets only what it needs, and every text section is tokenized once.
- **Result:** first token 0.288 → 0.101 s; grammar 54.5 → 0.2 ms at 382 messages.
- **Code:** patches 0004, 0012 and 0016, `kernels/parts/gx_textband.py`

Ranges, number of starts, kernel tests and what did not work: [DETAILS.md](DETAILS.md).

## How to use it

You need one GB10 machine, the container image `vllm/vllm-omni:nightly-f6e0087788a977e906200deb77e2605f5a9ca5d1` (Humming 0.1.20) and a CUDA 13 compiler that knows `sm_121a`.

1. **Install the fork** with the [E32 recipe](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark). It already applies 0001.
2. **Apply the patches** in the fork's own directory (it must be a git repository of its own, otherwise `git apply` skips everything without a word):
   `for p in /path/to/this/repo/patches/000[2-9]*.diff /path/to/this/repo/patches/001*.diff; do git apply "$p"; done`
3. **Build the sieve:** `kernels/output_sieve/build.sh`
4. **Make the token list** for the short draft head with `tools/make_draft_ids.py`.
5. **Make the main directions**, once: start the server with `GX_SPEICHER_KUNDEN=gx_mitschnitt` and `GX_MITSCHNITT=/some/path/vectors.pt`, let it write a few texts until the file is there, then run
   `python kernels/output_sieve/make_directions.py vectors.pt /path/to/model alle kernels/output_sieve/richtungen.pt`
6. **Start the container** with `--env-file config/deployed.env`, the flags in `config/serve-args.txt`, and the mounts `kernels` → `/kernels`, `config` → `/config`, your token list → `/draft-ids.json`.

Checked: all patches apply to a fresh copy of the fork, and the patched tree has the same code as the one we run, apart from a diagnostic log, an ineffective switch, translated texts and the folder the modules are loaded from. **Not checked yet:** a start from this repository as a whole, and the recorder in step 5. That test is queued.

**Only for these versions.** The kernels read Humming's internal weight layout; from CUDA 13.2 on Humming stores the expert tables differently.

## Where the code is

| Path | What |
|---|---|
| `patches/` | changes to the vLLM fork, applied in order, most with a switch ([list](patches/README.md)) |
| `kernels/output_sieve/` | output sieve: kernel, build script, tool for the main directions |
| `kernels/zero_skip/` | expert kernels: zero-skip and 2-bit scales |
| `kernels/search_head/` | search kernel with 4 heads |
| `kernels/parts/` | modules loaded at run time: sieve, draft head, Delta state, text tape, memory |
| `config/` | the switches and server flags we run |
| `checks/`, `results/` | comparisons of new against old computation, raw summaries |
| [DETAILS.md](DETAILS.md), [CHANGES-FROM-STOCK.md](CHANGES-FROM-STOCK.md), [CHANGELOG.md](CHANGELOG.md) | every measurement, every deviation from stock, what is new |

Comments in the kernels and most switch names are German; the patch list translates the switches.

## Licence

Built on Mistral's [vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview), the E32 recipe by tonyd2wild and the Delta layer kernels of [0x666c6f](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview); see [NOTICE](NOTICE).

Code: Apache License 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)), parts under MIT ([LICENSES/](LICENSES)).

**No weights are included.** The weights are under Mistral's own
[Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md). It covers the
4-bit version built in memory as well. Read it before you offer the model to others: running it as a service for third parties needs a separate
agreement with Mistral.

Unofficial community work. Not affiliated with or endorsed by Mistral AI, NVIDIA or the vLLM project.
