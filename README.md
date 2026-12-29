# nemochonk-gb10-kernels: faster Mistral 5 Nano on DGX Spark (GB10) with vLLM

CUDA kernels and vLLM patches that make **Mistral 5 Nano** (NemoChonk-Nano-95B-A7B-Preview) fast on one **NVIDIA GB10** machine
(DGX Spark, ASUS Ascent GX10 and relatives): mixture-of-experts, sparse attention, Delta linear attention, speculative decoding (MTP), INT4 weights.
[Deutsch](README.de.md)

## What we achieved

| Tokens per second | Stock¹ | 4-bit recipe alone¹ | Before the output sieve² | **Now²** |
|---|---|---|---|---|
| 1 user | 18.0 | 49.7 | 90.9 | **104.2** |
| 2 users | – | – | 151.7 | **166.1** |
| 4 users | – | – | 199.2 | **213.5** |
| 8 users | 103.3 | 158.6 | 283.3 | **296.0** |

Means over server starts on an idle machine. ¹ and ² are two separate series (three and four starts per column). Tokens per second depend on the text, so compare within a series.

### Precision

We run the model in 4 bit. The [E32 recipe](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) rounds the large tables to 4 bit while loading; the files on disk stay Mistral's originals.
The routed experts are 4 bit in Mistral's own release already and stay as shipped. Attention keeps its 8 bit.

| Stock against the 4-bit recipe | Stock | 4 bit |
|---|---|---|
| Mean distance to stock (KL per token, 9,725 positions; 0 = identical) | 0.0047 (stock against itself) | 0.0276 |
| Same first choice as stock | 97.7 % | 95.1 % |
| GSM-Hard, 400 tasks | 336 right | 337 right |
| MGSM German, 250 tasks | 232 right | 234 right |
| Own arithmetic tasks, 240 | 238 right | 234 right |

The 4-bit version picks a different first choice for about 1 token in 20; stock differs from itself for 1 in 43. On these tasks we saw no clear difference.
The table was measured before the output sieve, which brings the original 16-bit weights back for the final choice. Every deviation from stock: [CHANGES-FROM-STOCK.md](CHANGES-FROM-STOCK.md).

## How we did it

GB10 has plenty of computing power but a narrow memory bus: about 240 GB/s in practice (measured). Every decoding step reads several GB of weights to produce about two tokens, and the arithmetic waits for the bus.
That leaves three ways to get faster: read fewer bytes per step, get more tokens out of each step, or keep the bus busy.

In the order we built them, each measured in the whole model against the state before it:

| | Decoding step, 1 user | 8 users, tokens/s |
|---|---|---|
| 4-bit recipe | – | 114.2 → 158.6 |
| Skip zeros in the experts | – | 179.6 → 218.6 |
| Experts on a side stream | 24.6 → 22.4 ms | 218.0 → 221.5 |
| Merged Delta kernels, one draft from 6 requests on | 22.5 → 22.2 ms | 212.6 → 241.1 |
| Bug fix in the draft layer | – | 241.1 → 246.0 |
| Skip the multiplications, router in 16 bit | 22.0 → 20.1 ms | 248.8 → 267.1 |
| Lazy Delta state, 2-bit scales | 20.4 → 20.2 ms | 268.4 → 282.4 |
| Output sieve | 20.2 → 18.1 ms | 283.3 → 296.0 |

Every row is a separate series, so neighbouring rows do not line up exactly. Drafts, server code and the search kernel help elsewhere and have their numbers below.

### 1. Smaller weights: the 4-bit recipe

- **Why:** the large tables are shipped in 16 or 8 bit. Half the bits are half the bytes on the bus.
- **What:** while loading, the Delta projections, shared experts, dense layers and the output layer are rounded to 4 bit in groups of 32 with one scale each. This is the E32 recipe by tonyd2wild, not our work.
- **Result:** 1 user 20.0 → 49.7 tokens/s, 8 users 114.2 → 158.6. It is the only step that makes the model measurably less faithful (see above).
- **Code:** patch 0001

### 2. More tokens per step: better drafts

- **Why:** a small extra layer guesses the next tokens, the full model checks them in one go. Wrong guesses cost time, right ones are free tokens.
- **What:** two drafts instead of three, and one from 6 requests on, because more were rejected too often; drafts choose among 49,152 frequent tokens only; and a bug fix: the draft layer read the state after attention instead of before.
- **Result:** 1 user +10.7 % (two drafts), +9.9 % (short list) and later +4.5 % (bug fix) tokens/s; 8 users 219.1 → 233.4 tokens/s with one draft. The full model checks every draft, so the answers keep their distribution.
- **Code:** patches 0005, 0010 and 0011, `config/serve-args.txt`, `tools/make_draft_ids.py`

### 3. Server code before the first token

- **Why:** before the GPU does anything, the server rebuilt its parser tables for every request, wrote out the whole conversation for a grammar that never reads it, and tokenized the same text again and again.
- **What:** tables are built once, the grammar gets only what it needs, and every text section is tokenized once.
- **Result:** first token 0.288 → 0.101 s; grammar 54.5 → 0.2 ms at 382 messages.
- **Code:** patches 0004, 0012 and 0016, `kernels/parts/gx_textband.py`

### 4. Skip the zeros in the experts

- **Why:** each expert is two tables with an activation in between that sets negative values to zero. 74 to 91 % of the inputs to the second table are exactly zero (counted in six layers). Multiplying by zero gives zero, but the library still read those columns.
- **What:** our kernel first looks which inputs are not zero and reads only their columns.
- **Result:** 8 users +21.2 %, 1 user +11.5 % tokens/s.
- **Code:** patch 0006, `kernels/zero_skip/`

### 5. A search kernel that fits the model

- **Why:** sparse attention searches all earlier tokens and keeps the best 2,048. The model has 4 search heads, the library kernel exists only for 32 or more, so 28 heads were computed for nothing. In long conversations this dominated the time.
- **What:** our own kernel for 4 heads. It estimates a threshold per row from a sample of the keys and keeps only hits above it instead of writing the full table to memory.
- **Result:** reading 410,000 tokens 166.4–169.9 → 132.8–135.4 s, with identical values.
- **Code:** patches 0007 and 0008, `kernels/search_head/`

### 6. Keep the bus busy: experts on a side stream

- **Why:** attention and experts ran one after the other. While one kernel computed or started up, the bus was idle.
- **What:** the experts run on a second GPU stream beside attention.
- **Result:** step 24.56 → 22.39 ms, 1 user +11 % tokens/s.
- **Code:** patch 0009, `config/overlap.json`

### 7. The Delta layers: fewer kernels, fewer copies

- **Why:** the 32 Delta layers carry a memory of the conversation. The server prepared each step with many small kernels and copies.
- **What:** merged kernels without copies (by 0x666c6f).
- **Result:** reading 82,000 tokens 25.57 → 23.22 s.
- **Code:** patch 0002

### 8. Skip the multiplications too

- **Why:** the first zero-skip saved the reading, but still multiplied all 4,096 columns.
- **What:** while writing, eight small groups per row collect the non-zero inputs and sum only over them, without the matrix unit.
- **Result:** step 22.06 → 21.28 ms, 8 users 249.4 → 263.2 tokens/s.
- **Code:** `kernels/zero_skip/gx_nullsprung_b3.py`, switch `GX_NULLSPRUNG_B3`

### 9. The router in its own precision

- **Why:** the router chooses 10 of 512 experts in 28 layers. Its weights are stored in 16 bit, but on GB10 the server blew them up to 32 bit and used a slow general kernel: twice the bytes for the same information.
- **What:** the weights stay in 16 bit, and a small vLLM kernel that was only enabled for other GPUs does the sum in 32 bit.
- **Result:** step 22.02 → 21.06 ms, measured against the same state as step 8. Both together: 20.1 ms.
- **Code:** patch 0013

### 10. Write less, store scales smaller

- **Why:** after every token the server wrote the full memory of the Delta layers back, 786 KB per layer. And in the expert tables every group of weights has a scale of a full byte, although within one row the scales lie close together.
- **What:** the full state is written only every few tokens; in between a log of 37 KB is kept, and the next step replays it with the same instructions. The scales are stored as a base plus 2 bit, with an exception for the few that do not fit; every table is unpacked and compared while loading.
- **Result:** step 20.4 → 20.2 ms, 4 users +6.7 %, 8 users 268.4 → 282.4 tokens/s. The replayed states were compared with the ordinary ones in the running model: 69,485,568 tiles, 0 wrong numbers.
- **Code:** patches 0014 and 0015, `kernels/parts/gx_delta.py`, `kernels/zero_skip/gx_experten_dicht.py`

### 11. Find the next token without reading the whole output table: the output sieve

- **Why:** to pick one token the server multiplied its result with a table of 262,144 rows, about 0.45 GB per step. All but one row are thrown away.
- **What:** for every token we keep a small sketch: 32 main directions in 4 bit and 1,536 signs. From the sketch follows an upper bound: how good can this token be at best? A token whose bound is below the best exact score so far cannot win, and its row is never read. About 100 rows remain, and those are computed exactly with the original 16-bit weights.
- **Sampling:** at temperature 1 any token could be drawn, which seems to need all rows. But the randomness can be drawn first, one number per token, and added to the score. Then there is one fixed winner, and the sieve can look for it. The result has the same distribution as ordinary sampling.
- **Drafts too:** the draft layer picks its proposals with the same sieve.
- **Result:** 1 user: step 20.2 → 18.1 ms, 90.9 → 104.2 tokens/s; 8 users 283.3 → 296.0 tokens/s.
- **Check:** in the running model 0 of 2,394 tokens differed from the exact computation. The 4-bit table it replaces would have chosen 70 of them differently, so this step is both faster and closer to stock. On texts written without logprobs the distance to stock went down from 0.047 to 0.037. Own arithmetic tasks 237 → 236 of 240, tool calls 192 of 192 on both sides.
- **Limits:** the bound allows five standard deviations. That makes a lost winner very rare, but it is not a proof; in 3,740 recorded positions none was lost. Steps with `min_p`, `top_p`, `top_k`, penalties or logprobs still read the whole table.
- **Code:** `kernels/output_sieve/`, `kernels/parts/gx_ausgabe.py`, `kernels/parts/gx_kopf.py`

Ranges, number of starts, kernel tests and what did not work: [DETAILS.md](DETAILS.md).

## How to use it

You need a DGX Spark or another GB10 machine with Docker, about 60 GB of free disk space for the image, and the [model weights](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).

```bash
git clone https://github.com/shadowcrawllm/nemochonk-gb10-kernels && cd nemochonk-gb10-kernels
export MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview

scripts/install.sh      # fetches the vLLM fork, applies the patches, builds the environment
scripts/calibrate.sh    # once: builds the output sieve and computes its main directions
scripts/start.sh        # OpenAI-compatible server on http://127.0.0.1:8000
scripts/check.sh        # is the server up, and is every part really active?
```

- **Optional:** `scripts/install.sh --draft-ids FILE` switches on the short draft head. Build the list from your own texts with `tools/make_draft_ids.py`.
- **Settings:** `NEMO_HOME` (where everything is installed), `PORT`, `HOST` and `API_KEY_FILE`. The server listens on localhost only unless you change `HOST`.
- **Switching parts off:** every part has a switch in `config/deployed.env`, explained in the [patch list](patches/README.md).
- **Versions are pinned.** The scripts stop if the image, Humming or the fork differ from what the kernels were built for.

## Other hardware, other models

The kernels are written for GB10 and this model, the ideas behind them are not. [PORTING.md](PORTING.md) lists what carries over, which constants to change and how to check the result.
The code can also be ported with a coding agent such as Claude; a prompt to start with is included there.

## Where the code is

| Path | What |
|---|---|
| `patches/` | changes to the vLLM fork, applied in order, most with a switch ([list](patches/README.md)) |
| `kernels/output_sieve/` | output sieve: kernel, build script, tool for the main directions |
| `kernels/zero_skip/` | expert kernels: zero-skip and 2-bit scales |
| `kernels/search_head/` | search kernel with 4 heads |
| `kernels/parts/` | modules loaded at run time: sieve, draft head, Delta state, text tape, memory |
| `scripts/` | install, calibrate, start, check |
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
