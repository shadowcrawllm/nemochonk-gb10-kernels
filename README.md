# nemochonk-gb10-kernels: faster Mistral 5 Nano on DGX Spark (GB10) with vLLM

Patches and GPU kernels that make **Mistral 5 Nano** (NemoChonk-Nano-95B-A7B-Preview) faster on one **NVIDIA GB10** machine (DGX Spark,
ASUS Ascent GX10 and relatives). CUDA kernels and vLLM patches for local LLM inference: mixture-of-experts, sparse attention,
Delta linear attention, speculative decoding (MTP) and INT4 weights, with a full account of what differs from Mistral's original.

**Read this first: [What we changed in the model and the server, and why](CHANGES-FROM-STOCK.md)**
([deutsch](AENDERUNGEN-GEGENUEBER-ORIGINAL.md)). This README in German: [README.de.md](README.de.md). Short version: the weights are rounded to 4 and 8 bit at load, which is measurably less
faithful than stock. The kernels on top compute the same up to rounding.

Built on other people's work: Mistral's [vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview), the
[E32 recipe by tonyd2wild](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) and the Delta layer kernels of
[0x666c6f](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview). Details in [NOTICE](NOTICE).

What is new: [CHANGELOG.md](CHANGELOG.md). This repository is updated as we learn, one small commit per finding ([rule](UPDATING.md)).

## Results per lever

State: 29 December 2026, 02:58 CET, after round 7. **Every number is one of four kinds:** *measured* in the whole model, *kernel test* (measured on one kernel, artificial or real
weights, no whole model), *calculated*, or *provisional* (measured while other programs were running, or with too few starts; a repeat is planned).
Brackets give the range over server starts. **Gains overlap and must not be added.** "Step" is one decoding step with one user.
Classes: *identical* = same bits, *rounding* = same formula, other order of sums, *approximation* = coarser calculation, *scheduling* = other
timing only, *drafts* = changes only proposals that the full model checks.

### In use

| Lever | What it is | Result | Kind | Class |
|---|---|---|---|---|
| 4-bit weights, recipe E32 (0001) | large tables rounded to 4 bit at load | with 3 drafts on both sides: 1 user 20.0 → 49.7 tokens/s, 8 users 114.2 → 158.6; see "From stock to today" | measured, 3 starts each | **approximation** (KL 0.0276 against 0.0047 for stock with itself) |
| Zero-skipping expert kernel (0006) | 74 to 91 % of the inputs to the second expert table are exactly zero (counted in six layers); their columns are not read | 1 user +11.5 % (second series: +5.8 %), 8 users +21.2 % | measured, 2 starts each | identical to Humming's reproducible mode |
| **Zero-skip without the matrix unit, split (`GX_NULLSPRUNG_B3`)** | when writing with up to 24 rows, 8 small groups per row collect the non-zero inputs and sum only over them | step 22.06 → 21.28 ms (21.15–21.42), 1 user 79.0 → 81.8 tokens/s, 8 users 249.4 → 263.2 (262.6–263.7); reading unchanged | measured, 2 starts each | rounding; no value differed on the real tables at 1 to 16 rows |
| **Router in 16 bit with a small kernel (0013)** | see "Router" below; the decay table of the Delta layers uses it too | step 22.02 (21.99–22.04) → 21.06 ms (20.99–21.15), 1 user 80.2 → 83.2 tokens/s, 8 users 248.8 → 251.9, 82,000 tokens cold 22.19 → 21.61 s | measured, 4 starts each | rounding |
| **Round 7: three parts for writing (0014 to 0016)** | see "Round 7" below | step, 8 users 47.2 → 44.6 ms, 1 user 20.4 → 20.2 ms; 4 users 187.1 (184.6–189.0) → 199.6 tokens/s (196.8–203.4), 8 users 268.4 (266.8–270.6) → 282.4 (281.0–283.3); tokens/s with 1 and 2 users not proven; 24,500 tokens cold 6.43 → 6.54 s, not proven | measured together, 4 starts each | rounding |
| **Search kernel with 4 heads (0008)** | see "Search head" below | 410,000 tokens cold: 166.4–169.9 → 132.8–135.4 s | measured, 3 runs each | identical values |
| Search padded to 16 instead of 32 heads (0007) | first step towards 0008 | 410,000 tokens cold −5.3 %, 16,400 new tokens −10.5 %; 98,000 tokens no difference | measured, 2 starts each | same formula |
| Experts on a side stream (0009) | experts run beside attention instead of after it | step 24.56 → 22.39 ms, 1 user +11 %, 8 users equal | measured, 2 starts each | scheduling |
| Two drafts instead of three | fewer checked tokens per step | 1 user +10.7 % (95 % interval +5.7 to +16.0), 8 users +8.3 % (+3.7 to +13.1) | measured, 14 starts | drafts |
| Short draft head (0005) | drafts choose among 49,152 tokens | 1 user +9.9 % (+5.5 to +14.3); 8 users +2.2 % (−1.5 to +6.1), not proven | measured, 14 starts | drafts |
| One draft from 6 requests | drafts pay off less when many requests run | 8 users 219.1 (218.3–219.6) → 233.4 tokens/s (232.4–235.2) | measured, 3 starts each | drafts |
| Delta layer, reading (0002) | merged preparation, no copies | 82,000 tokens cold 25.57 (25.49–25.65) → 23.22 s (23.16–23.27) | measured, 3 starts each | identical |
| Delta layer, writing (0002) | small kernels merged | step 24.51 (24.42–24.70) → 23.42 ms (23.36–23.51); beside the side stream no gain left for 1 user | measured, 6 starts each | rounding |
| Last three together, with dense states | round 3 as deployed | 8 users 212.6 → 241.1 tokens/s, 1 user 68.1 → 69.2, 24,500 tokens cold 7.25 → 6.55 s, 330,000 tokens 102.7 → 94.0 s | measured, 3 starts each | rounding |
| Bug fix in the draft layer (0011) | it read the state after attention instead of before (same bug as vLLM #75718) | tokens/s on an idle machine: 1 user 69.2 → 72.3 (71.6–72.7), 3 users 149.2 → 156.6, 8 users 241.1 → 246.0 (245.5–246.4) | measured, 3 starts each | drafts |
| Grammar without messages (0012) | the server no longer writes out the whole conversation to build a grammar that never reads it | 15.1 → 0.2 ms at 102 messages, 54.5 → 0.2 ms at 382 | measured on the CPU | identical, 192 of 192 request shapes |
| Draft layer fills only its cache while reading (0010) | skipped drafts would never be read | 330,000 tokens cold 130.7 / 132.6 → 126.2 / 125.5 s | measured, 2 starts each | scheduling |
| Parser tables built once (0004) | server code | first token 0.288 (0.287–0.290) → 0.101 s (0.101–0.102) | measured, 3 starts each | identical |
| Long prompts throttled | reading only every third step while others write | four chats 3.8 (3.2–4.1) → 7.9 tokens/s (7.8–8.1), the long prompt 47.6 → 50.0 s | measured, 4 runs each | scheduling |
| KV cache fixed at 16 GiB | memory | about 8 GiB more free, no speed | measured | – |

### From stock to today

Four states in one series on 28 December, three starts each in alternating order, idle machine (measured, mean and range). "Today" is round 4.

| | stock, no drafts | stock, 3 drafts | recipe E32 alone | round 4 |
|---|---|---|---|---|
| 1 user, tokens/s | 18.0 (17.95–18.01) | 20.0 (19.8–20.3) | 49.7 (49.7–49.8) | **78.2** (78.0–78.7) |
| 8 users, tokens/s | 103.3 | 114.2 | 158.6 (157.7–160.2) | **248.4** (247.6–249.6) |
| 82,000 tokens cold | 31.5 s | 32.8 s | 26.7 s | **22.2 s** |
| first token, short text | 0.35 s | 0.42 s | 0.32 s | **0.10 s** |

- Against stock without drafts: 4.3 times as fast for one user. Against the recipe alone: +57 % for one user and for eight.
- Tokens per second depend on the text, because drafts are accepted more or less often. Compare only within one series.
- The recipe's author reports 29.3 tokens/s for stock and 71.5 for E32, on a different set of prompts.

### Round 7

Measured with four starts per side, two on 28 and two on 29 December. These numbers replace the provisional ones from the first two starts. "Not proven" means that the ranges of the two sides overlap.

Three parts, measured only together. We cannot say how much each one contributes in the whole model.

| Part | What it does | Evidence |
|---|---|---|
| Delta state with a lazy base image (`gx_delta.py`, needs 0014) | instead of writing a full state after every token (786 KB per layer) it keeps an older one and logs what is needed to replay the last tokens (37 KB) | replayed states against the usual ones: 69,485,568 tiles compared, 0 wrong numbers (measured in the running model) |
| Both expert tables with 2-bit scales (0015, `gx_experten_dicht.py`) | fewer bytes per expert, no information lost. First table and activation in one kernel, from 5 rows on; second table up to 32 rows | kernel test: second table at 3 / 16 rows 43.5 → 37.9 µs / 210.5 → 181.4 µs, first table at 6 / 16 rows 283 → 269 µs / 643 → 623 µs. No bit differs from Humming's reproducible mode (first) and from our split kernel (second) |
| Text tape (0016, `gx_textband.py`) | each text section is tokenized once, the model's own tokens come back unchanged, the prefix cache hashes raw bytes | same tokens in the test. Acts before the first token; the gain at 300,000 tokens (0.07 to 0.27 s) is only calculated |

- Four and eight users: step 38.1 → 36.5 ms and 47.2 → 44.6 ms, tokens/s +6.7 % and +5.2 %.
- Two users: step 27.4 → 26.4 ms; tokens/s 149.2 (144.6–152.0) → 152.2 (150.8–154.6), not proven.
- One user: step 20.4 → 20.2 ms, about half of the 0.41 ms the kernel tests promised. A second step test with other prompts shows the same gain, 20.2 → 20.0 ms. Our quality script computes the step in another way and does not separate the two sides (20.3 → 20.2 ms), because of one start. Tokens/s 90.2 (89.2–91.7) → 92.5 (88.3–96.0), not proven: they depend on how many drafts a text lets through. The +3.3 % we first reported did not hold.
- Reading cold: 24,500 tokens 6.43 (6.39–6.53) → 6.54 s (6.45–6.61), not proven, but slower in 3 of 4 rounds; 82,000 tokens 21.55 → 21.60 s, not proven.
- **Quality:** distance to stock on texts written by each state 0.0404 (95 % interval 0.0372–0.0436) → 0.0403 (0.0375–0.0436), own arithmetic tasks 236 → 235 of 240, tool calls 192 of 192 on both sides. Both states exceed the budget of 0.028 we set ourselves.
- **Repetition counter, corrected:** we used to report its marks as "endless loops". That was wrong. It marked 1 → 6 of the 240 answers here, and all of them ended by themselves and were right. The same holds for all 65 marks in 4,560 stored answers.
- **Answers that do not end:** what the counter missed is one arithmetic task that hit the limit of 16,000 tokens in 13 of 52 tries. It happened before round 7 too: 1 of 4 tries in round 6, 2 of 4 in round 7, 0 of 4 with stock. Too few to compare; a larger test is queued.
- **The acceptance rule was changed** after the first of the two measuring rounds. The old rule also counted tokens per step, which depends on the text, and would have failed this round after two starts per side (8 users, 1.59 → 1.58). The new one looks at the time per step. With four starts the round passes both. Both verdicts are in `results/round7-speed.txt`.
- **The first deployment was rolled back** by its own check: 21.05 ms per step and 266 tokens/s with 8 users, while a CPU job ran next to it. Without that job the second attempt passed (one start): 20.10 ms and 278 tokens/s. That the job was the cause is likely, not proven.
- Extra memory: about 1.2 GB (0.33 measured for the log, 0.87 calculated for the scales).

### Search head

The sparse attention first searches all earlier tokens and keeps the best 2,048. In long conversations this dominates: with 16,400 new tokens after
410,000 cached ones, scoring took 31.3 % and selection 19.5 % of GPU time (measured).

- **Finding:** the model has 4 search heads. The library kernel only exists for 32 or more, so 28 of 32 computed heads were zeros, and the full score table was written to memory and read back.
- **What we built:** our own kernel for 4 heads. From 1,024 rows on it never writes the table: it samples about 2 % of the keys, derives a threshold per row, stores only hits above it, and recomputes the few rows where that was not enough.
- **Kernel test**, scoring and selection per 1,000 rows, against the 16-head version:

  | Keys, rows | 16 heads | own kernel | share |
  |---|---|---|---|
  | 98,000, 3,072 | 10.3 ms | 7.3 ms | 71 % |
  | 98,000, 8,064 | 5.8 ms | 2.2 ms | 38 % |
  | 410,000, 1,024 | 27.5 ms | 15.9 ms | 58 % |
  | 410,000, 3,072 | 27.8 ms | 5.8 ms | 21 % |
  | 410,000, 8,064 | 27.2 ms | 6.5 ms | 24 % |
  | 850,000, 3,072 | 207 ms | 11.1 ms | 5 % |

- All values were identical in every case tested. With only 320 rows the version without a table is slower (178 %), so short pieces use a second version that keeps it (44 to 61 %).
- **Used** from 65,536 keys on. Below that the library's way runs. The kernel serves reading, not writing.
- **Next candidates:** starting at 16,384 keys (calculated: reading −2 to −4 % at 25,000 to 82,000 tokens). A two-stage *approximate* search found 99.1 % of the true hits in the median and 96.9 % in the worst row, reading 37 % of the bytes (counted on one layer and one text at about 70,000 tokens). It needs a quality test.
- **Ruled out:** a two-stage *exact* search saves at most 28 % of the bytes even in the best case (counted). Sharing the hit list between neighbouring tokens fails because they share only 36 % of it (counted on one uniform text).

### Router

**It can be improved, and since round 6 it is in use.** The router picks 10 of 512 experts in 28 layers. Mistral's fork demands FP32 sums. vLLM has a small kernel that keeps
the 16-bit weights and sums in FP32, but enables it only for Hopper and datacenter Blackwell. On GB10 the slow general path ran, with FP32 weights: twice the bytes for no extra information. Patch 0013 keeps the weights in 16 bit and runs that small kernel for up to 4 rows.

We ran that small kernel on GB10 with the real router weights (kernel test):

| Rows | before | small kernel | distance to FP64, before → small kernel |
|---|---|---|---|
| 1 | 29.4 µs | 13.5 µs | 8.6e-8 → 7.6e-8 |
| 2 | 35.6 µs | 13.5 µs | 9.7e-8 → 7.7e-8 |
| 3 (1 user, 2 drafts) | 36.9 µs | 13.5 µs | 9.7e-8 → 7.7e-8 |
| 6 | 34.6 µs | 26.9 µs | 9.8e-8 → 1.3e-7 |
| 16 | 37.9 µs | 26.9 µs | 9.8e-8 → 1.3e-7 |
| 24 | 62.4 µs | 45.1 µs | 1.25e-7 → 1.31e-7 |

- With one user it is about 2.7 times as fast and even slightly closer to the exact result. From 6 rows on it is slightly further away.
- Used for the decay table of the Delta layers as well (13.0 → 8.7 µs at 3 rows), it was calculated to save about 0.8 ms per step. In the whole model it saved 0.96 ms, 4.4 % (measured, 4 starts each).
- Class: rounding. In a near tie, a different expert can be picked. Quality test, 960 own arithmetic tasks per side: 944 right before, 942 with it; answers marked by our repetition counter 15 and 22, 11 of the 22 in a single start; all of them ended by themselves and were right. No loss beyond the noise, but smaller ones would not show.
- **Did not work:** skipping the padding to 512 rows (our switch sat in a code path for several GPUs and did nothing; the gain we first saw was noise). **Ruled out by calculation:** 8-bit router weights (at most 0.2 ms, changes the choice), the router on the CPU (about 4 ms), placing experts that are often chosen together side by side (the read rate does not depend on it: 227 GB/s in 109 pieces, 222 GB/s in 63).

### Tested, not in use

| Lever | Result | Kind | Class | Status |
|---|---|---|---|---|
| Long drafts from the conversation so far | editing a file +35 % (+31 to +42), 8 users +12 % (+10 to +15); prose −0.8 %, thinking −1.8 %, tool calls −2.1 %; cache −10 % | measured, 6 starts | drafts | missed our rule set beforehand; improved version queued |
| Reading kernels from konnosena/nemochonk-gb10-engine | at 8,064 tokens: Delta layer −67 %, attention −37 to −50 %, search below 64,500 keys −57 to −75 % | kernel test | rounding, same distance to FP64 | whole-model test queued |
| Both expert tables in one kernel, for reading | 1,146 tokens and more: −24 to −34 % | kernel test, artificial tables | rounding, 99.9 % or more identical | queued |
| Denser weights (trellis, 4.1 instead of 4.6 bit) | largest table 142.9 (140–152) → 131.0 µs (130–134) at 3 rows; at 6 rows no gain | kernel test | **approximation** | quality not measured |
| Prefetching weights into the cache | chain of one block 10 to 13 % shorter | kernel test | identical by design | fails at start in the whole model, cause being searched |
| Reading steps of 16,384 tokens | 82,000 tokens −2 % | measured, 3 starts | rounding | to be repeated |

### Drafts: calculated only, nothing measured

| Idea | Calculated |
|---|---|
| Scale groups of 64 instead of 32 in the 4-bit tables | step −2.2 to −3.3 %, less accurate |
| Search while other requests run: share keys in the cache | step −8 to −9 % at 300,000 tokens with one other request, alone nothing |
| Delta state in 16 instead of 32 bit | 1.0 % (1 user), 2.5 % (8 users), errors may accumulate |
| Router head merged into two kernels | 0.7 to 0.9 ms against today, at most 0.15 ms beyond the small router kernel |
| Fixed window instead of search in the draft layer | at most 1.6 % at 300,000 tokens |

### Did not work

| Tried | What happened | Kind |
|---|---|---|
| Large memory pages | step 24.55 ms, base 24.67: no difference | measured, 2 starts |
| Reading steps of 4,096 tokens | 82,000 tokens 27.0 instead of 25.6 s | measured, 3 starts |
| Lower temperature, `min_p`, `top_p` | temperature 1.0 alone: 176 of 180 right, 3 answers marked by our repetition counter (we did not check whether they ended by themselves). With `min_p` 0.02: 168 and 15. `top_p` 0.95: 170 and 12. Temperature 0.7: 163 and 24 | measured |
| Dropping earlier reasoning text from the conversation | 10.6 % more time, because the model wrote more; tasks were too easy to judge quality | measured, 6 pairs |
| Both expert tables in one kernel, for writing | identical, but 100 to 180 % of today's time | kernel test |
| Zero-skip that also skips the arithmetic of empty groups | 4 to 17 % **slower** at 1 and 3 rows | kernel test |
| Own merged Delta kernel | +1.2 % (−2.3 to +4.9), not proven; replaced by the one from 0x666c6f | measured, 14 starts |
| Merging or factorising weight tables | the tables have full rank; where it would pay off, 13 to 36 % of the result is missing | counted |
| Zero-skip for shared experts | all rows share one table, 95 % of the columns are needed at 24 rows | calculated |

### Do our kernels compute the right thing?

The server does not repeat itself bit for bit, with or without our changes. So we let it write texts and read them back (state after round 3), and compared the
log probability of every token. For scale, we also read the same texts twice.

| Texts | writing against reading | reading against reading |
|---|---|---|
| 36 short, one request (21,600 positions) | 0.052 | 0.052 |
| 108 short, eight requests (64,800) | 0.058 | 0.058 |
| 2 long, one request (6,000) | 0.049 | 0.014 |
| 12 long, eight requests (36,000) | 0.042 | 0.022 |
| **stock**: 2 long, one request (6,000) | 0.046 | 0.044 |
| **stock**: 12 long, eight requests (36,000) | 0.042 | 0.041 |

(measured, mean difference.) In short texts writing adds nothing visible. In long texts writing and reading differ more than two readings do. **Stock shows the same distance**
(one start, 28 December); six runs of our states gave 0.026 to 0.049 (one request) and 0.036 to 0.050 (eight).
With us two readings are often closer to each other.
Limit: single outliers at eight requests were larger in our states (up to 9.9 against 3.1). After a large deviation, 2 of the 144 short requests stayed further off, none of the 14 long ones.

Every deviation from stock in detail: [CHANGES-FROM-STOCK.md](CHANGES-FROM-STOCK.md);
raw summaries: [results/](results/README.md).

## Contents

| Path | What |
|---|---|
| `patches/` | one patch per change, applied in order; most have a switch, the others are left out by not applying them ([list](patches/README.md)) |
| `patches/pending/` | for patches that are measured but not yet in daily use; empty at the moment |
| `kernels/zero_skip/` | expert kernel that skips zero inputs (0006), with the split version for writing (`gx_nullsprung_b3.py`) |
| `kernels/search_head/` | search kernel with 4 heads (0008) |
| `kernels/parts/` | round 7: extra memory (0014), Delta state, text tape (0016); the expert kernels of 0015 are in `kernels/zero_skip/` |
| `config/` | the switches and server flags we run |
| `checks/` | comparisons of new against old computation, to run inside the container (`search_scoring.py` expects `kernels/search_head` at `/s`; `write_vs_read.py` talks to a running server on port 8002) |
| `CHANGELOG.md`, `UPDATING.md` | what is new, and the rule by which results get here |
| `tools/make_draft_ids.py` | builds the token list for the short draft head from your own texts |

Comments inside the kernels and checks are in German, as are most switch names. The patch list translates the switches.

## Use

Tested with the container image `vllm/vllm-omni:nightly-f6e0087788a977e906200deb77e2605f5a9ca5d1` and Humming 0.1.20 on one GB10.

1. Install the fork with the [E32 recipe](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) (it already applies 0001).
2. In the fork's directory: `for p in /path/to/this/repo/patches/000[2-9]*.diff /path/to/this/repo/patches/001*.diff; do git apply "$p"; done`
3. Build a token list with `tools/make_draft_ids.py`, or remove the two `GX_MTP_DRAFT_VOCAB` lines from `config/deployed.env`.
4. Start the container with `--env-file config/deployed.env`, the flags in `config/serve-args.txt`, and these mounts:
   `kernels` → `/kernels`, `config` → `/config`, your token list → `/draft-ids.json`.

What has been checked: the patches apply cleanly to the fork, and the patched tree has the same code as the tree we run, apart from a
diagnostic log, the ineffective router switch, translated texts and, since round 7, the folder the new modules are loaded from
(`GX_TEILE_PFAD`; that variable has not been run). **The steps above have not been run from this repository as a whole.**

**Do not carry this over to other versions.** The kernels read Humming's internal weight layout. From CUDA 13.2 on, Humming stores both expert
tables differently, and these kernels must then stay off until they have been checked again.

## Licence

Code: Apache License 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)), parts under MIT ([LICENSES/](LICENSES)).

**No weights are included.** The weights are under Mistral's own
[Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md). It covers the
4-bit version built in memory as well. Read it before you offer the model to others: running it as a service for third parties needs a separate
agreement with Mistral.

Unofficial community work. Not affiliated with or endorsed by Mistral AI, NVIDIA or the vLLM project.
