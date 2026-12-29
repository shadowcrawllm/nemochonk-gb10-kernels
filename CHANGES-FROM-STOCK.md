# What we changed in the model and the server, and why

State: 29 December 2026. "Stock" means Mistral's checkpoint NemoChonk-Nano-95B-A7B-Preview in Mistral's vLLM fork (commit `16916ca`).
The weight files on disk are Mistral's originals (SHA-256 of all four shards checked). Everything below happens while loading or while computing.

**In one sentence:** we run a 4-bit/8-bit version of the model, not the original precision. That is the one large deviation, it costs
measurable fidelity, and most of the speed comes from it. The kernels on top compute the same thing up to rounding.

How to read the tables:

- **Class** — *identical*: same bits in the kernel test. *Rounding*: same formula, other order of floating-point sums. *Approximation*: a different, coarser calculation. *Scheduling*: changes when something is computed, not what.
- **Evidence** — *measured* (on the machine; range over server starts in brackets), *calculated* (from sizes or other measurements), *estimate* (judgement, no number behind it).
- Gains overlap. They must not be added up.

## 1. FP32: where it is used, and that it is not our change

Three places matter. In none of them did we raise the precision to FP32, and in one we lowered it.

| Place | Checkpoint / Mistral's intent | What runs here | Who decided |
|---|---|---|---|
| **MoE router** (28 layers, picks 10 of 512 experts) | weights stored in 16 bit; the fork demands FP32 computation (`GateLinear(..., out_dtype=float32, force_fp32_compute=True)`) | since round 6: weights held in **16 bit**, summed in FP32. Before: held and multiplied in FP32 | Mistral's fork. On Hopper and datacenter Blackwell it has special kernels that keep 16-bit weights and sum in FP32. GB10 is neither, so `gate_linear.py` converted the weights to FP32 and used the general path. Patch 0013 opens the special kernel for GB10. |
| **State of the Delta (linear attention) layers** | FP32, "as the trainer keeps it" (`gdp.py`) | FP32, unchanged | Mistral's fork |
| **Output layer (logits)** | `params.json` asks for FP32 (`unemb_logits_in_fp32`) | 4-bit weights, result in **16 bit**, then converted to FP32 | the E32 recipe we use. This is **less** precise than stock. |

About the first two:

- **Router.** Converting 16-bit weights to FP32 is exact, so it adds no information; the point is the sum. The router's result is a ranking, and a small error can swap the tenth and eleventh expert (reasoning, not measured). The price is known: 176 MB of reads per token (calculated) and 36.9 µs per call, 1.07 ms per decoding step (measured). A small vLLM kernel that keeps 16-bit weights and sums in FP32 does run on GB10: 13.5 µs per call at 3 rows, and there even slightly closer to the FP64 result (kernel test, see README, "Router"). It passed a test in the whole model (960 tasks per side, 944 and 942 right) and is in use since round 6.
- **Delta state.** It is carried through the whole conversation, so rounding errors could accumulate (estimate). A 16-bit state would save 1.0 % per step for one user and 2.5 % for eight (calculated). Not used.

What the 16-bit logits do (calculated, rough): between 16 and 32 the 16-bit grid has steps of 0.125, so close candidates can land on the same value; the 4-bit weights add noise of about 0.14 per logit. How much of the total quality loss comes from here is not measured.

## 2. Precision of the weights: the E32 recipe (patch 0001)

Not our work: [tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark), variant E32. We chose it, so we disclose it.
Reason: GB10 is limited by memory bandwidth, and every weight byte not read is time saved.

| Part | Mistral ships | We compute with | Class | Distance to stock weights (counted on the real tables) |
|---|---|---|---|---|
| Delta projections, 32 layers | 16 bit | 4 bit, groups of 32 | approximation | 7.9 % |
| Output projection of the Delta layers | 16 bit | 4 bit | approximation | 8.0 % |
| Output layer | 16 bit | 4 bit | approximation | 8.0 % |
| Shared experts, 28 layers | trained for 8 bit | 4 bit | approximation | 8.4 % |
| Dense layers, 4 | trained for 8 bit | 4 bit | approximation | 8.6 % |
| Projections of the draft (MTP) layer | 16 or 8 bit | 4 bit | approximation, affects drafts only | not listed |
| Latent projections of the routed experts | 16 bit | 8 bit (e4m3) | approximation | 3.0 % |
| **Routed experts** (512 per layer) | 4 bit, trained for it | as shipped | unchanged | 0 |
| Sparse attention and its search queries | trained for 8 bit | 8 bit | unchanged | 0 |
| Router | 16 bit | 16 bit (before round 6: FP32, exact conversion) | unchanged | 0 |

What it costs and brings:

| | Stock | E32 | Evidence |
|---|---|---|---|
| Mean KL to stock, 9,725 positions | 0.0047 (stock against itself, figure from the recipe) | 0.0276 | measured, one run |
| Same first choice as stock | 97.7 % (recipe) | 95.1 % | measured, one run |
| GSM-Hard, 400 tasks | 336 right | 337 right | measured, one run each |
| MGSM German, 250 tasks | 232 right | 234 right | measured, one run each |
| Own arithmetic tasks, 240 | 238 right, 1 marked by our repetition counter | 234 right, 2 marked (all 3 ended by themselves and were right) | measured, 2 starts each |
| 1 user | 22.5 tokens/s (22.2–22.8) | 66.9 (66.9–67.0) | measured, 2 starts each, see note |
| 8 users together | 120.6 (120.4–120.8) | 218.8 (218.6–219.1) | measured, 2 starts each, see note |

Note: in the last three rows both arms used two drafts and patch 0004; the E32 arm also contained 0005, 0006 and 0007. The speed gain is therefore not from the recipe alone, and 22.5 is not quite the untouched original. The run that separates them (28 December, three starts each): stock without drafts 18.0, stock with three drafts 20.0, the recipe alone 49.7, round 4 78.2 tokens/s for one user; 103.3, 114.2, 158.6 and 248.4 for eight (other prompts than in the table).
The task scores show no loss larger than their noise. The KL value does show one: the model answers differently from stock more often than stock differs from itself.

The recipe also routes the expert and attention code to kernels that exist on GB10 (without this the model does not start), computes the experts' activation in a Triton kernel (bit-identical according to the recipe), runs the draft steps in one CUDA graph, and lowers `CHUNK_SIZE` for prompt logprobs from 1024 to 128 to save memory.

## 3. Kernels and server code

| Patch | What and why | Class | Effect | Evidence |
|---|---|---|---|---|
| 0002 reading | Delta layer reads prompts with convolution and preparation merged, without copies. Origin: 0x666c6f | identical in all 5 tested shapes | 82,000 tokens cold: 25.57 s (25.49–25.65) → 23.22 s (23.16–23.27) | measured, 3 starts each |
| 0002 writing | Small kernels of the Delta layer merged into one. Origin: 0x666c6f | **rounding**, largest difference 7e-7 in the state, 5e-4 in the 16-bit output | step 24.51 ms (24.42–24.70) → 23.42 ms (23.36–23.51) without 0009; next to 0009 no gain left for 1 user | measured, 6 starts each |
| 0003 | `[THINK]` markers are matched as control tokens. Before, a thinking budget never took effect | bug fix | the budget works | observed |
| 0004 | Tables of the output parser are built once instead of per request | identical in 300 of 300 random streams | first token 0.288 s (0.287–0.290) → 0.101 s (0.101–0.102) | measured, 3 starts each |
| 0005 | Drafts choose among 49,152 frequent tokens instead of 262,144 | drafts: approximation; answer: see below | 1 user +9.9 % (95 % interval +5.5 to +14.3); 8 users +2.2 % (−1.5 to +6.1), not proven | measured, 14 starts, regression |
| 0006 | Second expert table: columns whose input is zero are not read. The table is re-sorted in place at start and checked against the original | identical to Humming's reproducible mode; Humming's normal mode is itself not reproducible | 1 user +11.5 %, 8 users +21.2 %; a second series gave +5.8 % for 1 user | measured, 2 starts each |
| 0007 | Search of the sparse attention padded to 16 instead of 32 heads (the model has 4) | same formula, padding heads are zero | 410,000 tokens cold −5.3 %; 98,000 no difference | measured, 2 starts each |
| 0008 | Own search kernel with 4 heads, from 65,536 keys | identical values in the kernel test; ties at the last place may resolve differently | 410,000 tokens cold: 166.4–169.9 s → 132.8–135.4 s | measured, 3 runs each |
| 0009 | Routed experts run on a second GPU stream beside attention | scheduling | step 24.56 → 22.39 ms (starts differ by 0.03 ms or less); 8 users unchanged | measured, 2 starts each |
| 0010 | While a prompt is still being read, the draft layer only fills its cache | scheduling; skipped drafts would never be read | 330,000 tokens cold: 130.7 / 132.6 s → 126.2 / 125.5 s | measured, 2 starts each |

**About drafts.** Drafts are proposals. The full model checks each one against the whole vocabulary, so by design they change speed, not the distribution of answers.

**About "identical".** Even without our changes, this server does not return the same text twice at temperature 0, because Humming's normal mode sums in varying order. Token-by-token equality therefore cannot be shown for the whole model. Instead we compare the log probability of each written token with the value obtained when the same text is read back. The distance stayed inside the range of the older starts: with eight requests the mean over 21,600 positions was 0.052 to 0.061 before round 3 and 0.058 to 0.059 with it; 3 to 20 positions per start were off by more than 1 before, 8 to 19 with it. A finer test on 28 December (144 texts, 86,400 positions) found no error in the write path: writing against reading differed by 0.052 (one request) and 0.058 (eight), reading the same text twice by just as much. In 14 longer texts writing differed more than two readings did (0.049 against 0.014, and 0.042 against 0.022); stock shows the same distance between writing and reading (0.046 and 0.042, one start).

## 4. Server settings that differ from the defaults or from the recipe

| Setting | Value | Why | Class, evidence |
|---|---|---|---|
| Drafts per step | 2 (recipe: 3) | 1 user +10.7 % (+5.7 to +16.0), 8 users +8.3 % (+3.7 to +13.1) | drafts only; measured, 14 starts |
| Drafts from 6 parallel requests | 1 | 8 users 219.1 (218.3–219.6) → 233.4 tokens/s (232.4–235.2). Measured with the threshold at 3; the threshold 6 we run was confirmed at 8 requests only | drafts only; measured, 3 starts each |
| `--prefill-schedule-interval` | 3 | running chats keep writing while a long prompt is read: 3.8 → 7.9 tokens/s for four chats; the long prompt takes 47.6 → 50.0 s | scheduling; measured, 4 runs each |
| `--kv-cache-memory-bytes` | 16 GiB | leaves about 8 GiB more for the rest of the machine | no effect on speed; measured |
| `--prefix-cache-retention-interval` | None | saves Delta states densely; after a break in the cache more of the conversation is reused (22,848 instead of 14,784 of 45,062 tokens) | measured, 1 start each |
| `--gpu-memory-utilization` | 0.70 (recipe: 0.75) | shared memory with other programs | – |
| Vision encoder attention | `TORCH_SDPA` | the shipped kernel does not load with the recipe's driver | from the recipe |
| Telemetry | off | privacy | – |
| Sampling | temperature 1.0, no `min_p`, no `top_p` | Mistral recommends `min_p 0.005`, which we did not test. With `min_p 0.02` our repetition counter marked 15 of 180 answers instead of 3; we did not check whether they ended by themselves | measured, 180 answers per setting |

A small proxy in front of the server removes `chat_template` fields from requests, because the Mistral tokenizer path rejects them. It is not part of this repository.

## 5. Everything together

Round 3 (0002, one draft from 6 requests, dense states) against the state before it, two starts each. **These numbers are provisional:**

| | before | after |
|---|---|---|
| step, 1 user | 22.31 ms | 22.25 ms |
| 8 users | 217.4 tokens/s | 244.8 tokens/s |
| reading 24,500 tokens cold | 7.31 s | 6.67 s |
| reading 82,000 tokens cold | 24.85 s | 22.72 s |
| reading 330,000 tokens cold | 104.8 s | 102.9 s |
| GSM8K, 50 tasks, per start | 48, 48 | 49, 48 |
| own arithmetic tasks, 120 | 119 | 119 |

Other programs used the CPU during one of the two pairs. The 8-user gain and the 24,500-token gain appear in both pairs. The gain at 330,000 tokens does not (7 % faster in the undisturbed pair, 4 % slower in the disturbed one). Repeated on an idle machine on 28 December, three starts per state (state before round 3 → round 3): step 22.49 → 22.18 ms, 1 user 68.1 → 69.2 tokens/s, 8 users 212.6 → 241.1, 24,500 tokens 7.25 → 6.55 s, 82,000 tokens 24.5 → 22.3 s, 330,000 tokens 102.7 → 94.0 s. The gain at 330,000 tokens is therefore real.

## 6. Round 4, in use since 28 December, 00:27 CET

| Patch | What | Class | Effect |
|---|---|---|---|
| 0011 | The draft layer normalised its shortcut input after it had been overwritten (same bug as vLLM #75718) | bug fix, drafts only | tokens per step +5.0 % (1 request), +4.5 % (3), +3.9 % (8); tokens/s about +2 %, times disturbed by other load |
| 0012 | The server serialised the whole conversation to build a grammar that never reads it (compare vLLM #75904) | identical grammar in 192 of 192 request shapes | 54.5 → 0.2 ms at 382 messages (CPU) |

The first acceptance rule for 0011 (step at most 2 % longer) failed because of the disturbed times. It was changed afterwards to "more tokens per second over all starts"; that rule was met for 1, 2, 3, 6 and 8 requests (+1.9 to +3.3 %).
Repeated on an idle machine, three starts each (round 3 → round 4): 1 user 69.2 → 72.3 tokens/s (+4.5 %), 3 users 149.2 → 156.6 (+5.0 %), 8 users 241.1 → 246.0 (+2.0 %); the ranges do not overlap.

## 6a. Round 5, in use since 28 December, 13:17 CET

`GX_NULLSPRUNG_B3=24,8,8`: while writing (up to 24 rows) the second expert table is computed by a kernel without the matrix unit. The zero-skip kernel of 0006 skips only the *loading* of zero columns and still multiplies all 4,096; this one collects the non-zero inputs and sums over them alone. Eight groups per row share the work, their partial sums are added in a fixed order.

- **Kernel test**, second table alone, real table, rebuilt inputs (µs per call at 1 / 3 / 6 / 16 / 24 rows): 49.3 / 74.9 / 125.1 / 342.9 / 459.9 → 23.0 / 44.3 / 81.0 / 223.2 / 328.0.
- **Class: rounding.** Against Humming's reproducible mode no value differed at 1 to 16 rows, 1 to 2 of 5.5 million at 24 rows.
- **Whole model**, two starts each: 1 user +3.6 %, 8 users +5.5 %, reading unchanged. GSM8K, 50 tasks: 48 and 48 right with it, 48 and 49 without. That finds only coarse losses.
- After deployment (one start): step 21.22 ms, 8 users 263.2 tokens/s.
- **Origin:** own code. The idea is not new: tessera and spark.cu contain close relatives (see NOTICE).

## 6b. Round 6, in use since 28 December, 13:27 CET

Patch 0013: the router keeps its 16-bit weights and runs up to 4 rows on vLLM's small kernel, which sums in FP32; the decay table of the Delta layers does the same up to 6 rows. Class: rounding.
Four starts each, idle machine: step 22.02 → 21.06 ms, 1 user +3.8 %, 8 users +1.3 %, reading 24,500 and 82,000 tokens −3 %. After deployment, together with round 5 (one start): step 20.14 ms, 8 users 267.1 tokens/s.

## 6c. Round 7, in use since 29 December, 02:58 CET

Patches 0014 to 0016 with `kernels/parts/` and `kernels/zero_skip/gx_experten_dicht.py`. No weight is rounded any further.

- **Delta state:** still FP32. A full state is written only every few tokens (`GX_DELTA_FAUL=4`); in between, the last tokens are replayed with the same instructions. 69,485,568 tiles compared in the running model, no wrong number. Near block boundaries every state is written as before, because the prefix cache reads it there. Class: identical.
- **Expert tables:** the scales are packed into 2 bit, with a fallback for the few that do not fit; every table is unpacked and compared while loading. The first table (5 to 32 rows) equals Humming's reproducible mode bit for bit, which itself differs from Humming's default mode in the last bits. Class: rounding.
- **Text tape:** text already seen keeps its tokens. With `GX_TEXTBAND_EIGEN=1` the model's own answer comes back with exactly the tokens it wrote; in rare cases these differ from what the tokenizer would choose for the same text. The hash chain of the prefix cache uses other hashes, still SHA-256. Class: same text, rarely other tokens.
- **Whole model**, four starts each: 4 users +6.7 %, 8 users +5.2 % tokens/s; with 1 and 2 users only the time per step is proven shorter (−0.9 % and −3.8 %). Reading 24,500 tokens cold 1.7 % slower, not proven. Quality, the changed acceptance rule and the rolled-back first deployment: README, "Round 7".

## 6d. Output sieve, in use since 29 December, 14:24 CET

The output layer no longer runs in 4 bit while writing. A sketch of every row (32 main directions in 4 bit, 1,536 signs) gives an upper bound, the noise of sampling is drawn first and added, and only rows that can still win are computed, with the original 16-bit weights. The draft layer uses the same kernel.

- **Class:** closer to stock than before, because the original weights decide. A winner is lost only if its estimate is off by more than five standard deviations; none was lost in 3,740 recorded positions, and 0 of 2,394 tokens differed in the running model.
- **Not covered:** steps with `min_p`, `top_p`, `top_k`, penalties or logprobs still use the 4-bit output layer.
- **Whole model**, two starts each, two more follow: 1 user +13.9 %, 2 users +10.4 %, 4 users +6.8 %, 8 users +4.2 % tokens/s.

## 7. Tried and not used

- **Router without padding to 512 rows:** our switch had no effect. The code path only runs with several GPUs. The difference we first saw was noise.
- Large memory pages, 4,096-token reading steps, lower temperature, `min_p` 0.02, `top_p` 0.95: no gain or worse.

## 8. Not included

- **Model weights.** See the licence section in the README.
- **Our token list for the short draft head.** It may reflect private texts. `tools/make_draft_ids.py` builds one from your own. The gain of 0005 depends on that list.
