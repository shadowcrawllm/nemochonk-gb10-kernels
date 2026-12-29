# Results

Summaries as our scripts wrote them, in German. All prompts were synthetic or from public test sets.

| File | Content |
|---|---|
| `model-series.txt` | series of 23 December: arm, number of starts, mean (range). `ms` = step with 1 user, `c1`/`c8` = tokens/s with 1 and 8 users, `kurz` = first token of a short request, `8k` to `400k` = seconds to read about 6,520, 24,520, 82,010 and 329,990 tokens cold |
| `draft-factorial.txt` | 14 starts: number of drafts, short draft head, drafts at random; 95 % intervals |
| `gate-round1.txt` to `gate-round3.txt` | acceptance checks before each deployment, old → new |
| `gate-round4-first-rule.txt` | patch 0011 against the first rule, **not passed** (see CHANGES-FROM-STOCK.md, section 6) |
| `gate-round4.txt` | patch 0011 against the changed rule, passed |
| `kernel-delta-prefill.txt`, `kernel-delta-decode.txt`, `kernel-search-scoring.txt` | kernel tests with artificial inputs |
| `kernel-router.txt` | small 16-bit kernel for the router (`gate`) and the decay table (`w_decay_beta`) with the real weights, today → new, distance to FP64 |
| `stock-to-today.txt` | 28 December: fork without drafts (`roh`), with 3 drafts (`roh3`), recipe E32 alone (`rezept`), round 4 (`prod`), three starts each |
| `round5-split-zero-skip.txt` | split zero-skip kernel (`B3G`) against round 4 (`0`), two starts each |
| `round6-router.txt` | round 4 (`prod`), 16-bit router (`router16`), the same with the small kernel (`router16k`, in use), four starts each |
| `output-sieve-speed.txt` | before (`heute`) and with the output sieve (`Stapel`), four starts each |
| `output-sieve-quality.txt` | the same starts: distance to stock with and without logprobs, arithmetic tasks, tool calls |
| `round7-speed.txt` | round 6 (`heute`) against round 7 (`Stapel`), four starts each, with the verdicts of the old and the new acceptance rule, and the check after deployment |
| `round7-quality.txt` | the same starts: distance to stock (KL per token) on texts each state wrote itself and stock read back, arithmetic tasks, tool calls. `Schleifen` counts marks of our repetition counter, not endless answers |
| `write-vs-read-summary.txt` | finer test of the write path, 28 December: writing against reading, and reading against reading; first the short texts, then the long ones |

`model-series.txt` contains arms we did not adopt (`grossseiten` large pages, `stapel4k`/`stapel16k` reading steps, `aktivierung`, `temperatur`).
