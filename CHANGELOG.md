# Changelog

Newest first. One entry per new finding, including corrections and things that turned out not to work.
Kinds of numbers: *measured*, *kernel test*, *calculated*, *provisional* (see README). How entries get here: [UPDATING.md](UPDATING.md).

## 2026-12-28

- **Clarified:** the starting value of 22.5 tokens/s was measured with two drafts and our patch 0004, not with the untouched original. A cleaner comparison with three starts each is queued.
- **Round 4 in use:** patches 0011 (bug fix in the draft layer) and 0012 (grammar without messages) moved from pending. 0011 passed only after its acceptance rule was changed; both results are in `results/`.
- **Open question.** In long texts (3,000 tokens) writing and reading differ two to three times as much as two readings of the same text (measured, 14 texts). No error was found. The state before round 3 and stock are to be measured the same way.
- README: results per lever, with sections on the search head and the router, and a list of what did not work. German README added.
- Router: vLLM's small 16-bit kernel runs on GB10, 36.9 → 13.5 µs per call at 3 rows (kernel test). Not in use, whole-model test queued.
- First version: patches 0001 to 0010 as in use since 27 December, 0011 and 0012 pending, account of all deviations from stock.
