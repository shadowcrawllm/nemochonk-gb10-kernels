#!/usr/bin/env python3
"""Build the token list for the short draft head (patch 0005) from YOUR OWN texts.

    make_draft_ids.py OUT.json TOKENS.jsonl [more.jsonl ...] [--k 49152] [--vocab 262144]

Input: one JSON list of token ids per line, for example the `tokens` field of vLLM's /tokenize answers.
Output: a JSON list of exactly K token ids, the most frequent first; if the texts contain fewer than K
different tokens, the lowest unused ids fill the rest. The list only decides which tokens can be drafted.
The target model verifies every draft against the full vocabulary.

The list reveals which tokens are common in your texts. Treat it like the texts themselves.
"""
import argparse
import collections
import json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("tokens", nargs="+")
    p.add_argument("--k", type=int, default=49152)
    p.add_argument("--vocab", type=int, default=262144)
    a = p.parse_args()
    count = collections.Counter()
    for name in a.tokens:
        with open(name) as f:
            for line in f:
                if line.strip():
                    count.update(json.loads(line))
    bad = [t for t in count if not (isinstance(t, int) and 0 <= t < a.vocab)]
    if bad or not 0 < a.k <= a.vocab:
        raise SystemExit(f"token ids outside 0..{a.vocab - 1} or bad --k: {bad[:5]}")
    ids = [t for t, _ in count.most_common(a.k)]
    used = set(ids)
    ids += [t for t in range(a.vocab) if t not in used][: a.k - len(ids)]
    assert len(ids) == a.k == len(set(ids))
    with open(a.out, "w") as f:
        json.dump(ids, f)
    total = sum(count.values())
    covered = sum(count[t] for t in ids)
    print(f"{len(count)} different tokens, list covers {covered / max(total, 1):.2%} of {total} tokens")


if __name__ == "__main__":
    main()
