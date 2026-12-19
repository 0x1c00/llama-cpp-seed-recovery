#!/usr/bin/env python3
"""Generate synthetic intervals that a known seed satisfies exactly.

Usage: make_synthetic.py <seed> <n_tokens> <out.json> [--shift]
--shift prepends a dummy interval, so the seed only matches with
search offset -1 (token i checked against draw i-1).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from extract_intervals import MT19937  # noqa: E402


def main():
    seed, n_tokens, out_path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    shift = "--shift" in sys.argv[4:]
    perturb = "--perturb" in sys.argv[4:]  # simulate unknown-prompt intervals
    rng = MT19937(seed)
    intervals = []
    if shift:
        intervals.append({"lo": 0.0, "hi": 1.0, "p": 1.0})
    for i in range(n_tokens):
        out0, out1 = rng.next32(), rng.next32()
        u = (out1 + out0 / 4294967296.0) / 4294967296.0
        width = 0.25 + 0.05 * (i % 5)  # deterministic, informative widths
        lo = min(max(u - width / 2, 0.0), 1.0 - width)
        if perturb and i % 5 in (0, 1):
            # 40% of intervals displaced, as under a wrong/empty prompt:
            # the true seed then hits ~60% instead of 100%.
            lo = (lo + 0.45) % (1.0 - width)
        intervals.append({"lo": lo, "hi": lo + width, "p": width})
    with open(out_path, "w") as f:
        json.dump({"intervals": intervals}, f)


if __name__ == "__main__":
    main()
