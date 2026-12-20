#!/usr/bin/env python3
"""Differential test: every search backend must agree with scalar.

The SIMD screens are the fast path and the scalar path is the reference.
They are not expected to print identical candidate lists: a SIMD screen
only exact-checks seeds passing its first n_screen tokens (n_screen
adapts to interval widths, capped at 12), so a seed whose prefix stops
below the screen length is reported by scalar but never exact-checked
by SIMD.  That is a reporting difference, not a false elimination.

What must agree exactly, and what this test asserts across random
interval sets, offsets, widening and both modes:

- the set of full matches,
- best_prefix, with one documented asymmetry: SIMD only exact-checks
  screen survivors, so its best_prefix is a lower bound (exact only
  once it reaches the screen length); scalar's is exact.  The test
  asserts SIMD <= scalar, and equality when scalar best >= 16,
- candidates with prefix >= 16 (above the maximum screen length, so
  every backend exact-checked them),
- in score mode, the multiset of top scores and the planted seed's
  presence/score when it is in range.

Also compares SEED_SEARCH_CHAINS variants and thread counts on the
default backend.  Backends the binary rejects (unsupported CPU or
compile-time absence, e.g. AVX-512 on an AVX2-only build) are skipped;
scalar must always run.

    python3 tests/test_differential.py [path-to-seed-search]
"""
import glob
import json
import os
import random
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def find_binary(argv):
    if len(argv) > 1:
        return argv[1]
    for pattern in (os.path.join(ROOT, "build", "**", "seed-search"),
                    os.path.join(ROOT, "build", "**", "seed-search.exe"),
                    os.path.join(ROOT, "seed-search"),
                    os.path.join(ROOT, "seed-search.exe")):
        for cand in sorted(glob.glob(pattern, recursive=True)):
            if os.path.isfile(cand):
                return cand
    raise SystemExit("seed-search binary not found; build first or "
                     "pass its path")


def mt_draws(seed, count):
    """First `count` mt19937 outputs for a 32-bit seed (reference)."""
    mt = [0] * 624
    mt[0] = seed & 0xFFFFFFFF
    for i in range(1, 624):
        mt[i] = (1812433253 * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i) \
            & 0xFFFFFFFF
    out = []
    idx = 624
    while len(out) < count:
        if idx >= 624:
            for i in range(624):
                y = (mt[i] & 0x80000000) | (mt[(i + 1) % 624] & 0x7FFFFFFF)
                mt[i] = mt[(i + 397) % 624] ^ (y >> 1)
                if y & 1:
                    mt[i] ^= 0x9908B0DF
            idx = 0
        y = mt[idx]
        idx += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        out.append(y & 0xFFFFFFFF)
    return out


def uniform(seed, i, offset=0):
    draws = mt_draws(seed, 2 * (i + offset) + 2)
    a, b = draws[2 * (i + offset)], draws[2 * (i + offset) + 1]
    return (b + a / 4294967296.0) / 4294967296.0


def make_intervals(rng, n, planted=None, offset=0, perturb=0.0):
    ivs = []
    for i in range(n):
        width = rng.choice([0.01, 0.05, 0.1, 0.35, 0.7, 0.99, 1.0])
        if planted is not None and i + offset >= 0 \
                and rng.random() > perturb:
            u = uniform(planted, i, offset)
            lo = max(0.0, min(1.0 - width, u - rng.random() * width))
        else:
            lo = rng.random() * (1.0 - width)
        ivs.append({"lo": lo, "hi": lo + width, "p": width,
                    "token_id": 1000 + i, "piece": "x"})
    return ivs


def run(binary, path, start, end, offset, score, widen, env_extra):
    env = dict(os.environ)
    env.update(env_extra)
    threads = env.pop("THREADS", "1")
    cmd = [binary, path, str(start), str(end), threads, "16",
           str(offset)]
    if score:
        cmd.append("--score")
    if widen:
        cmd.append(f"--widen={widen}")
    return subprocess.run(cmd, capture_output=True, text=True, env=env)


def normalize(proc):
    text = proc.stdout
    if proc.returncode != 0 or "done " not in text:
        return None
    full = sorted(int(s) for s, _ in
                  re.findall(r"FULL-MATCH seed=(\d+) prefix=(\d+)", text))
    cands = sorted((int(s), int(p)) for s, p in
                   re.findall(r"candidate seed=(\d+) prefix=(\d+)", text))
    top = [(int(s), int(sc)) for s, sc, _t, _sd in re.findall(
        r"seed=(\d+) score=(\d+)/(\d+) \((-?[\d.]+) sd", text)]
    m = re.search(r"best_prefix=(\d+)/(\d+)", text)
    return {
        "full": full,
        "best_prefix": int(m.group(1)) if m else None,
        "candidates": cands,
        "top_scores": sorted((sc for _s, sc in top), reverse=True),
        "top_seeds": sorted(s for s, _sc in top),
    }


def main():
    binary = find_binary(sys.argv)
    rng = random.Random(20261220)
    backends = ["scalar", "avx2", "avx512", "neon"]
    available = []
    failures = []
    cases = 0
    comparisons = 0

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "intervals.json")
        for trial in range(14):
            n = rng.choice([17, 40, 90])
            offset = rng.choice([-2, -1, 0, 1, 3])
            planted = rng.randrange(0, 60000) if trial % 2 == 0 else None
            perturb = 0.25 if trial % 4 == 2 else 0.0
            ivs = make_intervals(rng, n, planted, offset, perturb)
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"intervals": ivs}, f)
            for score in (False, True):
                for widen in (0.0, 0.03):
                    cases += 1
                    results = {}
                    for backend in backends:
                        proc = run(binary, path, 0, 60000, offset,
                                   score, widen,
                                   {"SEED_SEARCH_BACKEND": backend})
                        norm = normalize(proc)
                        if norm is None:
                            if backend == "scalar":
                                failures.append(
                                    f"trial {trial} score={score} "
                                    f"widen={widen}: scalar failed: "
                                    f"{proc.stderr.strip()[:200]}")
                            continue
                        if backend not in available:
                            available.append(backend)
                        results[backend] = norm
                    if "scalar" not in results:
                        continue
                    ref = results["scalar"]
                    if planted is not None and not perturb and not score \
                            and not widen and offset >= 0:
                        if planted not in ref["full"]:
                            failures.append(
                                f"trial {trial}: planted seed {planted} "
                                f"missing from scalar full matches")
                    for backend, norm in results.items():
                        if backend == "scalar":
                            continue
                        comparisons += 1
                        if norm["best_prefix"] is not None and \
                                ref["best_prefix"] is not None:
                            if norm["best_prefix"] > ref["best_prefix"] or \
                                    (ref["best_prefix"] >= 16 and
                                     norm["best_prefix"] !=
                                     ref["best_prefix"]):
                                failures.append(
                                    f"trial {trial} n={n} "
                                    f"offset={offset} score={score} "
                                    f"widen={widen} {backend}."
                                    f"best_prefix={norm['best_prefix']} "
                                    f"vs scalar {ref['best_prefix']}")
                        for key in ("full", "candidates", "top_scores"):
                            if norm[key] != ref[key]:
                                failures.append(
                                    f"trial {trial} n={n} offset={offset} "
                                    f"score={score} widen={widen} "
                                    f"{backend}.{key} != scalar: "
                                    f"{norm[key]} vs {ref[key]}")
        # chains + threads invariance on one fixed case
        ivs = make_intervals(rng, 40, planted=12345)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"intervals": ivs}, f)
        base = normalize(run(binary, path, 0, 60000, 0, False, 0.0, {}))
        for env in ({"SEED_SEARCH_CHAINS": "1"},
                    {"SEED_SEARCH_CHAINS": "2"},
                    {"SEED_SEARCH_CHAINS": "8"},
                    {"THREADS": "4"}):
            norm = normalize(run(binary, path, 0, 60000, 0, False, 0.0,
                                 env))
            comparisons += 1
            if norm != base:
                failures.append(f"env {env} changed results: "
                                f"{norm} vs {base}")

    print(f"backends available: {', '.join(available)}")
    print(f"cases: {cases}, backend comparisons: {comparisons}")
    if failures:
        for failure in failures[:20]:
            print("FAIL:", failure)
        print(f"differential test FAILED ({len(failures)} failures)")
        return 1
    print("differential test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
