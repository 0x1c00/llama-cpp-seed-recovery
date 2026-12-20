#!/usr/bin/env python3
"""Tests for diagnose.py: identifiability, family-wise significance,
hold-out evaluation, search-output parsing, and the auto ladder.

Run: python3 tests/test_diagnose.py
(The auto-ladder part uses build/seed-search if present, else skips.)
"""
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import diagnose as d
from extract_intervals import MT19937


def synthetic(seed, n, perturb=False):
    rng = MT19937(seed)
    ivs = []
    for i in range(n):
        out0, out1 = rng.next32(), rng.next32()
        u = (out1 + out0 / 4294967296.0) / 4294967296.0
        width = 0.25 + 0.05 * (i % 5)
        lo = min(max(u - width / 2, 0.0), 1.0 - width)
        if perturb and i % 5 in (0, 1):
            lo = (lo + 0.45) % (1.0 - width)
        ivs.append({"lo": lo, "hi": lo + width, "p": width})
    return {"intervals": ivs, "temperature": 0.7, "top_k": 20}


def main():
    # Poisson-binomial tail against a hand-computable case.
    assert abs(d.poisson_binomial_tail([0.5, 0.5], 2) - 0.25) < 1e-12
    assert abs(d.poisson_binomial_tail([0.5, 0.5], 1) - 0.75) < 1e-12
    assert d.poisson_binomial_tail([0.1] * 10, 11) == 0.0
    print("poisson-binomial tail: ok")

    # Identifiability: 10 wide tokens cannot pin down 2^32 seeds.
    short = {"intervals": [{"lo": 0.0, "hi": 0.5, "p": 0.5}] * 10}
    pre = d.analyze(short)
    assert pre["identifiability"] == "insufficient", pre
    assert pre["expected_false_survivors"] > 1e6
    assert pre["extra_tokens_estimate"] > 0
    long = synthetic(42, 60)
    pre = d.analyze(long)
    assert pre["identifiability"] == "identifiable", pre
    assert pre["score_chance"]["score_needed_for_strong_signal"] <= 60
    print("identifiability preflight: ok")

    # Warnings: greedy metadata, missing tokens, invalid bounds.
    bad = {"temperature": 0, "top_k": 1,
           "missing": [{"pos": 0}],
           "intervals": [{"lo": 0.5, "hi": 0.4}, {"lo": 0.0, "hi": 1.0}]}
    pre = d.analyze(bad)
    joined = " ".join(pre["warnings"])
    assert "greedy" in joined and "top_k=1" in joined
    assert pre["invalid_intervals"] == 1
    verdict, _, _ = d.interpret(bad, pre)
    assert verdict == "unusable_intervals"
    print("warnings / unusable: ok")

    # Candidate + hold-out evaluation keep true draw alignment.
    data = synthetic(1234567, 200, perturb=True)
    ev = d.evaluate_seed(data, 1234567)
    assert ev["hits"] == 120 and ev["total"] == 200, ev
    split = d.holdout_split(200)
    tail = d.evaluate_seed(data, 1234567, start=split)
    assert tail["hits"] == 36 and tail["total"] == 60, tail
    assert tail["z"] > 3
    assert d.holdout_split(10) is None
    print("candidate / hold-out evaluation: ok")

    # Search-output parsing matches search.cpp's actual wording
    # ("sd above chance", not "sigma" — recover.py once missed this).
    parsed = d.parse_search_output(
        "FULL-MATCH seed=7 prefix=40\n"
        "candidate seed=9 prefix=20/40\n"
        "  seed=123 score=41/45 (6.2 sd above chance)\n"
        "done 1.0s rate 74.00M seeds/s best_prefix=20/40\n")
    assert parsed["full_matches"] == [{"seed": 7, "prefix": 40}]
    assert parsed["top"][0]["seed"] == 123
    assert parsed["best_prefix"] == 20
    print("search output parsing: ok")

    # A top score that noise routinely produces over the full space
    # must be called no_signal even if it is many sd above the mean
    # for a single seed.
    noise = synthetic(999, 45)  # intervals from some other seed
    widths = [iv["hi"] - iv["lo"] for iv in noise["intervals"]]
    mean = sum(widths)
    sd = math.sqrt(sum(w * (1 - w) for w in widths))
    fake_top = int(mean + 5 * sd)  # >5 sigma, still noise over 2^32
    score = {"top": [{"seed": 1, "score": fake_top, "total": 45,
                      "sd_above_chance": 5.0}],
             "full_matches": [], "prefix_candidates": [],
             "best_prefix": None}
    verdict, steps, detail = d.interpret(
        noise, d.analyze(noise), score=score)
    assert detail["expected_random_seeds_at_or_above_top"] >= 1, detail
    assert verdict == "no_signal", (verdict, detail)
    print("family-wise no-signal call: ok")

    # Auto ladder end-to-end on a small range, if the binary exists.
    binary = d.find_binary() if os.path.isfile(
        Path(__file__).resolve().parent.parent / "build" / "seed-search") \
        else None
    if binary:
        with tempfile.TemporaryDirectory() as tmp:
            exact_path = os.path.join(tmp, "exact.json")
            approx_path = os.path.join(tmp, "approx.json")
            json.dump(synthetic(1234567, 40), open(exact_path, "w"))
            json.dump(data, open(approx_path, "w"))
            rep = d.diagnose(json.load(open(exact_path)), path=exact_path,
                             mode="auto", start=1200000, end=1300000)
            assert rep["verdict"] == "full_match_found", rep["verdict"]
            rep = d.diagnose(data, path=approx_path, mode="auto",
                             start=1200000, end=1300000)
            assert rep["verdict"] == "strong_candidate", rep
            assert rep["detail"]["holdout"]["best"]["seed"] == 1234567
            # CLI JSON mode + exit code.
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parent.parent
                                     / "diagnose.py"),
                 approx_path, "--auto", "--json",
                 "--start", "1200000", "--end", "1300000"],
                capture_output=True, text=True)
            assert proc.returncode == 0, proc.stderr
            assert json.loads(proc.stdout)["verdict"] == "strong_candidate"
        print("auto ladder (exact -> score -> hold-out): ok")
    else:
        print("auto ladder: skipped (seed-search not built)")

    # Random intervals: diagnosis must not invent a candidate.
    rng = random.Random(1)
    rand = {"intervals": []}
    for _ in range(60):
        lo = rng.random() * 0.65
        rand["intervals"].append({"lo": lo, "hi": lo + 0.35, "p": 0.35})
    rep = d.diagnose(rand)  # preflight only
    assert rep["verdict"] == "preflight_only"
    print("ALL OK")


if __name__ == "__main__":
    main()
