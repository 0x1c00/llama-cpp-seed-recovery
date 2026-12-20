#!/usr/bin/env python3
"""Automatic diagnosis for llama.cpp seed recovery.

The searcher answers "which seed scored highest?".  This module answers
the questions that decide whether that answer means anything:

* Do these intervals carry enough information to identify one seed in
  the searched space at all (bits vs. expected false survivors)?
* Is the top score actually surprising once you account for having
  searched billions of seeds (family-wise / multiple-testing level),
  or is it just the expected maximum of pure noise?
* Does a candidate found on one part of the reply also hit intervals
  it was *not* screened on (hold-out), at a rate chance cannot explain?
* What is most likely wrong, and what should you do next?

Usage:

    # Preflight only: identifiability, warnings, next steps. No search.
    python3 diagnose.py intervals.json

    # Full automatic ladder: exact scan, score scan if exact fails,
    # hold-out confirmation scan if a score candidate looks real.
    python3 diagnose.py intervals.json --auto

    # Check a known-seed sample (draw-model / parameter sanity) and/or
    # evaluate specific candidates against the intervals.
    python3 diagnose.py intervals.json --verify-seed 42 --candidate 123

    python3 diagnose.py intervals.json --auto --json   # machine-readable

Exit code: 0 = full match or a candidate that survives the
family-wise + hold-out checks; 1 = no credible candidate (yet);
2 = the intervals themselves are unusable.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile

from extract_intervals import MT19937

HERE = os.path.dirname(os.path.abspath(__file__))
FULL_SPACE = 1 << 32
SCORE_CAP = 512  # search.cpp scores at most this many leading tokens


# --------------------------------------------------------------------------
# Interval statistics
# --------------------------------------------------------------------------

def effective_intervals(data, widen=0.0):
    """[(lo, hi, width)] with optional symmetric widening applied."""
    out = []
    for iv in data.get("intervals", []):
        lo, hi = float(iv["lo"]), float(iv["hi"])
        if widen:
            lo = max(0.0, lo - widen)
            hi = min(1.0, hi + widen)
        out.append((lo, hi, hi - lo))
    return out


def _bits(widths):
    return sum(-math.log2(w) for w in widths if 0.0 < w < 1.0)


def poisson_binomial_tail(widths, score):
    """P(X >= score) for X = sum of independent Bernoulli(widths).

    This is the exact random-seed score distribution (draws treated as
    independent uniforms), not a normal approximation, so it stays
    honest in the far tail where candidate decisions live.
    """
    if score <= 0:
        return 1.0
    dist = [1.0]
    for w in widths:
        w = min(1.0, max(0.0, w))
        nxt = [0.0] * (len(dist) + 1)
        for k, p in enumerate(dist):
            nxt[k] += p * (1.0 - w)
            nxt[k + 1] += p * w
        dist = nxt
    return sum(dist[score:]) if score < len(dist) else 0.0


def _score_threshold(widths, search_space, max_expected=0.01):
    """Smallest score whose expected random count in the space is
    <= max_expected, or None if even a perfect score cannot reach it."""
    dist = [1.0]
    for w in widths:
        w = min(1.0, max(0.0, w))
        nxt = [0.0] * (len(dist) + 1)
        for k, p in enumerate(dist):
            nxt[k] += p * (1.0 - w)
            nxt[k + 1] += p * w
        dist = nxt
    tail = 0.0
    for score in range(len(dist) - 1, -1, -1):
        tail += dist[score]
        if tail * search_space > max_expected:
            return score + 1 if score + 1 < len(dist) else None
    return 0


def analyze(data, search_space=FULL_SPACE, widen=0.0, offset=0):
    """Preflight identifiability analysis of an intervals document."""
    ivs = effective_intervals(data, widen)
    widths = [w for _, _, w in ivs]
    n = len(ivs)
    invalid = [i for i, (lo, hi, w) in enumerate(ivs)
               if not (0.0 <= lo < hi <= 1.0) or w <= 0.0]
    informative = [w for w in widths if 0.0 < w < 1.0 - 1e-12]
    bits = _bits(widths)
    # Score mode sees only the first SCORE_CAP tokens from max(0,-offset).
    i0 = max(0, -offset)
    scored_widths = [min(1.0, max(0.0, w))
                     for w in widths[i0:i0 + SCORE_CAP]]
    mean = sum(scored_widths)
    var = sum(w * (1.0 - w) for w in scored_widths)
    missing = data.get("missing") or []
    p_mismatch = sum(
        1 for iv, (_, _, w) in zip(data.get("intervals", []), ivs)
        if "p" in iv and abs(float(iv["p"]) - (float(iv["hi"]) - float(iv["lo"]))) > 1e-3)

    warnings = []
    if n == 0:
        warnings.append("no intervals: nothing to search")
    if invalid:
        warnings.append(f"{len(invalid)} interval(s) have invalid bounds "
                        f"(first at position {invalid[0]})")
    temp = data.get("temperature")
    if temp is not None and temp <= 0:
        warnings.append("temperature <= 0 in metadata: greedy decoding "
                        "consumes no PRNG draws, there is no seed")
    if data.get("top_k") == 1:
        warnings.append("top_k=1 in metadata: every position is forced, "
                        "draws carry no information about the seed")
    if missing:
        frac = len(missing) / n if n else 0.0
        warnings.append(
            f"{len(missing)}/{n} target tokens were outside the candidate "
            f"set at extraction ({frac:.0%}); those positions carry no "
            "information" + (" — this many usually means sampling "
                             "parameters or tokenization do not match the "
                             "original run" if frac > 0.1 else ""))
    if p_mismatch:
        warnings.append(f"{p_mismatch} interval(s) where recorded p does "
                        "not match hi-lo; extraction may be inconsistent")
    meta_bits = data.get("information_bits")
    if meta_bits is not None and not widen and abs(meta_bits - bits) > 0.5:
        warnings.append(f"metadata information_bits={meta_bits:.1f} but "
                        f"intervals recompute to {bits:.1f} bits")
    if widen:
        warnings.append(f"widen={widen} applied: effective information "
                        f"drops to {bits:.1f} bits; widened candidates "
                        "must clear the random baseline below, not just "
                        "look like a longer prefix")

    expected_false = search_space * (2.0 ** -bits) if bits else float(search_space)
    if expected_false > 10:
        identifiability = "insufficient"
    elif expected_false > 0.01:
        identifiability = "marginal"
    else:
        identifiability = "identifiable"
    avg_bits = bits / len(informative) if informative else 0.0
    bits_needed = max(0.0, math.log2(search_space) + math.log2(100) - bits)

    return {
        "n_tokens": n,
        "informative_tokens": len(informative),
        "information_bits": round(bits, 2),
        "avg_bits_per_informative_token": round(avg_bits, 3),
        "search_space": search_space,
        "expected_false_survivors": expected_false,
        "identifiability": identifiability,
        "extra_bits_for_strong_id": round(bits_needed, 1),
        "extra_tokens_estimate": (math.ceil(bits_needed / avg_bits)
                                  if bits_needed and avg_bits else 0),
        "score_chance": {
            "tokens_scored": len(scored_widths),
            "mean_hits": round(mean, 2),
            "sd_hits": round(math.sqrt(var), 2),
            "score_needed_for_strong_signal":
                _score_threshold(scored_widths, search_space),
        },
        "missing_tokens": len(missing),
        "invalid_intervals": len(invalid),
        "warnings": warnings,
    }


# --------------------------------------------------------------------------
# Candidate evaluation / hold-out
# --------------------------------------------------------------------------

def evaluate_seed(data, seed, widen=0.0, offset=0, start=0, end=None):
    """Hits of one seed over interval indices [start, end).

    Token i is checked against draw i+offset, exactly as search.cpp
    does, so a hold-out slice keeps the true draw alignment.
    """
    ivs = effective_intervals(data, widen)
    end = len(ivs) if end is None else min(end, len(ivs))
    idx = [i for i in range(start, end) if i + offset >= 0]
    widths = [ivs[i][2] for i in idx]
    rng = MT19937(seed & 0xFFFFFFFF)
    draws = {}
    if idx:
        for d in range(max(i + offset for i in idx) + 1):
            out0, out1 = rng.next32(), rng.next32()
            draws[d] = (out1 + out0 / 4294967296.0) / 4294967296.0
    hits = sum(1 for i in idx if ivs[i][0] <= draws[i + offset] < ivs[i][1])
    mean = sum(widths)
    var = sum(w * (1.0 - w) for w in widths)
    return {
        "seed": seed,
        "hits": hits,
        "total": len(idx),
        "chance_mean": round(mean, 2),
        "chance_sd": round(math.sqrt(var), 2),
        "z": round((hits - mean) / math.sqrt(var), 2) if var > 0 else 0.0,
        "p_random_seed_at_least_this": poisson_binomial_tail(widths, hits),
    }


def holdout_split(n, fraction=0.3):
    """Screening/hold-out boundary, or None if the reply is too short
    for a meaningful split (both sides need >= 10 tokens)."""
    if n < 20:
        return None
    split = int(round(n * (1.0 - fraction)))
    return min(max(split, 10), n - 10)


# --------------------------------------------------------------------------
# Search output parsing and interpretation
# --------------------------------------------------------------------------

def parse_search_output(text):
    full = [{"seed": int(s), "prefix": int(p)} for s, p in
            re.findall(r"FULL-MATCH seed=(\d+) prefix=(\d+)", text)]
    cands = [{"seed": int(s), "prefix": int(p)} for s, p in
             re.findall(r"candidate seed=(\d+) prefix=(\d+)", text)]
    top = [{"seed": int(s), "score": int(sc), "total": int(t),
            "sd_above_chance": float(sd)} for s, sc, t, sd in
           re.findall(r"seed=(\d+) score=(\d+)/(\d+) \((-?[\d.]+) sd", text)]
    m = re.search(r"best_prefix=(\d+)/(\d+)", text)
    rate = re.search(r"rate ([\d.]+)M seeds/s", text)
    return {
        "full_matches": full,
        "prefix_candidates": sorted(cands, key=lambda c: -c["prefix"]),
        "top": sorted(top, key=lambda c: -c["score"]),
        "best_prefix": int(m.group(1)) if m else None,
        "rate_m_seeds_per_s": float(rate.group(1)) if rate else None,
    }


def _prefix_expected(data, prefix, search_space, widen, offset):
    """Expected number of random seeds matching the first `prefix`
    tokens — the baseline a near-miss prefix must beat to be signal."""
    widths = [w for _, _, w in effective_intervals(data, widen)]
    log_p = sum(math.log2(w) for w in widths[:prefix]
                if 0.0 < w < 1.0)
    return search_space * (2.0 ** log_p)


def interpret(data, preflight, exact=None, score=None, holdout=None,
              search_space=FULL_SPACE, widen=0.0, offset=0):
    """Turn preflight + search results into a verdict and next steps."""
    steps = []
    verdict = "preflight_only"
    detail = {}

    if preflight["invalid_intervals"] or preflight["n_tokens"] == 0:
        return "unusable_intervals", ["fix or re-extract the intervals; "
                                      "searching them cannot work"], detail
    if preflight["identifiability"] == "insufficient":
        steps.append(
            f"only {preflight['information_bits']} bits for a "
            f"{search_space:,}-seed space: expect "
            f"~{preflight['expected_false_survivors']:.3g} false "
            f"survivors; get ~{preflight['extra_tokens_estimate']} more "
            "informative tokens (longer reply) before trusting a match")
    elif preflight["identifiability"] == "marginal":
        steps.append(
            f"{preflight['information_bits']} bits: a full match is "
            f"suggestive but ~{preflight['expected_false_survivors']:.3g} "
            "false survivors are expected; confirm by replay or hold-out")

    if exact and exact["full_matches"]:
        verdict = "full_match_found"
        detail["full_matches"] = exact["full_matches"]
        steps.append("replay the seed in llama.cpp with the original "
                     "prompt/parameters and diff verbatim before "
                     "reporting it as recovered")
        return verdict, steps, detail

    if exact and exact["best_prefix"] is not None:
        bp = exact["best_prefix"]
        exp = _prefix_expected(data, bp, search_space, widen, offset)
        detail["best_prefix"] = bp
        detail["expected_random_seeds_at_best_prefix"] = exp
        if exp >= 1:
            steps.append(
                f"best exact prefix {bp} is random-seed level "
                f"(~{exp:.3g} seeds expected there by chance); it is "
                "not a near miss and widening will only inflate it")

    if score and score["top"]:
        top = score["top"][0]
        i0 = max(0, -offset)
        widths = [w for _, _, w in effective_intervals(data, widen)]
        scored = widths[i0:i0 + SCORE_CAP]
        p = poisson_binomial_tail(scored, top["score"])
        expected = search_space * p
        tied = [t for t in score["top"] if t["score"] == top["score"]]
        detail.update({
            "top_seed": top["seed"], "top_score": top["score"],
            "top_total": top["total"],
            "expected_random_seeds_at_or_above_top": expected,
            "tied_at_top": len(tied),
        })
        if expected >= 1:
            verdict = "no_signal"
            steps.append(
                f"top score {top['score']}/{top['total']} is what pure "
                f"noise produces over {search_space:,} seeds "
                f"(~{expected:.3g} random seeds expected at or above "
                "it); the intervals do not contain this seed's signal")
            steps.append("check, in order: prompt diffed verbatim "
                         "against the original record; sampling "
                         "parameters incl. defaults (min_p=0.05); "
                         "same model + quantization; token alignment "
                         "(align.py); draw offset -1/+1; --verify-seed "
                         "on a known-seed sample from the same build")
        elif expected >= 0.01 or len(tied) > 1:
            verdict = "promising_unconfirmed"
            steps.append(
                f"top score {top['score']}/{top['total']} beats chance "
                f"(~{expected:.3g} random seeds expected there)"
                + (f" but {len(tied)} seeds tie at the top" if len(tied) > 1
                   else "") +
                "; confirm with hold-out tokens or replay before "
                "trusting it")
        else:
            verdict = "strong_candidate"
            steps.append(
                f"top score {top['score']}/{top['total']} is far beyond "
                f"the family-wise noise level (~{expected:.3g} random "
                "seeds expected at or above it in the whole space); "
                "still replay-verify in llama.cpp")

    if holdout:
        detail["holdout"] = holdout
        best = holdout.get("best")
        if best:
            if best["expected_among_screened"] < 0.01:
                if verdict in ("promising_unconfirmed", "strong_candidate",
                               "preflight_only"):
                    verdict = "strong_candidate"
                steps.append(
                    f"hold-out confirms seed {best['seed']}: "
                    f"{best['hits']}/{best['total']} hits on tokens it "
                    f"was not screened on (chance mean "
                    f"{best['chance_mean']}, z={best['z']:+.1f})")
            elif verdict == "strong_candidate":
                verdict = "promising_unconfirmed"
                steps.append(
                    "hold-out does NOT confirm the screened candidate "
                    f"({best['hits']}/{best['total']} vs chance mean "
                    f"{best['chance_mean']}); treat the score lead as "
                    "unproven — distribution drift or a wrong prompt "
                    "can manufacture it")
            else:
                steps.append(
                    "hold-out is inconclusive "
                    f"(best {best['hits']}/{best['total']} vs chance "
                    f"mean {best['chance_mean']}, "
                    f"~{best['expected_among_screened']:.3g} expected "
                    "among screened candidates by chance); a longer "
                    "reply or replay is needed to settle it")

    if verdict == "preflight_only" and not steps:
        steps.append("intervals look identifiable; run --auto "
                     "(exact, then score, then hold-out if needed)")
    return verdict, steps, detail


# --------------------------------------------------------------------------
# Running the searcher (automatic ladder)
# --------------------------------------------------------------------------

def find_binary(explicit=None):
    if explicit:
        return explicit
    for cand in (os.path.join(HERE, "build", "seed-search"),
                 os.path.join(HERE, "build", "Release", "seed-search.exe"),
                 os.path.join(HERE, "seed-search"),
                 os.path.join(HERE, "seed-search.exe")):
        if os.path.isfile(cand):
            return cand
    raise SystemExit("seed-search binary not found; build it first "
                     "(cmake -S . -B build && cmake --build build) "
                     "or pass --binary")


def run_search(binary, path, start, end, score=False, widen=0.0,
               offset=0, profile="default"):
    cmd = [binary, path, str(start), str(end), "0",
           "0" if score else "16", str(offset), "--profile=" + profile]
    if widen:
        cmd.append(f"--widen={widen}")
    if score:
        cmd.append("--score")
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise SystemExit(f"seed-search failed: {proc.stderr.strip()}")
    return parse_search_output(proc.stdout)


def auto_search(data, path, binary, start=0, end=FULL_SPACE, widen=0.0,
                offset=0, profile="default", holdout="auto",
                holdout_fraction=0.3, log=lambda *a: None):
    """Exact scan -> score scan -> hold-out confirmation, as needed.

    Returns (exact, score, holdout_report).  The hold-out scan screens
    on the first part of the reply only, so its tail evaluation is a
    genuine out-of-sample test, and it only runs when a score
    candidate is promising enough to be worth confirming.
    """
    log("exact scan...")
    exact = run_search(binary, path, start, end, widen=widen,
                       offset=offset, profile=profile)
    if exact["full_matches"]:
        return exact, None, None
    log("no full match; score scan...")
    score = run_search(binary, path, start, end, score=True, widen=widen,
                       offset=offset, profile=profile)
    hold = None
    split = holdout_split(len(data.get("intervals", [])), holdout_fraction)
    if holdout != "never" and split and score["top"]:
        pre = analyze(data, end - start, widen, offset)
        verdict, _, _ = interpret(data, pre, exact, score,
                                  search_space=end - start,
                                  widen=widen, offset=offset)
        if holdout == "always" or verdict in ("promising_unconfirmed",
                                              "strong_candidate"):
            log(f"hold-out scan (screen on first {split} tokens)...")
            hold = holdout_search(data, binary, start, end, split,
                                  widen, offset, profile)
    return exact, score, hold


def holdout_search(data, binary, start, end, split, widen=0.0, offset=0,
                   profile="default"):
    screening = dict(data)
    screening["intervals"] = data["intervals"][:split]
    fd, tmp = tempfile.mkstemp(suffix=".json", prefix="seed-holdout-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(screening, f)
        screened = run_search(binary, tmp, start, end, score=True,
                              widen=widen, offset=offset, profile=profile)
    finally:
        os.unlink(tmp)
    evaluated = []
    for cand in screened["top"]:
        ev = evaluate_seed(data, cand["seed"], widen, offset,
                           start=split)
        ev["screening_score"] = cand["score"]
        ev["expected_among_screened"] = (
            len(screened["top"]) * ev["p_random_seed_at_least_this"])
        evaluated.append(ev)
    evaluated.sort(key=lambda e: e["p_random_seed_at_least_this"])
    return {"split_at": split, "screened_top": screened["top"],
            "evaluated": evaluated,
            "best": evaluated[0] if evaluated else None}


def diagnose(data, path=None, binary=None, mode="preflight", start=0,
             end=FULL_SPACE, widen=0.0, offset=0, profile="default",
             holdout="auto", holdout_fraction=0.3, candidates=(),
             verify_seed=None, log=lambda *a: None):
    """Full diagnosis report as a JSON-serializable dict."""
    space = end - start
    pre = analyze(data, space, widen, offset)
    exact = score = hold = None
    if mode in ("exact", "score", "auto"):
        if path is None:
            raise ValueError("search modes need the intervals file path")
        binary = find_binary(binary)
        if mode == "exact":
            exact = run_search(binary, path, start, end, widen=widen,
                               offset=offset, profile=profile)
        elif mode == "score":
            score = run_search(binary, path, start, end, score=True,
                               widen=widen, offset=offset, profile=profile)
            split = holdout_split(pre["n_tokens"], holdout_fraction)
            if holdout == "always" and split:
                hold = holdout_search(data, binary, start, end, split,
                                      widen, offset, profile)
        else:
            exact, score, hold = auto_search(
                data, path, binary, start, end, widen, offset, profile,
                holdout, holdout_fraction, log)
    verdict, steps, detail = interpret(data, pre, exact, score, hold,
                                       space, widen, offset)
    report = {"verdict": verdict, "preflight": pre, "detail": detail,
              "next_steps": steps}
    if exact:
        report["exact_search"] = exact
    if score:
        report["score_search"] = score
    if candidates:
        report["candidates"] = [evaluate_seed(data, s, widen, offset)
                                for s in candidates]
    if verify_seed is not None:
        ev = evaluate_seed(data, verify_seed, widen, offset)
        ev["draw_model_ok"] = ev["hits"] == ev["total"] and ev["total"] > 0
        report["verify_seed"] = ev
        if not ev["draw_model_ok"]:
            report["next_steps"].append(
                f"verify-seed {verify_seed}: {ev['hits']}/{ev['total']} "
                f"hits (chance mean {ev['chance_mean']}) — if this "
                "sample really was generated with that seed, the draw "
                "model, parameters, or tokenization differ from the "
                "original run; do not trust a full scan until a "
                "known-seed sample verifies clean")
    return report


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def format_report(report):
    pre = report["preflight"]
    lines = [
        f"verdict: {report['verdict']}",
        f"tokens: {pre['n_tokens']} "
        f"({pre['informative_tokens']} informative, "
        f"{pre['missing_tokens']} missing)",
        f"information: {pre['information_bits']} bits "
        f"({pre['avg_bits_per_informative_token']}/token) over "
        f"{pre['search_space']:,} seeds -> "
        f"~{pre['expected_false_survivors']:.3g} expected false "
        f"survivors [{pre['identifiability']}]",
        f"score chance level: mean {pre['score_chance']['mean_hits']} "
        f"hits, sd {pre['score_chance']['sd_hits']} over "
        f"{pre['score_chance']['tokens_scored']} tokens; strong signal "
        f"needs score >= "
        f"{pre['score_chance']['score_needed_for_strong_signal']}",
    ]
    for w in pre["warnings"]:
        lines.append(f"warning: {w}")
    detail = report["detail"]
    if "top_seed" in detail:
        lines.append(
            f"top candidate: seed {detail['top_seed']} "
            f"score {detail['top_score']}/{detail['top_total']}, "
            f"~{detail['expected_random_seeds_at_or_above_top']:.3g} "
            "random seeds expected at or above it")
    if "best_prefix" in detail:
        lines.append(
            f"best exact prefix: {detail['best_prefix']} "
            f"(~{detail['expected_random_seeds_at_best_prefix']:.3g} "
            "random seeds expected there)")
    hold = detail.get("holdout")
    if hold and hold.get("best"):
        b = hold["best"]
        lines.append(
            f"hold-out (split at {hold['split_at']}): seed {b['seed']} "
            f"{b['hits']}/{b['total']} hits vs chance mean "
            f"{b['chance_mean']} (z={b['z']:+.1f})")
    for ev in report.get("candidates", []):
        lines.append(f"candidate {ev['seed']}: {ev['hits']}/{ev['total']} "
                     f"hits, chance mean {ev['chance_mean']}, "
                     f"z={ev['z']:+.1f}")
    if "verify_seed" in report:
        ev = report["verify_seed"]
        lines.append(f"verify seed {ev['seed']}: {ev['hits']}/{ev['total']} "
                     f"hits, draw model "
                     f"{'OK' if ev['draw_model_ok'] else 'MISMATCH'}")
    lines.append("next steps:")
    lines += [f"  - {s}" for s in report["next_steps"]]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Diagnose seed-recovery intervals: identifiability, "
                    "family-wise significance, hold-out confirmation, "
                    "and what to do next.")
    ap.add_argument("intervals", help="intervals JSON from "
                                      "extract_intervals.py / align.py")
    ap.add_argument("--auto", action="store_true",
                    help="exact scan, then score scan if needed, then "
                         "hold-out confirmation if a candidate looks real")
    ap.add_argument("--exact", action="store_true", help="exact scan only")
    ap.add_argument("--score", action="store_true", help="score scan only")
    ap.add_argument("--holdout", choices=["auto", "always", "never"],
                    default="auto")
    ap.add_argument("--holdout-fraction", type=float, default=0.3)
    ap.add_argument("--candidate", type=int, action="append", default=[],
                    help="evaluate this seed against the intervals "
                         "(repeatable)")
    ap.add_argument("--verify-seed", type=int, default=None,
                    help="known-seed sample check (draw model sanity)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=FULL_SPACE)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--widen", type=float, default=0.0)
    ap.add_argument("--profile", default="default",
                    choices=["conservative", "default", "extreme"])
    ap.add_argument("--binary")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    with open(args.intervals, encoding="utf-8") as f:
        data = json.load(f)
    mode = ("auto" if args.auto else "exact" if args.exact
            else "score" if args.score else "preflight")
    report = diagnose(
        data, path=args.intervals, binary=args.binary, mode=mode,
        start=args.start, end=args.end, widen=args.widen,
        offset=args.offset, profile=args.profile, holdout=args.holdout,
        holdout_fraction=args.holdout_fraction,
        candidates=args.candidate, verify_seed=args.verify_seed,
        log=lambda msg: print(msg, file=sys.stderr))
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=1))
    else:
        print(format_report(report))
    if report["verdict"] == "unusable_intervals":
        return 2
    return 0 if report["verdict"] in ("full_match_found",
                                      "strong_candidate") else 1


if __name__ == "__main__":
    sys.exit(main())
