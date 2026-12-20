#!/usr/bin/env python3
"""One-command seed recovery: extract intervals, then search.

    python3 recover.py --server http://127.0.0.1:8080 \
        --prompt-file prompt.txt --target-file reply.txt \
        --temperature 0.7 --top-k 20 --top-p 0.9 --min-p 0.05

Wraps extract_intervals.py + seed-search, prints a JSON summary
(matches, best candidate, bits, rate, diagnosis) so both humans and
scripts / AI agents can consume the result without parsing logs.
Every run includes an automatic diagnosis (see diagnose.py):
identifiability in bits, family-wise significance of the top score
over the whole searched space, and concrete next steps. Exit code 0
iff a full match was found or the diagnosis calls a candidate strong
(expected random seeds at or above its score < 0.01 — a bare
">5 sigma" is not enough after searching billions of seeds).

Options pass through: --auto (exact scan, then score scan if exact
fails, then hold-out confirmation if a candidate looks real),
--score (unknown prompt), --widen EPS (systematic distribution
shift), --profile, --offset, --prompt-tokens/--target-tokens
(exact ids, multi-turn history), --align (branch over ambiguous
transcription instead of exact text).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import diagnose as diagnose_mod
from extract_intervals import (SAMPLER_PARAMS, add_sampler_args,
                               collect_sampler_params)

HERE = os.path.dirname(os.path.abspath(__file__))


def find_binary(explicit):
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


def run(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    sys.stderr.write(proc.stderr)
    return proc


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key", default=os.environ.get("LLAMA_API_KEY"))
    ap.add_argument("--prompt")
    ap.add_argument("--prompt-file")
    ap.add_argument("--prompt-tokens")
    ap.add_argument("--target")
    ap.add_argument("--target-file")
    ap.add_argument("--target-tokens")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--eos", default="<|im_end|>")
    ap.add_argument("--binary")
    ap.add_argument("--profile", default="default",
                    choices=["conservative", "default", "extreme"])
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--auto", action="store_true",
                    help="automatic ladder: exact scan, score scan if "
                         "exact fails, hold-out confirmation if a "
                         "score candidate looks real (diagnose.py)")
    ap.add_argument("--widen", type=float, default=0.0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--align", action="store_true",
                    help="branch over ambiguous transcription (align.py), "
                         "search every alignment")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=4294967296)
    ap.add_argument("--keep-intervals", help="copy intervals JSON here")
    add_sampler_args(ap)  # DRY / mirostat / grammar / logit bias / ...
    ap.add_argument("--extra-params-json", default=None,
                    help="extra sampler params as a JSON object with "
                         "llama-server field names, e.g. "
                         "{dry_multiplier: 0.8, mirostat: 2}; "
                         "explicit flags above take precedence")
    args = ap.parse_args()

    binary = find_binary(args.binary)
    tmp = tempfile.mkdtemp(prefix="seed-recovery-")
    interval_files = []
    common = ["--server", args.server, "--temperature", str(args.temperature),
              "--top-k", str(args.top_k), "--top-p", str(args.top_p),
              "--min-p", str(args.min_p)]
    if args.api_key:
        common += ["--api-key", args.api_key]
    # Forward sampler pass-through parameters to extract/align.
    sampler = {}
    if args.extra_params_json:
        sampler.update(json.loads(args.extra_params_json))
    sampler.update(collect_sampler_params(args))
    for key, val in sampler.items():
        flag = "--" + key.replace("_", "-")
        if key == "dry_sequence_breakers":
            for breaker in val:
                common += ["--dry-sequence-breaker", str(breaker)]
        elif key in ("logit_bias", "json_schema"):
            common += [flag, val if isinstance(val, str)
                       else json.dumps(val)]
        else:
            common += [flag, str(val)]
    for flag, val in [("--prompt", args.prompt),
                      ("--prompt-file", args.prompt_file),
                      ("--prompt-tokens", args.prompt_tokens),
                      ("--target", args.target),
                      ("--target-file", args.target_file)]:
        if val:
            common += [flag, val]

    if args.align:
        prefix = os.path.join(tmp, "align")
        proc = run([sys.executable, os.path.join(HERE, "align.py")]
                   + common + ["--out-prefix", prefix])
        if proc.returncode != 0:
            raise SystemExit("align.py failed")
        interval_files = sorted(
            os.path.join(tmp, f) for f in os.listdir(tmp)
            if f.startswith("align-"))
        if not interval_files:
            raise SystemExit("no alignment found; check prompt/target/params")
    else:
        out = os.path.join(tmp, "intervals.json")
        cmd = [sys.executable, os.path.join(HERE, "extract_intervals.py")]
        cmd += common + ["--eos", args.eos, "--out", out]
        if args.target_tokens:
            cmd += ["--target-tokens", args.target_tokens]
        proc = run(cmd)
        if proc.returncode != 0:
            raise SystemExit("extract_intervals.py failed")
        interval_files = [out]

    if args.keep_intervals and interval_files:
        with open(interval_files[0], encoding="utf-8") as f:
            data = f.read()
        with open(args.keep_intervals, "w", encoding="utf-8") as f:
            f.write(data)

    mode = "auto" if args.auto else "score" if args.score else "exact"
    summary = {"mode": mode,
               "alignments_searched": len(interval_files),
               "full_matches": [], "candidates": [], "top": [],
               "diagnoses": []}
    for path in interval_files:
        with open(path, encoding="utf-8") as f:
            meta = json.load(f)
        summary.setdefault("information_bits", meta.get("information_bits"))
        report = diagnose_mod.diagnose(
            meta, path=path, binary=binary, mode=mode,
            start=args.start, end=args.end, widen=args.widen,
            offset=args.offset, profile=args.profile,
            log=lambda msg: print(msg, file=sys.stderr))
        summary["diagnoses"].append(report)
        for search in (report.get("exact_search"),
                       report.get("score_search")):
            if not search:
                continue
            for hit in search["full_matches"]:
                summary["full_matches"].append({**hit, "file": path})
            for cand in search["prefix_candidates"]:
                summary["candidates"].append({**cand, "file": path})
            for entry in search["top"]:
                summary["top"].append(
                    {**entry, "sigma": entry["sd_above_chance"],
                     "file": path})
            if search.get("rate_m_seeds_per_s"):
                summary["rate_m_seeds_per_s"] = search["rate_m_seeds_per_s"]
    if len(summary["diagnoses"]) == 1:
        summary["diagnosis"] = summary["diagnoses"][0]
    summary["candidates"].sort(key=lambda c: -c["prefix"])
    summary["top"].sort(key=lambda c: -c["score"])
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if summary["full_matches"]:
        return 0
    if any(d["verdict"] == "strong_candidate"
           for d in summary["diagnoses"]):
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
