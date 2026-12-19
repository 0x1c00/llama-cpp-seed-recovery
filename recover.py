#!/usr/bin/env python3
"""One-command seed recovery: extract intervals, then search.

    python3 recover.py --server http://127.0.0.1:8080 \
        --prompt-file prompt.txt --target-file reply.txt \
        --temperature 0.7 --top-k 20 --top-p 0.9 --min-p 0.05

Wraps extract_intervals.py + seed-search, prints a JSON summary
(matches, best candidate, bits, rate) so both humans and scripts /
AI agents can consume the result without parsing logs. Exit code 0
iff a full match was found (exact mode) or a top candidate stands
>5 sigma above chance (score mode).

Options pass through: --score (unknown prompt), --widen EPS
(systematic distribution shift), --profile, --offset,
--prompt-tokens/--target-tokens (exact ids, multi-turn history),
--align (branch over ambiguous transcription instead of exact text).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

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
    ap.add_argument("--widen", type=float, default=0.0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--align", action="store_true",
                    help="branch over ambiguous transcription (align.py), "
                         "search every alignment")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=4294967296)
    ap.add_argument("--keep-intervals", help="copy intervals JSON here")
    args = ap.parse_args()

    binary = find_binary(args.binary)
    tmp = tempfile.mkdtemp(prefix="seed-recovery-")
    interval_files = []
    common = ["--server", args.server, "--temperature", str(args.temperature),
              "--top-k", str(args.top_k), "--top-p", str(args.top_p),
              "--min-p", str(args.min_p)]
    if args.api_key:
        common += ["--api-key", args.api_key]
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

    summary = {"mode": "score" if args.score else "exact",
               "alignments_searched": len(interval_files),
               "full_matches": [], "candidates": [], "top": []}
    for path in interval_files:
        with open(path, encoding="utf-8") as f:
            meta = json.load(f)
        summary.setdefault("information_bits", meta.get("information_bits"))
        cmd = [binary, path, str(args.start), str(args.end), "0",
               "0" if args.score else "16", str(args.offset),
               "--profile=" + args.profile]
        if args.widen:
            cmd.append(f"--widen={args.widen}")
        if args.score:
            cmd.append("--score")
        proc = run(cmd)
        out = proc.stdout
        for seed, prefix in re.findall(
                r"FULL-MATCH seed=(\d+) prefix=(\d+)", out):
            summary["full_matches"].append(
                {"seed": int(seed), "prefix": int(prefix), "file": path})
        for seed, prefix in re.findall(
                r"candidate seed=(\d+) prefix=(\d+)", out):
            summary["candidates"].append(
                {"seed": int(seed), "prefix": int(prefix), "file": path})
        for seed, score, total, sigma in re.findall(
                r"seed=(\d+) score=(\d+)/(\d+) \(([\d.]+) sigma", out):
            summary["top"].append(
                {"seed": int(seed), "score": int(score),
                 "total": int(total), "sigma": float(sigma), "file": path})
        m = re.search(r"rate ([\d.]+)M seeds/s", out)
        if m:
            summary["rate_m_seeds_per_s"] = float(m.group(1))
    summary["candidates"].sort(key=lambda c: -c["prefix"])
    summary["top"].sort(key=lambda c: -c["sigma"])
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if summary["full_matches"]:
        return 0
    if summary["top"] and summary["top"][0]["sigma"] > 5:
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
