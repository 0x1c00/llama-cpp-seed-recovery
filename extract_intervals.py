#!/usr/bin/env python3
"""Reconstruct per-token sampling intervals for a known llama.cpp output.

Teacher-forces the target text through llama-server: at each position it
asks for the post-sampling candidate distribution (n_probs +
post_sampling_probs) and records the cumulative-probability interval
[lo, hi) that the observed token occupied. A candidate seed is then
tested purely by simulating mt19937 draws against these intervals
(see search.cpp), without running the model again.

Empirically validated on llama.cpp b13489 (libstdc++ build): each
generated token consumes exactly two std::mt19937 outputs, and the
uniform variate is u = (out[2i+1] + out[2i] / 2^32) / 2^32, matching
std::discrete_distribution fed by generate_canonical<double>. Other
standard libraries (MSVC, libc++) may consume draws differently;
--verify-seed checks the model against a known seed before you trust
a full scan.

Sampling parameters must match the original generation exactly,
including defaults you never set (llama.cpp's min_p=0.05 is in the
chain even if you did not ask for it).
"""
import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.request


def post(server, path, body, api_key=None):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(
        server + path, data=json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"llama-server {path} -> HTTP {e.code}: "
                         f"{e.read().decode(errors='replace')[:500]}")


def tokenize(server, text, api_key, parse_special=False):
    res = post(server, "/tokenize", {
        "content": text,
        "add_special": False,
        "parse_special": parse_special,
        "with_pieces": True,
    }, api_key)
    return res["tokens"]


class MT19937:
    """std::mt19937-compatible stream (init_genrand seeding), for
    verifying intervals against a known seed. Standard algorithm."""

    def __init__(self, seed):
        mt = [0] * 624
        mt[0] = seed & 0xFFFFFFFF
        for i in range(1, 624):
            prev = mt[i - 1]
            mt[i] = (1812433253 * (prev ^ (prev >> 30)) + i) & 0xFFFFFFFF
        self.mt = mt
        self.idx = 624

    def _twist(self):
        mt = self.mt
        for i in range(624):
            y = (mt[i] & 0x80000000) | (mt[(i + 1) % 624] & 0x7FFFFFFF)
            x = mt[(i + 397) % 624] ^ (y >> 1)
            if y & 1:
                x ^= 0x9908B0DF
            mt[i] = x & 0xFFFFFFFF
        self.idx = 0

    def next32(self):
        if self.idx >= 624:
            self._twist()
        y = self.mt[self.idx]
        self.idx += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y & 0xFFFFFFFF


def verify_seed(intervals, seed):
    """Return (hits, total): how many intervals the seed's draws land in."""
    rng = MT19937(seed)
    hits = 0
    for iv in intervals:
        out0 = rng.next32()
        out1 = rng.next32()
        u = (out1 + out0 / 4294967296.0) / 4294967296.0
        if iv["lo"] <= u < iv["hi"]:
            hits += 1
    return hits, len(intervals)


# Optional sampler parameters passed through to llama-server verbatim.
# The sampler chain itself runs server-side (post_sampling_probs is the
# distribution after the whole chain), so supporting a sampler means
# forwarding its parameters exactly, not reimplementing it here.
# Only explicitly set parameters are sent, so server defaults stay in
# effect otherwise.  Caveat: mirostat is stateful (its mu adapts per
# generated token); teacher-forcing each position as an independent
# request may not reproduce that state evolution, so intervals under
# mirostat carry extra uncertainty (diagnose.py warns about this).
SAMPLER_PARAMS = [
    ("repeat-penalty", float), ("repeat-last-n", int),
    ("presence-penalty", float), ("frequency-penalty", float),
    ("typical-p", float), ("xtc-probability", float),
    ("xtc-threshold", float), ("dynatemp-range", float),
    ("dynatemp-exponent", float), ("top-n-sigma", float),
    ("dry-multiplier", float), ("dry-base", float),
    ("dry-allowed-length", int), ("dry-penalty-last-n", int),
    ("mirostat", int), ("mirostat-tau", float), ("mirostat-eta", float),
]


def add_sampler_args(ap):
    """Add the optional sampler pass-through flags to a parser."""
    for name, typ in SAMPLER_PARAMS:
        ap.add_argument("--" + name, type=typ, default=None)
    ap.add_argument("--dry-sequence-breaker", action="append", default=None,
                    help="DRY sequence breaker string (repeatable)")
    ap.add_argument("--grammar", default=None,
                    help="GBNF grammar string used in the original run")
    ap.add_argument("--grammar-file", default=None,
                    help="read the GBNF grammar from this file")
    ap.add_argument("--json-schema", default=None,
                    help="JSON schema string used in the original run "
                         "(server converts it to a grammar)")
    ap.add_argument("--logit-bias", default=None,
                    help="logit bias as JSON list of [token_id, bias] "
                         "pairs, e.g. '[[15043, 1.0]]'")
    ap.add_argument("--samplers", default=None,
                    help="sampler order string, e.g. "
                         "'penalties;dry;top_k;top_p;min_p;temperature'")


def collect_sampler_params(args):
    """Sampler parameters explicitly set on the command line, as the
    JSON fields llama-server expects."""
    extra = {}
    for name, _ in SAMPLER_PARAMS:
        key = name.replace("-", "_")
        val = getattr(args, key, None)
        if val is not None:
            extra[key] = val
    if getattr(args, "dry_sequence_breaker", None):
        extra["dry_sequence_breakers"] = args.dry_sequence_breaker
    grammar = getattr(args, "grammar", None)
    if getattr(args, "grammar_file", None):
        with open(args.grammar_file, encoding="utf-8") as f:
            grammar = f.read()
    if grammar is not None:
        extra["grammar"] = grammar
    if getattr(args, "json_schema", None) is not None:
        try:
            extra["json_schema"] = json.loads(args.json_schema)
        except json.JSONDecodeError:
            extra["json_schema"] = args.json_schema
    if getattr(args, "logit_bias", None) is not None:
        try:
            extra["logit_bias"] = json.loads(args.logit_bias)
        except json.JSONDecodeError:
            raise SystemExit("--logit-bias must be JSON, e.g. "
                             "'[[15043, 1.0]]'")
    if getattr(args, "samplers", None) is not None:
        extra["samplers"] = args.samplers
    return extra


def read_arg_text(value, file_value, name):
    if file_value:
        with open(file_value, encoding="utf-8") as f:
            return f.read()
    if value is None:
        raise SystemExit(f"--{name} or --{name}-file is required")
    return value


def main():
    ap = argparse.ArgumentParser(
        description="Extract per-token sampling intervals from llama-server.")
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key", default=os.environ.get("LLAMA_API_KEY"),
                    help="llama-server API key (or set LLAMA_API_KEY)")
    ap.add_argument("--prompt", help="full raw prompt incl. chat template")
    ap.add_argument("--prompt-file", help="read the prompt from a UTF-8 file")
    ap.add_argument("--target", help="observed assistant reply text")
    ap.add_argument("--target-file", help="read the target from a UTF-8 file")
    ap.add_argument("--prompt-tokens",
                    help="JSON file with exact prompt token ids (list, or "
                         "object with prompt_token_ids/token_ids). Use this "
                         "for multi-turn history: re-tokenizing generated "
                         "text can change token boundaries and silently "
                         "invalidate every interval")
    ap.add_argument("--target-tokens",
                    help="JSON file with exact target token ids, same format")
    ap.add_argument("--eos", default="<|im_end|>",
                    help="end token text appended to target, '' to skip")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--n-probs", type=int, default=0,
                    help="candidates to request (0 = auto: max(32, top_k))")
    ap.add_argument("--verify-seed", type=int, default=None,
                    help="check intervals against this known seed and report hits")
    ap.add_argument("--out", default="-")
    add_sampler_args(ap)
    args = ap.parse_args()

    if args.temperature <= 0:
        raise SystemExit("temperature must be > 0: greedy decoding consumes "
                         "no PRNG draws, so there is no seed to recover")
    prompt = None
    if not args.prompt_tokens:
        prompt = read_arg_text(args.prompt, args.prompt_file, "prompt")
    target = ""
    if not args.target_tokens:
        target = read_arg_text(args.target, args.target_file, "target")
    server = args.server.rstrip("/")
    n_probs = args.n_probs or max(32, args.top_k)

    extra = collect_sampler_params(args)

    def load_ids(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            for key in ("prompt_token_ids", "target_token_ids", "token_ids"):
                if key in data:
                    return [int(x) for x in data[key]]
            raise SystemExit(f"{path}: no token id list found")
        return [int(x) for x in data]

    if args.prompt_tokens:
        pids = load_ids(args.prompt_tokens)
    else:
        prompt_tokens = tokenize(server, prompt, args.api_key,
                                 parse_special=True)
        pids = [t["id"] for t in prompt_tokens]
    if args.target_tokens:
        seq = load_ids(args.target_tokens)
        pieces = [f"<{tid}>" for tid in seq]
    else:
        target_tokens = tokenize(server, target, args.api_key)
        seq = [t["id"] for t in target_tokens]
        pieces = [t["piece"] for t in target_tokens]
    if args.eos:
        eos_tokens = tokenize(server, args.eos, args.api_key, parse_special=True)
        seq += [t["id"] for t in eos_tokens]
        pieces += [t["piece"] for t in eos_tokens]

    intervals = []
    missing = []
    bits = 0.0
    for i, tid in enumerate(seq):
        body = {
            "prompt": pids + seq[:i],
            # NOTE: do not send "seed": 0 — llama-server then returns
            # a corrupted post_sampling_probs distribution (verified:
            # 100% on a continuation-byte token). No seed field at all.
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "min_p": args.min_p,
            "n_predict": 1,
            "n_probs": n_probs,
            "post_sampling_probs": True,
            "cache_prompt": False,
        }
        body.update(extra)
        res = post(server, "/completion", body, args.api_key)
        entry = res["completion_probabilities"][0]
        cum = 0.0
        found = None
        for tp in entry.get("top_probs", []):
            if tp["id"] == tid:
                found = {"lo": cum, "hi": cum + tp["prob"], "p": tp["prob"]}
            cum += tp["prob"]
        if found is None:
            # Token was filtered out of the candidate set (or beyond
            # n_probs): this position carries no information. If many
            # positions are missing, your sampling parameters or
            # tokenization probably do not match the original run.
            missing.append({"pos": i, "token_id": tid, "piece": pieces[i]})
            found = {"lo": 0.0, "hi": 1.0, "p": 1.0}
        else:
            bits -= math.log2(found["p"])
        found.update({"pos": i, "token_id": tid, "piece": pieces[i],
                      "n_candidates": len(entry.get("top_probs", []))})
        intervals.append(found)
        print(f"[{i + 1}/{len(seq)}] {pieces[i]!r} p={found['p']:.4f} "
              f"interval=[{found['lo']:.4f},{found['hi']:.4f})", file=sys.stderr)

    out = {
        "target": target,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "min_p": args.min_p,
        "extra_sampler_params": extra,
        "n_tokens": len(seq),
        "information_bits": bits,
        "expected_false_survivors_in_2_32": 2 ** (32 - bits),
        "missing": missing,
        "prompt_token_ids": pids,
        "target_token_ids": seq,
        "intervals": intervals,
    }
    text = json.dumps(out, ensure_ascii=False, indent=1)
    if args.out == "-":
        print(text)
    else:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    print(f"bits={bits:.2f} expected_false={out['expected_false_survivors_in_2_32']:.3g} "
          f"missing={len(missing)}", file=sys.stderr)
    if bits < 40:
        print("warning: under ~40 bits, expect false survivors in a full "
              "2^32 scan; use a longer reply or verify candidates by replay",
              file=sys.stderr)
    if args.verify_seed is not None:
        hits, total = verify_seed(intervals, args.verify_seed)
        print(f"verify seed={args.verify_seed}: {hits}/{total} intervals hit"
              + (" (draw model OK)" if hits == total else
                 " (MISMATCH: parameters, tokenization, or standard-library "
                 "draw model differ)"), file=sys.stderr)


if __name__ == "__main__":
    main()
