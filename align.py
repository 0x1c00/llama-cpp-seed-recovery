#!/usr/bin/env python3
"""Forced-alignment interval extraction from an ambiguous transcription.

The exact-text extractor (extract_intervals.py) assumes you know the
reply byte-for-byte and that re-tokenizing it reproduces the token
boundaries from generation time. Both assumptions break in practice:

- Screenshots/transcripts blur fullwidth vs halfwidth punctuation
  (~ vs ～, …… vs ......) and invent rendering spaces.
- Re-tokenizing generated text can merge/split tokens differently
  than generation did. Verified example: a reply containing
  "耳朵尖" re-tokenizes "耳朵" as one token, after which the model
  puts ~100% on a byte fragment of "耷" — the true continuation is
  unreachable under that segmentation, and every interval from that
  point on is wrong. Text equality is not token equality.

Instead of guessing one transcription/segmentation, this tool walks
the candidate distribution at each position and branches over every
token whose piece matches the next observed characters (under
punctuation equivalence, spaces ignored). Each complete alignment
yields an interval file for seed-search; scan them all — the true
alignment is the one whose scan produces a long-prefix/full match.

    python3 align.py --server http://127.0.0.1:8080 \
        --prompt-file prompt.txt --target-file reply.txt \
        --temperature 0.7 --top-k 20 --top-p 0.9 --min-p 0.05 \
        --out-prefix align

    # multi-turn: exact history token ids, never re-tokenized
    python3 align.py ... --prompt-tokens history-ids.json

    # optional: branch-check against the full GGUF vocabulary
    python3 gguf_vocab.py model.gguf --out vocab.json
    python3 align.py ... --vocab vocab.json

With --vocab, every vocabulary piece matching the observed text is
considered: pieces present in the server's candidate list branch as
usual; pieces absent from it were filtered out by the sampler chain
(or truncated by n_probs) and cannot be the sampled token, so those
branches are counted and pruned — a large pruned count means your
sampling parameters probably do not match the original run.
"""
import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.request

from extract_intervals import add_sampler_args, collect_sampler_params

EQUIV = {
    "～": "~", "…": "...", "？": "?", "！": "!", "，": ",", "（": "(",
    "）": ")", "。": ".", "：": ":", "；": ";", "“": '"', "”": '"',
    "‘": "'", "’": "'", "、": ",",
}


def normalize(s):
    return "".join(EQUIV.get(c, c) for c in s).replace(" ", "")


def piece_bytes(raw):
    """Normalized matchable bytes for a token piece (bytes or str)."""
    if isinstance(raw, str):
        raw = raw.encode("utf-8", errors="surrogateescape")
    try:
        return normalize(raw.decode()).encode()
    except UnicodeDecodeError:
        return raw  # partial UTF-8 byte token: match raw bytes


def vocab_piece_bytes(token):
    """Matchable bytes for a GGUF vocabulary entry."""
    if len(token) == 6 and token.startswith("<0x") and token.endswith(">"):
        try:
            return bytes([int(token[3:5], 16)])
        except ValueError:
            pass
    return piece_bytes(token.replace("▁", " "))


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


def load_ids(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        for key in ("prompt_token_ids", "target_token_ids", "token_ids"):
            if key in data:
                return [int(x) for x in data[key]]
        raise SystemExit(f"{path}: no token id list found")
    return [int(x) for x in data]


def read_text(value, file_value, name, required=True):
    if file_value:
        with open(file_value, encoding="utf-8") as f:
            return f.read()
    if value is None and required:
        raise SystemExit(f"--{name} or --{name}-file is required")
    return value or ""


def align(server, api_key, pids, target, params, n_probs,
          max_nodes=4000, max_tokens=512, vocab=None):
    """Return (results, stats). results: [(bits, seq, intervals)] sorted
    by information bits descending. vocab: optional list of token
    strings for branch-checking."""
    observed = normalize(target).encode()
    vocab_by_prefix = None
    if vocab is not None:
        vocab_by_prefix = {}
        for tid, token in enumerate(vocab):
            pb = vocab_piece_bytes(token)
            if pb:
                vocab_by_prefix.setdefault(pb[:1], []).append((pb, tid))

    cache = {}

    def distribution(seq):
        key = tuple(seq)
        if key not in cache:
            # NOTE: no "seed" field — seed=0 corrupts the returned
            # post_sampling_probs distribution on llama-server.
            body = {"prompt": pids + list(seq),
                    "n_predict": 1, "n_probs": n_probs,
                    "post_sampling_probs": True, "cache_prompt": False}
            body.update(params)
            res = post(server, "/completion", body, api_key)
            if "completion_probabilities" not in res:
                raise RuntimeError(f"server error: {res}")
            cache[key] = res["completion_probabilities"][0]["top_probs"]
        return cache[key]

    results = []
    nodes = 0
    pruned_vocab = 0
    stack = [(0, [], [], 0.0)]
    while stack and nodes < max_nodes:
        pos, seq, intervals, bits = stack.pop()
        if pos >= len(observed):
            results.append((bits, seq, intervals))
            continue
        if len(seq) >= max_tokens:
            continue
        nodes += 1
        candidates = distribution(seq)
        candidate_ids = {tp["id"] for tp in candidates}
        if vocab_by_prefix is not None:
            for pb, tid in vocab_by_prefix.get(observed[pos:pos + 1], []):
                if (tid not in candidate_ids
                        and observed[pos:pos + len(pb)] == pb):
                    pruned_vocab += 1
        cum = 0.0
        for tp in candidates:
            lo, hi = cum, cum + tp["prob"]
            cum = hi
            raw = tp.get("bytes")
            piece = piece_bytes(bytes(raw) if raw else tp["token"])
            if not piece:
                continue
            if observed[pos:pos + len(piece)] == piece:
                iv = {"lo": lo, "hi": hi, "p": tp["prob"],
                      "pos": len(seq), "token_id": tp["id"],
                      "piece": tp["token"]}
                stack.append((pos + len(piece), seq + [tp["id"]],
                              intervals + [iv],
                              bits - math.log2(tp["prob"])))
    results.sort(key=lambda r: -r[0])
    return results, {"nodes": nodes, "pruned_vocab": pruned_vocab,
                     "truncated": bool(stack)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key", default=os.environ.get("LLAMA_API_KEY"))
    ap.add_argument("--prompt")
    ap.add_argument("--prompt-file")
    ap.add_argument("--prompt-tokens",
                    help="JSON file with exact prompt/history token ids; "
                         "overrides --prompt (never re-tokenize history)")
    ap.add_argument("--target", help="observed reply text (may be fuzzy)")
    ap.add_argument("--target-file")
    ap.add_argument("--vocab", help="vocab.json from gguf_vocab.py")
    ap.add_argument("--prompt-variants",
                    help="JSON list of template variants to enumerate: "
                         '[{"name": "plain", "prompt": "..."}, '
                         '{"name": "think", "prompt_token_ids": [...]}]. '
                         "Covers think-block in/out of history, truncated "
                         "reply stored with/without EOS, BOS on/off. "
                         "Overrides --prompt/--prompt-tokens; output files "
                         "are <out-prefix>-<name>-<rank>.json")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--n-probs", type=int, default=0,
                    help="candidates to request (0 = auto: max(32, top_k))")
    add_sampler_args(ap)
    ap.add_argument("--max-nodes", type=int, default=4000)
    ap.add_argument("--max-alignments", type=int, default=10)
    ap.add_argument("--out-prefix", required=True)
    args = ap.parse_args()

    if args.temperature <= 0:
        raise SystemExit("temperature must be > 0: greedy decoding "
                         "consumes no PRNG draws")
    server = args.server.rstrip("/")
    target = read_text(args.target, args.target_file, "target")

    def tokenize_prompt(prompt):
        tokens = post(server, "/tokenize", {
            "content": prompt, "add_special": False,
            "parse_special": True, "with_pieces": True},
            args.api_key)["tokens"]
        return [t["id"] for t in tokens]

    if args.prompt_variants:
        with open(args.prompt_variants, encoding="utf-8") as f:
            variants = json.load(f)
        jobs = []
        for v in variants:
            if "prompt_token_ids" in v:
                jobs.append((v["name"], [int(x) for x in v["prompt_token_ids"]]))
            else:
                jobs.append((v["name"], tokenize_prompt(v["prompt"])))
    elif args.prompt_tokens:
        jobs = [(None, load_ids(args.prompt_tokens))]
    else:
        prompt = read_text(args.prompt, args.prompt_file, "prompt")
        jobs = [(None, tokenize_prompt(prompt))]
    vocab = None
    if args.vocab:
        with open(args.vocab, encoding="utf-8") as f:
            vocab = json.load(f)["tokens"]
    params = {"temperature": args.temperature, "top_k": args.top_k,
              "top_p": args.top_p, "min_p": args.min_p}
    params.update(collect_sampler_params(args))
    n_probs = args.n_probs or max(32, args.top_k)
    for variant_name, pids in jobs:
        results, stats = align(server, args.api_key, pids, target, params,
                               n_probs, max_nodes=args.max_nodes, vocab=vocab)
        label = f"[{variant_name}] " if variant_name else ""
        print(f"{label}nodes={stats['nodes']} alignments={len(results)} "
              f"pruned_vocab={stats['pruned_vocab']}"
              + (" (node budget hit, raise --max-nodes)"
                 if stats["truncated"] else ""), file=sys.stderr)
        for rank, (bits, seq, intervals) in enumerate(
                results[:args.max_alignments]):
            suffix = f"-{variant_name}-{rank}" if variant_name else f"-{rank}"
            path = f"{args.out_prefix}{suffix}.json"
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"target": target, "information_bits": bits,
                           "extra_sampler_params":
                               collect_sampler_params(args),
                           "variant": variant_name,
                           "prompt_token_ids": pids, "token_ids": seq,
                           "intervals": intervals},
                          f, ensure_ascii=False, indent=1)
            pieces = [iv["piece"] for iv in intervals]
            print(f"{label}rank{rank} bits={bits:.1f} tokens={len(seq)} "
                  f"{path} {pieces}", file=sys.stderr)


if __name__ == "__main__":
    main()
