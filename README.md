# llama-cpp-seed-recovery

Recover the 32-bit sampling seed behind a known [llama.cpp](https://github.com/ggml-org/llama.cpp)
output — without running the model once per candidate seed.

You give it the exact prompt, the exact reply text, and the sampling
parameters that were used. It rebuilds the probability interval each
observed token was sampled from, then brute-forces all 2^32 seeds by
simulating only the PRNG. On a modest CPU VM the full space takes
about a minute; on a desktop, seconds to a minute. No GPU needed.


[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-blue)
![SIMD](https://img.shields.io/badge/SIMD-AVX--512%20%7C%20AVX2%20%7C%20NEON-green)
![GPU](https://img.shields.io/badge/GPU-not%20required-lightgrey)

[中文说明](README.zh-CN.md)



**Check the original input first.** Verified case: five turns of
seeds recovered, four replayed verbatim, the fifth diverged at
token 2 through 62 parameter variants and two external-model
reviews — because the transcribed user input had one extra
character vs the original. Fixing that one character made all five
turns replay exactly. Before suspecting state drift, diff your
prompt against the original record character by character. A score
like 107/133 instead of 133/133 is itself the signal that the
prompt differs slightly; anchoring on "the seed must be right, so
the physics must be off" wastes days.

## One command / for AI agents

Humans: `recover.py` runs extract + search and prints a JSON summary.

```bash
python3 recover.py --server http://127.0.0.1:8080 \
    --prompt-file prompt.txt --target-file reply.txt \
    --temperature 0.7 --top-k 20 --top-p 0.9 --min-p 0.05
```

Not sure whether your intervals can identify a seed at all, or
whether a top score means anything? `diagnose.py` is the automatic
diagnosis mode: preflight identifiability (bits vs. expected false
survivors), family-wise significance of the top score over the whole
searched space (exact Poisson-binomial tail — a bare ">5 sigma" is
routine noise after searching 2^32 seeds), hold-out confirmation on
tokens the candidate was not screened on, warnings, and concrete
next steps.

```bash
python3 diagnose.py intervals.json          # preflight, no search
python3 diagnose.py intervals.json --auto   # exact -> score -> hold-out
python3 recover.py --auto ...               # same ladder, one command
```

AI agents: `mcp_server.py` is a zero-dependency MCP stdio server
(`recover_seed`, `diagnose_seed`, `search_seed`, `verify_seed`,
`gguf_vocab`).
Register `{"mcpServers": {"seed-recovery": {"command": "python3",
"args": ["/path/to/mcp_server.py"]}}}`. See `AGENTS.md` for the
agent-facing instructions and verified pitfalls, `llms.txt` for a
machine-readable index.


## Integration channels

Pick the surface that fits your stack — same core, many doors:

| Channel | Entry | For |
|---|---|---|
| One command | `recover.py` (JSON out) | humans, scripts |
| MCP | `mcp_server.py` (stdio) | AI agents |
| REST API | `api_server.py` (`/recover` `/search` `/verify` `/diagnose`) | web UIs, bots, any program |
| GUI | `gui.py` (Tkinter) | desktop |
| Cluster | `cluster.py` coordinator/worker | many devices |
| Docker | `Dockerfile` (API by default, MCP via command) | deployment |
| pip | `pyproject.toml` (`seed-recover`, `seed-recovery-mcp`, ...) | Python ecosystems |
| GitHub Action | `action.yml` composite action | other repos' CI |
| Library-style | intervals JSON + `seed-search` CLI | embedding in other tools |

The REST API and cluster coordinator run local subprocesses: bind
localhost/LAN/Tailscale only, set a token, never expose publicly.

## Credit and relation to prior work

The method — reconstructing per-token sampling intervals and searching
the seed space against them — comes from the paper
**"Steganography Without Modification: Hidden Communication via LLM Seeds"**
(Felix Mächtle, Jonas Sander, Sebastian Berndt, Ben Weimar, Nils Loose,
Thomas Eisenbarth; [arXiv:2606.09135](https://arxiv.org/abs/2606.09135)),
whose [reference repository](https://github.com/UzL-ITS/Hidden-Communication-via-LLM-Seeds)
is a minimal `transformers` example. Please cite the paper if you use
this tool (see `CITATION.cff`).

This repository is an **independent implementation** for the llama.cpp
stack; it contains no code from that repository. Differences from the
minimal example:

| | Reference example | This tool |
|---|---|---|
| Inference stack | `transformers`, sampler reimplemented | real llama.cpp via `llama-server` |
| Search space | 16-bit (65,536 seeds), pure Python | full 32-bit (4.29 B seeds), SIMD C++ |
| Sampler chain | top-k/top-p, `top_p = 1` in the example | whatever llama.cpp applied: top-k, top-p < 1, min-p, temperature, penalties, … via `post_sampling_probs` |
| Prompt | unknown-prompt setting, statistical hit counting with ±1 offsets | both: known-prompt exact matching, and `--score` unknown-prompt hit counting with draw offset |
| Hardware | CPU Python (~0.5 ms/seed); paper uses CUDA | CPU SIMD, no GPU: AVX-512 / AVX2 / NEON / scalar |

Exact mode assumes you know the prompt and the exact tokenization of
the reply; then the true seed matches every interval, and a 24-token
reply (~45 bits) already pins it down uniquely. If you do not know the
prompt, extract intervals under an empty/wrong prompt and use
`--score`: the intervals are approximate, so the true seed appears as
a statistical outlier in hit count instead of a perfect match. That
needs a long reply (a few hundred tokens) to separate from chance.

## How it works

1. `extract_intervals.py` teacher-forces the observed reply through
   `llama-server` (`n_probs` + `post_sampling_probs`) and records, for
   each token, the cumulative-probability interval `[lo, hi)` it was
   sampled from after the full sampler chain.
2. `seed-search` (from `search.cpp`) tests every seed by simulating
   only `std::mt19937`: a seed matches iff every draw lands in the
   observed token's interval.

Key llama.cpp details, validated empirically on build b13489:

- Each generated token consumes **two** `std::mt19937` outputs, and the
  uniform variate is `u = (out[2i+1] + out[2i] / 2^32) / 2^32`
  (`std::discrete_distribution` fed by `generate_canonical<double>`,
  libstdc++). Single-candidate positions still consume their draw.
- llama.cpp's default `min_p = 0.05` is in the chain even if you never
  set it. Parameters passed to the extractor must match the original
  generation exactly, including defaults.
- `llama-cli` resets the sampler before each user turn, so each turn
  of an unseeded session has its own independent random seed. Recover
  turns one at a time, feeding each recovered reply into the next
  turn's prompt.

### Speed tricks

- Output `k` of mt19937 only needs seeded state words up to
  `mt[k+397]`, so the seeding recurrence is generated lazily and most
  seeds die on the first token after ~399 steps instead of the full
  624-word init + twist.
- SIMD screening checks batches of seeds at once against the first
  few intervals (how many is chosen adaptively from interval widths),
  with bounds widened by 1 ulp so there are no false negatives;
  survivors are rechecked exactly with a full mt19937 stream.
- The seeding recurrence is a serial dependency chain, so several
  SIMD batches run interleaved in lockstep to hide multiply latency.
  Profiles: `--profile=conservative` (2 chains, half the threads),
  `default` (8 chains, all threads), `extreme` (16 chains, all
  threads). `SEED_SEARCH_CHAINS=1|2|4|8|16|32` overrides for tuning.
- Multithreaded over seed-range chunks, with progress and ETA.

Measured single-threaded on a small VM (AVX-512, batch = chains × 16):
1 chain 7.6 M seeds/s, 2 → 14 M, 4 → 26 M, 8 → 34–43 M,
16 → ~54 M, 32 → ~43 M (register spills). AVX2 peaks around
27 M seeds/s at 16–32 chains. With 4 threads the same VM does
~21 M (conservative), ~62 M (default), ~74 M seeds/s (extreme), so
the full 2^32 space is roughly a minute there. The structural floor
remains ~400 serial recurrence steps per seed; a GPU port is in
`cuda/` but is **untested** (written without GPU access — see
`cuda/README.md`).

## Platform support

The searcher builds and runs on Linux, macOS, and Windows, on x86-64
and ARM64 (CI covers all three OSes). On GCC/Clang x86-64 one binary
dispatches AVX-512 → AVX2 → scalar at runtime; ARM64 uses NEON; MSVC
picks the backend at compile time (`-DSEED_MSVC_ARCH=AVX2|AVX512|NONE`).
Force a backend with `SEED_SEARCH_BACKEND=scalar|avx2|avx512|neon`.

One caveat: the *draw model* above is validated against a libstdc++
llama.cpp build (typical Linux, MinGW). llama.cpp built with MSVC or
libc++ (typical Windows/macOS binaries) uses a different
`std::discrete_distribution` implementation and may consume draws
differently. Before trusting a full scan against such a build,
generate a reply with a known seed and check it:

```bash
python3 extract_intervals.py ... --verify-seed 42
# want: verify seed=42: N/N intervals hit (draw model OK)
```

If it mismatches, please open an issue with your llama.cpp build info.

## Usage

Build:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
./build/seed-search --selftest
```

Extract intervals from a running `llama-server` (same model file and
quantization as the original run):

```bash
python3 extract_intervals.py \
    --server http://127.0.0.1:8080 \
    --prompt-file prompt.txt \
    --target-file reply.txt \
    --temperature 0.7 --top-k 20 --top-p 0.9 --min-p 0.05 \
    --out intervals.json
```

`--prompt` is the full raw prompt including chat-template markup.
The extractor reports the information content in bits; under ~40 bits
expect false survivors, so prefer a longer reply.

Search:

```bash
./build/seed-search intervals.json 0 4294967296        # full space, default profile
./build/seed-search intervals.json 0 4294967296 --profile=extreme
./build/seed-search intervals.json 0 4294967296 --profile=conservative
./build/seed-search intervals.json 0 4294967296 8 16   # 8 threads, report >=16-token matches
./build/seed-search intervals.json 0 4294967296 0 16 -1  # draw offset -1
./build/seed-search intervals.json 0 4294967296 --score  # unknown prompt: top-10 by hit count
```

Candidates matching at least `report_prefix` leading tokens are
printed as they are found; a full match prints `FULL-MATCH`. Near
misses are diagnostic gold: if the best candidate matches 22/24
tokens, your transcription of the last tokens is probably wrong
(e.g. fullwidth `～` vs halfwidth `~` — a real case). Verify a
recovered seed by replaying it through llama.cpp and comparing the
reply byte for byte.

## Limitations

- Exact mode needs the known prompt and exact tokenization. Score
  mode relaxes the prompt but needs a long reply and is slower per
  seed (it evaluates up to 512 tokens for every seed).
- Sampler parameters must still be known or guessed: try the common
  presets (llama.cpp defaults, your chat UI's defaults) as separate
  extraction + search runs.
- Stochastic sampling only: temperature 0 consumes no draws.
- The sampler chain runs server-side, so supporting a sampler means
  forwarding its parameters exactly: DRY (`--dry-multiplier` etc.),
  mirostat, grammar/JSON schema, logit bias and sampler order are
  pass-through flags on `extract_intervals.py`, `align.py` and
  `recover.py` (or `extra_params` via MCP). Caveat: mirostat is
  stateful (its mu adapts per token) and teacher-forced extraction
  may not reproduce that evolution; `diagnose.py` warns, and score
  mode + replay verification are essential there.
- `best_prefix` from a SIMD backend is a lower bound (only screen
  survivors are exact-checked); the scalar backend's is exact. Full
  matches and candidates at/above the screen length agree across
  backends, enforced by `tests/test_differential.py`.
- Draw model validated on libstdc++ builds; see the platform caveat.


## Contributing

Issues and pull requests welcome. Especially wanted: draw-model
verification reports from MSVC/libc++ llama.cpp builds
(`--verify-seed`), NEON/Windows/macOS test results, and a tested
CUDA build. Run `./build/seed-search --selftest` and the synthetic
tests in `tests/` before submitting.

## License

MIT — see `LICENSE`. The method is from the paper cited above; please
cite it.

A zero-dependency Tkinter GUI (beta) wraps the two steps: `python3 gui.py`.


## Ambiguous transcripts and token boundaries

Exact extraction assumes the reply text is byte-exact **and** that
re-tokenizing it reproduces generation-time token boundaries. Both
break in practice: screenshots blur fullwidth/halfwidth punctuation
(`～` vs `~`) and invent spaces, and re-tokenizing generated text can
merge tokens differently than generation did (verified: a reply with
"耳朵尖" re-tokenizes "耳朵" as one token, after which the true
continuation is unreachable — text equality is not token equality).

`align.py` branches over every candidate token matching the observed
text instead of guessing, emitting one interval file per alignment;
scan them all and keep the one with a long-prefix/full match. For
multi-turn history, pass exact token ids (`--prompt-tokens`, also on
`extract_intervals.py`) and never re-tokenize generated turns.
`gguf_vocab.py` extracts the model vocabulary from the GGUF file so
`align.py --vocab` can branch-check against every vocabulary piece,
not just the server's candidate list.


Two server-side pitfalls, both verified the hard way: never send
`"seed": 0` when extracting probabilities — llama-server then
returns a corrupted `post_sampling_probs` distribution (100% on a
continuation-byte token); omit the seed field entirely. And keep
`cache_prompt` off while branching over alignments: cached recurrent
state (hybrid models like Qwen3.5) bleeds across requests and the
distributions drift. Punctuation is equally treacherous: an ellipsis
that looks like `......` may be the single fullwidth `……` token, and
spaces in a transcript may be real or pure rendering artifacts —
`align.py` branches over both instead of trusting the transcript.


Extraction-time distributions can also differ from generation time:
full prefill vs token-by-token generation take different numeric
paths, and hybrid recurrent models (Qwen3.5) drift. Verified case:
the true seed matched only 41/45 exact intervals (four positions
drifted, one by 0.249), yet was unique in the full 2^32 space under
`--score` (next best 38/45), and held out on tokens not used for
screening. So **`--score` is the primary tolerant mode** when exact
matching fails. `seed-search --widen=EPS` also exists, but widening
raises the best prefix mechanically: in that same case the best
prefix rose 19/45 → 28/45 (EPS 0.02) → 31/45 (EPS 0.05), which is
exactly random-seed level (expected ≈4.9 / 0.5 / 1.5 seeds reaching
those prefixes), not evidence the true seed is emerging. Before
treating any widened candidate as signal, compare its prefix
information against the random baseline 2^(32−bits), then
replay-verify or check hold-out tokens. Template ambiguity
(think block in/out of history, truncated reply stored with/without
EOS, BOS on/off) is enumerated with `align.py --prompt-variants`,
one interval set per variant.

## Personal cluster (multiple devices)

Split the search across your own machines — PC, server, phone
(Termux) — with `cluster.py`. One device coordinates, each device
runs a worker with its own compiled `seed-search`; workers pull
seed-range chunks over HTTP, leases expire if a device drops off,
and coordinator state resumes after restart.

```bash
# coordinator (LAN/Tailscale reachable)
python3 cluster.py serve --intervals intervals.json --host 0.0.0.0
# each worker device
python3 cluster.py worker --coordinator http://<host>:8765 \
    --token <printed-by-coordinator> --binary ./build/seed-search
```

Keep the coordinator on your LAN or Tailscale network only; the
token is the only access control.
