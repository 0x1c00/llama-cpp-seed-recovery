# AGENTS.md — instructions for AI agents using this repo

Recover the 32-bit sampling seed behind a known llama.cpp output.
Method: reconstruct per-token sampling intervals, brute-force 2^32
seeds simulating only mt19937. Paper: arXiv:2606.09135 (cite it).

## Fastest path
- MCP: run `python3 mcp_server.py` (stdio), call `recover_seed`.
- CLI one-shot: `python3 recover.py --auto --server URL
  --prompt-file p.txt --target-file r.txt --temperature T --top-k K
  --top-p P --min-p M` prints JSON summary incl. automatic diagnosis;
  exit 0 = full match / strong candidate (expected random seeds at
  or above its score < 0.01 over the searched space).
- Diagnosis: `python3 diagnose.py intervals.json` (preflight only:
  bits, expected false survivors, warnings, next steps) or `--auto`
  (exact -> score -> hold-out confirmation ladder). Judge candidates
  by the diagnosis verdict, never by raw sigma: >5 sigma is routine
  noise after searching 2^32 seeds.
- Build searcher first: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
  && cmake --build build --config Release && ./build/seed-search --selftest`

## Inputs you must obtain exactly
Same model file + quantization running in llama-server; exact prompt
incl. chat template; exact reply text; sampling parameters including
defaults never set (llama.cpp min_p=0.05 is in the chain by default).

## Pitfalls (verified, do not rediscover)
- Never send `"seed": 0` when extracting probabilities: llama-server
  returns a corrupted distribution. Omit seed. Keep cache_prompt off.
- Multi-turn history: use exact token ids (`--prompt-tokens`), never
  re-tokenize generated turns (boundaries shift, intervals die).
- Ambiguous transcript (fullwidth/halfwidth, fake spaces, ellipsis
  `……` vs `......`): use `align.py` branching, scan every alignment.
- No full match: use `--score` first (verified case: true seed
  41/45 exact-interval hits, unique in 2^32, next best 38).
  `--widen` raises the best prefix mechanically — 19→28→31/45 in
  that case was random-seed level (expected ≈4.9/0.5/1.5 seeds),
  not signal. Compare against 2^(32−bits), replay/hold-out verify.
- Unknown prompt: `--score` mode, needs a few hundred tokens.
- MSVC/libc++ llama.cpp builds may consume draws differently:
  `--verify-seed` with a known-seed sample before a full scan.
- Temperature 0 = greedy = no draws = nothing to recover.
- Sampler chain is server-side: DRY/mirostat/grammar/logit-bias are
  pass-through flags (recover.py `--dry-multiplier` etc. or
  `--extra-params-json`), never reimplemented client-side. Mirostat
  is stateful; extraction may not reproduce its mu evolution.
- Replay diverges: FIRST diff your prompt against the original
  record character by character (one extra character cost 62
  variants + two external reviews in a verified case; fixing it
  made 5/5 turns exact). Score < full (e.g. 107/133) signals a
  slightly wrong prompt, not just drift.
- Always replay-verify a candidate seed in llama.cpp before
  reporting it as recovered. Near-miss prefix candidates are noise
  unless hold-out tokens (not used in screening) also hit.
