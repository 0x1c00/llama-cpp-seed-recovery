#!/usr/bin/env python3
"""Regression test for extraction request bodies (stub llama-server).

Empirical pitfalls that must never come back, asserted on the actual
HTTP bodies extract_intervals.py and align.py send:

- no "seed" field at all (seed: 0 corrupts the returned distribution),
- cache_prompt off (branches must not contaminate each other),
- post_sampling_probs requested (intervals come from the distribution
  after the full server-side sampler chain),
- base sampling parameters present (temperature/top_k/top_p/min_p,
  including the min_p=0.05 default that is in the chain even when the
  user never set it),
- optional sampler parameters (DRY, mirostat, grammar, logit bias,
  sampler order) forwarded verbatim when set, absent when not set
  (so server defaults stay in effect).

    python3 tests/test_request_regression.py
"""
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

BODIES = []


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        BODIES.append((self.path, body))
        if self.path == "/tokenize":
            content = body.get("content", "")
            tokens = [{"id": 100 + i, "piece": ch}
                      for i, ch in enumerate(content)]
            payload = {"tokens": tokens}
        elif self.path == "/completion":
            payload = {
                "content": "",
                "completion_probabilities": [{
                    "id": 200,
                    "content": "x",
                    "probs": [
                        {"id": 200, "prob": 0.6},
                        {"id": 201, "prob": 0.3},
                        {"id": 202, "prob": 0.1},
                    ],
                    "post_sampling_probs": [
                        {"id": 200, "prob": 0.6},
                        {"id": 201, "prob": 0.3},
                        {"id": 202, "prob": 0.1},
                    ],
                }],
            }
        else:
            payload = {}
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def check_bodies(label, expect_extra):
    failures = []
    completions = [b for path, b in BODIES if path == "/completion"]
    if not completions:
        return [f"{label}: no /completion requests captured"]
    for body in completions:
        if "seed" in body:
            failures.append(f"{label}: seed field sent: {body['seed']!r}")
        if body.get("cache_prompt") is not False:
            failures.append(f"{label}: cache_prompt not False: "
                            f"{body.get('cache_prompt')!r}")
        if not body.get("post_sampling_probs"):
            failures.append(f"{label}: post_sampling_probs not requested")
        for key in ("temperature", "top_k", "top_p", "min_p"):
            if key not in body:
                failures.append(f"{label}: {key} missing")
        for key, val in expect_extra.items():
            if body.get(key) != val:
                failures.append(f"{label}: {key}={body.get(key)!r}, "
                                f"expected {val!r}")
        for key in ("dry_multiplier", "mirostat", "grammar",
                    "logit_bias", "samplers"):
            if key not in expect_extra and key in body:
                failures.append(f"{label}: {key} sent but not set")
    return failures


def run_extract(server, extra_args):
    BODIES.clear()
    cmd = [sys.executable, os.path.join(ROOT, "extract_intervals.py"),
           "--server", server, "--prompt", "hi", "--target", "x",
           "--eos", "", "--out", os.devnull] + extra_args
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return [f"extract_intervals failed: {proc.stderr.strip()[:300]}"]
    return []


def main():
    server = HTTPServer(("127.0.0.1", 0), Stub)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}"
    failures = []

    failures += run_extract(url, [])
    failures += check_bodies("extract defaults", {})

    failures += run_extract(url, [
        "--dry-multiplier", "0.8", "--dry-base", "1.75",
        "--dry-sequence-breaker", "\n", "--dry-sequence-breaker", ":",
        "--mirostat", "2", "--mirostat-tau", "5.0",
        "--grammar", "root ::= \"x\"",
        "--logit-bias", "[[201, -1.5]]",
        "--samplers", "penalties;dry;top_k;temperature",
    ])
    failures += check_bodies("extract sampler params", {
        "dry_multiplier": 0.8,
        "dry_base": 1.75,
        "dry_sequence_breakers": ["\n", ":"],
        "mirostat": 2,
        "mirostat_tau": 5.0,
        "grammar": "root ::= \"x\"",
        "logit_bias": [[201, -1.5]],
        "samplers": "penalties;dry;top_k;temperature",
    })

    # align.py builds its own bodies; same invariants must hold.
    BODIES.clear()
    import align as align_mod
    params = {"temperature": 0.7, "top_k": 20, "top_p": 0.9,
              "min_p": 0.05, "dry_multiplier": 0.8}
    try:
        align_mod.align(url, None, [100, 101], "x", params, 32)
    except Exception as exc:  # stub may not satisfy every branch
        if not any(path == "/completion" for path, _ in BODIES):
            failures.append(f"align raised before any request: {exc}")
    failures += check_bodies("align", {"dry_multiplier": 0.8})

    server.shutdown()
    if failures:
        for failure in failures:
            print("FAIL:", failure)
        print(f"request regression test FAILED ({len(failures)})")
        return 1
    print("request regression test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
