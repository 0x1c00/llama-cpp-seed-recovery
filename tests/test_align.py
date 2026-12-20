#!/usr/bin/env python3
"""Tests for align.py branching and gguf_vocab.py parsing.

Uses a stub llama-server: at each position the candidate list offers
both a halfwidth and a fullwidth tilde token (and a merged token vs
split tokens), so alignment must branch instead of guessing.
Run: python3 tests/test_align.py
"""
import json
import struct
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import align as align_mod
import gguf_vocab

# Stub distributions keyed by generated-so-far token ids.
# Target text "喵～好" (fullwidth) must align via token 2 (～),
# while "喵~好" (halfwidth) aligns via token 1 (~).
DIST = {
    (): [("喵", 10, 0.6), ("汪", 11, 0.4)],
    (10,): [("~", 1, 0.5), ("～", 2, 0.3), ("!", 3, 0.2)],
    (10, 1): [("好", 20, 0.7), ("坏", 21, 0.3)],
    (10, 2): [("好", 20, 0.7), ("坏", 21, 0.3)],
    (10, 1, 20): [("<eos>", 99, 1.0)],
    (10, 2, 20): [("<eos>", 99, 1.0)],
}


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(
            int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/tokenize":
            out = {"tokens": [{"id": 7, "piece": "p"}]}
        else:
            seq = tuple(body["prompt"][1:])  # drop prompt token
            top = [{"token": t, "id": i, "prob": p}
                   for t, i, p in DIST.get(seq, [])]
            out = {"completion_probabilities": [{"top_probs": top}]}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def make_gguf(path, tokens):
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    kv = b""
    kv += s("tokenizer.ggml.tokens") + struct.pack("<I", 9)
    kv += struct.pack("<I", 8) + struct.pack("<Q", len(tokens))
    for t in tokens:
        kv += s(t)
    kv += s("tokenizer.ggml.token_type") + struct.pack("<I", 9)
    kv += struct.pack("<I", 5) + struct.pack("<Q", len(tokens))
    for _ in tokens:
        kv += struct.pack("<i", 1)
    kv += s("general.name") + struct.pack("<I", 8) + s("stub")
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 3) + kv)


def main():
    # Windows consoles default to cp1252, which cannot print the
    # vocab pieces below (▁, 喵, ...); force UTF-8 where supported.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    params = {"temperature": 0.7, "top_k": 20, "top_p": 0.9, "min_p": 0.05}

    # Fullwidth target: normalize() maps ～->~, so both tilde tokens
    # match and alignment must produce BOTH segmentations.
    results, stats = align_mod.align(base, None, [7], "喵～好", params, 32)
    seqs = [tuple(seq) for _, seq, _ in results]
    assert (10, 1, 20) in seqs and (10, 2, 20) in seqs, seqs
    print("align branching (fullwidth/halfwidth): ok", seqs)

    # Vocab branch-check: token 55 "好" exists in vocab but is never
    # in the candidate list under a different id -> pruned count > 0.
    vocab = [""] * 60
    vocab[10], vocab[1], vocab[2], vocab[20], vocab[55] = \
        "喵", "~", "～", "好", "好"
    results, stats = align_mod.align(base, None, [7], "喵～好", params, 32,
                                     vocab=vocab)
    assert stats["pruned_vocab"] > 0, stats
    print("align vocab prune counting: ok", stats)

    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        make_gguf(tf.name, ["<unk>", "▁hello", "喵", "<0x0A>"])
        tokens, types = gguf_vocab.extract_vocab(tf.name)
    assert tokens == ["<unk>", "▁hello", "喵", "<0x0A>"], tokens
    assert types == [1, 1, 1, 1], types
    assert align_mod.vocab_piece_bytes("▁hello") == b"hello"
    assert align_mod.vocab_piece_bytes("<0x0A>") == b"\n"
    print("gguf vocab extraction: ok", tokens)
    server.shutdown()
    print("ALL OK")


if __name__ == "__main__":
    main()
