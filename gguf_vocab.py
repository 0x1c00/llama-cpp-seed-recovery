#!/usr/bin/env python3
"""Extract the tokenizer vocabulary from a GGUF model file.

    python3 gguf_vocab.py model.gguf --out vocab.json

Writes {"tokens": [...], "token_types": [...]} from the
tokenizer.ggml.tokens metadata array. Feed the result to
align.py --vocab so alignment can branch over every vocabulary piece
that matches the observed text, not only the tokens the server
happened to return in its candidate list.

Token strings are stored as-is. SentencePiece-style pieces use '▁'
for a leading space and '<0xXX>' for raw byte tokens; align.py
converts those when matching. Byte-level BPE pieces (GPT-2 style
'Ġ' etc.) are left untouched and will not byte-match raw text —
for those models, rely on the server candidate list instead.

Only the GGUF header/metadata is read; tensor data is never touched,
so this is fast even on multi-GB models. Pure standard library.
"""
import argparse
import json
import struct
import sys

# GGUF metadata value types
T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32 = 0, 1, 2, 3, 4, 5
T_FLOAT32, T_BOOL, T_STRING, T_ARRAY = 6, 7, 8, 9
T_UINT64, T_INT64, T_FLOAT64 = 10, 11, 12

_FIXED = {
    T_UINT8: ("B", 1), T_INT8: ("b", 1), T_UINT16: ("H", 2),
    T_INT16: ("h", 2), T_UINT32: ("I", 4), T_INT32: ("i", 4),
    T_FLOAT32: ("f", 4), T_BOOL: ("B", 1),
    T_UINT64: ("Q", 8), T_INT64: ("q", 8), T_FLOAT64: ("d", 8),
}


class Reader:
    def __init__(self, f):
        self.f = f

    def read(self, n):
        data = self.f.read(n)
        if len(data) != n:
            raise ValueError("unexpected end of GGUF file")
        return data

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        n = self.u64()
        return self.read(n).decode("utf-8", errors="surrogateescape")

    def value(self, vtype, want=False):
        """Read one metadata value. Returns it only if want=True
        (strings/arrays of strings), else skips and returns None."""
        if vtype in _FIXED:
            fmt, size = _FIXED[vtype]
            data = self.read(size)
            return struct.unpack("<" + fmt, data)[0] if want else None
        if vtype == T_STRING:
            s = self.string()
            return s if want else None
        if vtype == T_ARRAY:
            elem_type = self.u32()
            count = self.u64()
            if want:
                return [self.value(elem_type, want=True)
                        for _ in range(count)]
            if elem_type in _FIXED:
                self.f.seek(_FIXED[elem_type][1] * count, 1)
            else:
                for _ in range(count):
                    self.value(elem_type)
            return None
        raise ValueError(f"unknown GGUF metadata type {vtype}")


def extract_vocab(path):
    with open(path, "rb") as f:
        r = Reader(f)
        magic = r.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file (magic {magic!r})")
        version = r.u32()
        if version not in (2, 3):
            print(f"warning: GGUF version {version}, parser tested on 2/3",
                  file=sys.stderr)
        r.u64()  # tensor count
        kv_count = r.u64()
        tokens = None
        token_types = None
        for _ in range(kv_count):
            key = r.string()
            vtype = r.u32()
            if key == "tokenizer.ggml.tokens":
                tokens = r.value(vtype, want=True)
            elif key == "tokenizer.ggml.token_type":
                token_types = r.value(vtype, want=True)
            else:
                r.value(vtype)
            if tokens is not None and token_types is not None:
                break
    if tokens is None:
        raise ValueError("tokenizer.ggml.tokens not found in GGUF metadata")
    return tokens, token_types


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", help="path to .gguf model file")
    ap.add_argument("--out", default="-")
    args = ap.parse_args()
    tokens, token_types = extract_vocab(args.model)
    out = {"tokens": tokens, "token_types": token_types}
    text = json.dumps(out, ensure_ascii=False)
    if args.out == "-":
        print(text)
    else:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    print(f"{len(tokens)} tokens extracted", file=sys.stderr)


if __name__ == "__main__":
    main()
