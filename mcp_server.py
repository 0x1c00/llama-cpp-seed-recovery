#!/usr/bin/env python3
"""MCP server for llama-cpp-seed-recovery (stdio, zero dependencies).

Lets an AI agent drive seed recovery as tools instead of shelling
out and parsing logs:

    python3 mcp_server.py

Register in your MCP client, e.g.:

    {"mcpServers": {"seed-recovery": {
        "command": "python3", "args": ["/path/to/mcp_server.py"]}}}

Tools:
  recover_seed     one-shot: prompt+reply+params -> seed candidates
                   (+ automatic diagnosis; auto=true for the full
                   exact -> score -> hold-out ladder)
  diagnose_seed    identifiability / significance / hold-out report
                   for an intervals file, with next steps
  search_seed      scan an intervals file (exact/score/widen)
  verify_seed      check intervals against a known seed
  gguf_vocab       extract vocabulary from a GGUF model

Implements the MCP stdio transport (newline-delimited JSON-RPC 2.0):
initialize, tools/list, tools/call, ping. No third-party packages.
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

TOOLS = [
    {
        "name": "recover_seed",
        "description": "Recover the 32-bit sampling seed behind a known "
                       "llama.cpp output in one call. Needs a running "
                       "llama-server with the same model/quantization, the "
                       "exact prompt (incl. chat template), exact reply, "
                       "and the sampling parameters used. Returns JSON "
                       "with full_matches / candidates / top (score mode).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "server": {"type": "string", "default": "http://127.0.0.1:8080"},
                "prompt": {"type": "string"},
                "prompt_token_ids": {"type": "array", "items": {"type": "integer"},
                                     "description": "exact history ids; prefer over prompt for multi-turn"},
                "target": {"type": "string"},
                "temperature": {"type": "number", "default": 0.7},
                "top_k": {"type": "integer", "default": 20},
                "top_p": {"type": "number", "default": 0.9},
                "min_p": {"type": "number", "default": 0.05},
                "score": {"type": "boolean", "default": False,
                          "description": "unknown-prompt hit counting"},
                "align": {"type": "boolean", "default": False,
                          "description": "branch over ambiguous transcription"},
                "auto": {"type": "boolean", "default": False,
                         "description": "automatic ladder: exact, then "
                                        "score, then hold-out "
                                        "confirmation (diagnose.py)"},
                "widen": {"type": "number", "default": 0.0,
                          "description": "interval widening for distribution shift, try 0.02/0.05"},
                "profile": {"type": "string", "default": "default",
                            "enum": ["conservative", "default", "extreme"]},
                "extra_params": {"type": "object",
                                 "description": "extra sampler params "
                                                "with llama-server "
                                                "field names, e.g. "
                                                "{dry_multiplier: 0.8, "
                                                "mirostat: 2, grammar: "
                                                "'...', logit_bias: "
                                                "[[15043, 1.0]]}"},
            },
            "required": ["target"],
        },
    },
    {
        "name": "diagnose_seed",
        "description": "Automatic diagnosis of an intervals file: "
                       "information bits vs expected false survivors, "
                       "family-wise significance of the top score over "
                       "the searched space, hold-out confirmation, "
                       "warnings, and concrete next steps. mode=auto "
                       "runs exact, then score, then hold-out as "
                       "needed; mode=preflight searches nothing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "intervals_file": {"type": "string"},
                "mode": {"type": "string", "default": "preflight",
                         "enum": ["preflight", "exact", "score", "auto"]},
                "start": {"type": "integer", "default": 0},
                "end": {"type": "integer", "default": 4294967296},
                "widen": {"type": "number", "default": 0.0},
                "offset": {"type": "integer", "default": 0},
                "profile": {"type": "string", "default": "default",
                            "enum": ["conservative", "default",
                                     "extreme"]},
                "candidate": {"type": "integer",
                              "description": "also evaluate this seed"},
                "verify_seed": {"type": "integer",
                                "description": "known-seed draw-model "
                                               "check"},
            },
            "required": ["intervals_file"],
        },
    },
    {
        "name": "search_seed",
        "description": "Scan an intervals JSON file for seeds "
                       "(exact prefix match, or --score hit counting).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "intervals_file": {"type": "string"},
                "start": {"type": "integer", "default": 0},
                "end": {"type": "integer", "default": 4294967296},
                "score": {"type": "boolean", "default": False},
                "widen": {"type": "number", "default": 0.0},
                "offset": {"type": "integer", "default": 0},
                "profile": {"type": "string", "default": "default"},
            },
            "required": ["intervals_file"],
        },
    },
    {
        "name": "verify_seed",
        "description": "Check how many intervals a known seed's draws "
                       "land in. Use before trusting a scan against "
                       "MSVC/libc++ llama.cpp builds.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "intervals_file": {"type": "string"},
                "seed": {"type": "integer"},
            },
            "required": ["intervals_file", "seed"],
        },
    },
    {
        "name": "gguf_vocab",
        "description": "Extract tokenizer vocabulary from a GGUF model "
                       "file to a JSON file for align --vocab.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string"},
                "out": {"type": "string", "default": "vocab.json"},
            },
            "required": ["model"],
        },
    },
]


def find_binary():
    for cand in (os.path.join(HERE, "build", "seed-search"),
                 os.path.join(HERE, "build", "Release", "seed-search.exe"),
                 os.path.join(HERE, "seed-search"),
                 os.path.join(HERE, "seed-search.exe")):
        if os.path.isfile(cand):
            return cand
    return None


def run(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=3600)
    return proc.returncode, proc.stdout, proc.stderr


def call_tool(name, args):
    if name == "recover_seed":
        cmd = [sys.executable, os.path.join(HERE, "recover.py"),
               "--server", args.get("server", "http://127.0.0.1:8080"),
               "--target", args["target"],
               "--temperature", str(args.get("temperature", 0.7)),
               "--top-k", str(args.get("top_k", 20)),
               "--top-p", str(args.get("top_p", 0.9)),
               "--min-p", str(args.get("min_p", 0.05)),
               "--profile", args.get("profile", "default")]
        if args.get("prompt_token_ids"):
            fd, path = tempfile.mkstemp(suffix=".json")
            with os.fdopen(fd, "w") as f:
                json.dump(args["prompt_token_ids"], f)
            cmd += ["--prompt-tokens", path]
        elif args.get("prompt"):
            cmd += ["--prompt", args["prompt"]]
        if args.get("score"):
            cmd.append("--score")
        if args.get("align"):
            cmd.append("--align")
        if args.get("auto"):
            cmd.append("--auto")
        if args.get("extra_params"):
            cmd += ["--extra-params-json",
                    json.dumps(args["extra_params"])]
        if args.get("widen"):
            cmd += ["--widen", str(args["widen"])]
        code, out, err = run(cmd)
        return out or err
    if name == "diagnose_seed":
        sys.path.insert(0, HERE)
        import diagnose as diagnose_mod
        with open(args["intervals_file"], encoding="utf-8") as f:
            data = json.load(f)
        report = diagnose_mod.diagnose(
            data, path=args["intervals_file"],
            mode=args.get("mode", "preflight"),
            start=args.get("start", 0), end=args.get("end", 4294967296),
            widen=args.get("widen", 0.0), offset=args.get("offset", 0),
            profile=args.get("profile", "default"),
            candidates=[args["candidate"]] if "candidate" in args else (),
            verify_seed=args.get("verify_seed"))
        return json.dumps(report, ensure_ascii=False)
    if name == "search_seed":
        binary = find_binary()
        if not binary:
            return "error: seed-search binary not built (cmake -S . -B build && cmake --build build)"
        cmd = [binary, args["intervals_file"], str(args.get("start", 0)),
               str(args.get("end", 4294967296)), "0",
               "0" if args.get("score") else "16",
               str(args.get("offset", 0)),
               "--profile=" + args.get("profile", "default")]
        if args.get("widen"):
            cmd.append(f"--widen={args['widen']}")
        if args.get("score"):
            cmd.append("--score")
        code, out, err = run(cmd)
        return out + err
    if name == "verify_seed":
        sys.path.insert(0, HERE)
        import extract_intervals
        with open(args["intervals_file"], encoding="utf-8") as f:
            intervals = json.load(f)["intervals"]
        hits, total = extract_intervals.verify_seed(intervals, args["seed"])
        return json.dumps({"seed": args["seed"], "hits": hits,
                           "total": total, "draw_model_ok": hits == total})
    if name == "gguf_vocab":
        code, out, err = run([sys.executable,
                              os.path.join(HERE, "gguf_vocab.py"),
                              args["model"], "--out", args.get("out", "vocab.json")])
        return err or out
    return f"error: unknown tool {name}"


def handle(req):
    method = req.get("method", "")
    rid = req.get("id")
    if method == "initialize":
        result = {
            "protocolVersion": req.get("params", {}).get(
                "protocolVersion", "2024-11-05"),
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "llama-cpp-seed-recovery",
                           "version": "1.0.0"},
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        params = req.get("params", {})
        try:
            text = call_tool(params.get("name", ""),
                             params.get("arguments") or {})
            result = {"content": [{"type": "text", "text": text}],
                      "isError": text.startswith("error:")}
        except Exception as e:  # keep the server alive on tool errors
            result = {"content": [{"type": "text", "text": f"error: {e}"}],
                      "isError": True}
    elif rid is None:
        return None  # notification, no reply
    else:
        return {"jsonrpc": "2.0", "id": rid,
                "error": {"code": -32601, "message": f"unknown method {method}"}}
    if rid is None:
        return None
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
