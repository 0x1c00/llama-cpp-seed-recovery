#!/usr/bin/env python3
"""REST API bridge for llama-cpp-seed-recovery (zero dependencies).

The Shizuku-style integration point: run this once, and any program
(web UI, bot, another tool, an AI agent without MCP) can recover
seeds over HTTP JSON instead of shelling out.

    python3 api_server.py --host 127.0.0.1 --port 8766 [--token SECRET]

Endpoints:
  GET  /health          -> {"ok": true, "binary": "..."}
  POST /recover         -> same fields as MCP recover_seed
  POST /search          -> {intervals_file, score, widen, offset, profile}
  POST /diagnose        -> {intervals_file, mode, ...} automatic diagnosis
  POST /verify          -> {intervals_file, seed}

Security: /recover and /search run local subprocesses and read local
files. Bind localhost or a private network (LAN/Tailscale) only,
and set --token if anything else can reach it. Never expose to the
public internet.
"""
import argparse
import json
import os
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import mcp_server


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--token", default=os.environ.get("SEED_API_TOKEN"))
    args = ap.parse_args()
    token = args.token

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send_json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def authorized(self):
            if token and not secrets.compare_digest(
                    self.headers.get("X-API-Token", ""), token):
                self.send_json(403, {"error": "bad token"})
                return False
            return True

        def do_GET(self):
            if self.path == "/health":
                self.send_json(200, {"ok": True,
                                     "binary": mcp_server.find_binary()})
            else:
                self.send_json(404, {"error": "not found"})

        def do_POST(self):
            if not self.authorized():
                return
            routes = {"/recover": "recover_seed", "/search": "search_seed",
                      "/verify": "verify_seed", "/vocab": "gguf_vocab",
                      "/diagnose": "diagnose_seed"}
            tool = routes.get(self.path)
            if not tool:
                self.send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                text = mcp_server.call_tool(tool, body)
            except Exception as e:
                self.send_json(500, {"error": str(e)})
                return
            try:
                self.send_json(200, json.loads(text))
            except json.JSONDecodeError:
                self.send_json(200, {"output": text})

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"seed-recovery API on http://{args.host}:{args.port} "
          f"(token {'on' if token else 'OFF - localhost only'})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
