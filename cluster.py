#!/usr/bin/env python3
"""Personal cluster mode: split the seed search across your own devices.

One machine runs the coordinator, every device (PC, server, phone via
Termux, ...) runs a worker with its own compiled seed-search binary.
Workers pull seed-range chunks over HTTP, search them locally, and
report matches back. Chunk leases expire, so a device that sleeps or
drops off simply has its chunk re-issued; coordinator state is saved
to disk so it can restart and resume.

    # coordinator (e.g. on your server, reachable via LAN/Tailscale)
    python3 cluster.py serve --intervals intervals.json --host 0.0.0.0

    # worker (on each device)
    python3 cluster.py worker --coordinator http://<host>:8765 \
        --token <printed-by-coordinator> --binary ./build/seed-search

Security: the coordinator can hand out work and receive results from
anyone who can reach it and knows the token. Keep it on your LAN or
Tailscale network; do not expose it to the public internet. A token
is generated automatically unless --token is given (or --no-token for
pure localhost use).
"""
import argparse
import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LEASE_SECONDS = 600


class Coordinator:
    def __init__(self, args):
        self.args = args
        with open(args.intervals, "rb") as f:
            self.intervals_bytes = f.read()
        self.intervals_sha = hashlib.sha256(self.intervals_bytes).hexdigest()
        self.lock = threading.Lock()
        self.state_path = args.state
        if os.path.exists(self.state_path) and not args.fresh:
            with open(self.state_path) as f:
                self.state = json.load(f)
            if self.state["intervals_sha"] != self.intervals_sha:
                raise SystemExit("state file is for different intervals; "
                                 "use --fresh or another --state")
            print(f"resumed state: {len(self.state['done'])}/"
                  f"{self.state['n_chunks']} chunks done")
        else:
            n_chunks = (args.end - args.start + args.chunk - 1) // args.chunk
            self.state = {
                "intervals_sha": self.intervals_sha,
                "start": args.start, "end": args.end, "chunk": args.chunk,
                "n_chunks": n_chunks, "done": {}, "matches": [],
                "best": None,
            }
            self.save()
        self.leases = {}  # chunk_id -> (worker, expiry)

    def save(self):
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f)
        os.replace(tmp, self.state_path)

    def next_chunk(self, worker):
        with self.lock:
            now = time.time()
            self.leases = {c: v for c, v in self.leases.items()
                           if v[1] > now and str(c) not in self.state["done"]}
            for cid in range(self.state["n_chunks"]):
                if str(cid) in self.state["done"] or cid in self.leases:
                    continue
                self.leases[cid] = (worker, now + LEASE_SECONDS)
                lo = self.state["start"] + cid * self.state["chunk"]
                hi = min(lo + self.state["chunk"], self.state["end"])
                return {"chunk_id": cid, "start": lo, "end": hi,
                        "mode": "score" if self.args.score else "exact",
                        "offset": self.args.offset,
                        "profile": self.args.profile,
                        "report": self.args.report}
            done = len(self.state["done"])
            return {"done": done >= self.state["n_chunks"],
                    "waiting": done < self.state["n_chunks"],
                    "done_chunks": done, "n_chunks": self.state["n_chunks"]}

    def report(self, body):
        with self.lock:
            cid = str(body["chunk_id"])
            if cid in self.state["done"]:
                return {"ok": True, "duplicate": True}
            self.state["done"][cid] = {
                "worker": body.get("worker", "?"),
                "elapsed": body.get("elapsed"),
                "rate": body.get("rate"),
            }
            self.leases.pop(body["chunk_id"], None)
            for match in body.get("matches", []):
                if match not in self.state["matches"]:
                    self.state["matches"].append(match)
                    print(f"MATCH {match} (chunk {cid}, {body.get('worker')})",
                          flush=True)
            best = body.get("best")
            if best and (self.state["best"] is None or
                         best["value"] > self.state["best"]["value"]):
                self.state["best"] = best
            self.save()
            done = len(self.state["done"])
            print(f"chunk {cid} done by {body.get('worker')} "
                  f"({done}/{self.state['n_chunks']})", flush=True)
            return {"ok": True, "done_chunks": done,
                    "n_chunks": self.state["n_chunks"]}

    def status(self):
        with self.lock:
            return {"done_chunks": len(self.state["done"]),
                    "n_chunks": self.state["n_chunks"],
                    "matches": self.state["matches"],
                    "best": self.state["best"],
                    "workers": sorted({v["worker"] for v in
                                       self.state["done"].values()})}


def serve(args):
    coord = Coordinator(args)
    token = None if args.no_token else (args.token or secrets.token_hex(8))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def check_token(self):
            if token and self.headers.get("X-Cluster-Token") != token:
                self.send_json(403, {"error": "bad token"})
                return False
            return True

        def send_json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self.check_token():
                return
            if self.path.startswith("/next"):
                worker = self.path.split("worker=")[-1] if "worker=" in self.path else "?"
                self.send_json(200, coord.next_chunk(worker))
            elif self.path == "/intervals":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(coord.intervals_bytes)))
                self.end_headers()
                self.wfile.write(coord.intervals_bytes)
            elif self.path == "/status":
                self.send_json(200, coord.status())
            else:
                self.send_json(404, {"error": "not found"})

        def do_POST(self):
            if not self.check_token():
                return
            if self.path != "/result":
                self.send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            self.send_json(200, coord.report(body))

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"coordinator on http://{args.host}:{args.port} "
          f"({coord.state['n_chunks']} chunks, "
          f"mode={'score' if args.score else 'exact'})")
    if token:
        print(f"token: {token}")
        print(f"worker: python3 cluster.py worker --coordinator "
              f"http://<this-host>:{args.port} --token {token} "
              f"--binary ./build/seed-search")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstatus:", json.dumps(coord.status(), indent=1))


def http_json(url, token, body=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Cluster-Token"] = token
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


MATCH_RE = re.compile(r"(FULL-MATCH|candidate) seed=(\d+) (?:prefix|score)=(\d+)")
TOP_RE = re.compile(r"seed=(\d+) score=(\d+)/\d+")
RATE_RE = re.compile(r"rate ([\d.]+)M seeds/s")


def worker(args):
    base = args.coordinator.rstrip("/")
    name = args.name or os.uname().nodename if hasattr(os, "uname") else "worker"
    intervals_path = args.intervals_out
    headers = {"X-Cluster-Token": args.token} if args.token else {}
    req = urllib.request.Request(base + "/intervals", headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:
        data = r.read()
    with open(intervals_path, "wb") as f:
        f.write(data)
    print(f"{name}: got intervals ({len(data)} bytes), binary={args.binary}")
    while True:
        task = http_json(f"{base}/next?worker={name}", args.token)
        if task.get("done"):
            print("all chunks done:", http_json(base + "/status", args.token))
            return
        if task.get("waiting"):
            print("waiting for leased chunks to finish/expire...")
            time.sleep(10)
            continue
        cmd = [args.binary, intervals_path, str(task["start"]), str(task["end"]),
               str(args.threads), str(task["report"]), str(task["offset"]),
               "--profile=" + task["profile"]]
        if task["mode"] == "score":
            cmd.append("--score")
        print(f"chunk {task['chunk_id']}: [{task['start']}, {task['end']})")
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        elapsed = time.time() - t0
        out = proc.stdout + proc.stderr
        matches, best = [], None
        for kind, seed, value in MATCH_RE.findall(out):
            entry = {"seed": int(seed), "value": int(value), "kind": kind}
            if kind == "FULL-MATCH" or task["mode"] == "score":
                matches.append(entry)
            if best is None or entry["value"] > best["value"]:
                best = entry
        if task["mode"] == "score":
            for seed, value in TOP_RE.findall(out):
                entry = {"seed": int(seed), "value": int(value), "kind": "top"}
                if entry not in matches:
                    matches.append(entry)
        rate_match = RATE_RE.search(out)
        result = http_json(base + "/result", args.token, {
            "chunk_id": task["chunk_id"], "worker": name,
            "elapsed": round(elapsed, 1),
            "rate": float(rate_match.group(1)) if rate_match else None,
            "matches": matches, "best": best,
        })
        print(f"  reported ({result['done_chunks']}/{result['n_chunks']} chunks, "
              f"{elapsed:.1f}s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the coordinator")
    s.add_argument("--intervals", required=True)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--end", type=int, default=4294967296)
    s.add_argument("--chunk", type=int, default=1 << 26,
                   help="seeds per chunk (default 67M)")
    s.add_argument("--offset", type=int, default=0)
    s.add_argument("--profile", default="default",
                   choices=["conservative", "default", "extreme"])
    s.add_argument("--report", type=int, default=16,
                   help="exact-mode report prefix (score mode: 0)")
    s.add_argument("--score", action="store_true")
    s.add_argument("--state", default="cluster-state.json")
    s.add_argument("--fresh", action="store_true")
    s.add_argument("--token")
    s.add_argument("--no-token", action="store_true")

    w = sub.add_parser("worker", help="run a worker on this device")
    w.add_argument("--coordinator", required=True)
    w.add_argument("--token")
    w.add_argument("--binary", default="./build/seed-search")
    w.add_argument("--name")
    w.add_argument("--threads", type=int, default=0)
    w.add_argument("--intervals-out", default="cluster-intervals.json")

    args = ap.parse_args()
    if args.cmd == "serve":
        if args.score and args.report == 16:
            args.report = 0
        serve(args)
    else:
        worker(args)


if __name__ == "__main__":
    main()
