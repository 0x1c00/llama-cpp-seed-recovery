#!/usr/bin/env python3
"""Simple GUI for llama-cpp-seed-recovery (beta).

Zero dependencies beyond Python's standard library (tkinter).
Wraps extract_intervals.py and the compiled seed-search binary:

    python3 gui.py

Build seed-search first (see README), or point the GUI at an existing
binary. The GUI runs the same commands documented in the README and
shows their output live; it adds no logic of its own.
"""
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

HERE = os.path.dirname(os.path.abspath(__file__))


def find_binary():
    for cand in (os.path.join(HERE, "build", "seed-search"),
                 os.path.join(HERE, "build", "Release", "seed-search.exe"),
                 os.path.join(HERE, "seed-search"),
                 os.path.join(HERE, "seed-search.exe")):
        if os.path.isfile(cand):
            return cand
    return ""


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("llama-cpp-seed-recovery")
        self.geometry("860x720")
        self.log_queue = queue.Queue()
        self.proc = None

        pad = {"padx": 6, "pady": 3}
        frame = ttk.Frame(self)
        frame.pack(fill="x", **pad)

        def row(r, label, widget):
            ttk.Label(frame, text=label).grid(row=r, column=0, sticky="e", **pad)
            widget.grid(row=r, column=1, columnspan=3, sticky="we", **pad)

        self.server = tk.StringVar(value="http://127.0.0.1:8080")
        row(0, "llama-server", ttk.Entry(frame, textvariable=self.server))
        self.binary = tk.StringVar(value=find_binary())
        row(1, "seed-search 程序", ttk.Entry(frame, textvariable=self.binary))

        ttk.Label(frame, text="提示词 prompt（含聊天模板）").grid(
            row=2, column=0, sticky="ne", **pad)
        self.prompt = tk.Text(frame, height=4)
        self.prompt.grid(row=2, column=1, columnspan=3, sticky="we", **pad)
        ttk.Label(frame, text="回复原文 target").grid(
            row=3, column=0, sticky="ne", **pad)
        self.target = tk.Text(frame, height=4)
        self.target.grid(row=3, column=1, columnspan=3, sticky="we", **pad)

        params = ttk.Frame(frame)
        params.grid(row=4, column=0, columnspan=4, sticky="w", **pad)
        self.vars = {}
        for i, (name, default) in enumerate([
                ("temperature", "0.7"), ("top-k", "20"),
                ("top-p", "0.9"), ("min-p", "0.05"), ("eos", "<|im_end|>")]):
            ttk.Label(params, text=name).grid(row=0, column=2 * i, **pad)
            var = tk.StringVar(value=default)
            self.vars[name] = var
            ttk.Entry(params, textvariable=var, width=10).grid(
                row=0, column=2 * i + 1, **pad)

        opts = ttk.Frame(frame)
        opts.grid(row=5, column=0, columnspan=4, sticky="w", **pad)
        ttk.Label(opts, text="档位 profile").pack(side="left", **pad)
        self.profile = tk.StringVar(value="default")
        ttk.Combobox(opts, textvariable=self.profile, width=14,
                     values=["conservative", "default", "extreme"]).pack(side="left", **pad)
        self.score = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, text="未知提示词打分 --score",
                        variable=self.score).pack(side="left", **pad)
        ttk.Label(opts, text="偏移 offset").pack(side="left", **pad)
        self.offset = tk.StringVar(value="0")
        ttk.Entry(opts, textvariable=self.offset, width=5).pack(side="left", **pad)

        buttons = ttk.Frame(frame)
        buttons.grid(row=6, column=0, columnspan=4, sticky="w", **pad)
        ttk.Button(buttons, text="1. 提取区间", command=self.extract).pack(side="left", **pad)
        ttk.Button(buttons, text="2. 搜索种子", command=self.search).pack(side="left", **pad)
        ttk.Button(buttons, text="自动诊断", command=self.diagnose).pack(side="left", **pad)
        ttk.Button(buttons, text="停止", command=self.stop).pack(side="left", **pad)
        ttk.Button(buttons, text="选程序…", command=self.pick_binary).pack(side="left", **pad)

        frame.columnconfigure(1, weight=1)
        self.log = scrolledtext.ScrolledText(self, state="disabled")
        self.log.pack(fill="both", expand=True, **pad)
        self.after(100, self.drain_log)
        self.say("先启动 llama-server（模型和量化与原始运行一致），"
                 "填提示词和回复原文，点“提取区间”，再点“搜索种子”。\n")

    def say(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    def drain_log(self):
        while True:
            try:
                self.say(self.log_queue.get_nowait())
            except queue.Empty:
                break
        self.after(100, self.drain_log)

    def pick_binary(self):
        path = filedialog.askopenfilename(title="选择 seed-search 程序")
        if path:
            self.binary.set(path)

    def run(self, cmd):
        if self.proc and self.proc.poll() is None:
            messagebox.showwarning("正在运行", "上一个任务还没结束")
            return
        self.say("$ " + " ".join(cmd) + "\n")

        def worker():
            try:
                self.proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace")
                for line in self.proc.stdout:
                    self.log_queue.put(line)
                self.log_queue.put(f"[退出码 {self.proc.wait()}]\n")
            except OSError as e:
                self.log_queue.put(f"[启动失败] {e}\n")

        threading.Thread(target=worker, daemon=True).start()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.say("[已停止]\n")

    def extract(self):
        prompt = self.prompt.get("1.0", "end-1c")
        target = self.target.get("1.0", "end-1c")
        if not prompt or not target:
            messagebox.showwarning("缺内容", "提示词和回复原文都要填")
            return
        with open(os.path.join(HERE, "prompt.txt"), "w", encoding="utf-8") as f:
            f.write(prompt)
        with open(os.path.join(HERE, "reply.txt"), "w", encoding="utf-8") as f:
            f.write(target)
        cmd = [sys.executable, os.path.join(HERE, "extract_intervals.py"),
               "--server", self.server.get(),
               "--prompt-file", os.path.join(HERE, "prompt.txt"),
               "--target-file", os.path.join(HERE, "reply.txt"),
               "--temperature", self.vars["temperature"].get(),
               "--top-k", self.vars["top-k"].get(),
               "--top-p", self.vars["top-p"].get(),
               "--min-p", self.vars["min-p"].get(),
               "--eos", self.vars["eos"].get(),
               "--out", os.path.join(HERE, "intervals.json")]
        self.run(cmd)

    def search(self):
        binary = self.binary.get()
        if not binary or not os.path.isfile(binary):
            messagebox.showwarning(
                "找不到程序", "先按 README 构建 seed-search，或点“选程序…”指定路径")
            return
        intervals = os.path.join(HERE, "intervals.json")
        if not os.path.isfile(intervals):
            messagebox.showwarning("缺区间文件", "先点“提取区间”")
            return
        cmd = [binary, intervals, "0", "4294967296", "0",
               "0" if self.score.get() else "16", self.offset.get(),
               "--profile=" + self.profile.get()]
        if self.score.get():
            cmd.append("--score")
        self.run(cmd)

    def diagnose(self):
        intervals = os.path.join(HERE, "intervals.json")
        if not os.path.isfile(intervals):
            messagebox.showwarning("缺区间文件", "先点“提取区间”")
            return
        cmd = [sys.executable, os.path.join(HERE, "diagnose.py"),
               intervals, "--auto", "--offset", self.offset.get(),
               "--profile", self.profile.get()]
        if self.binary.get():
            cmd += ["--binary", self.binary.get()]
        self.run(cmd)


if __name__ == "__main__":
    App().mainloop()
