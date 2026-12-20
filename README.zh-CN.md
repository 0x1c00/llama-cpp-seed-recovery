# llama-cpp-seed-recovery

找回一段已知 [llama.cpp](https://github.com/ggml-org/llama.cpp) 输出背后的
32 位采样种子——不用对每个候选种子都跑一遍模型。

给它确切的提示词、确切的回复原文和当时用的采样参数，它会重建每个字被采样时
所在的概率区间，然后只模拟伪随机数发生器，蛮力搜完整个 2^32 种子空间。
普通 CPU 上大约一分钟量级，不需要显卡。


[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-blue)
![SIMD](https://img.shields.io/badge/SIMD-AVX--512%20%7C%20AVX2%20%7C%20NEON-green)
![GPU](https://img.shields.io/badge/GPU-not%20required-lightgrey)

[English README](README.md)


## 快速开始

```bash
git clone https://github.com/0x1c00/llama-cpp-seed-recovery
cd llama-cpp-seed-recovery
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release
./build/seed-search --selftest
python3 extract_intervals.py --server http://127.0.0.1:8080 \
    --prompt-file prompt.txt --target-file reply.txt \
    --temperature 0.7 --top-k 20 --top-p 0.9 --min-p 0.05 --out intervals.json
./build/seed-search intervals.json 0 4294967296 --profile=extreme
```

## 特性

- **精确模式**：已知提示词+回复，真种子命中每个区间
- **打分模式** `--score`：未知提示词，长回复统计命中
- **SIMD 筛选**：AVX-512 / AVX2 / NEON / 标量，运行时分派，多链交织
- **三档**：保守 / 默认 / 极限
- **自动诊断**：`diagnose.py` 判断区间信息量够不够、最高分在全空间搜完后还算不算信号（精确 Poisson-binomial 尾部，不是裸的“>5 sigma”）、hold-out 确认，并给出下一步；`recover.py --auto` 自动走精确→打分→hold-out 阶梯
- **一键 + MCP**：`recover.py` JSON 流水线；`mcp_server.py` 给 AI agent
- **GUI**：零依赖 Tkinter（`python3 gui.py`，beta）
- **对齐分支**：模糊转录与 token 切分歧义（`align.py`、`gguf_vocab.py`）
- **个人集群**：电脑+服务器+手机分片搜索（`cluster.py`）
- **CUDA 版**：已包含，明确待测（见 `cuda/`）



**先核对原件。** 实测案例：五轮种子全找回、四轮逐字复现，第五轮
第 2 个 token 分叉，试了 62 个参数变体、问了两个外部模型——最后
发现是我们转录的用户输入比原件多了一个字。改回那一个字，五轮
全部逐字 exact。怀疑状态漂移之前，先把 prompt 和原始记录逐字
diff。打分 107/133 而不是 133/133 本身就是 prompt 差一点的信号；
锚定“种子肯定对，所以是物理问题”会浪费几天。

## 一键 / 给 AI 用

人用：`recover.py` 一条命令跑完提取+搜索，输出 JSON 摘要。

```bash
python3 recover.py --server http://127.0.0.1:8080 \
    --prompt-file prompt.txt --target-file reply.txt \
    --temperature 0.7 --top-k 20 --top-p 0.9 --min-p 0.05
```

拿不准区间到底能不能锁定种子、最高分算不算信号时，先跑诊断：

```bash
python3 diagnose.py intervals.json          # 只做预检，不搜索
python3 diagnose.py intervals.json --auto   # 精确 -> 打分 -> hold-out
python3 recover.py --auto ...               # 同一阶梯，一条命令
```

AI 用：`mcp_server.py` 是零依赖 MCP stdio 服务器
（`recover_seed`、`diagnose_seed`、`search_seed`、`verify_seed`、
`gguf_vocab`），
注册 `{"mcpServers": {"seed-recovery": {"command": "python3",
"args": ["/path/to/mcp_server.py"]}}}`。agent 说明见 `AGENTS.md`，
机器可读索引见 `llms.txt`。


## 集成渠道

同一个核心，多个入口，按你的技术栈选：

| 渠道 | 入口 | 给谁 |
|---|---|---|
| 一键命令 | `recover.py`（JSON 输出） | 人、脚本 |
| MCP | `mcp_server.py`（stdio） | AI agent |
| REST API | `api_server.py`（`/recover` `/search` `/verify`） | 网页、机器人、任何程序 |
| GUI | `gui.py`（Tkinter） | 桌面 |
| 集群 | `cluster.py` 协调者/worker | 多设备 |
| Docker | `Dockerfile`（默认 API，可切 MCP） | 部署 |
| pip | `pyproject.toml`（`seed-recover` 等命令） | Python 生态 |
| GitHub Action | `action.yml` 复合 Action | 其他仓库的 CI |
| 类库 | 区间 JSON + `seed-search` CLI | 嵌入其他工具 |

REST API 和集群协调者会跑本地子进程：只绑本地/局域网/Tailscale，
设令牌，绝不暴露公网。

## 出处与署名

方法——重建每个 token 的采样区间、再对种子空间逐个验证——来自论文
**《Steganography Without Modification: Hidden Communication via LLM Seeds》**
（Felix Mächtle、Jonas Sander、Sebastian Berndt、Ben Weimar、Nils Loose、
Thomas Eisenbarth；[arXiv:2606.09135](https://arxiv.org/abs/2606.09135)），
其[参考仓库](https://github.com/UzL-ITS/Hidden-Communication-via-LLM-Seeds)
是一个最小化的 transformers 示例。用这个工具请引用该论文（见 `CITATION.cff`）。

本仓库是面向 llama.cpp 的**独立实现**，不含原仓库的任何代码（原仓库没有
LICENSE 文件）。与最小示例的区别：

| | 参考示例 | 本工具 |
|---|---|---|
| 推理栈 | transformers，采样器重新实现 | 真实的 llama.cpp（经 llama-server） |
| 搜索空间 | 16 位（65536 个种子），纯 Python | 完整 32 位（42.9 亿），SIMD C++ |
| 采样链 | top-k/top-p，示例中 top_p = 1 | llama.cpp 实际施加的整条链：top-k、top-p < 1、min-p、温度、惩罚项等，经 `post_sampling_probs` 读取 |
| 提示词 | 未知提示词，统计命中计数 ±1 偏移 | 两种都支持：已知提示词精确匹配；`--score` 未知提示词命中打分 |
| 硬件 | CPU Python（约 0.5 毫秒/种子）；论文用 CUDA | CPU SIMD，无需显卡：AVX-512 / AVX2 / NEON / 标量 |

精确模式需要确切的提示词和回复分词，此时真种子命中每一个区间，24 个 token
的回复（约 45 bit）就足以唯一锁定。若不知道提示词，用空/错提示词提取区间再
跑 `--score`：区间是近似的，真种子表现为命中数的统计离群点，需要较长的回复
（几百个 token）才能和随机水平拉开。

## 原理

1. `extract_intervals.py` 把回复原文逐字喂给 llama-server（teacher forcing，
   `n_probs` + `post_sampling_probs`），记录每个 token 在整条采样链之后被
   采样时所在的累积概率区间 `[lo, hi)`。
2. `seed-search`（`search.cpp`）只模拟 `std::mt19937` 逐个验证种子：每个
   抽签都落进对应区间才算命中。

在 llama.cpp b13489 上实测确认的细节：

- 每个生成的 token 消耗**两个** `std::mt19937` 输出，均匀随机数是
  `u = (out[2i+1] + out[2i] / 2^32) / 2^32`（libstdc++ 的
  `std::discrete_distribution` + `generate_canonical<double>`）。
  只剩一个候选的位置同样消耗抽签。
- llama.cpp 默认的 `min_p = 0.05` 即使你没设也在采样链里。传给提取脚本的
  参数必须和原始生成完全一致，包括你没动过的默认值。
- `llama-cli` 每轮用户输入前会重置采样器，所以未固定种子的会话里每轮是
  各自独立的随机种子。逐轮找回，把上一轮回复拼进下一轮提示词。

### 速度

- 懒生成种子递推：mt19937 第 k 个输出只需要状态里 mt[k+397] 之前的词，
  大多数种子在第一个字就被淘汰，不用做完整的 624 词初始化和扭转。
- SIMD 批量筛选：按区间宽度自适应决定筛几个字，边界放宽 1 ulp 保证无
  漏检，幸存者再用完整 mt19937 流精确复检。
- 种子递推是串行依赖链（乘法延迟受限），所以多条 SIMD 链交织并行跑来
  掩盖延迟。三档：`--profile=conservative`（2 条链、半数线程，凉快安静）、
  `default`（8 条链、全线程）、`extreme`（16 条链、全线程，实测最快）。
  可用 `SEED_SEARCH_CHAINS=1|2|4|8|16|32` 手动调。
- 多线程分块搜索，带进度和预计剩余时间。

小 VM 上单线程实测（AVX-512，批量 = 链数 × 16）：1 链 7.6M 种子/秒，
2 → 14M，4 → 26M，8 → 34–43M，16 → 约 54M，32 → 约 43M（寄存器溢出）。
AVX2 在 16–32 链时约 27M/秒封顶。同一台 VM 4 线程：保守约 21M、默认约
62M、极限约 74M 种子/秒，全量 2^32 大约一分钟。结构下限仍是每个种子约
400 步串行递推；`cuda/` 里有 GPU 版，但**未经测试**（写它时没有显卡，
见 `cuda/README.md`）。

## 平台支持

搜索器可在 Linux、macOS、Windows 上构建运行，x86-64 和 ARM64 都行
（CI 覆盖三系统）。GCC/Clang x86-64 一个二进制运行时自动分派
AVX-512 → AVX2 → 标量；ARM64 用 NEON；MSVC 编译时选后端
（`-DSEED_MSVC_ARCH=AVX2|AVX512|NONE`）。可用
`SEED_SEARCH_BACKEND=scalar|avx2|avx512|neon` 强制指定。

注意：上面的抽签模型是在 libstdc++ 构建的 llama.cpp（典型 Linux、MinGW）
上验证的。MSVC 或 libc++ 构建（典型 Windows/macOS 官方包）的
`std::discrete_distribution` 实现不同，抽签消耗可能不一样。对这类构建
跑全量扫描前，先用已知种子生成一段回复验证：

```bash
python3 extract_intervals.py ... --verify-seed 42
# 期望：verify seed=42: N/N intervals hit (draw model OK)
```

对不上请开 issue 并附上你的 llama.cpp 构建信息。

## 用法

构建：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
./build/seed-search --selftest
```

从运行中的 llama-server 提取区间（模型文件和量化要和原始运行一致）：

```bash
python3 extract_intervals.py \
    --server http://127.0.0.1:8080 \
    --prompt-file prompt.txt \
    --target-file reply.txt \
    --temperature 0.7 --top-k 20 --top-p 0.9 --min-p 0.05 \
    --out intervals.json
```

`--prompt` 是包含聊天模板标记的完整原始提示词。提取脚本会报告信息量
（bit）；低于约 40 bit 时全量扫描会有假幸存者，尽量用长回复。

搜索：

```bash
./build/seed-search intervals.json 0 4294967296        # 全量，默认档
./build/seed-search intervals.json 0 4294967296 --profile=extreme
./build/seed-search intervals.json 0 4294967296 --profile=conservative
./build/seed-search intervals.json 0 4294967296 8 16   # 8 线程，报告匹配≥16 字的候选
./build/seed-search intervals.json 0 4294967296 0 16 -1  # 抽签偏移 -1
./build/seed-search intervals.json 0 4294967296 --score  # 未知提示词：按命中数报前十
```

匹配至少 `report_prefix` 个开头 token 的候选会即时打印，全匹配打印
`FULL-MATCH`。近失候选很有诊断价值：若最佳候选匹配 22/24，多半是你
抄错了最后几个字（比如全角 `～` 和半角 `~`，真实案例）。找回的种子
请用 llama.cpp 回放逐字比对确认。

## 局限

- 精确模式需要确切的提示词和分词。打分模式放宽了提示词，但需要长回复，
  且每个种子要评估最多 512 个 token，更慢。
- 采样参数仍需已知或猜测：拿常见预设（llama.cpp 默认、你聊天界面的默认）
  逐个组合提取+搜索。
- 只适用于随机采样：温度 0 不消耗抽签，没有种子可找。
- 采样链在服务端执行，所以支持某个采样器等于把它的参数原样透传：
  DRY（`--dry-multiplier` 等）、mirostat、grammar/JSON schema、
  logit bias、采样器顺序都是 `extract_intervals.py`、`align.py`、
  `recover.py` 的透传参数（MCP 用 `extra_params`）。注意 mirostat
  是有状态的（mu 逐 token 自适应），teacher-forcing 提取未必能
  复现其状态演化；`diagnose.py` 会警告，此时必须用打分模式并
  回放验证。
- SIMD 后端的 `best_prefix` 是下界（只有通过筛选的种子才精确
  检查）；scalar 后端的是精确值。full match 与筛选长度以上的
  候选在各后端一致，由 `tests/test_differential.py` 保证。
- 抽签模型在 libstdc++ 构建上验证过，见平台注意事项。


## 参与贡献

欢迎 issue 和 PR。尤其需要：MSVC/libc++ 构建的 llama.cpp 抽签模型
验证报告（`--verify-seed`）、NEON/Windows/macOS 测试结果、测通的
CUDA 构建。提交前跑 `./build/seed-search --selftest` 和 `tests/`
里的合成测试。

## 许可证

MIT，见 `LICENSE`。方法来自上面引用的论文，请引用它。

另有一个零依赖的 Tkinter 图形界面（beta），把两步包在一起：`python3 gui.py`。


## 模糊转录与 token 切分

精确提取假设回复文本逐字无误、且重新分词能复现生成时的 token 边界。
实际两者都会破：截图分不清全角/半角标点（`～` 和 `~`）、会多出假
空格；生成文本重新分词可能和生成时切法不同（实测：含“耳朵尖”的回复
重分词把“耳朵”切成一个 token，之后真续写不可达——文本相同不等于
token 相同）。

`align.py` 不猜：对每个位置分支所有与观测文本匹配的候选 token，
每种对齐产出一份区间文件，全部扫一遍，留长前缀/全匹配的那份。
多轮历史用 exact token ids（`--prompt-tokens`，提取脚本也有），
生成过的轮次禁止重新分词。`gguf_vocab.py` 从 GGUF 抽词表，
`align.py --vocab` 可按全词表 piece 分支核对，不只看服务器候选列表。


两个服务器侧的坑，都是实锤踩出来的：提取概率时绝不要发 `"seed": 0`
——llama-server 会返回损坏的 `post_sampling_probs` 分布（100% 给续
字节 token），seed 字段整个省略。分支对齐时 `cache_prompt` 保持关：
缓存的递推状态（Qwen3.5 这类混合模型）会在请求间串扰，分布漂移。
标点同样阴险：看着像 `......` 的省略号可能是单个全角 `……` token，
转录里的空格可能真可能假——`align.py` 对两种都分支，不信转录。


提取时的分布还可能和生成时不一致：全量 prefill 和逐 token
生成走不同的数值路径，混合递推模型（Qwen3.5）会漂移。实测案例：
真种子只命中 41/45 个精确区间（4 个位置漂移，其中一个偏了
0.249），但在 `--score` 打分模式下是全量 2^32 空间里唯一的第一名
（第二名 38/45），且在未参与筛选的留出 token 上也成立。所以精确
匹配失败时，**`--score` 是首选的容错模式**。`seed-search
--widen=EPS` 也能用，但放宽区间会机械地抬高最好前缀：同一案例里
最好前缀 19/45 → 28/45（EPS 0.02）→ 31/45（EPS 0.05），这正是
随机种子的水平（期望分别约 4.9 / 0.5 / 1.5 个种子能达到），不是
真种子露头的证据。把放宽后的候选当信号前，先拿它的前缀信息量和
随机基线 2^(32−bits) 比，再回放验证或查留出 token。模板歧义（think 块
进不进历史、截断回复存不存 EOS、BOS 有无）用
`align.py --prompt-variants` 枚举，每种变体一份区间。

## 个人集群（多设备分片）

用 `cluster.py` 把搜索分到自己的多台设备上——电脑、服务器、手机
（Termux）。一台做协调者，每台设备跑一个 worker（各自编译的
`seed-search`）；worker 通过 HTTP 拉种子区间分片，设备掉线时分片
租约过期自动重发，协调者状态落盘可断点续跑。

```bash
# 协调者（局域网/Tailscale 可达）
python3 cluster.py serve --intervals intervals.json --host 0.0.0.0
# 每台 worker 设备
python3 cluster.py worker --coordinator http://<主机>:8765 \
    --token <协调者打印的令牌> --binary ./build/seed-search
```

协调者只放在局域网或 Tailscale 里，不要暴露到公网；令牌是唯一的
访问控制。
