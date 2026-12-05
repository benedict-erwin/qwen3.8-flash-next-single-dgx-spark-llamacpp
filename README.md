# Qwen3.8-Flash-Next on DGX Spark (GB10)

A measured recipe for serving **Qwen3.8-Flash-Next** (MoE 125B / 6B active + 51B PLE)
on a single NVIDIA DGX Spark GB10 with 128 GB unified memory, and for pointing a
coding agent at it.

Two backends were benchmarked head to head. **llama.cpp + MTP wins** for this
workload; vLLM is kept as an option. Numbers, method and the paths that failed are
in [`OPTIMIZATION.md`](OPTIMIZATION.md). A third backend, TensorFold through
MiaAI-Lab's recipe, measured faster than both in 2026-11 and is available as an
option too ([below](#optional-backend-tensorfold)); llama.cpp stays the default.
The table below is the 2026-09 comparison; vLLM 0.33 was re-measured in 2026-12
([below](#optional-backend-vllm)).

| Backend | TTFT (10.9k prompt) | Decode | RAM | Start |
|---|---|---|---|---|
| **llama.cpp fork + MTP** ⭐ | 21.6s / **1.8s** cached | **37.8 tok/s** | 88 GiB | 45s |
| vLLM NVFP4 | 11.3s / 1.9s cached | 30.3 tok/s | 112 GiB | 14 min |

vLLM is 1.44x faster only on cold prompts; llama.cpp wins on cache hits and costs
24 GiB less. Break-even is 12% cold calls.

### The shipped profile, measured

What `./stack.sh start llamacpp` runs today, and what it measured on this machine. Every
number links to the file it came from; none is typed from memory.

| | Value | Source |
|---|---|---|
| Config | Unsloth fork `b10715`, UD-Q4_K_XL, MTP head Q8_0 `--nmax 3` `--pmin 0.50`, KV q8_0, context 131k, `-ub 256`, vision projector when `download-mmproj.sh` has run | `stack.sh`, `serve.sh` |
| TTFT, 10.9k-token prompt | 26.2 s cold, 1.8 s on a prefix-cache hit | `runs/bench-stream2.jsonl` |
| Decode, benchmark | 36.7 tok/s at p-min 0.75 (median of 2, `-ub 256`); p-min 0.50, the default since 2026-09-06, measured +10% on matched prompts | `runs/bench-stream2.jsonl` |
| Decode, real coding sessions | 33.0 tok/s at ≤40k context; 27.0 tok/s at 30–70k | `runs/cache-ratio-2026-09-05.jsonl`, `runs/cache-ratio-2026-09-06-marked.jsonl` |
| Decode vs depth, same build | 43/35 tok/s at 8k, 33/26 at 64k (MTP); the optional `QSA_GATHER=1` build below holds 33–36 at 100k | `runs/longctx-2026-09-06.jsonl` |
| Prefix-cache hit, real sessions | 95.9% (23 requests); 99.1%, 0 cold (94 requests) | same two files |
| MTP draft acceptance, real sessions | 0.86 | same two files |
| Accuracy, thinking off, greedy | GSM8K 97.3%, HumanEval+ 93.9% | `runs/accuracy-2026-09-04.jsonl` |
| Images | two test images answered correctly; MTP stays active, 42 tok/s | `runs/vision-2026-09-05.jsonl` |
| Memory | 88 GiB resident + ~1 GiB for vision, ~28 GiB left | `stack.sh status` |
| Start to ready | ~45 s | `stack.sh` |

The cold TTFT is 4 s worse than the 21.6 s in the table above: that is the price of
`-ub 256`, the workaround for the cuBLAS crash described below. Cached TTFT and decode are
unchanged by it. One known cost not in the table: about 2% of requests miss the prefix
cache because the generated tokens are not the canonical tokenisation of their text, and
on this hybrid model such a miss re-prefills the whole previous response — 7 s after a
2.6k-token answer, 37 s after a 16k one (`OPTIMIZATION.md`, 2026-09-06).

### `p-min 0.50`: the speculative threshold, and why it is the default

The MTP drafter proposes up to 3 tokens per step and stops early when its confidence for
the next token drops below `--spec-draft-p-min`. The recipe shipped 0.75 until
2026-09-06; it now ships 0.50, measured as follows (`runs/bench-stream2.jsonl`, labels
`sweepA2-*`, three fresh-cache restarts per side, identical prompts):

| | p-min 0.75 | p-min 0.50 (default) |
|---|---|---|
| decode, same code prompt, 3 restarts | 34.0 / 36.0 / 35.0 tok/s | 39.0 / 39.1 / 38.1 tok/s |
| draft acceptance | 0.93 | 0.84 |
| accepted draft tokens per step | 3.21 | 3.30 |
| TTFT, RAM | unchanged | unchanged |

**What it does not change:** who decides the answer. The target model verifies every drafted
token and keeps only what it would have chosen itself, so p-min sets how much draft work is
wasted, not the quality of what comes out. The text is not guaranteed byte-identical across
draft settings, though: verification batches differ, so a near-tie between two tokens can
resolve differently. **What it costs:** more rejected drafts, so the gain shrinks on
text the drafter predicts badly. Coding-agent traffic is easy for it — real sessions here
run at 0.84–0.91 acceptance even at 0.75, far above the ~0.4 where a lower p-min would
start to lose. `PMIN=0.75 ./stack.sh start llamacpp` restores the old setting; `nmax 4`
was also tried (+2.5%, within noise, not adopted). With MTP on, greedy output is not
bit-reproducible at either setting (`OPTIMIZATION.md`, 2026-09-06); `MTP=0` restores exact
reproducibility at ~24 tok/s.

### Optional: a lighter draft head (`requant-mtp-head.sh`)

The MTP head carries its own vocabulary projection (`output.weight`, 644 MiB at Q8_0), read
once per drafted token, three times per step. `./requant-mtp-head.sh` writes a copy of the
downloaded head with only that tensor at Q4_K (341 MiB): a few seconds, no download, the
original file untouched. Use it per start with
`MTP_MODEL=models/MTP/mtp-Qwen3.8-Flash-Next-Q8_0-outQ4_K.gguf ./stack.sh start llamacpp`, or
put that `MTP_MODEL=` line in `stack.local`. It is not the default: the gain depends on the
build and the workload, measured 2026-11-12 with alternating restarts
(`runs/bench-stream2.jsonl` labels `nov12-*`, `runs/bench-chat-2026-11-12.jsonl`,
`runs/accuracy-2026-11-12.jsonl`):

| | Q8_0 head | Q4_K `output.weight` |
|---|---|---|
| decode, code prompts, shipped prebuilt (`-ub 256`), median of two starts each | 39.9 / 38.4 tok/s | 41.0 / 41.6 tok/s (+3–4%, per-prompt ranges overlap) |
| decode, code prompts, `HC_FUSE=1` build (`-ub 512`), same | 39.2 / 38.5 tok/s | 42.7 / 42.7 tok/s (+9–11%) |
| decode, prose, thinking off (`HC_FUSE=1` build) | 33.4 tok/s | 34.8 tok/s (+4%) |
| decode, thinking on (`HC_FUSE=1` build) | 40.4 tok/s | 41.3 tok/s (inside the spread) |
| draft acceptance, code prompts | 0.72–0.85 | 0.81–0.83 |
| GSM8K 300 / HumanEval+ base / plus | 97.3% / 96.3% / 93.9% (`runs/accuracy-2026-09-04.jsonl`) | 97.3% / 96.3% / 93.9% |

The target model still verifies every drafted token, so the head changes how fast a step is,
not which tokens the model accepts. A same-day Q8_0 run on the same build scored two
HumanEval+ plus problems higher (95.1%); with one run per side that is inside the run-to-run
spread of the Q8_0 head itself. A Q3_K projection and a
fully Q4_K head were also tried and added nothing (`OPTIMIZATION.md`, 2026-11-12).

### Optional: n-gram drafts next to the MTP head (`NGRAM=1`)

`NGRAM=1 ./stack.sh start llamacpp` adds llama.cpp's `ngram-mod` drafter to the MTP head. When
the last 24 tokens of the reply also occur earlier in the context, it drafts the 48–64 tokens
that followed them there; otherwise the MTP head drafts as usual. On a recorded 16-turn agent
conversation (context to ~80k tokens, patched build, Q4_K head, `nmax 4` / `pmin 0.35`) the four
turns that rewrite code from the context went from 42.2 to 59.3 tok/s (two of them from ~42 to
~97), while the twelve other turns lost 1% (34.85 → 34.4). It is off by default because a session
that rarely repeats its context only pays that 1%, and because the reply text can differ from the
MTP-only one (10 of 16 turns here). Numbers and method: `OPTIMIZATION.md`, 2026-11-23;
`runs/ngram-ab-2026-11-23.jsonl`.

### Optional: build it yourself to drop `-ub 256`

The prefill crash that forces `-ub 256` is upstream issue ggml-org/llama.cpp#27792: the
MMQ `mul_mat_id` path under-sizes a buffer, and whether the out-of-bounds read is visible
depends on the allocator, hence only some ubatch sizes die. Its fix (PR #27044) is one
line and unmerged as of 2026-09-06, so no prebuilt carries it yet. `build-fork.sh`
reproduces the Unsloth prebuilt's exact source composition (upstream tag + the PR set the
fork pins) on this machine, applies the line, and builds it:

```bash
./build-fork.sh                                   # ~15 min, ~1.3 GB of source clones
FORK=unsloth-mixfix UBATCH=512 ./stack.sh start llamacpp
```

Measured 2026-09-06 on the default tag (`b10798-mix-659e406`, `runs/bench-stream2.jsonl`
labels `b10798fix-*`): cold TTFT on the 10.9k prompt 26.2 → 21.1 s, decode 36.7 → 39.0
tok/s (the newer upstream base adds MoE and attention fusions), and the 1..600 ubatch
sweep that crashes the prebuilt at 367 and 512 runs clean. Everything else (MTP, images,
`PMIN`) is identical because only the binary directory changes. `TAG=b10715-mix-86bd2d3`
rebuilds the shipped prebuilt's base instead (23.4 s / 36.1 tok/s, also clean).

Two warnings from getting there, in `OPTIMIZATION.md`: the fork's release tags are
manifests, not source trees, so cloning a tag and building it does not give you the
prebuilt; and building the fork's MTP *branch* instead fixes the crash but is 30–50%
slower at prefill for reasons that are not the compiler. The shipped profile stays on
the prebuilt with `-ub 256` because it needs no build; this path becomes moot once
#27044 lands upstream and in a prebuilt.

Long context is where decode really drops (39 → 27 tok/s over a 70k coding session),
and two open Unsloth PRs target exactly that: #150 (QSA inputs once per ubatch) and #165
(attend only over the top-k cells instead of masking the whole cache). Measured
2026-09-06 (`runs/longctx-2026-09-06.jsonl`, `bench-longctx.py`): #150's idea is already
in the b10798 base in upstream form. #165 as written only engages for single-token
ubatches, so it never runs under MTP verification; `patches/unsloth-pr165-qsa-gather.diff`
is a port of it onto this tree extended to the 1 + draft verification batch, gated to
contexts above 24k cells where it pays off. Greedy output stays byte-identical, and the
gain grows with depth: the verification step gets 9–13% shorter at 64k and 16% at 100k,
where decode goes 27 → 33–36 tok/s; about 3% at 32k, nothing below. GSM8K behind a 30k
prefix (`bench-accuracy-longctx.py`, 100 items): 98 with the patch, 97 without, same two
misses. Recommended for long sessions; the prebuilt stays the default for a first install:

```bash
QSA_GATHER=1 ./build-fork.sh                      # ~15 min, on top of the crash fix above
FORK=unsloth-qsa UBATCH=512 ./stack.sh start llamacpp
```

Not the default because it needs a build, the patch is pinned to the b10798 mix and
maintained only here, and it only helps deep into a session; the measurements and the
port's caveats are in `OPTIMIZATION.md`.

A second optional patch on top of that tree fuses the model's hyper-connection
scaffolding — the per-layer mix and combine over the `[n_embd, 4, n_tokens]` residual,
which an nsys profile showed to be 18% of prefill time spread over unfused elementwise
kernels — into three CUDA kernels (`patches/hc-combine-fusion.diff`, 2026-10-09/10, the
profile and the per-kernel accounting are in `OPTIMIZATION.md`). Measured at `-ub 1024`:
prefill 707–715 → 792–804 tok/s (+12%), TTFT −12%, decode unchanged; the same session
found `-ub 1024` itself worth +18% prefill for +3 GiB now that the crash is patched, so
against the shipped `-ub 512` profile the pair is +32%. The kernels mirror the unfused
roundings and are checked against the CPU backend by `test-backend-ops`:

```bash
HC_FUSE=1 QSA_GATHER=1 ./build-fork.sh           # ~15 min
FORK=unsloth-hcf UBATCH=1024 ./stack.sh start llamacpp
```

The same build carries `patches/topk-deterministic.diff`: with
`GGML_CUDA_TOPK_DETERMINISTIC=1` in the environment (or in `stack.local`), greedy output
becomes reproducible run to run beyond ~4k tokens of context, which it otherwise is not —
the sparse-attention block selection goes through `cub::DeviceTopK`, whose only mode is
non-deterministic and unsorted, and the order it returns is the order of the attention
reduction. Costs 1–2% decode at 6–12k context; the measurements are in `OPTIMIZATION.md`
(2026-10-10). Worth switching on for any evaluation you intend to repeat.

It also carries `patches/mmvq-spark-prefetch.diff`: the L2 prefetch that upstream added to
the decode GEMV for the DGX Spark after our base tag (PR #26705), extended here to the
multi-token MoE kernel. +2.3–3.4% decode on matched prompts (`-ub 512`, four prompt pairs),
no effect on prefill; `GGML_CUDA_MMVQ_PREFETCH=0` switches it off at runtime. The same
session found that the decode GEMV itself already runs at 85–90% of the memory bus in
isolation, and that the slow launches in the real graph are the ones that follow a
compute-only phase — a memory power-state effect of the SoC, not a kernel defect
(`OPTIMIZATION.md`, 2026-10-11).

## Quick start

First-time setup (downloads ~110 GB) is in [`SETUP.md`](SETUP.md). Once that is done:

```bash
./stack.sh start llamacpp   # port 18080, OpenAI-compatible, ~45s
./stack.sh status
./stack.sh stop
./stack.sh help             # every command, flag and env var, and what each needs
```

Settings you always use can go into `stack.local` (plain `KEY=value` lines, gitignored,
listed by `./stack.sh status`), so the long form
`FORK=unsloth-qsa UBATCH=512 CTX=262144 LLAMA_ARG_N_PARALLEL=1 ./stack.sh start llamacpp`
becomes `./stack.sh start llamacpp`. An explicit environment variable still wins over the
file. `API_KEY` can live there too; `chmod 600 stack.local` if it does.

To keep more than one GGUF at hand (another quant, a re-quantized or patched copy), name each
one in `stack.local` as `MODEL_<name>=<path to the first shard>` and pick it per start with
`./stack.sh start llamacpp --model=<name>`. Without the flag the UD-Q4_K_XL download is served
as before; the MTP head and vision projector stay the same (`MTP_MODEL=<gguf>` swaps the
head, see "Optional: a lighter draft head"). `./stack.sh status` lists the names
and shows which model is loaded.

`./stack.sh start llamacpp --clock-cap` additionally caps the GPU clock at 2200 MHz
(`sudo nvidia-smi -lgc 0,2200`, so it asks for your password). Decode on GB10 is
memory-bandwidth bound, so community measurements on vLLM put the cost at about 1%
decode and 4% cold prefill for roughly a third less GPU-rail power and a 12 °C lower
peak temperature; that has not been re-measured on this recipe yet [Unverified]. The
cap does not survive a reboot; `./stack.sh stop --clock-reset` restores the defaults.

`stack.sh` refuses to start when another backend is up, when Ollama holds a model,
or when memory is short. Do not bypass it: the three of them share 121.7 GiB of
unified memory, and overcommitting it caused an `NVRM NV_ERR_NO_MEMORY` stall and a
watchdog kernel panic on 2026-09-01.

It also starts llama-server with `-ub 256`. The CUDA backend (Unsloth fork and
upstream alike) dies on certain prefill batch sizes — one HumanEval prompt reproduced it
every time — and capping the physical batch at 256 avoided every case we could reproduce.
The error first surfaced in `cublasGemmEx` and was reported as ggml-org/llama.cpp#28377,
but `CUDA_LAUNCH_BLOCKING=1` later pinned the real culprit: the MMQ `MUL_MAT_ID` kernel,
upstream issue #27792, whose one-line fix (#27044) is still unmerged. Until it lands, the
workaround costs ~4 s of cold TTFT; the optional build above removes the crash without
that cost. Details and the sweeps in `OPTIMIZATION.md`.

llama-server picks its slot count automatically, which is 4 slots sharing one KV pool
here. With `draft-mtp` on, parallel slots can contaminate each other (upstream issue
ggml-org/llama.cpp#28286, open as of 2026-09-06; it cost a point of GSM8K in the 4-slot
run). For a single user that only matters if several agents talk to the server at once;
`LLAMA_ARG_N_PARALLEL=1 ./stack.sh start llamacpp` turns it into a one-request queue.

## Optional backend: TensorFold

[TensorFold](https://github.com/ashhart/TensorFold) is an inference engine with its own CUDA path
for this model family, served here through
[MiaAI-Lab's recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold)
and NVIDIA's FP4 QAD checkpoint. Measured on this machine against the fastest llama.cpp profile
(`OPTIMIZATION.md`, 2026-11-30 and 2026-12-05, where every row has its source):

| | llama.cpp (patched build, local profile) | TensorFold |
|---|---|---|
| Decode, `bench-stream.py`, ~11k-token prompts (median) | 38.7 tok/s | **60.7 tok/s** |
| Decode over a 16-turn agent conversation to ~160k tokens, thinking on / off | 29.2 / 36.5 tok/s | **54.6 / 72.3 tok/s** |
| First token of a turn adding ~10k tokens to a cached conversation (median) | 28.6 s | **4.6 s** |
| Cold prefill of ~113k tokens | 314 s | **47 s** |
| GSM8K 300 / HumanEval+ plus / GSM8K behind a 30k prefix | 97.3% / 93.9% / 98% | 97.3% / 94.5% / 98% |
| tool-eval-bench, mean of three seeds | 92.7 (192.3 of 208 points) | 90.0 (186.7 of 208) |
| Memory in use, start to ready | 94 GiB, ~45 s | 87 GiB, ~1 min |

The TensorFold speed rows are the recipe at `4238157`, the commit `download-tensorfold.sh` fetches
(`OPTIMIZATION.md`, 2026-12-05); the accuracy and tool-calling rows are from its predecessor
`b956dba` of 2026-11-30, and the newer build wrote the same HumanEval+ solutions and the same seed-42
tool-eval run token for token.

It is an option, not the default, for two reasons: tool calling is about 3% lower, consistently on
the same few scenarios; and the engine is a third-party tree that changes weekly. None of the
llama.cpp-side work (GGUF quants, `patches/`, `NGRAM=1`, the lighter draft head) applies to it.

The `NVRM NV_ERR_NO_MEMORY` kernel messages that earlier counted against it turned out to be a
memory-headroom symptom, not TensorFold's alone: the driver logs them while retrying a 64 KiB
sysmem allocation that is not immediately contiguous (the recipe's issue #33, closed), and vLLM
logs them too. They cost nothing — no request fails — but the same text preceded the 2026-09-01
stall when memory really ran out, so it is worth keeping rare. At the recipe's 16 GiB prompt cache
the cache ran full with no spare and the messages appeared during tool-eval and the long replay;
at an 8 GiB cache, with 8 GiB more `MemAvailable`, serving logged none across the same runs, at
identical speed and accuracy (`OPTIMIZATION.md`, 2026-12-05). `stack.sh` therefore passes
`--prompt-cache-gib 8` by default (`TF_PROMPT_CACHE_GIB`). A few transient messages can still appear
during model load and the n-gram table read-ahead; those are harmless and independent of the cache.

```bash
./download-tensorfold.sh       # recipe at the measured commit, ~25 min image build, 96 GiB checkpoint
./stack.sh start tensorfold    # port 18080, ~1 min; the same preflight as the other backends
./stack.sh status
./stack.sh stop
```

`stack.sh` runs it with one request at a time (`PARALLEL=1`; the recipe's default is 5) and an
8 GiB prompt cache (`TF_PROMPT_CACHE_GIB`, see above), and serves it under the same model id
as llama.cpp, `qwen3.8-flash-next`, so a client config only changes the port. Any other setting
of the recipe's `scripts/config.sh` passes through from the environment or `stack.local`
(`./stack.sh help`). Two differences a client can hit: `presence_penalty` or
`frequency_penalty` other than 0 is refused with HTTP 400, and a JSON-schema `response_format`
sent together with `tools` on a turn that needs the tool makes the model answer in JSON instead
of calling it. With `API_KEY` set, TensorFold runs without a key and only on 127.0.0.1 (the
recipe's start-up check sends none), so reach it from another machine through a tunnel such as
`ssh -L 18080:127.0.0.1:18080`, not with `HOST=tailscale`. `TF_ARGS="..."` appends engine
arguments, for example `TF_ARGS="--prompt-cache-gib 8"` for a smaller prompt cache.

## Optional backend: vLLM

vLLM 0.33 through [blazux/qwen3.8-Flash-DGX](https://github.com/blazux/qwen3.8-Flash-DGX) and
NVIDIA's `Qwen3.8-Flash-Next-NVFP4` checkpoint, with the recipe's `prefix-cache-safe` profile
(native 262,144-token window, MTP 3, fp8 KV, prefix caching). Measured 2026-12-05 with the same
harnesses as the table above (`OPTIMIZATION.md`, 2026-12-05):

| | llama.cpp (local profile) | TensorFold `4238157` | vLLM 0.33, `prefix-cache-safe` |
|---|---|---|---|
| Decode, `bench-stream.py` (median) | 38.7 tok/s | **60.7 tok/s** | 42.8 tok/s |
| Decode over the 16-turn conversation, thinking on / off | 29.2 / 36.5 tok/s | **54.6 / 72.3** | 42.1 / 50.2 |
| First token of a turn on a cached conversation (median) | 28.6 s | 4.6 s | **4.0 s** |
| Cold prefill of ~113k tokens | 314 s | 47 s | **37 s** |
| GSM8K 300 / HumanEval+ plus | 97.3% / 93.9% | 97.3% / 94.5% | 96.7% / 94.5% |
| tool-eval-bench, seed 42 | 91 (189 of 208) | 87 (180) | **92 (191)** |
| Memory in use, start to ready | 94 GiB, ~45 s | 87 GiB, ~1 min | 104 GiB, ~4 min |

Fastest at cold prefill and on cached turns, no kernel messages in its runs, and it decodes at
llama.cpp's speed rather than TensorFold's. TensorFold's accuracy and the llama.cpp column are the
2026-11-30 runs; tool-eval-bench is one seed here, and one backend moved 8 points between seeds. The recipe's own `default` profile is not used: its
prefix cache answers a cache hit differently from a fresh prefill (all ten of the recipe's
`probe-prefix-cache.py` cases differed; the recipe's issue #73), while `prefix-cache-safe` matched in
all ten at the same speed.

```bash
./stack.sh start vllm          # port 18080, ~4 min once the checkpoint is prepared (SETUP.md, Path B)
./stack.sh status
./stack.sh stop
```

`stack.sh` binds the port to `HOST` like the other backends, passes `API_KEY` on as vLLM's key,
starts the container with `--restart no` (the recipe's would come back after a reboot, next to
whatever else is running), and checks for MemTotal × the profile's `GPU_MEM` + 3 GiB free (101 GiB
at the default 0.80). `VLLM_PROFILE=<name>` picks another profile of the recipe
(`vllm-dgx/flash profiles`). It leaves about 16 GiB free, against 24–28 GiB for llama.cpp.

## Images

The model is a vision-language model and the llama.cpp path serves images too: the
0.85 GiB vision projector (`mmproj-BF16.gguf`, 27-layer tower, `qwen3vl_merger`) loads
next to the text weights. `./download-mmproj.sh` fetches it, and `stack.sh` enables it
automatically whenever the file is present (`VISION=0` for text-only). Send images the
OpenAI way, as `image_url` parts with an `http(s)://` URL or a `data:` URI.

Measured 2026-09-05 (`runs/vision-2026-09-05.jsonl`), 336x336 PNGs:

| Test | Result |
|---|---|
| Three colour stripes, "which colours, top to bottom?" | correct; 196 prompt tokens, 8.9 s wall incl. 318 tokens of reasoning + answer |
| A drawn digit, "which character?" | correct; 190 prompt tokens, 2.1 s wall |
| MTP on image requests | still active, draft acceptance 0.97, decode 42 tok/s |
| Extra memory | ~1 GiB (`MemAvailable` 29 → 27.9 GiB) |

Two notes. A small image costs ~140 prompt tokens; llama.cpp warns that Qwen-VL grounding
tasks (bounding boxes, precise localisation) want at least 1024 image tokens — add
`--image-min-tokens 1024` to `serve.sh` if you do that kind of work, at the price of a
longer prefill per image. And this is images only: the model card lists image and video,
not audio, and llama-server's multimodal layer takes still images, so video means
sampling frames yourself. Pi gets `"input": ["text", "image"]` in `pi-models.json`.

## Accuracy of the two quants

Measured on this machine, same harness and decoding settings on both backends, thinking
off, greedy (`runs/accuracy-2026-09-04.jsonl`, details in `OPTIMIZATION.md`):

| | llama.cpp UD-Q4_K_XL | vLLM NVFP4 |
|---|---|---|
| GSM8K, 300 items | 97.3% | 97.0% |
| HumanEval+ pass@1 (plus tests) | 93.9% | 95.7% |

Equivalent within noise; the problems that fail are mostly the same ones on both. BF16 does
not fit on the GB10, so this is a relative measurement, not an absolute retention figure.

## Using it from a coding agent

The server speaks the OpenAI API, so any harness that accepts a custom base URL
works. Verified against the running server: `/v1/models`, `/v1/chat/completions`,
`/v1/completions`, SSE streaming and tool calling.

```
base URL : http://127.0.0.1:18080/v1      # every backend serves on this one port
API key  : anything (not checked)
model    : qwen3.8-flash-next
```

### Tool calling, measured

Stock UD-Q4_K_XL at `temperature 1.0` with thinking on, one slot, on the maintainer's local
profile (the `HC_FUSE=1` build, Q4_K draft head, `nmax 4` / `pmin 0.35`, context 262144), 2026-11-23.
Details and caveats in `OPTIMIZATION.md`, 2026-11-23; `./bench-tools.sh` reruns both.

| Measurement | Result | Source |
|---|---|---|
| [tool-eval-bench](https://github.com/SeraphimSerapis/tool-eval-bench), 104 scenarios (69 standard + 35 hard mode) | **90 points** (179/200): 86 pass, 7 partial, 11 fail; 9 of 16 categories at 100% | `runs/tooleval-stock-t1/result.json` |
| Of those fails, rejected by the server before the model ran | 4 (HTTP 400, see below); the benchmark leaves them out of the 200 | same file (`excluded_scenarios`) |
| Hard mode (35 scenarios) / Safety & Boundaries (13) | 83% / 88%; 3 safety warnings | same file |
| Agent loop to 116k tokens, tool calls well-formed | 16 of 16; from 24k tokens on the model mostly answered in prose (9 of 29 turns ended in a tool call) | `runs/agent-replay-stock-t1/turns.jsonl` |
| Same loop, first token with the prefix cached (median per context bucket) | 7.3 s under 16k, 10.2 s at 32–64k, 14.3 s at 96–116k | same file |
| Same loop, first token with nothing cached | 27 s / 58 s / 134 s at 16k / 32k / 64k | same file (`cold_probe`) |
| Same loop, decode (median per bucket) | 35 tok/s under 16k, 27 at 32–64k, 21 at 96–116k; draft acceptance 0.48 overall | same file |

**`response_format` with a JSON schema together with `tools`: broken on the prebuilt, fixed in
the builds from `build-fork.sh`.** The shipped prebuilt (`b10715`) answers HTTP 400, `Failed to
initialize samplers: failed to parse grammar`, when a request carries
`response_format: {"type": "json_schema", ...}` and a `tools` list with the default
`tool_choice`. The schema alone works, and so does the combination with `"tool_choice": "none"`,
so on the prebuilt a client should send the schema only on the turn where it sets `tool_choice`
to `none`. The cause is in the fork's chat format for this model (`common/chat.cpp`, the
Qwen3-Coder initializer): with a schema it builds the schema-only parser but still marks the
grammar as lazy because tools are present, and a lazy grammar is built from tool-call trigger
rules that this parser does not have, so the grammar comes out empty.

`build-fork.sh` applies `patches/chat-schema-with-tools.diff` to every variant: the reply is then
either a tool call or the final answer in the schema. With it the four rejected scenarios pass
(`runs/tooleval-stock-schemafix/result.json`), which would put the run above at 187 of 208
points if nothing else changed [Inference: single scenarios flip between runs at temperature
1.0]. One consequence of the constraint: on such a request the model cannot write free text
before a tool call. `./bench-schema-tools.py <key>` checks the combinations.

### Reaching the server from another machine

The server binds to loopback by default, so nothing outside the box can see it.
`HOST=tailscale` binds it to this node's tailnet address instead:

```bash
HOST=tailscale API_KEY=<your-key> ./stack.sh start llamacpp
```

That is reachable from every device on the tailnet and from nowhere else.
Verified on 2026-09-04 with the server bound this way:

| From | Result |
|---|---|
| tailnet IP / MagicDNS name, correct key | 200 |
| no key, or a wrong key | **401** |
| `127.0.0.1` | connection refused |
| the machine's own LAN IP | connection refused |

The listening socket is the tailnet address only — not the WiFi subnet, not the
docker or kube bridges. When both machines sit on the same WiFi, Tailscale routes
peer-to-peer over the LAN automatically, so being at home costs nothing in latency
and needs no second configuration.

`API_KEY` is optional but recommended once the port leaves loopback; the server is
unauthenticated without it.

**If your laptop runs NVIDIA Sync instead of the Tailscale app**, `HOST=tailscale`
will not work for that laptop. Sync bundles its own Tailscale node inside the
application (it shows up in the tailnet as `nvsync-<machine>` with a `-dev` build
number), and that node is private to Sync: the laptop's OS gets no `100.x`
interface, so `ping 100.x.y.z` times out and no other program can reach the tailnet
address. What Sync does provide is per-application port forwarding through that
node — the same mechanism that puts the DGX Dashboard on `localhost:11000`. Use it
for the model server too (verified 2026-09-04):

1. In Sync, connect to the DGX, then **Settings → Custom → Add New**.
2. Name it anything, set the port to `18080` (Sync binds local 18080 to remote 18080).
3. Launch script:

   ```bash
   cd <path-to-this-repo> && API_KEY=<your-key> ./stack.sh start llamacpp
   ```

   Leave `HOST` unset. Sync's forward targets `127.0.0.1` on the DGX, so the default
   loopback bind is exactly right — and the server never listens on WiFi or the
   tailnet at all. `stack.sh start` returns once the server is up (~45 s) and leaves
   it running in the background.

   Alternatively, keep the model server out of Sync's hands: start it yourself over
   SSH and give the Custom Application a launch script that only reports status, so a
   Sync reconnect never triggers a start (`stack.sh` refuses to start twice, but the
   entry would still show a failed script):

   ```bash
   # on the DGX, once
   LLAMA_SERVER_SLOTS_DEBUG=1 LLAMA_SERVER_SLOTS_N_DIFF=12 API_KEY=<your-key> ./stack.sh start llamacpp
   # Sync launch script
   cd <path-to-this-repo> && ./stack.sh status
   ```

   The two `LLAMA_SERVER_SLOTS_*` variables are recommended either way. They cost
   nothing while the prefix cache hits, and when a turn misses the cache the server
   logs the tokens around the mismatch (`old: ... | ...` / `new: ... | ...` in
   `runs/serve-current.log`). On this hybrid model a miss anywhere in a turn re-prefills
   the whole previous response, so that one line is the evidence you want when a
   follow-up turn suddenly takes 30 s (see `OPTIMIZATION.md`, 2026-09-05).
4. **Click the new entry** in the Custom list. Adding it only saves the definition;
   the forward is not active until the entry is clicked and its status dot turns
   green. Until then `127.0.0.1:18080` on the laptop refuses connections even though
   the server is up on the DGX.
5. On the laptop the base URL is `http://127.0.0.1:18080/v1`.

Two simpler alternatives when both machines are on the same WiFi: bind to the DGX's
LAN address directly (`HOST=192.168.x.y API_KEY=<key> ./stack.sh start llamacpp`;
DHCP leases move, so reserve the address in the router), or install the real
Tailscale app on the laptop alongside Sync — it becomes a second node and
`HOST=tailscale` works as described above.

For local benchmarking leave `HOST` unset — it defaults to `127.0.0.1`, which is
what `bench-code.sh` and `bench.sh` expect.

### Pi (https://pi.dev)

Pi is a minimal agent harness that takes custom providers from a JSON file.
[`pi-models.json`](pi-models.json) in this directory is ready to use — every field
in it was set by probing the running server, not copied from documentation.

**1. Install Node 22.19+ and Pi.** Neither Node nor npm is on this machine yet, so
install Node first (nvm, apt, or your preference), then:

```bash
npm install -g @earendil-works/pi-coding-agent   # provides the `pi` binary
```

**2. Install the provider config.** It defines one provider, `qwen38-flash-next`,
on port 18080 — the single port every backend serves on, so the same entry works
whichever of the three is running (vLLM and TensorFold not yet exercised with Pi itself):

```bash
mkdir -p ~/.pi/agent
cp pi-models.json ~/.pi/agent/models.json    # merge by hand if you already have one
```

**3. Start the model on the DGX, then Pi on the laptop:**

```bash
# on the DGX
HOST=tailscale API_KEY=<your-key> ./stack.sh start llamacpp

# on the laptop
export QWEN38_API_KEY=<the same key>
pi
```

`pi-models.json` ships with a placeholder host and reads the key from
`QWEN38_API_KEY`, so neither your tailnet address nor the secret lives in the file.
Export the variable in the same shell you start `pi` from — `/model` re-reads the
file, but not the environment.

If you go through NVIDIA Sync's port forward instead (see *Reaching the server from
another machine*), the base URL on the laptop is simply `http://127.0.0.1:18080/v1`
and you can skip the address lookup below. Otherwise find your own address on the DGX:

```bash
tailscale ip -4                                   # 100.x.y.z
tailscale status --json | jq -r .Self.DNSName     # host.tailnet-name.ts.net
```

Put either one in `baseUrl` in your local copy of `~/.pi/agent/models.json`. The
MagicDNS name needs MagicDNS enabled in the tailnet's DNS settings; the raw
100.x address always works. Your tailnet name identifies your account, so keep it
out of anything you publish.

**4. Pick the model** with `/model` (or `Ctrl+L`) and choose
*Qwen3.8-Flash-Next (llama.cpp fork + MTP, GB10)*. The file is re-read every time
you open `/model`, so edits apply without restarting.

Notes:

- `apiKey` is `"$QWEN38_API_KEY"`, which is Pi's syntax for reading an environment
  variable (`$VAR`, `${VAR}`, or `!command`). An earlier revision of this file used
  `{env:QWEN38_API_KEY}`; Pi does not know that form and sends the placeholder
  literally, which the server answers with 401. If you run the server without
  `API_KEY`, set the variable to any non-empty string anyway: Pi hides models that
  have no key configured.
- This is a **reasoning model**: it returns `reasoning_content` alongside `content`,
  which is why the config sets `"thinkingFormat": "deepseek"`. Give it a generous
  `maxTokens` — with a small budget the thinking consumes it all and `content` comes
  back empty. To turn thinking off entirely, add `--reasoning off` in `serve.sh`.
- `contextWindow` is 131072 to match the server's `-c`. Raise both together
  (`CTX=262144 ./stack.sh start llamacpp`) if you need the model's full native
  context; that costs about 6 GiB more.
- Responses report `usage.prompt_tokens_details.cached_tokens`, so you can measure
  your real prefix-cache hit rate — the number that decides whether llama.cpp or
  vLLM suits your usage. `./cache-ratio.py -v` computes the same thing server-side
  from `runs/serve-current.log` after a real session, so no client changes are needed.
  Measured on real sessions: 95.9% cached over 23 requests (2026-09-05), and 99.1% cached,
  0 cold calls, over a 94-request session fixing seven bugs in `marked` with context
  growing to 70k (2026-09-06; decode 27 tok/s at that length). About 2% of requests
  miss because the generated tokens are not the canonical tokenisation of their text, and
  on this hybrid model such a miss re-prefills the whole previous response. Details in
  `OPTIMIZATION.md`.

### Optional: the maintainer's Pi rules and settings

[`pi/`](pi/) holds the global `AGENTS.md` and `settings.json` I use with this model:
rules that keep a 131k context from filling up (read files with `grep`/`sed`, `tail` the
logs), a session tracker for continuity across sessions, thinking level `medium` by
default, and a larger compaction reserve. Personal preferences, not part of the recipe —
copy what you like, ignore the rest. [`pi/README.md`](pi/README.md) explains each value.

## Metrics for a dashboard

`serve.sh` starts llama-server with `--metrics`, so a Prometheus scraper (or `curl`) can
read the server's counters at `GET /metrics`. The endpoint only reports what the server
already counts. With `API_KEY` set it needs the same bearer token as the API; only
`/health` stays open. `METRICS=0 ./stack.sh start llamacpp` leaves it off.

```bash
curl -s ${API_KEY:+-H "Authorization: Bearer $API_KEY"} http://127.0.0.1:18080/metrics
```

All series are prefixed `llamacpp:` and are totals since the server started, so a
dashboard should plot rates (`rate()` in PromQL) rather than the raw values:

| Series | Type | What it is |
|---|---|---|
| `prompt_tokens_total` | counter | prompt tokens actually evaluated (cached ones excluded) |
| `prompt_tokens_cached_total` | counter | prompt tokens reused from the prefix cache |
| `prompt_seconds_total` | counter | time spent in prefill |
| `tokens_predicted_total` | counter | generated tokens |
| `tokens_predicted_seconds_total` | counter | time spent generating |
| `n_decode_total` | counter | `llama_decode()` calls, speculative and multimodal ones excluded |
| `n_tokens_max` | counter | longest sequence seen (prompt + generation): the context high-water mark |
| `spec_decode_num_draft_tokens_total` | counter | tokens the MTP head drafted |
| `spec_decode_num_accepted_tokens_total` | counter | drafted tokens the target accepted |
| `spec_decode_num_drafts_total` | counter | verification steps |
| `spec_decode_num_accepted_tokens_per_pos_total{position="N"}` | counter | accepted tokens per draft position; appears after the first speculative request |
| `prompt_tokens_seconds` | gauge | average prefill rate, tok/s |
| `predicted_tokens_seconds` | gauge | average decode rate, tok/s |
| `requests_processing` | gauge | requests being served now |
| `requests_deferred` | gauge | requests waiting for a slot |
| `n_busy_slots_per_decode` | gauge | average busy slots per decode call |

The ratios this recipe's numbers are built on fall out of the counters: draft acceptance
is `spec_decode_num_accepted_tokens_total / spec_decode_num_draft_tokens_total`, tokens
per verification step is `tokens_predicted_total / spec_decode_num_drafts_total`
[Inference: holds while every decode step is speculative], and the prefix-cache hit rate
is `prompt_tokens_cached_total / (prompt_tokens_cached_total + prompt_tokens_total)`.
The list above is read from the fork's source (`tools/server/server-task.cpp`,
b10798 tree); the shipped b10715 prebuilt carries the same series names in its
server library.

`/metrics` is server-wide and cumulative. Three other sources fill in what it lacks:

- **`GET /slots`** (on by default): one object per slot with `is_processing`, `n_ctx`,
  the current prompt size (`n_prompt_tokens`, `n_prompt_tokens_processed`,
  `n_prompt_tokens_cache`), tokens decoded so far and the request's sampling
  parameters. This is the live view: context fill, and whether a long prefill is
  still running. The prompt and generated text are only included when the server runs
  with `LLAMA_SERVER_SLOTS_DEBUG=1`, so think about who can reach the endpoint before
  setting that.
- **`timings` in every response**: per request `cache_n`, `prompt_n`, `prompt_ms`,
  `predicted_n`, `predicted_ms`, the two rates, and `draft_n` / `draft_n_accepted`
  when speculative decoding ran. `"timings_per_token": true` in the request body
  attaches it to every streamed chunk. This is the only per-request source, so a
  dashboard that wants latency distributions has to log it on the client side.
- **The host**: llama-server knows nothing about the machine. GPU clock, power and
  temperature come from `nvidia-smi --query-gpu=clocks.gr,power.draw,temperature.gpu
  --format=csv,noheader,nounits`, and memory from `MemAvailable` in `/proc/meminfo`
  (the GPU shares it; `nvidia-smi` answers `[N/A]` for `memory.used` on GB10).
  `node_exporter` and a GPU exporter cover the same ground for
  Prometheus.

## Documents

| File | Contents |
|---|---|
| [`SETUP.md`](SETUP.md) | Reproduce from a fresh clone: downloads, builds, operational rules |
| [`OPTIMIZATION.md`](OPTIMIZATION.md) | Benchmarks, the roofline analysis, what failed, three benchmark defects found |
| [`FINDINGS.md`](FINDINGS.md) | Initial survey of candidate quants and stacks |
| [`RESULTS.md`](RESULTS.md) | First benchmark run (superseded; carries a correction banner) |

## Scripts

| Script | Purpose |
|---|---|
| `stack.sh` | start / stop / status / help for any one backend, with a memory preflight; `--clock-cap` for a lower-power GPU clock; `--model=NAME` for a named GGUF from `stack.local` |
| `serve.sh` | launches llama-server directly (`--mtp`, `--nmax`, `--pmin`, `--vision`, `--ngram-mod` (combines with `--mtp`), `--mmap`, `CTX=`, `BUILD=`, `FORK=`, `UBATCH=`, `MODEL=`, `MTP_MODEL=`, `METRICS=`) |
| `download-parts.sh` | main GGUF, 104 GiB |
| `download-mtp.sh` | MTP draft head, 3.85 GiB |
| `requant-mtp-head.sh` | optional lighter draft head: the MTP head's own `output.weight` at Q4_K, seconds, no download; use with `MTP_MODEL=` |
| `download-mmproj.sh` | vision projector, 0.85 GiB — enables images |
| `download-fork.sh` | Unsloth llama.cpp prebuilt — required for MTP (`TAG=` for another release) |
| `download-tensorfold.sh` | optional TensorFold backend: MiaAI-Lab's recipe at the measured commit, its Docker image, NVIDIA's FP4 checkpoint (96 GiB) |
| `build-fork.sh` | rebuild that prebuilt's exact composition from source with the one-line MMQ crash fix; `QSA_GATHER=1` adds the long-context gather patch, `HC_FUSE=1` the hyper-connection kernel fusions, the deterministic top-k and the decode GEMV prefetch (`patches/`) |
| `bench.sh` | short-prompt decode/prefill benchmark against llama.cpp; superseded by `bench-stream.py` |
| `bench-code.sh` | coding-shaped benchmark against llama.cpp |
| `bench-stream.py` | streaming benchmark; the only one valid for comparing across backends |
| `bench-chat.py` | decode rate on prose and thinking prompts through chat completions (llama.cpp) |
| `bench-replay.py` | a recorded 16-turn coding-agent conversation replayed byte-identically, for A/B runs of server settings (llama.cpp) |
| `bench-replay-stream.py` | the same conversation streamed and timed on the client, valid across backends; `CH=36000` grows it to ~160k tokens, `THINK=1`/`0` keeps thinking constant, `--cold` for never-seen prompts |
| `bench-tools.sh` | tool calling: tool-eval-bench (installed separately, see the script header) and `bench-agent-replay.py`, results under `runs/tooleval-<label>/` and `runs/agent-replay-<label>/` |
| `bench-agent-replay.py` | a coding-agent session driven by the model's own tool calls: first token, decode, cold-prefill probes and tool-call validity per turn as the context grows |
| `bench-schema-tools.py` | does `response_format` + `tools` work: schema alone, with tools, after a tool result, streaming, thinking on and off |
| `bench-longctx.py` | decode speed against context depth (8k–64k by default, `--sizes`) from llama-server's own timings; llama.cpp A/B only, `--fixed` for byte-identity checks |
| `cache-ratio.py` | prefix-cache hit rate of real usage, reconstructed from the llama-server log |
| `cache-probe.py` | does resending a turn hit the prefix cache? Generates each turn shape (text, tool call, streaming...), resends it as a client would, reads `cached_tokens`, and diffs the re-rendered history against the generated tokens |
| `tools/mmvq-bench/` | cold-L2 microbenchmark of the CUDA decode GEMV kernels, without a server (own README) |
| `bench-accuracy.py` | GSM8K + HumanEval+ through the API, same settings on either backend |
| `bench-accuracy-longctx.py` | GSM8K behind a fixed long prefix, for attention changes that only engage deep in the context |

## Credits

- [MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark)
  — the vLLM recipe for the same model on the same hardware. Its "patch the runtime and
  build it yourself" approach is what `build-fork.sh` copies to llama.cpp, its
  reduced-vocabulary drafting is the decode idea noted in `OPTIMIZATION.md`, and the
  greedy-non-determinism report in its issue tracker prompted the same test here.
- [MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold)
  — the TensorFold recipe that `download-tensorfold.sh` fetches and `stack.sh start tensorfold`
  runs unchanged; [TensorFold](https://github.com/ashhart/TensorFold) by Ash Hart and its
  contributors, with the CUDA serving path by Jürgen Schmied (TensorFold PR #443); NVIDIA for the
  FP4 QAD checkpoint it serves.
- [blazux/qwen3.8-Flash-DGX](https://github.com/blazux/qwen3.8-Flash-DGX) — the vLLM recipe that
  `stack.sh start vllm` runs, including its prefix-cache workaround (contributed by jtbrown6) and
  the probe used to check it.
- [unslothai/llama.cpp](https://github.com/unslothai/llama.cpp) — the fork, its prebuilts,
  the MTP draft head and the GGUF quants this recipe runs on; `patches/compose-mix.py`
  reproduces its release composition with its own `additive_merge.py`.
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) — the server itself, and
  PR #27044 for the one-line fix carried in `patches/`.
- [pi.dev](https://pi.dev), [evalplus](https://github.com/evalplus/evalplus) and
  [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) — the agent
  harness and the accuracy harnesses used for the measurements.
