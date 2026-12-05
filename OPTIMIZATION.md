# Optimal recipe for Qwen3.8-Flash-Next on DGX Spark GB10

> Follow-up research 2026-09-02. Supersedes part of the conclusions in `RESULTS.md` (see "Correction" below).
> All tensor size numbers in this document are parsed directly from the local GGUF
> (`models/UD-Q4_K_XL/*.gguf`), not from the model card.

> ## ⚠️ EXECUTION RESULTS 2026-09-03 — several claims below are REFUTED
>
> The plan in this document has been executed through step 5. In short: **not a single
> path produced a speedup.** Details in the "Execution results" section
> below. What has to be read with a correction:
>
> - **"+3-10% from the build update"** → actually **+0.4%** (within noise). The
>   +24.7% figure I reported at one point is an artefact of the benchmark method, not a speedup.
> - **"MTP available as a 2.60 GB sidecar"** → true that the file exists, **false**
>   that upstream can use it. Both variants are rejected by `llama.cpp` 0ba6499.
> - **"Projected 31-39 tok/s"** → not proven and currently blocked.
> - **"origin/master already wires MTP into qwen4exp"** → the graph is there, but
>   the loader for a separate draft head is not. Grepping 35 nextn/mtp references is not enough
>   as evidence; it should have been tested, not inferred.
> - The correct **roofline efficiency**: **57%** (23.71 / 41.4), not 51% or 66%.

## TL;DR

1. **MTP turns out to be AVAILABLE for the model we already have.** The old conclusion ("MTP failed, we have to swap GGUFs, another big download") is **wrong**. Unsloth released the MTP head as a **separate 2.60 GB sidecar file** that is attached alongside our current UD-Q4_K_XL — no need to re-download 104 GB.
2. **Our llama.cpp is 40 commits behind**, and `origin/master` **already** wires MTP into the `qwen4exp` architecture. When we tested on 2026-09-01, that support genuinely was not in our build. A `git pull` + rebuild is enough.
3. **Our decode is already memory-bandwidth bound, not misconfigured.** Our efficiency is 51–53% of roofline — the same as other publicly reported GB10 systems. That means there is no "magic flag" left; the only way to gain significantly is to **reduce bytes per token** (a smaller quant) or **raise tokens per byte** (speculative decoding).
4. **Recommendation: a combined recipe** — UD-Q4_K_XL (what we already have) + MTP sidecar + `-lm mmap` + latest llama.cpp. Projected **31–39 tok/s** `[estimate]` with retention still 92.3%, resident down from ~104 → **~77 GiB**.

---

## 1. The physical limit: where we actually stand

### Model anatomy (parsed directly from the local GGUF)

| Tensor group | GiB | % of file | Read per token? |
|---|---|---|---|
| MoE experts (`*_exps`) | 71.73 | 69.2% | **No** — only 10 of 512 experts |
| PLE (`per_layer_token_embd`) | 26.82 | 25.9% | No — just a row lookup |
| attn / ssm / norm | 3.86 | 3.7% | **Yes, in full** |
| `token_embd` + `output` | 1.26 | 1.2% | Partly (`output` in full) |
| **TOTAL** | **103.68** | | |

Validation: tensor total 103.68 GiB = file size on disk 103.69 GiB. PLE measures **4.500 bits/element** for 51.2 billion elements — matching the "26.82 GB lookup table" figure that circulates in llama.cpp discussions.

### Decode roofline

Bytes that must be read per token = full attn/ssm + 10/512 experts + output head:

```
attn/ssm/norm (full)      3.86 GiB   63%
active experts (10/512)   1.40 GiB   23%
output head               0.63 GiB   10%
--------------------------------------------
per token                 5.90 GiB = 6.34 GB
```

GB10 = 273 GB/s → **roofline ≈ 43 tok/s**.

| Configuration | Size | Measured | % of roofline |
|---|---|---|---|
| UD-Q4_K_XL — ours, 2026-09-01 | 103.69 GiB | 21.8 tok/s | **51%** |
| UD-Q4_K_XL — NVIDIA forum | 103.69 GiB | 25.0 tok/s | 58% |
| UD-IQ1_S — kubesimplify (tg128) | 67.55 GiB | 34.5 tok/s | 54% |

**This is the most important finding of this research.** Two different quants, on the same hardware, land at almost identical bandwidth efficiency (51–54%). The speed ratio 34.5/21.8 = 1.58 is almost exactly the size ratio 103.69/67.55 = 1.54.

Meaning: **our setup is not misconfigured.** The 34.5 tok/s figure going around is not a "better recipe", it is simply a **much smaller and much more damaged quant** (IQ1_S = 3.28 bpw effective). Stop looking for a missing flag — look for ways to reduce bytes/token or raise tokens/byte.

---

## 2. Correction to `RESULTS.md`

`RESULTS.md` states: *"MTP FAILED — the Unsloth GGUF has no MTP/nextn head... To really get MTP: you have to switch to an MTP-bearing GGUF, a different quant, another big download."*

**The first part is right, the conclusion is wrong.** What is actually true:

- The main model indeed has no `nextn` tensors (grep = 0 tensors — still true today).
- But the Flash-Next MTP head is **a whole qwen4exp block (4B params)** that can stand as a **separate draft file** and be attached with `-md`. Not something that has to be fused into the target GGUF.
- Unsloth has already released it in `unsloth/Qwen3.8-Flash-Next-GGUF` under the `MTP/` directory:

  | File | Size | Draft acceptance |
  |---|---|---|
  | `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | 2.60 GB | 66.1% |
  | `mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf` | 1.78 GB | 64.4% |
  | `mtp-Qwen3.8-Flash-Next-shared-BF16.gguf` | 4.87 GB | 66.5% |

- There is also a third-party route, `dzannotti/Qwen3.8-Flash-Next-MTP-GGUF` (2.5 GB Q4_K_M), explicitly **"tested with unsloth's UD-Q4_K_XL and UD-IQ4_XS"** — exactly our files.

**Why it failed back then:** our build `5d4a3be` (2026-08-31) did not yet have the MTP graph for `qwen4exp`. Checked today: in our commit, the `LLM_ARCH_QWEN4EXP` case has **0** nextn/mtp references; in `origin/master` today there are **35**. The error was correct, but its cause was the llama.cpp version, not the absence of an MTP head.

---

## 3. What we are behind on in llama.cpp (40 commits)

Relevant commits between `5d4a3be` and `origin/master`:

| Commit | Content | Impact |
|---|---|---|
| `0eadefe` | `qwen4exp: support recurrent state rollback` (#28123) | **MTP prerequisite** — SSM state rollback when a draft is rejected |
| `36b1015` | `qwen4exp: fix seq_cp, block position keying, cuda abort` (#27941) | Stability |
| `09412af` | `qwen4exp: sum the indexer heads by slices` (#28023) | Indexer perf |
| `3466812` | `cuda: fuse MoE weighted expert reduction` (#25952) | **Faster MoE decode** |
| `e4b9af0` | `CUDA: XOR swizzle flash attn K,V smem fp16 tiles` (#25635) | Faster flash-attention |

The last two give a direct speedup with no MTP at all `[estimate]` +3–10%.

---

## 4. Ranking the options

### ⭐ A+. UD-Q4_K_XL (existing) + MTP sidecar + mmap — **recommended**

```bash
llama-server \
  -m models/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  -md models/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf -ngld 999 \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.75 \
  -ngl 999 -lm mmap -ot "per_layer_token_embd.weight=CPU" \
  -fa on --cache-type-k q8_0 --cache-type-v q8_0 -c 32768
```

- Download: **2.60 GB** only. The existing 104 GB model is used as-is.
- Retention stays **92.3%** — MTP is *lossless*: wrong drafts are rejected, output is identical to non-spec.
- Projected **31–39 tok/s** `[estimate]`, basis: Strix Halo (unified memory, similar bandwidth class) 20.3 → 35.8 tok/s (+76%) on code; M3 Max 27.4 → 38.8 (+42%). Prose will be at the low end, code at the high end.
- `-lm mmap` puts the 26.82 GiB PLE in **page cache** (reclaimable) instead of resident → resident ~**77 GiB**.

### A. UD-Q4_K_XL as-is (status quo)
21.8 tok/s, 92.3%, resident ~104 GiB. The proven safe point.

### B. blazux NVFP4 + vLLM
Resident ~76 GiB, decode 26 tok/s (NVFP4) / **31 tok/s** (hybrid fp8 side-layer), **prefill 1,500–2,000 tok/s** — 20–40× our prefill. A docker + patched-vLLM stack, not llama.cpp.
- This is the outright winner **if prompts are long** (agentic, RAG, codebase). Our ~50–800 tok/s prefill is the biggest weakness of option A, and MTP **does not improve prefill at all**.

### C. UD-IQ4_XS + MTP
93.7 GiB, retention 89.6%, per-token ~5.3 GiB → baseline ~24 tok/s, with MTP ~34–43 `[estimate]`. Trades 2.7 points of retention for ~10% speed. Less attractive than A+.

### D. UD-IQ1_S
34.5 tok/s but 3.28 bpw — retention far below the 90% target. Only for draft/experiments.

---

## 5. Can we build our own recipe? Yes — and the analysis points in the opposite direction from intuition

Per-token traffic breakdown, by tensor family (excluding experts & PLE):

| Tensor family | GiB | % of traffic per token |
|---|---|---|
| `attn_qkv.weight` | 0.934 | 15.2% |
| `output.weight` | 0.629 | 10.2% |
| `attn_gate.weight` | 0.560 | 9.1% |
| `ssm_out.weight` | 0.560 | 9.1% |
| `attn_q.weight` | 0.374 | 6.1% |
| `ffn_gate_inp.weight` (router) | 0.234 | 3.8% |
| `attn_output.weight` | 0.187 | 3.0% |
| `hc_*` (hyper-connections) ×4 | 0.624 | 10.2% |

**The usable insight:** the conventional quant rule — "keep attention at high precision, squeeze the experts" — is **inverted for decode speed on this model**:

- Experts = **69% of the file** but only **23% of traffic/token**. Squeezing experts Q4→Q3 cuts ~18 GiB off the file but decode only +6% `[estimate]`, at a quality cost that spreads across every domain.
- attn/ssm = **3.7% of the file** but **63% of traffic/token**. Dropping the top 4 families (`attn_qkv`, `attn_gate`, `ssm_out`, `attn_q` = 2.43 GiB = 41% of traffic) from ~5 bpw to 4 bpw cuts ~0.49 GiB/token → **+9% decode** with the file size almost unchanged.

So a custom quant recipe for this hardware would take the shape: **leave experts as high as possible (quality is cheap there), squeeze the per-token tensors**. This is the opposite of the Baekpica recipe, which raises the precision of edge layers.

**But:** the maximum result is only ~+10–15%, while MTP gives +40–76% with no quality sacrifice at all. And rolling our own quant needs either a Q8_0 188 GB or BF16 355 GB source (big download → must confirm first) plus hours of imatrix runs.

**Conclusion: do MTP first. A custom quant only makes sense if it is still too slow after MTP**, and it is better aimed at saving *memory* (so it fits alongside Ollama) than at speed.

---

## 6. Staged execution plan

| # | Step | Cost | Expectation | Risk |
|---|---|---|---|---|
| 1 | `git pull` llama.cpp + CUDA rebuild | ~15 min | +3–10%, unlocks MTP | Low — separate build, old binary kept |
| 2 | Re-bench the baseline with the new build | ~10 min | A clean comparison number | — |
| 3 | Test `--spec-type ngram-mod` (**never tried** — yesterday we used `ngram-cache`) | ~10 min | Free; sparkrun reports up to ~45 tok/s on copy-heavy work | — |
| 4 | Download the Q8_0 MTP head (2.60 GB) | ~5 min | — | — |
| 5 | Bench MTP `n-max` 2 vs 3, prose vs code | ~20 min | **31–39 tok/s** | Medium — spec can regress on certain backends |
| 6 | Add `-lm mmap`, measure resident | ~10 min | ~104 → ~77 GiB | Low |
| 7 | *(optional)* blazux vLLM stack if prefill becomes the problem | ~2 hours + docker | prefill 20–40× | High — custom stack |

Total for steps 1–6: **± 1 hour**, 2.6 GB download. Below the "ask first" threshold (>30 min of processing / >10 GB download) except for step 7.

### Memory note — relevant to the 2026-09-01 incident

`-lm mmap` is not only about saving. The 26.82 GiB PLE in page cache is **reclaimable**: when memory gets tight, the kernel drops the page cache and the model slows down. Without mmap that allocation is resident and running out of memory ends in `NVRM NV_ERR_NO_MEMORY` → stall → watchdog panic, exactly what happened on 2026-09-01.

**`-lm mmap` changes the failure mode from a kernel panic to merely slow.** That alone is reason enough to use it, regardless of the resident numbers.

Even so, resident ~77 GiB + KV is still not comfortable alongside the current Ollama load (~36.5 GiB): 77 + 36.5 = 113.5 of 121.7 GiB, and the PLE page cache would be evicted continuously → decode collapses. Decision #4 (stop Ollama before serving) still stands.

## 7. Not yet verified

- The Unsloth MTP speedup figure (1.67×, "83.2 → 138.8 tok/s") is clearly **not** from a GB10 — the hardware is not stated `[Unverified]`. The only thing transferable to our case is the **acceptance rate ~66%**.
- The 31–39 tok/s projection is derived from Strix Halo & M3 Max (both unified memory) `[estimate]`. PR #27836 notes that CUDA unified memory gets "similar gains", but I found no GB10-specific numbers.
- `--spec-type ngram-mod` we have never measured at all.
- NVFP4 accuracy retention (option B): **measured ourselves 2026-09-04**, on par with UD-Q4_K_XL
  on GSM8K and HumanEval+ — see the "Accuracy retention: measured" section below. The RadixArk
  model card reports GSM8K 97.27 vs BF16 97.12–97.50 (vendor-reported).
- There is no DFlash/DSpark draft head for Flash-Next (the ones circulating are only for Qwen3.8-27B) — that route is closed for now.

## Sources

- https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/blob/main/MTP/README.md
- https://huggingface.co/dzannotti/Qwen3.8-Flash-Next-MTP-GGUF
- https://github.com/ggml-org/llama.cpp/pull/27836 · https://github.com/ggml-org/llama.cpp/discussions/27864
- https://github.com/styles01/sparkrun-recipes/blob/main/runbooks/qwen38-flash-next-image.md
- https://blog.kubesimplify.com/running-qwen3-8-flash-next-on-dgx-spark-and-rtx-pro-6000
- https://github.com/blazux/qwen3.8-Flash-DGX
- https://forums.developer.nvidia.com/t/qwen3-8-flash-next-ud-q4-k-xl-gguf-on-dgx-spark-with-llama-cpp-gpu-experts-ple-n-gram-table-streamed-from-disk-25-tok-s-up-to-1m-context/381720
- https://www.lmsys.org/blog/2025-10-13-nvidia-dgx-spark/


---

# Execution results 2026-09-03

All numbers from `runs/bench-2026-09-03.jsonl`, 3 runs per configuration, `n_predict` 256, temperature 0.

## Methodological finding: the old benchmark overstated by 14.6%

The old `bench.sh` sent **the same prompt 3 times at temperature 0**. Because
the output was identical every run, the server could exploit slot/KV reuse — and for
speculative decoding, the n-gram cache simply copied the previous run's output.

| Method | old build | new build | + ngram-mod |
|---|---|---|---|
| A: same prompt repeated 3× | 21.80 | **27.18** | **86.05** |
| B: 5 different prompts rotated | 23.62 | **23.71** | **23.58** |

The A vs B gap on the same build: **+14.6%** without speculation, and **+263%** with
ngram-mod. `bench.sh` now rotates 5 different prompts; method A must not be used again.

## The real results (method B)

| Configuration | Median tok/s | vs baseline | Draft accepted |
|---|---|---|---|
| build 5d4a3be (old) | 23.62 | — | — |
| build 0ba6499 (63 commits newer) | 23.71 | **+0.4%** | — |
| + `--spec-type ngram-mod` | 23.58 | **-0.6%** | 0 |
| + `--spec-type draft-mtp` | — | **FAILED TO LOAD** | — |

**The llama.cpp update gives no measurable decode speedup.** `cuda: fuse MoE
weighted expert reduction` (#25952) and `XOR swizzle flash attn` (#25635) change
nothing for this model on a single-stream load.

**ngram-mod gives no gain on prose** — zero drafts accepted with varied prompts,
consistent with the `ngram-cache` result of 2026-09-01 (16% acceptance). The old conclusion that
ngram "has never been tried and might be different" is now answered: it is the same.

## MTP is blocked in upstream llama.cpp

Both Unsloth head variants are rejected by build 0ba6499:

| Variant | Size | Tensors | Error |
|---|---|---|---|
| `mtp-...-shared-Q8_0.gguf` | 2.60 GiB | 32 | `tensor 'token_embd.weight' not found` |
| `mtp-...-Q8_0.gguf` (standalone) | 3.85 GiB | 34 | `tensor 'output_hc_norm.weight' not found` |

Verified by diffing the tensor set against the target model (1224 tensors):

| Tensor | target | MTP standalone | MTP shared |
|---|---|---|---|
| `token_embd.weight` | present | present | **absent** |
| `output.weight` | present | present | **absent** |
| `output_hc_norm.weight` | present | **absent** | **absent** |

Upstream treats the draft model as a complete `qwen4exp` model and requires the full
tensor set (`LLM_TENSOR_HC_HEAD_NORM` is registered at `llama-arch.cpp:522`). The Unsloth
head is built for the `unslothai/llama.cpp` fork, which knows it is a partial head.

**Remaining paths to MTP:**
1. Build the `unslothai/llama.cpp` fork at tag `b10715-mix-86bd2d3` or newer.
2. Wait for PR #27836 to merge — still in draft status, plus it needs `crusaderky`'s
   detached-head loader commit a82a58a.
3. Add `output_hc_norm.weight` to the head GGUF ourselves (tensor patch) — untested,
   and not necessarily sufficient since there may be other required tensors.

## Memory status (measured, not estimated)

With the default `--load-mode auto` (which turns out to already be mmap):

- used with the model loaded: **83.4-84.3 GiB**, not ~104 GiB as first assumed
- page cache: ~24 GiB
- available left: ~35 GiB
- load time: **44.5 seconds** (warm)

The claim that `-lm mmap` would drop resident from 104 → 77 GiB is **irrelevant** — the default
is already mmap. Any additional benefit from that flag is unmeasured.

## Conclusions that survive

What still stands from the initial analysis: **decode is memory-bandwidth bound**. The honest
efficiency is 57% of a 41.4 tok/s roofline. But there is no cheap path to raise it —
build update zero, ngram zero, MTP blocked. What genuinely remains:

1. **The unslothai fork** for MTP — the only path with actual numbers on comparable
   hardware (Strix Halo 20.3 → 35.8).
2. **blazux NVFP4 + vLLM** — 31 tok/s hybrid, prefill 20-40× faster. A different stack.
3. **Accept 23.7 tok/s** with 92.3% retention.

---

# Unsloth fork results + coding-agent workload (2026-09-03, follow-up session)

The real workload: **a coding agent with long prompts**. `bench.sh` (prose, ~30-token
prompts) is not representative of that, so `bench-code.sh` was written: ~10.9K-token prompts from
real `llama.cpp` source + a coding task, 3 different files & 3 different tasks per run.

The Unsloth fork is used via the **prebuilt** `app-b10715-mix-86bd2d3-linux-arm64-cuda13-portable`
(180 MB, no compile) — `BUILD=fork ./serve.sh`.

## MTP WORKS on the fork

Prompt 10,886 tokens, output 256 tokens, median of 3 runs:

| Configuration | Prefill tok/s | TTFT | Decode tok/s | Acceptance | RAM |
|---|---|---|---|---|---|
| upstream `0ba6499` | 337.8 | 33.1s | 22.11 | — | 84.3 GiB |
| fork `b10715` | **525.3** | **20.8s** | 24.07 | — | 84.3 GiB |
| fork + MTP n-max 2 | 505.6 | 21.7s | **36.45** | **94.3%** | 88.8 GiB |
| fork + MTP n-max 3 | 505.7 | 21.7s | **37.81** | 92.8% | 89.1 GiB |

**Two separate wins:**

1. **MTP: decode 24.07 → 37.81 tok/s (+57%)**, acceptance **92–94%** on code. That is far above
   the expectation from the Strix Halo data (0.90 on code) and explains why yesterday's prose test
   was misleading — prose is the worst case for MTP, code the best case. Lossless: wrong
   drafts are rejected, output identical to non-spec.
2. **The fork prefills faster: 337.8 → 525.3 tok/s (+55%)**, TTFT 33.1s → 20.8s, even without
   MTP. This was unexpected and is not an MTP effect.

MTP's cost: **+4.5 GiB** RAM (84.3 → 88.8 GiB) for the Q8_0 head.

## End-to-end for a single agent call

| Configuration | TTFT | Decode | Total | Prefill share |
|---|---|---|---|---|
| upstream | 33.1s | 11.6s | **44.7s** | 74% |
| fork | 20.8s | 10.6s | 31.5s | 66% |
| fork + MTP n3 | 21.7s | 6.8s | **28.5s** | **76%** |

**End-to-end improvement 44.7s → 28.5s (+57%).** The recommended configuration:
`BUILD=fork ./serve.sh --mtp --nmax 3`.

## But prefill remains the dominant problem

After MTP, **76% of the time per call goes to prefill**. Decode is no longer the bottleneck.
For a coding agent, this is what determines how it feels to use:

- prompt 10.9K → TTFT ~21s
- prompt 32K → TTFT ~63s `[estimate]`, linear extrapolation from 505 tok/s

blazux NVFP4+vLLM claims prefill of **1,500–2,000 tok/s** (3–4× this fork) plus prefix caching
with TTFT 1.4s for 20K tokens it has already seen. For an agent that calls repeatedly
with a growing context, that prefix caching could matter more than the raw
prefill number.

**Tiered recommendation:**
1. **Now:** use `BUILD=fork ./serve.sh --mtp --nmax 3`. Free, already measured, +57%.
2. **Next:** evaluate blazux vLLM specifically for prefill + prefix caching. Requires downloading
   ~122 GiB of NVFP4 weights (confirm first) and NVFP4 accuracy retention has not been measured by a third party.
3. Consequence of using the fork: behind upstream, dependent on Unsloth releases. For now
   it is worth it — upstream cannot load the MTP head at all.

---

# Final comparison: llama.cpp fork+MTP vs vLLM NVFP4 (2026-09-03 evening)

Measured from the client side over streaming SSE for both stacks (`bench-stream.py`), identical
~10.9K-token prompts from real source, 256 tokens of output, `finish_reason=length` in every
run. Token counts taken from the `usage.completion_tokens` reported by the server.

## Results

| Stack | TTFT | Decode | Total/call | RAM | Load |
|---|---|---|---|---|---|
| llama.cpp fork+MTP n3 | 21.59s | **37.77** | 28.4s | **88 GiB** | **45s** |
| vLLM NVFP4 | **11.30s** | 30.27 | **19.8s** | 112 GiB | 14 min |
| llama.cpp — prefix cache hit | 1.82s | 35.83 | **9.0s** | | |
| vLLM — prefix cache hit | 1.86s | 30.71 | 10.2s | | |

- **Cold** (a new context every call): vLLM is **1.44× faster** — a 1.9× prefill covers
  a decode that is 1.25× slower.
- **Warm** (same prefix): llama.cpp is **1.14× faster**, and **prefix caching is
  practically equal on both (1.82s vs 1.86s)**.
- **Break-even: vLLM wins when >12% of calls are cold.**

## Correction: prefix caching is NOT a vLLM-specific advantage

Throughout this research I treated prefix caching as the main reason to move to vLLM,
citing the blazux claim of "TTFT 1.4s for 20K tokens". Measured: **llama.cpp has the same
capability and is just as fast** (1.82s vs 1.86s on a 10.9K prompt). The argument for switching stacks because of
prefix caching does not hold.

## Three methodological flaws found today

All of them produced numbers that looked plausible while measuring something else:

1. **Repeated prompt + temperature 0** → 14.6% inflation without speculation, 263% with ngram-mod.
2. **`"model": "x"`** → vLLM replies HTTP 404 (llama.cpp ignores this field). The model name is now
   read from `/v1/models`.
3. **Counting SSE chunks as tokens** → vLLM packs ~2.6 tokens per chunk, making decode
   look like 9.7 tok/s when it was 30.3. Now uses `usage.completion_tokens`.

Plus: the first request after server start sometimes fails/comes back empty and was included in the median.
`bench-stream.py` now discards one warm-up run and rejects failed runs explicitly.

## Recommendation: stay on llama.cpp fork + MTP

```bash
BUILD=fork ./serve.sh --mtp --nmax 3
```

vLLM's 1.44× advantage applies only to cold calls. For a coding agent with a stable system prompt
and a context that grows at the end, the majority of calls are cache hits — the region where
llama.cpp is in fact slightly faster. Beyond speed:

| | llama.cpp fork | vLLM NVFP4 |
|---|---|---|
| RAM | 88 GiB (33 left) | 112 GiB (~8 left) |
| Restart | 45 seconds | 14 minutes |
| Accuracy retention (measured, thinking off) | GSM8K 97.3%, HumanEval+ 93.9% | GSM8K 97.0%, HumanEval+ 95.7% |
| Stack | a single binary | docker + patched vLLM |

vLLM's memory margin (~8 GiB) is dangerous on this machine given the 2026-09-01 watchdog incident.

**Moving to vLLM only makes sense if** the workload turns out to be dominated by always-new
context (>12% cold), e.g. scanning many different files each call. That can be
measured from real usage patterns, not guessed now: `./cache-ratio.py -v` reads
`runs/serve-current.log` after a real session and reports the ratio of cold calls against this
break-even point. The benchmark log is deliberately 100% cold (a different prompt every run), so it is not representative.
**Measured 2026-09-05** (bottom-most section): 8.7% cold, 95.9% of tokens from cache.

---

## 2026-09-04: CUDA crash during prefill — fork AND upstream, mitigated with `-ub 256`

Found while running `bench-accuracy.py` (HumanEval+): llama-server died on problem
`HumanEval/68` with

```
CUDA error: an internal operation failed
  in function ggml_cuda_mul_mat_cublas_impl at ggml-cuda.cu:1623 (cublasGemmEx)
```

Deterministic reproduction: freshly started server, one request with that prompt (381 prompt tokens,
thinking off), dead within 1 second. Not OOM — 116 GiB available at the time.

**Isolation** (`runs/crash-sweep-2026-09-04.jsonl`, crash logs in `runs/serve-crash-*.log`):

| Configuration | Prompt HumanEval/68 |
|---|---|
| Unsloth fork b10715 + MTP | crash |
| Unsloth fork b10715 without MTP | crash |
| upstream `0ba6499` (build-new) `--ngram-mod` | crash |
| fork + MTP, **`-ub 256`** | **runs** (474-token completion) |

So it is neither MTP nor the fork — a llama.cpp CUDA backend bug on GB10 (sm_121), present in
upstream too. A neutral prompt sweep (raw token ids via `/completion`, `cache_prompt`
off) of sizes 300–600 at the default `-ub`: only **367 and 512** crash; but a neutral 381
does *not* crash even though the HumanEval/68 prompt (381 tokens) does. The trigger is **data-dependent,
not merely batch size** — `[Inference]` the per-expert GEMM shape (how many tokens are
routed to each expert within one ubatch) hitting the problematic cuBLAS path.

**Mitigation:** `-ub 256`. With it, the 1–600 sweep is clean and HumanEval/68 runs. It is now the
default in `stack.sh` (`UBATCH=256`, overridable). This avoids every case we could
reproduce, not a guarantee — the root cause is not fixed upstream.
Why this never showed up in the 2026-09-03 benchmark: the ~10.9K-token prompts are processed
in full 2048/512 ubatches; only the last ubatch has a random size, and three prompts
were not enough to hit it. A coding agent sending hundreds of varied prompts **will**
hit it sooner or later — 468 eval requests hit it on request 369.

**2026-09-06, the kernel that actually fails: `MUL_MAT_ID`, not cuBLAS.** Retested at `-ub 512`
with a raw-token probe of size 367 (`runs/crash-sweep-2026-09-04.jsonl`, the 2026-09-06 entry):
`GGML_CUDA_CUBLAS_COMPUTE_TYPE` f32 / bf16 / f16 all crash at the same size, and this time
the error is "illegal memory access" surfacing in `launch_mul_mat_q`, not "internal operation
failed" in `cublasGemmEx` as on the 4th. CUDA errors of this kind are asynchronous, and the reported location
is the next call that happens to check status, so neither report points at the
faulty kernel. With `CUDA_LAUNCH_BLOCKING=1` (errors become synchronous) the culprit reads out unambiguously:

```
ggml_cuda_compute_forward: MUL_MAT_ID failed
CUDA error: an illegal memory access was encountered
```

`MUL_MAT_ID` = the MoE expert matmul via ggml's MMQ kernel (Q4_K experts). This is exactly
**ggml-org/llama.cpp#27792** (still OPEN): the tail padding of the `src1_q8_1` buffer in the `mul_mat_id` path
is computed from `ne11`, which is always 1 for MoE, so the last tile of the last expert reads past
the end of the allocation; whether it is visible or not depends on VMM pool slack, which is why only certain
ubatch sizes (367, 512) and why it is data-dependent (expert routing). The fix already exists as PR
**#27044** ("size MMQ ids-path tail padding from the flattened row count") — opened 2026-08-13,
not yet merged. Our report #28377 is therefore a duplicate of #27792 with a symptom whose
location is misleading. Consequence: `GGML_CUDA_FORCE_MMQ` is in fact the wrong path;
`GGML_CUDA_FORCE_CUBLAS` (compile-time) or the #27044 patch in a self-built binary is what avoids it.
A newer Unsloth prebuilt (`b10798-mix-659e406`, 2026-09-04) is tested below.

Reported upstream as **ggml-org/llama.cpp#28377** (2026-09-04) with the sweep reproduction
above. Related candidates: #28251 (same call site, `cublasGemmEx` in the MoE path, different cuBLAS
status, RTX 3070) and #27792 (OOB read in MMQ `mul_mat_id`, a different kernel path
but likewise ubatch-dependent) `[Speculation]`.

**The cost of `-ub 256`** (`runs/bench-stream2.jsonl`, labels `llamacpp-mtp-ub256` vs `-ub512`,
~10.9K-token prompts, median of 2 valid runs): TTFT **26.2 s vs 21.9 s** (+20% prefill),
decode 36.7 vs 37.2 tok/s (equivalent). Prefill does get more expensive; that is the price of
stability until upstream fixes the kernel. Note: run 4 (source
`speculative.cpp`) failed on both configurations — the server returned 1 token then stopped.
The same prompt ran normally on vLLM on 2026-09-03. Not yet investigated `[Unverified]`.

---

## 2026-09-04: Accuracy retention — measured, not from the model card

The question left over from the backend comparison: is NVFP4 (RadixArk) worse than
UD-Q4_K_XL (Unsloth)? BF16 360 GB does not fit on GB10, so what was measured is **both quants
on an identical task set, harness and decoding settings**, then compared against each other
and against published BF16 numbers. Tool: `bench-accuracy.py`; data:
`runs/accuracy-2026-09-04.jsonl`; per-problem samples in `tmp/accuracy/<label>/` (not tracked).

Settings: thinking **off** (`chat_template_kwargs.enable_thinking=false`, both servers
honour it — 27 identical prompt tokens), temperature 0, seed 1234. GSM8K: lm-eval
`gsm8k_cot_zeroshot`, first 300 test problems, max 1024 tokens. HumanEval+: evalplus, 164 problems,
greedy, max 2048 tokens (the default 768 truncated two answers that reason at length first).

| | llama.cpp UD-Q4_K_XL + MTP | vLLM NVFP4 (RadixArk) | BF16 published |
|---|---|---|---|
| GSM8K (300, final-paragraph) | **97.3%** (292) | **97.0%** (291) | 97.1–97.5 (RadixArk card, thinking on) |
| GSM8K (300, lm-eval flexible-extract) | 86.3% | 85.3% | — |
| HumanEval+ pass@1 base | 96.3% (158/164) | 97.0% (159/164) | — |
| HumanEval+ pass@1 plus | **93.9%** (154/164) | **95.7%** (157/164) | — |

GSM8K stderr ≈ 2.0 points; HumanEval+ ≈ 1.9 points. **Conclusion: the two quants are equivalent within
noise.** Stronger evidence than the aggregate numbers is *which problems* failed:

- GSM8K: 7 problems fail on both; llama.cpp fails 1 additional problem, vLLM 2. The remaining failures
  are model limits (e.g. 36.36 vs 36, rounding), not a quant effect.
- HumanEval+: 7 problems fail on both; **vLLM's failure set is a strict subset** of
  llama.cpp's, which fails 3 additional problems (38, 116, 124). A 1.8-point gap, within stderr,
  but the direction is consistent: NVFP4 is not worse, if anything slightly better.

The backend comparison table row above ("not yet measured") has been corrected. Unsloth's 92.3%
figure is not comparable to these (a "top-1% accuracy" metric vs BF16, not a task score).

**Two harness flaws found and fixed** (continuing the flaw list from 2026-09-03):

4. lm-eval `flexible-extract` takes the *last* number in the response. This model closes with
   "Kylar needs to pay **$64** for the 16 glasses" → read as 16. Also `$26.00` ≠ `26`. Of the 48
   lm-eval "failures", 37 were correct answers. The `acc_final_para` scorer (last number
   in the last paragraph, bold numbers preferred) fixes it without turning a single correct
   verdict into a wrong one. Both numbers are stored; read the final-paragraph one.
5. llama.cpp + MTP with 4 parallel slots: 96.3% vs 97.3% with 1 slot, and one response
   stopped after 5 characters ("Let $"). Matches the symptoms of upstream #28286 (cross-slot
   contamination with draft-mtp). The official result uses 1 slot; vLLM may use 4 in parallel.

---

## 2026-09-05: Real cache hit ratio — first coding agent session

The number that was previously blank in the Recommendation section. Source:
`runs/cache-ratio-2026-09-05.jsonl` (23 requests, reconstructed from the llama-server log by
`cache-ratio.py`; the `draft_acceptance` column added from the same `print_timing` lines). Load: two
Pi sessions from a laptop over an NVIDIA Sync port-forward — one one-shot "mini spreadsheet" (a
single HTML file, formula parser + dependency graph) then a follow-up session (bug fix + new
feature) on the same file. The model wrote code, ran Node tests, fixed its own tests; 23 requests
total, context grew from 1.6k to 40k tokens.

| | Value |
|---|---|
| Prompt tokens total / cached | 606 854 / 582 177 (**95.9%**) |
| Cold calls (cached < 50%) | **2 / 23 = 8.7%** — below the 12% break-even point |
| Prefill wall total | 66.0 s, 2.87 s per call; **37.1 s** of that in a single call |
| Prefill per call if that call is excluded | ~1.3 s (22 calls, 29 s) |
| Completion tokens total / decode wall | 35 461 / 1076 s → **33.0 tok/s** aggregate |
| Decode per call | 26.6–38.5 tok/s; ≥30k context tends toward 27–30 |
| Aggregate MTP draft acceptance | 0.856 (20 670 / 24 145), 0.78–0.99 per call |

**Conclusion:** the usage pattern of a real coding agent falls in llama.cpp + MTP territory, just as
the Recommendation assumed. Small sample (one user, two sessions, one kind of task), but the
direction is clear: 21 of 23 calls hit ≥ 82% cache, and 17 of those ≥ 98%.

**Those two cold calls are not the ones you would guess.** The first is the initial probe (expected).
The second, task 6875, is the **second turn** of the first session: an 18 364-token prompt, only
1 988 cached, 16 376 tokens re-prefilled over 37 s. The size that got re-prefilled is almost exactly
the size of the previous response (16 342 tokens, 456 s decode — the one-shot response contained a
long thinking block plus the whole file). `[Inference]` Pi sends the content of that response back as
history, but the prefix cache does not match: candidate causes are (a) the generated tokens ≠ the
result of re-tokenizing the same text, so one differing token at the start invalidates everything
after it, or (b) the chat template re-renders the thinking block in a format different from the one
that was generated. Which one is right has not been tested; after that turn, every subsequent turn
hit ≥ 90%, so the cache works normally — this miss only happens once per conversation, right after
the first response. If the pattern is consistent, the cost of a session = one prefill the size of the
first response; for short responses the cost is small, for a 16k-token one-shot like this it is 37 s.

**Narrowed down the same day.** Two sources: a capture of Pi traffic on the laptop (socat) and
`cache-probe.py` on the server.

*Client (socat capture, 2-turn Pi conversation without tools):* Pi **does send `reasoning_content`
back** (28 occurrences in the request body), and its turn 2 hit 99.0% (task 15198). So the "Pi drops
the thinking" hypothesis is REJECTED for ordinary text turns.

*Server (`cache-probe.py`, `usage.prompt_tokens_details.cached_tokens` read directly, turn 2
`max_tokens=1`):* every form of turn that is sent back as-is **HITs**:

| Form of turn 1 | non-streaming | streaming (deltas reassembled, arguments re-serialised) |
|---|---|---|
| thinking + text | HIT | HIT |
| thinking + tool call | HIT | HIT |
| thinking + text + tool call | HIT | HIT |
| ... with a 3.6k-token tool call (HTML file) | HIT | HIT |
| long thinking (puzzle) + tool call | — | HIT |

And the diff of the re-rendered history tokens vs the generated tokens: **identical** for every form.
Only three things break the cache (deterministic diff via `/apply-template`): `reasoning_content`
being dropped or moved to another field (`reasoning` is ignored by the template); the key order of
`arguments` changing; a trailing newline in a parameter value being stripped. The Pi source
(`packages/ai/src/api/openai-completions.ts`) does none of the three: the field follows the signature
it received (`reasoning_content`), `arguments` = `JSON.stringify` of the parsed object (key order
preserved), an empty `content` is dropped (identical render).

**Why one mismatch costs an entire response.** This model is `qwen4exp`: SSM layers
(`ssm.state_size` 128, `full_attention_interval` 4 → 3 of every 4 layers are linear attention). A
recurrent state cannot be rewound to an arbitrary position, so llama-server can only go back to a
**context checkpoint** (`--ctx-checkpoints` 32, `--checkpoint-min-step` 8192; created during prompt
processing, not during generate). A mismatch anywhere in a turn → rollback to the end-of-prompt
checkpoint of the previous turn → re-prefill the entire response. Visible in the probe: the variants
without reasoning always show `cached` = the size of the turn-1 prompt (or an earlier checkpoint),
not the mismatch position. The task 6875 pattern (`cached` 1988 ≈ the 1992-token turn-1 prompt) is
the signature of this rollback; the mismatch itself could be anywhere inside those 16k tokens.

**Status: not yet reproduced from the server side.** The most faithful reproduction (the original
spreadsheet prompt via `write_file`, streaming) hit `max_tokens` 24000 without finishing (682 s
decode), so it is inconclusive. The decisive next step gets executed during a real Pi session: the
server itself can print the tokens around the mismatch. In the Sync launch script:

```bash
LLAMA_SERVER_SLOTS_DEBUG=1 LLAMA_SERVER_SLOTS_N_DIFF=12 API_KEY=<key> ./stack.sh start llamacpp
```

then repeat the Pi task that ends with a large tool call, and look in `runs/serve-current.log` for
the lines `old: ... | ...` / `new: ... | ...` (WARN, shown without verbose) — the tokens before the
`|` match, what follows is the mismatch. The env vars are inherited `stack.sh` → `serve.sh` →
`llama-server`.

`cache-ratio.py` note: the "vLLM territory" 18.5% verdict after this session is polluted by synthetic
probes (3 of 5 cold calls are probes). Without the probes: 3/25 = 12.0%, and two of those are the
first turn of a new conversation, which is always cold anyway. The cold ratio therefore depends on
conversation length, not only on the task pattern.

**Decode note:** 33 tok/s aggregate vs 36.7 tok/s in the benchmark. The gap is consistent with a much
longer context (benchmark ~2k, this session up to 40k) and a lower MTP acceptance on code that has
never existed before (0.78–0.89) compared to re-copying existing code (0.99). The benchmark number is
not wrong; this is the number that represents real usage.

---

## 2026-09-05: Vision (mmproj) on the llama.cpp path — works, MTP unaffected

This model is a VLM (27-layer vision tower, `qwen3vl_merger` projector, `image_size` 768,
`patch_size` 16). Unsloth ships `mmproj-BF16.gguf` (907 542 944 bytes) in the same GGUF repo; this
recipe previously only fetched the text shards + MTP head. Fork b10715 brings `libmtmd`, so
`--mmproj` in `serve.sh` (`--vision`) is enough — no rebuild.

Test 2026-09-05 (`runs/vision-2026-09-05.jsonl`; server `--mtp --nmax 3 -ub 256 --vision`):

| Request | prompt tok | prefill | completion | decode | MTP acceptance | result |
|---|---|---|---|---|---|---|
| 336² PNG with three colour bands, "what colours, top to bottom?" | 196 | 1.39 s | 318 | 42.6 tok/s | 0.977 | correct: red, green, blue |
| 336² PNG with a black 7 on white, "what character?" | 190 | 0.75 s | 51 | 41.5 tok/s | 0.971 | correct: 7 |
| text-only control, same server | 58 | 0.26 s | 87 | 31.5 tok/s | 0.909 | correct |

Notes:
- **MTP stays active on image requests** — in contrast to vLLM (Mia repo): the draft model there does
  not receive multimodal embeddings and falls back to non-speculative decode. In llama.cpp the MTP
  draft only sees the text tokens after the image block, and its acceptance is actually high (0.97)
  because descriptive answers are predictable.
- Memory: `MemAvailable` 29 → 27.9 GiB, about 1 GiB (0.85 GiB projector weights + encode buffers).
- A small image ≈ 140 prompt tokens. llama.cpp warns: "Qwen-VL models require at minimum 1024 image
  tokens to function correctly on grounding tasks; try `--image-min-tokens 1024`". Not made the
  default because it raises prefill per image; relevant only for bounding boxes / precise
  localisation. `[Unverified]` grounding accuracy at the default setting.
- The `LLAMA_SERVER_SLOTS_DEBUG` dump also shows `<|vision_start|> | [mtmd]...` when two different
  image requests land in the same slot — that is an expected mismatch (different images), not a cache
  anomaly.
- Images only. Model card: image + video, no audio. mtmd llama-server accepts still images; video has
  to be sampled into frames by the client. vLLM (Mia repo) accepts `video_url` directly.
- Decision: `stack.sh` turns on `--vision` automatically if `models/mmproj/` exists (`VISION=0`
  disables it). The 1 GiB cost is judged worth a capability that was previously assumed absent.

---

## 2026-09-06: Many-file load — 7 marked bugs in a single Pi session, and the root cause of the cache miss found

The "many-file load" test that has been pending since 2026-09-05. Repo `markedjs/marked` (13 source
files, 410 spec files), a snapshot without git history from commit `c6119b3c` with `test/` from HEAD,
so that **seven bug-fixes** that landed upstream on 4–5 September 2026 (clearly outside the training
data) are ripped out at once. One prompt: fix them all until `npm test` is green, do not touch
`test/`, do not use git history or the network. The `pi/AGENTS.md` rules were active, thinking
`medium`, server 131k + vision. Source of the numbers:
`runs/cache-ratio-2026-09-06-marked.jsonl` (94 requests, from log line 807 onward).

### Model results

**7/7 bugs fixed, 1801 spec + 191 unit tests green, no test file touched, one 31-minute turn**
(28 minutes of that thinking), 94 requests, context grew 2.6k → 70k tokens. The final report uses the
format and the rules labels (`[Inferensi]`, "Diverifikasi / Tidak diverifikasi") in Indonesian —
`AGENTS.md` was obeyed right up to the last turn. Comparison with the upstream fixes:

| Bug | Model fix vs upstream | Note |
|---|---|---|
| HTML tag name (#4083) | identical | both rules (block + inline) exactly the same |
| fence indent (#4074) | identical | same `Math.min(...)` |
| empty code block (#4073) | identical | without the comment |
| nested bracket (#4064) | equivalent | one nesting level inlined, upstream uses a separate sub-rule |
| email autolink (#4063) | different, valid | `(?![a-zA-Z0-9]*[-_])` vs `(?![\w-])`; its backtracking analysis is correct |
| ATX heading tab (#4084) | **passes the tests, latent defect** | the model widened `endingSpaceChar` to `/[ \t]$/`; upstream added a new rule because `endingSpaceChar` is also used by code spans (`Tokenizer.ts:848`), which per CommonMark may only be spaces. No spec catches the space+tab combination |
| character reference autolink (#4053) | different design | the model escapes the text in the **tokenizer** and adds an `&` regex in the renderer; upstream keeps the raw token and escapes in the **renderer** via the `autolink` flag. Passes every spec, but consumers of custom tokens would receive already-escaped text — a reviewer would reject it |

Quality conclusion: 5 fixes on par with upstream, 2 that pass the tests but lose on design, one of
them a latent bug. For a local 4-bit model with no help, this is the level of a contributor whose PR
needs one review round, not one that needs rewriting.

### Cache and speed

| | Value |
|---|---|
| Requests / total prompt tokens | 94 / 3 123 134 |
| Cached | **99.1%**; cold calls **0/94** |
| Prefill wall | 109 s total, 1.16 s per call; longest 9.3 s (4.2k-token tool result) |
| Completion tokens / decode | 45 900 tok / 1700 s → **27.0 tok/s** aggregate at 30–70k context |
| MTP draft acceptance | 0.861 |
| Final context | 70 043 tokens, no compaction (threshold 106k) |

Decode 27 tok/s vs 33 in the spreadsheet session (≤40k) vs 36.7 in the benchmark (~2k): the drop is
consistent with context length. cache-ratio verdict: llama.cpp + MTP territory, by a wide margin.

### Root cause of the turn-2 cache miss (yesterday's task 6875) — ANSWERED: token boundary drift

The `LLAMA_SERVER_SLOTS_DEBUG` trap caught **2 real mismatches out of 93 requests** in the session
(2.2%), plus 1 at the start of the session that is expected (the cwd in the system prompt changed
`marked` → `marked-eval`). Both are the same pattern: **identical text, different token ids**.

- task 6211: inside the tool call command `sed -n '/^const atx/,/$/p' src/rules.ts | head -12`, the
  split is around `/,` + ` /$/p'`. Rollback of 225 tokens, 0.7 s.
- task 14580: inside reasoning containing a regex, ``...or end. ` `` + `@` — the cache has a `` ` ``
  token then `@...`, the new prompt has a `` `@ `` token (ids `... 13151 75370 ...` vs
  `... 74988 5431 ...`). Rollback to the checkpoint = **the entire previous response (2 597 tokens) +
  the tool result**, 2 667 tokens, 7.4 s.

So hypothesis (a) is the right one, not (b) the template and not (c) the client: **the generated
tokens are not the canonical tokenization of their text**. The client (Pi) sends the text back, the
server re-tokenizes canonically, and at the drift position the token ids differ even though the text
is the same. In this hybrid model a mismatch that small rewinds to the previous end-of-prompt
checkpoint, so the cost = the length of the previous response: 0.7 s for a 200-token response, 7 s
for 2.6k, **37 s for yesterday's 16k-token one-shot response**. Frequency ~2% of requests, tending to
occur on text dense with punctuation (regex, shell, backticks). All the synthetic `cache-probe.py`
tests HIT because their output is ordinary prose and code.

`[Speculation]` The source of the drift is probably MTP: the draft head proposes tokens, and the
accepted sequence need not match what the tokenizer would produce for the same text. The test: a
similar session with `--spec-type` disabled and count the mismatches — not run yet because decode
without MTP is far slower. Mitigation available today: none that is cheap; the cost is tied to the
length of the previous response, so thinking `medium` (shorter responses) also shrinks the cost of a
miss. The real fix is in the server: comparing the cache by text rather than by token id, or periodic
checkpoints during generate. Worth reporting upstream with the dump above.

---

## 2026-09-06: Idea from the Mia repo — reduced-vocabulary drafting (not possible in llama.cpp yet)

The MiaAI-Lab repo (vLLM) raised single-stream decode 36.9 → 46.3 tok/s (+25%) with one change: the
MTP draft head computes argmax over only the 65 536 most frequently used tokens instead of the whole
248 320 vocab (FR-Spec style, `files/patch_mtp_draft_vocab.py`). The reasoning: the drafter's
`lm_head` is read once per draft step, three times per engine step at MTP 3, and decode is already
against the bandwidth wall, so the bytes saved turn into time almost one-to-one. Output accuracy does
not change because the target verifies every draft; a wrong draft only lowers acceptance (MGSM, 250
problems per language: EN 94.8% vs 93.6%, ZH 86.4% vs 86.4%, their numbers, single-run).

Relevance to this recipe `[Inference]`: llama.cpp's `draft-mtp` path also computes full logits over
248 320 tokens for each draft token. `[estimate]` a Q8_0 head = 248 320 × 2 560 ≈ 0.67 GB per draft,
~2 GB per step at `--nmax 3`, compared to ~6.35 GB per target token from the roofline (273 GB/s ÷ 43
tok/s) — about a quarter of the bytes per step. If it could be trimmed as in vLLM, decode could
potentially reach the 45 tok/s range. **There is no llama-server flag for this**; it needs a code
change in the speculative path (draft argmax over a vocab subset). Recorded as an idea, not a plan:
nothing in the recipe can change today, and an upstream contribution from me is impossible (see the
llama.cpp AI policy). If upstream ever adds it, that is the first flag worth testing.

Two other things from their update that do not apply here: PLE page-fault prefetch (`posix_fadvise`)
— our PLE is resident, not mmap; and `CUDAGRAPH_CAPTURE_SIZES=auto` — vLLM-specific.

---

## 2026-09-06: Option A — speculative flag sweep: `--spec-draft-p-min 0.50` +10% decode

The only speculative knob that had never been swept. `serve.sh` now accepts `--pmin` (default 0.75,
the value that was previously hardcoded) and `stack.sh` passes `NMAX`/`PMIN` through from the
environment. All numbers from `runs/bench-stream2.jsonl`, labels `sweepA-*` and `sweepA2-*`, server
restarted per configuration (empty cache), 3 requests per start, warm-up discarded.

**Round 1, five configurations, 2 valid runs each:**

| nmax / p-min | median decode | vs baseline |
|---|---|---|
| 3 / 0.75 (today's baseline) | 38.1 tok/s | — |
| 4 / 0.75 | 39.1 | +2.5%, noise |
| **3 / 0.50** | **41.7** | **+9.4%** |
| 2 / 0.75 | 36.8 | −3.4%, noise |
| 3 / 0.90 | 33.8 | invalid — the failing prompt differs from the baseline |

**Round 2, alternating A/B with 3 restarts per side** (labels `sweepA2-*`):

| | p-min 0.75 | p-min 0.50 |
|---|---|---|
| valid runs | 5 | 4 |
| prompt `llama-kv-cache.cpp`, 3 restarts | 34.0 / 36.0 / 35.0 → **35.0** | 39.0 / 39.1 / 38.1 → **38.8** (+10.7%) |
| prompt `arg.cpp` | 41.5 / 41.2 | 46.2 (+11.7%, 1 run) |
| median TTFT | 28.25 s | 28.25 s |
| draft acceptance | 0.931 | 0.840 |
| mean accepted length | 3.21 | 3.30 |

The mechanism is coherent: a lower p-min makes the drafter propose more tokens per step (approaching
`nmax` 3 every time), more of them get rejected (acceptance drops), but the number of accepted tokens
per step actually rises (3.21 → 3.30) and that is what determines tok/s. Output quality is untouched:
the target verifies every draft, so p-min only tunes cost, not the result. On the same prompt, three
consecutive restarts, the ranges do not overlap (34.0–36.0 vs 38.1–39.1). `nmax` 4 does not help; the
remaining gain from p-min 0.50 is about +10%, not the +25% of reduced-vocab drafting in vLLM.

**Decision (2026-09-06, after option C):** `p-min 0.50` becomes the default in `stack.sh`/`serve.sh`;
`PMIN=0.75` restores the old value.

**The "prompt `speculative.cpp` → 1 token" anomaly is ANSWERED (an old item in the tracker).** In all
11 starts of this sweep, the first request (warm-up, prompt `speculative.cpp`, 10 892 tokens) ended
after 1 token, and the 3rd run (same prompt, the RAM cache restoring the state → only 4 tokens
prefilled) also gave 1 token. The `arg.cpp` prompt does the same thing intermittently (3 of 6
starts). `bench-stream.py` uses raw `/v1/completions` without a chat template, and on those prompts
the model immediately emits an end token. This is a harness artefact, not a server bug, and it does
not depend on the speculative parameters. The consequence: each start yields only 1–2 valid runs out
of 3. Harness flaw #6 to fix if this benchmark is used again: use chat completions or add prompts.

---

## 2026-09-06: Greedy is not deterministic — and in llama.cpp the cause is MTP

Trigger: issue #28 in the Mia repo (an independent reproduction on another Spark): on their vLLM,
five identical `temperature=0` requests produced five different outputs, **even with MTP off**, and
on a "continue the story" prompt the model sometimes reads the context back verbatim, which inflates
MTP acceptance (0.93 on recital vs 0.37–0.41 on honest generation) and with it their prose decode
numbers.

Tested on our server, two prompts (code and prose), five identical requests per prompt, `max_tokens`
220, greedy, all requests landing in the same slot (slot 3, prefix-cache hit of 4 tokens) so slot
rotation is not a variable:

| | MTP 3 (installed profile) | MTP off (`MTP=0 ./stack.sh start llamacpp`) |
|---|---|---|
| code, differing outputs | **5/5**, diverging after ~275 characters | **1/5** — byte-for-byte identical |
| prose, differing outputs | **3/5**, diverging after ~236 characters | **1/5** |

So it differs from vLLM: **llama.cpp's non-speculative path is deterministic**, and the
non-determinism comes from speculative decoding. `[Inference]` During verification the target
processes 1+n tokens in one batch, not a single token; a different batch shape takes a different
kernel path / reduction order, and on near-tied logits the argmax can differ. Since the draft length
per step depends on `p-min` and on the content, the batch shape keeps changing, and one differing
token changes everything that follows. This is also a consistent explanation for the token boundary
drift (the 2026-09-06 section above): the draft proposes a non-canonical token split, and the target
accepts it on a tie.

Practical consequences:
- Output stays equally good on average (each token is the target's argmax for that batch), but it is
  **not bit-reproducible** while MTP is active. Our accuracy eval (2026-09-04) was run with MTP on,
  so the 97.3% / 93.9% numbers have a small run-to-run variance that has not been measured; for evals
  that must be reproducible, use `MTP=0`.
- Decode benchmarks on prompts that invite quoting (e.g. "explain this file") raise acceptance. Our
  bench number of 0.93 vs 0.86 in a real coding session is consistent with that effect; the real
  session number is the representative one.
- `stack.sh` now accepts `MTP=0` for diagnostics like this; decode without MTP is ~24 tok/s.

Two other things from the Mia issue that do not apply here: the 3 200-token QSA attention block that
makes prefix-cache hits impossible below ~6 400 prompt tokens — in llama.cpp our probe hits on a
100-token prompt; and verbatim recital, which we have not observed in a coding session (acceptance
0.84–0.86, not 0.93).

---

## 2026-09-06: Option C done — own build with a patch, crash gone, speed on par with prebuilt

The question answered: can the "Mia way" (runtime patch + own build) be used in llama.cpp to
eliminate the `MUL_MAT_ID` crash without `-ub 256`, and at what price. The answer: yes, a one-line
patch, and once the source composition is right, without losing speed. But getting there taught a few
things about the Unsloth prebuilt binaries that are not visible from the outside.

### What was tried, in chronological order (`runs/bench-stream2.jsonl`, labels in the first column; crash probe =
raw tokens of size 367/512 at `-ub 512`; server restarted per row)

| Label | Source | Compiler | Crash 367 | TTFT 10.9k | Decode |
|---|---|---|---|---|---|
| `llamacpp-mtp-ub256` | prebuilt b10715 (installed profile) | nvcc 13.3 (CI) | avoided via ub 256 | 26.2 s | 36.7 |
| `llamacpp-mtp-ub512` | prebuilt b10715 | — | **crash** | 21.9 s | 37.2 |
| `b10798-ub256` | prebuilt b10798 (2026-09-04) | — | crash at ub 512 | 25.8 s | 39.3 |
| `mmqfix-ub512` | branch `mtp/qwen4exp-nextn` + patch | nvcc 13.0 | **no crash**, sweep 1–600 clean | 33.6 s | 33.1 |
| `mmqfix-cub-ub512/256` | same + CUB 3.2 | nvcc 13.0 | no crash | 36.1 / 38.7 s | 33.6 / 35.1 |
| `mmqfix-n133-ub512/256` | same + CUB 3.2 | nvcc 13.3 (local redist) | no crash | 36.0 / 41.5 s | 34.8 / 34.2 |
| **`mixfix-ub256`** | **b10715 mix reassembled + patch** | nvcc 13.0 | — | **26.1 s** | **38.0** |
| **`mixfix-ub512`** | same | nvcc 13.0 | **no crash** | **23.4 s** | **36.2** |

### Three things learned

1. **The Unsloth "mix" release tag is not a source tree.** `git clone --branch b10715-mix-86bd2d3`
   gives a manifest commit without `qwen4exp`. The prebuilt binaries are assembled by CI from
   upstream b10715 + 14 PR commits pinned in `scripts/unsloth/pr-set.json`, merged in order, add/add
   conflicts resolved by their `additive_merge.py`. `patches/compose-mix.py` repeats that process
   locally; the result is a commit with a different hash but the same content, and all 14 merges are
   clean (two via add/add resolution).
2. **The fork's MTP branch (`mtp/qwen4exp-nextn`) is not an equivalent substitute.** A build from
   that branch fixes the crash but prefill is 30–50% slower and decode −10%, and that is **not** the
   compiler: nvcc 13.0 vs 13.3, CUB 3.0 vs 3.2, and CPU backend configurations were all tried with no
   effect. Nor is it the upstream base (prebuilt b10798 is newer and is in fact the fastest). The
   difference is in the source composition: that branch carries MTP commits different from the
   repinned #144 in the mix (among others "key the CUDA graph cache by shape" and the *borrow target
   tensors* path from PR #142, which is absent in the mix). `[Inference]` exactly which one is slow
   has not been isolated; no need, since the reassembled mix is already on par with the prebuilt.
3. **Memory harness.** An `nvcc -j8` build alongside a 91 GiB server turned out to be safe on the
   system (no `NV_ERR_NO_MEMORY`), but a memory guard in the terminal session killed the build process several
   times; the practical solution is to run the build detached (`setsid nohup`) with the server
   stopped.

### Results and artefacts

- `patches/mmq-ids-tail-padding.patch`: one line in `ggml/src/ggml-cuda/mmq.cu`, identical to
  upstream PR #27044, for the `mul_mat_id` path only (the dense path line is left alone).
- `patches/compose-mix.py` + `build-fork.sh`: full upstream clone, assemble the mix per the tag
  manifest, apply the patch, build (`GGML_CUDA_CUB_3DOT2=ON`, native arch), result in
  `forks/unsloth-mixfix/`. The script refuses if the patch no longer applies, so an upstream fix will
  be visible.
- Usage: `FORK=unsloth-mixfix UBATCH=512 ./stack.sh start llamacpp`. All other features (MTP, vision,
  `--pmin`) are the same because `serve.sh` only swaps the binary directory.
- Measured benefit vs the installed profile: cold TTFT 26.2 → 23.4 s (−11%) on a 10.9k prompt, decode
  on par, and the main one: **no ubatch size crashes any more**. Sweep 1–600 at `-ub 512`:
  **600/600 sizes pass, 0 `CUDA error` lines in the log**, and a re-bench after the sweep of
  23.5 s / 36.0 tok/s.
- The installed profile is **unchanged**: prebuilt + `-ub 256` remains the default because it needs
  no build. This is an option for those who want it, and it becomes unnecessary once #27044 is merged
  upstream and reaches the Unsloth prebuilds.

### 2026-09-06 (continued): b10798 base + patch, and a CUDA graphs test

The next two items from the follow-up optimisation list, done with the same pipeline
(`TAG=b10798-mix-659e406 ./build-fork.sh`; `runs/bench-stream2.jsonl` labels `b10798fix-*`,
`runs/crash-sweep-2026-09-04.jsonl` b10798 entries):

| | prebuilt b10715 + `-ub 256` (installed) | b10715 mix + patch, `-ub 512` | **b10798 mix + patch, `-ub 512`** |
|---|---|---|---|
| Ubatch sweep 1–600 | crashes without ub 256 | 600/600 | **600/600, 0 CUDA errors** |
| TTFT 10.9k | 26.2 s | 23.4 s | **21.1 s (−20%)** |
| Decode | 36.7 tok/s | 36.2 | **39.0 (+6%)** |

The decode gain comes from the 83 upstream commits between b10715 and b10798 — MoE fusion extended
to speculative decoding, fused weighted expert reduction, flash attention K/V tile swizzle, per-slice
qwen4exp indexer — not from the patch. The same as measured on the b10798 prebuilt (39.3 tok/s at ub
256), only now without the crash. This is the best build available right now; `build-fork.sh` uses
this tag as its default.

**CUDA graphs are not hidden overhead.** A/B on the same build, ub 256:
`GGML_CUDA_DISABLE_GRAPHS=1` → 37.5 vs 38.9 tok/s, about −4%, same TTFT. So graphs are indeed active
in the MTP verification path and their contribution is small; the per-step overhead that remains is
elsewhere (PLE gather on the CPU, QSA indexer, draft synchronisation). The "graph cache" patch
candidate is crossed off. What is left to reach 40+ at short context: `PMIN=0.50` (+10% measured) on
top of this build `[estimate]` ~43 tok/s; for long context: Unsloth PRs #150/#165 (QSA decode) have
not been tried.

Note: b10798 contains upstream #28123 "qwen4exp: support recurrent state rollback". `[Inference]`
this could cut the cost of the token-drift cache miss (the rollback to the previous end-of-prompt
checkpoint); not yet re-measured with `cache-probe.py`.

## 2026-09-06: Unsloth PRs #150/#165 (QSA decode at long context) — tested, ported, not adopted

Two open PRs in the Unsloth fork target the long-context decode drop that we measured ourselves
(39 tok/s at short prompts → 27 tok/s at 30–70k in the marked session). Their claims on the discrete
cards: #150 computes the QSA layout input once per ubatch instead of 48× per layer (decode at 131k
16.2 → 21.1 tok/s on 2× RTX 3090); #165 replaces masked attention over the whole cache with a gather
of 2 048 selected cells (141k: 7.1 → 18–22 tok/s on 2× A6000), plus CUDA top-k batching, a kv-cells
scan, and a compact mask. Both target the fork's `qwen4exp/qwen3.8-flash-next` branch, not the
upstream tree used by the mix.

### Findings before building

1. **The idea behind #150 is already in b10798** in upstream form: #27941 (2026-09-01) shares one QSA
   input set across all layers (`qsa_inps` in `qwen4exp.cpp`, with the comment "the layers sharing a
   ratio share one input set") and its host scan is 865 µs per ubatch at 33k according to a TODO in
   `llama-memory-hybrid-idx.cpp`. The prebuilt b10715 (installed) does not contain it yet. Merging
   the PR into the mix fails in 11 files (parallel histories: the mix pins vs the fork branch), and
   it is unnecessary.
2. **Upstream sparse flash attention (#27970) does not apply to this model yet.** `qwen4exp.cpp` has
   a commented-out line `build_attn_mha(..., top_k->ne[0], ...)` with the comment "TODO: enable
   sparse attention when we are ready", but the CUDA kernel exists only for head dim 512/576
   (`may_use_sparse` in `fattn-mma-f16.cuh`, i.e. DeepSeek V4). Enabling that line changes nothing
   here.
3. **#165 can be ported, with one semantic adjustment.** Four files apply cleanly via a 3-way apply
   (`qwen4exp.cpp`, `llama-graph.cpp`, `models.h`, `top-k.cu`); the `kv-cells.h` hunk is obsolete
   (its function has been replaced upstream); the mix's `set_input_qsa` was rewritten entirely, so
   `mask_row` was added by hand. The PR's per-block top-k shortcut is DISABLED: `blk_cells` in the
   mix only contains fully populated groups, and the not-yet-full tail cells sit in one spare block
   whose row is zero, so expanding block → cell would discard the tail and repeatedly attend to cell
   0. The per-cell gather path (the core of the saving) is kept. Result:
   `patches/unsloth-pr165-qsa-gather.diff` (398 lines) on top of the `build-fork.sh` b10798 tree +
   crash patch; clean build.

### Results (`runs/longctx-2026-09-06.jsonl`, `bench-longctx.py`, 256 output tokens, 2 different prompts per point)

| decode tok/s | 8k | 16k | 32k | 64k |
|---|---|---|---|---|
| installed b10715 `-ub 256`, MTP | 34.7 / 43.6 | 44.4 / 29.2 | 40.6 / 37.8 | 33.2 / 26.0 |
| b10798+patch `-ub 512`, MTP | 38.0 / 37.2 | 37.1 / 34.3 | 37.0 / 39.4 | 32.5 / 30.1 |
| #165 port, gather ON, MTP | 45.0 / 37.4 | 32.2 / 36.2 | 38.2 / 37.5 | 28.8 / 33.3 |
| #165 port, gather OFF, MTP | 45.1 / 34.4 | 35.3 / 38.9 | 39.9 / 38.0 | 32.5 / 34.1 |
| #165 port, gather ON, **MTP=0** | 24.7 / 24.8 | 23.9 / 24.1 | **22.7 / 22.5** | **19.5 / 19.6** |
| #165 port, gather OFF, **MTP=0** | 24.9 / 24.9 | 23.6 / 23.6 | 21.1 / 21.3 | 16.9 / 16.8 |

Prefill was recorded too: 359 tok/s at 64k on the installed build, 458–500 on the `-ub 512` build
(the effect of the crash patch, not the gather; the #165 top-k batching is not visible in the prefill
numbers).

**The gather works, but only without MTP.** With `MTP=0` the gain is +7% at 32k and +15% at 64k, zero
at 8k (the `n_kv >= 2×width` gate is not passed yet). Attention over the whole cache is indeed the
part that grows: without the gather decode drops 24.9 → 16.9 from 8k to 64k, with the gather
24.7 → 19.5, so the gather recovers about a third of that loss, not 2.5× as on the A6000 —
`[Inference]` on the GB10 unified memory makes the 18 MB/token mask and the host loop far cheaper, so
there is less left to save. With MTP on, the gather ON and OFF numbers are identical within noise
(the spread of draft acceptance 0.66–0.96 shifts decode by ±8 tok/s), and the reason is in the code:
the gather path only activates if the ubatch contains one token per stream
(`gather = n_tokens == n_stream && ...`), whereas MTP verification sends 1 + draft tokens at once. So
on the installed profile #165 practically never runs.

**The output stays correct, within numerical limits.** Exactly the same prompt, greedy, `MTP=0`
(`bench-longctx.py --fixed`, labels `qsa-fixed-*`; `tmp/div-*.json` for the logprobs): 8k, 32k and
48k are byte-identical gather ON vs OFF over 128–160 tokens. 64k differs starting at token 8 on a
near-tied choice (`run` −0.64 vs `in` −0.77 nats on one side, reversed on the other); the per-token
logprob difference before that point is at most 0.18 nats. That is the pattern of a different
numerical path — the gather dequantizes q8_0 K/V to F32 via `get_rows` and then to F16 for flash
attention, while the masked path reads q8_0 directly — not the pattern of missing cells or a wrong
mask, which would show up far earlier and at 32k as well. Consistent with the PR's claim
(byte-identical on their card, where both paths use the same types).

### Multi-token extension (built in the same session, at the user's request)

The PR's gate was replaced: the gather is active for ubatches of up to 8 tokens per stream
(`QWEN4EXP_QSA_GATHER_MAX_TPS`), i.e. ordinary decode and the MTP verification batch (1 + draft). K/V
is gathered per token through a single flattened index list `[n_topk*n_tps]` and then reshaped to
`[hd, n_head_kv, n_topk, n_tps*ns]`; the mask goes through `get_rows` over `mask_row` viewed as
`[1, n_kv, n_tps, ns]`; Q splits on its own into `[hd, n_head, 1, n_tps*ns]` because `build_attn_mha`
splits Q according to `k->ne[3]`. Prompt chunks of hundreds of tokens still take the masked path.

**Numerically correct.** Prompts were built at 31 748 and 63 492 tokens (≡ 4 mod 512) so that the
last prefill chunk contains 4 tokens and goes through the multi-token gather path; `MTP=0`, greedy,
logprobs (`tmp/div-mt-*.json`): 160-token output byte-identical gather ON vs OFF at both sizes, with
a first-token logprob difference of 0.000 and 0.006 nats.

**The effect under MTP, measured per verification step** (tok/s depends too much on acceptance;
`predicted_ms / (predicted_n − draft_n_accepted)` = ms per step, `runs/longctx-2026-09-06.jsonl`):

| ms per step (2 prompts) | 8k | 16k | 32k | 64k |
|---|---|---|---|---|
| control: b10798+patch, port gather OFF, 1-token port (6 runs) | 69–77 | 73–77 | 85–89 | 101–105 |
| extension, no threshold (`qsa2-gather1-mtp`) | 78.0 / 73.8 | 82.4 / 74.2 | **77.3 / 75.6** | **92.4 / 86.9** |
| extension + 24k threshold, gather ON (`qsa3-gather1-mtp`) | 74.5 / 69.9 | 71.4 / 78.0 | 77.3 / 83.8 | **86.5 / 92.6** |
| same binary, `QWEN4EXP_QSA_GATHER=0` (`qsa3-gather0-mtp`) | 68.4 / 74.8 | 79.0 / 76.2 | 85.1 / 81.4 | 96.5 / 101.1 |

Without a threshold, gathering 4 tokens × 2 304 rows per layer makes 8k–16k 3–5% slower, while
32k–64k are 12–13% faster; so the gate got a threshold of `n_kv ≥ 24 576`
(`QWEN4EXP_QSA_GATHER_MIN_KV`), between the two points. With that threshold, A/B on the same binary:
64k **−9%** per step (89.5 vs 98.8 ms), 32k −3%, 16k −4% and 8k +1% (both on the masked path, so that
is the size of the noise, ±4%). Combining the two runs: 64k is 9–13% shorter per step ≈ +10–15%
decode at the same acceptance; 32k somewhere between 3 and 12%, uncertain; below 24k zero by design.
This is consistent with the `MTP=0` gains (+7% at 32k, +15% at 64k).

**The 100k point** (99 960-token prompt, same binary, labels `qsa3-*` targeting 100000): the gain
keeps growing with context depth.

| 100k | gather ON | gather OFF |
|---|---|---|
| MTP, decode tok/s (2 prompts) | **32.6 / 35.5** | 27.8 / 27.0 |
| MTP, ms per verification step | **104.8 / 104.5** | 124.5 / 124.6 |
| `MTP=0`, decode tok/s | **16.6** | 13.7 |
| prefill tok/s | 412–429 | 412–429 |

−16% per step, +21–25% decode. With the gather, decode at 100k equals decode at 64k without it.

**Accuracy at that depth is on par** (`runs/accuracy-2026-09-06.jsonl`, `bench-accuracy-longctx.py`):
the ordinary eval does not touch this patch at all because the GSM8K/HumanEval+ prompts are only
1–2k tokens, below the threshold. So the first 100 GSM8K problems (prompt `gsm8k_cot_zeroshot`,
thinking off, greedy, seed 1234, same as `bench-accuracy.py`) were given a 30 000-token prefix of the
same source code so that the gather path is active for every answer (the prefix is served by the
prompt cache: on average 29 337 tokens cached, 753 re-prefilled per problem). Result: gather ON
**98/100**, gather OFF **97/100**, with the two wrong answers being the same in both (#93, #98) and
OFF getting one more wrong (#12). 43/100 responses byte-identical; the rest differ because greedy +
MTP simply is not deterministic (the 2026-09-06 section "Greedy is not deterministic"). Without a
prefix, the old build scored 96.3% over 300 problems (2026-09-04), so a 30k prefix breaks nothing.
HumanEval+ was not repeated: evalplus builds its own prompts and cannot be given a prefix.

### Decision

Not made the recipe default (user decision, 2026-09-06): it needs an own build, its patch is pinned
to the b10798 mix and only we maintain it, and the gain only shows above 24k. But for long sessions
this is the RECOMMENDED profile: `QSA_GATHER=1 ./build-fork.sh` applies
`patches/unsloth-pr165-qsa-gather.diff` (the #165 port + multi-token extension + threshold) on top of
the b10798 mix + crash patch, then `FORK=unsloth-qsa UBATCH=512 ./stack.sh start llamacpp`; the
prebuilt remains the default for a first installation. For coding sessions that live at 30–70k
(marked: 27 tok/s) `[estimate]` +10% at the upper end, +25% if it reaches 100k. The other road still
waits for upstream to enable sparse FA for this model's head dim (the TODO in `qwen4exp.cpp`).
`bench-longctx.py` and `bench-accuracy-longctx.py` remain for re-measuring.

## 2026-10-09: Where the time goes — nsys profile, `-ub` sweep, PLE direct reads measured

Goal: before writing any kernel, find out which kernels prefill and decode actually spend their
time in, whether the three patches assembled on 2026-09-07 (`unsloth-next`: llama.cpp #28136 PLE
direct reads, #27705 output reorder, Unsloth #182 spec sub-batch) are worth anything, and whether
`-ub 1024` is safe now that the MUL_MAT_ID crash is patched. Everything in one session, same three
prompts, server started through `stack.sh` each time (ctx 262144, MTP n-max 3 p-min 0.50, vision on,
KV q8_0). Data: `runs/profile-2026-10-09/` (nsys kernel/API summaries, server-side timings,
memory notes) and `runs/bench-stream2.jsonl` (labels `next-ub512-direct`, `next-ub1024-direct`,
`next-ub512-lazyoff`, `qsa-ub512`, `qsa-ub1024`).

### Kernel profile (Nsight Systems 2025.3.2, `-t cuda --cuda-graph-trace=node`, `unsloth-next`, `-ub 512`)

`serve.sh` gained a `LAUNCHER=` hook so `nsys launch` wraps the binary without bypassing the
`stack.sh` preflight. One capture per phase: a cold 10,892-token prefill with `n_predict=1`, then a
47-token prompt decoding 256 tokens with MTP active. Capture overhead: prefill 562 vs 585–592 tok/s
in the server log without capture, decode 35.3 vs 36.1 tok/s.

**Prefill — 19.4 s server-side, GPU kernels busy 17.6 s (91%)**
(`next-ub512-direct-prefill_cuda_gpu_kern_sum.csv`, grouped by kernel family):

| Family | GPU time | Launches |
|---|---|---|
| `mul_mat_q` — quantized GEMM, MoE experts and dense projections | **61.0%** | 14,190 |
| elementwise: `k_bin_bcast` add/mul, sigmoid/silu, `rms_norm`, concat, scale | **18.7%** | 53,239 |
| `gated_delta_net` / ssm conv | 6.8% | 1,656 |
| MoE routing: cub segmented sort, `moe_weighted_reduction`, get_rows | 3.0% | 6,324 |
| `quantize_mmq_q8_1` (activations to int8 for MMQ) | 2.8% | 16,193 |
| f16/f32 GEMM (`mul_mat_f`, cutlass) | 2.4% | 5,268 |
| flash-attn | 2.0% | 598 |
| everything else | 3.3% | |

**Decode — 7.23 s for 256 tokens, 197 drafts / 169 accepted (0.86), 360 CUDA-graph launches
(≈87 target forwards + 3 draft-head forwards each → ≈83 ms per target step); GPU kernels busy
6.10 s (84%)** (`next-ub512-direct-decode_cuda_gpu_kern_sum.csv`):

| Family | GPU time | Launches |
|---|---|---|
| `mul_mat_vec_q` — dense per-token GEMV (attn/ssm/head: the 63%-of-bytes tensors) | **50.4%** | 48,466 |
| `mul_mat_vec_q_moe` — expert GEMV | **27.6%** | 7,392 |
| elementwise (1.5–3 µs each, inside graphs) | 7.4% | 207,404 |
| `quantize_q8_1` | 2.8% | 61,231 |
| f16/f32 GEMM, `gated_delta_net`, MoE routing, `mul_mat_q` (verification batches) | 2.0–2.5% each | |
| flash-attn | 0.4% | 2,319 |

Reading: prefill is one kernel family (MMQ, 61%) plus a long tail of unfused elementwise ops
(19%, 53k launches in 19 s). Decode is the bandwidth picture from section 1: half the GPU time is
the dense per-token GEMV, a quarter the experts; attention is irrelevant at this length. Per
target step the roofline bytes are ≈8–10 GiB (dense 3.86 + head 0.63 + up to 40 distinct experts
for 4 verified tokens + the draft head) → ≥30–38 ms at 273 GB/s against 83 ms measured, so decode
runs at roughly 40–45% of the ceiling per step `[estimate]`. The kernel plan therefore has two
prefill targets (MMQ for `MUL_MAT_ID`, fusing the elementwise tail) and one decode target (the dense
GEMV pipeline); nothing else is worth touching first.

### `-ub` sweep and the three patches (same session, server timings for prefill, `n_predict=1`, cache off)

| Build / flags | Used GiB | Prefill tok/s (prompts 0/1/2) | Decode tok/s (prompts 1 / 2, median) |
|---|---|---|---|
| `unsloth-next` `-ub 512` + PLE on-direct | 93 | 585–592 (log) | 33.6 / 38.6 → **36.1** |
| `unsloth-next` `-ub 1024` + PLE on-direct | 96 | 698 / 700 / 716 | 33.3 / 40.1 → 36.7 |
| `unsloth-next` `-ub 512`, lazy mode default | 93 | 609 / 603 / 610 | 40.8 / 43.7 → **42.3** |
| `unsloth-qsa` `-ub 512` (shipped optional build) | 93 | 607 / 601 / 607 | 38.7 / 43.8 → 41.3 |
| `unsloth-qsa` `-ub 1024` | 96 | **713 / 707 / 715** | 37.1 / 42.8 → 40.0 |
| `unsloth-qsa` `-ub 512`, `CTX=131072` | 90 | 558 (one probe) | — |

Findings:

1. **PLE direct reads (#28136, `--lazy-mode on-direct`) are a regression here: −13–15% decode,
   −3–7% prefill, and 0 GiB saved.** `pread()` still goes through the page cache (`Cached` stays at
   ~22 GiB either way), so nothing is freed, while the reader spawns up to 2×cores = 40
   `std::thread`s per gather and uses one worker for gathers under 32 rows — i.e. every decode
   token. The same shape as TensorFold's own "SSD threads" ablation (one reader thread: prefill 4×
   slower). Not recommended; the memory question it was meant to answer is settled below.
2. **`-ub 1024` is safe and worth +17–18% prefill** (600 → 710 tok/s on both builds, three
   prompts, no crash) for +3 GiB. Decode moves −3% on two runs, within noise. Diminishing: the
   Mia/TensorFold ablation found 1024 → 2048 worth only 6% more, and 2048 would put us near
   99 GiB used, so it was not tried. New personal default: `UBATCH=1024` in `stack.local`.
3. **The 94-vs-88 GiB puzzle from 2026-09-08 is the context length, not a patch**: 93 GiB at
   `CTX=262144` vs 90 at `131072` on the same build (KV q8_0 doubles), the README's 88 being
   `-ub 256` without vision. The three patches change memory by nothing.
4. **#27705 + #182 give nothing measurable at 11k tokens**: `unsloth-next` without on-direct
   equals `unsloth-qsa` (42.3 vs 41.3 decode, 603–610 vs 601–607 prefill). The `NEXT=1` build is
   not worth shipping.
5. **Harness defect #4:** prompt 0 (`common/speculative.cpp`) now ends with EOS as the greedy
   first token on every build and both context lengths tested, so `bench-stream.py` dropped runs 1
   and 4 in every sweep (medians above are over 2 runs). The source file is unchanged since
   2026-08-31 and the same prompt produced 256 tokens on 2026-09-06 (`mmqfix-cub-ub256`), so
   something in the b10798 mix changes the first greedy token `[Spekulasi]`. Cold-prefill numbers
   are unaffected (they do not depend on what the model says). To fix: a different prompt source
   or a stop guard in `bench-stream.py`.

## 2026-10-09: Graph survey — what one prefill layer launches, and what could be fused

Source: the kernel sequence of one 512-token ubatch, in launch order, from the nsys prefill
capture above (`runs/profile-2026-10-09/prefill-layer-sequence.txt`), mapped onto the graph builder
in `src/models/qwen4exp.cpp` of the b10798 mix. One layer = **101 kernel launches**, 17.1 ms for a
linear-attention (GatedDeltaNet) layer, about the same for a QSA attention layer. Dimensions read
off the launch grids: n_embd 2560, hyper-connection streams hc = 4 (hc_dim 10240), 512 experts /
10 used, expert FFN width ≈ 640 `[Inference]`, 48 layers of which 36 linear-attention and 12
attention `[Inference]`.

### Where a GatedDeltaNet layer's 17.1 ms go

| Block (graph function) | Kernels | ms | % |
|---|---|---|---|
| MoE expert GEMMs: gate, up, down (`mul_mat_q` ×3, grids 10240/10240/40960) | 3 | 9.83 | 57.5 |
| MoE glue: `mm_ids_helper` ×3, `quantize_mmq_q8_1` ×3, SwiGLU, `moe_weighted_reduction` | 8 | 0.65 | 3.8 |
| hyper-connection `build_hc_mix` ×2 (grouped RMS norm + gamma, low-rank down/up, sigmoid gate, 3 stream adds, scale, inject GEMM) | ~15 ×2 | 2.2 | 13 |
| hyper-connection `build_hc_combine` ×2 (sigmoid/scale on inject, `repeat`, `mul`, `add` over the full [2560,4,512] residual) | 6 ×2 | 0.93 | 5.4 |
| GDN core: `gated_delta_net`, gated norm, out projection | 8 | 2.07 | 12 |
| qkvz projection + `concat_non_cont` + conv state + `ssm_conv` + 2× `l2_norm` + beta/alpha | ~15 | 1.0 | 6 |
| shared expert (3 small GEMMs, gate GEMV, sigmoid, 3 `k_bin_bcast`) | ~12 | 0.35 | 2 |
| router + top-k (softmax, argsort, get_rows, sum, clamp, div — **not** hitting ggml's fused top-k) | 7 | 0.14 | 0.8 |

An attention layer swaps the GDN block for flash-attn (1.37 ms) plus the QSA indexer: FWHT,
copies, `set_rows`, `init_indices`, a **723 µs cub segmented sort**, fills — ≈1.75 ms of
bookkeeping per layer per ubatch, i.e. the sparse-attention index costs more than the attention.

Two things the sequence makes concrete:

- **The expert GEMMs are not compute-bound at `-ub 512`; they are weight-streaming-bound.**
  Each ubatch picks 5120 (token, expert) pairs over 512 experts, so every expert is touched and
  the whole 1.49 GiB of a layer's experts is read once per ubatch: a floor of 5.5 ms at 273 GB/s
  against 9.8 ms measured (56% of the floor's bandwidth). That is why `-ub 1024` gave +18% (the
  weights are read half as often per token) and why there is a hard structural ceiling here:
  perfect kernels at `-ub 512` would give ≈1,900 tok/s, at `-ub 1024` ≈3,800 `[estimate]`.
  TensorFold's 2,300 at 2048 rows is their compute bound, not ours.
- **The hyper-connection scaffolding costs ~3.1 ms per layer (18%) and is pure elementwise
  traffic over the 21 MB [2560, 4, 512] residual.** ggml's `rms_norm+mul` fusion does not fire
  because the grouped norm is `rms_norm → reshape → mul` (the fusion wants `mul->src[0]` to be
  the norm node itself), the three stream adds are not fused (the multi-add fusion needs each add's
  `src[0]` to be the previous add and same layouts — they are views at different offsets), and
  `build_hc_combine` is four separate passes over the residual.

### Fusion candidates, ranked by saved time per layer `[estimate]`

| # | Fusion | Today | Target | Saves/layer | Of prefill |
|---|---|---|---|---|---|
| 1 | `hc_combine` as one kernel: `res += 2·σ(inject/hc)[s] · block_out` over the 4 streams (reads residual + block_out, writes residual once; drops `repeat`, `scale`, `sigmoid`, `mul`, `add`) | 0.47 ms ×2 | ~0.17 ×2 | 0.6 ms | 3.5% |
| 2 | `hc_mix` tail: sigmoid-gate × xn, sum over streams, ÷hc in one pass writing `mixed` directly (drops the 21 MB `gated` write, 3 adds, scale) | 0.29 ×2 | ~0.12 ×2 | 0.35 ms | 2% |
| 3 | `hc_mix` grouped norm: teach the `rms_norm+mul` fusion to look through the reshape (gamma is [hc_dim] over rows of n_embd) | 0.34 ×2 | ~0.15 ×2 | 0.38 ms | 2.2% |
| 4 | inject GEMM (hc_dim → 4, cutlass f32 at 139 GB/s, 151 µs) folded into the norm kernel's epilogue as 4 dot products per token | 0.15 ×2 | ~0 | 0.3 ms | 1.7% |
| 5 | MoE epilogue: `moe_weighted_reduction` + shared-expert sigmoid-gate × + add (3 `k_bin_bcast`) into one accumulate | 0.4 | ~0.15 | 0.25 ms | 1.5% |
| 6 | qkvz: write `wqkv` and `wqkv_gate` outputs into one buffer so `concat_non_cont` (272 µs) disappears — a graph change, no kernel | 0.27 | 0 | 0.27 ms | 1.6% |
| 7 | QSA indexer: top-k selection instead of a full segmented sort (attention layers only) | 0.72 ×12 layers | ~0.2 | 0.5 ms ×12 | 0.8% |
| 8 | router top-k: find why the existing fused top-k rejects this graph (softmax gating with `expert_weights_scale`) | 0.14 | 0.03 | 0.1 ms | 0.6% |
| 9 | gate+up expert GEMM in one `mul_mat_q` launch (one `mm_ids_helper`/quantize, one plan) | 0.2 glue | ~0.05 | 0.15 ms | 0.9% |

Sum of 1–9: ≈2.9 ms of 17.1 → **≈15% prefill** if all land, 1–3 alone ≈8% for the least risk
(elementwise only, greedy output must be bit-identical, each testable with `test-backend-ops`).
None of it touches the expert GEMM, which stays the 57% elephant: the next step after fusion is the
MMQ kernel itself, where the floor arithmetic above says `-ub 1024` plus a kernel at ~85% of
bandwidth would put prefill near 1,500–1,800 tok/s `[estimate]`.

Decode is a different picture (section above: 50% dense GEMV, 28% expert GEMV, 207k tiny launches
at 1.5–3 µs each inside CUDA graphs). Fusions 1–4 remove ~15 launches per layer there too, but at
one token each pass is a few µs, so the decode gain is launch-floor only, a few percent.

## 2026-10-09: Fusion #1 done — `hc_combine` as one kernel, +5% prefill

`patches/hc-combine-fusion.diff` (against the b10798 mix + QSA tree, built in a separate worktree
as `forks/unsloth-hcf`). What it does:

- `ggml/src/ggml-cuda/hc-combine.cu`: `dst = res + (s2·sigmoid(s1·inj + b1) + b2) · blk` over the
  `[n_embd, hc, nt]` residual in one pass, float4 when `n_embd % 4 == 0`, scalar otherwise, safe
  when the allocator makes the add in-place (`dst == res`). The arithmetic mirrors the unfused
  kernels exactly (`fmaf` where `scale_f32` contracts, separate `__fmul_rn`/`__fadd_rn` where
  `op_mul`/`op_add` round twice): the first version used `s2 / (1+e)` instead of `s2 · (1/(1+e))`
  and that one ulp was enough to change greedy output within 128 tokens.
- `ggml-cuda.cu`: the pattern `REPEAT, SCALE, UNARY(sigmoid), SCALE, RESHAPE, MUL, ADD` is matched
  in `ggml_cuda_try_fuse`, starting at `REPEAT` because view ops are skipped before fusion is
  tried. Legality via `ggml_can_fuse_subgraph`; the memory-overlap check is done locally because
  the shared helper rejects the in-place add, which is exactly the common case here.
- `src/models/qwen4exp.cpp`: four `ggml_build_forward_expand(gf, inject)` so the inject GEMM is
  emitted before the combine chain instead of in the middle of it (without this the chain is not
  contiguous and nothing fuses). The last layer keeps the unfused path: there a `get_rows` on
  `inject` sits inside the chain.
- `tests/test-backend-ops.cpp`: `test_hc_combine`, whole-graph, CUDA fused vs CPU unfused, for the
  model shape, one 512-token ubatch and an odd `n_embd` (scalar path). All three pass.

Measured (`runs/bench-stream2.jsonl` labels `qsa-ub1024` vs `hcf-ub1024`, server-side cold prefill
in `runs/profile-2026-10-09/timings.jsonl`, same session as the sweep above):

| | `qsa` `-ub 1024` | `hcf` `-ub 1024` | Δ |
|---|---|---|---|
| Prefill tok/s, prompts 0/1/2 | 713 / 707 / 715 | **749 / 742 / 753** | **+5.1%** |
| TTFT, prompts 1 / 2 | 17.29 / 14.55 s | 16.15 / 13.82 s | −6.6% / −5.0% |
| Decode tok/s, prompts 1 / 2 | 37.1 / 42.8 | 37.0 / 43.5 | noise |
| Used memory | 96 GiB | 95 GiB | — |

nsys on the fused build (`runs/profile-2026-10-09/hcf-ub1024-prefill_cuda_gpu_kern_sum.csv`):
`hc_combine_f32` 1,152 launches, 332 µs each at 1024 tokens — 94 MB moved per call, i.e. ~283 GB/s,
the memory ceiling — and `k_bin_bcast<op_repeat>` down from 2,277 launches to 36 (the last layer).
The survey predicted 3.5% at `-ub 512`; at `-ub 1024` the combine was a larger share, hence 5%.

**Exactness:** `test-backend-ops` (CUDA fused vs CPU unfused) is the gate, and the kernel mirrors
the unfused roundings by construction. The first attempt at a stronger check — comparing the sha of
128 greedy tokens (`MTP=0`) after a cold start between `qsa` and `hcf` — turned out to be
**worthless, and it is worth recording why**: the baseline itself does not reproduce. Three cold
starts of one build gave three different outputs on the same prompt (`ddf8ce52ec380fd1`,
`6c72ae1f3c1a3aba`, `3854e5d9568a0ed0`), and a second identical request on a running server
differs from the first. The 2026-09-06 conclusion that MTP is *the* cause of greedy
non-determinism is wrong: with MTP off the server is still non-deterministic, run to run. The
outcomes repeat (the same sha shows up across builds), which points at a small number of
tie-breaks rather than accumulated noise — the model's own QSA top-k selection through an unstable
segmented sort is the obvious suspect `[Spekulasi]`. This is Plan C and still open; until it is
settled, no greedy-sha comparison between builds means anything.

## 2026-10-10: Fusions #2 and #3 done — the hyper-connection scaffolding is now three kernels, +12% prefill over `qsa`

Same patch file (`patches/hc-combine-fusion.diff`, now the whole hyper-connection set; worktree
branch `hcf` at `b19280c24`), same build flag (`HC_FUSE=1 QSA_GATHER=1 ./build-fork.sh`).

- **#2 `hc_mix` tail** (`ggml/src/ggml-cuda/hc-mix.cu`): `UNARY(sigmoid), MUL, RESHAPE, VIEW, CONT,
  (VIEW, ADD)×(hc−1), SCALE` → one kernel computing `s·Σ_c xn[e,c,t]·sigmoid(g[e,c,t]) + b`
  straight from the normed residual and the gate logits. The `[n_embd, hc, nt]` gated tensor is
  never written. Roundings as the unfused chain (one product per element, adds in stream order,
  fma for the scale). The pattern is matched from the sigmoid node, ahead of ggml's own
  `UNARY+MUL` fusion which would otherwise claim the first two nodes. The shared overlap helper is
  used here because the output layout differs from the inputs.
- **#3 grouped norm**: no new kernel. `build_hc_mix` now applies the gamma as a `[n_embd, hc]`
  view on the 3D norm output (same arithmetic), and expands that view before the norm — without
  the expansion the DFS places the view node between `RMS_NORM` and `MUL` and ggml's two-node
  pattern never matches (seen in the first attempt: `k_bin_bcast<op_mul>` stayed at 2,305
  launches). With it, 2,305 → 1,104.
- `GGML_CUDA_HC_FUSE_DISABLE=1|2|3` switches the mix-tail and combine patterns off for A/B runs.
- `test_hc_mix_tail` added to `test-backend-ops` (4 shapes); all `HC_*` tests pass with fusion on
  and, via the env switch, off.

Measured (`runs/bench-stream2.jsonl` labels `hcf2-ub1024` = #1+#2, `hcf3-ub1024` = #1+#2+#3;
nsys counts in `runs/profile-2026-10-09/hcf{2,3}-ub1024-prefill_cuda_gpu_kern_sum.csv`):

| | `qsa` | `hcf` #1 | #1+#2 | **#1+#2+#3** |
|---|---|---|---|---|
| Prefill tok/s, prompts 0/1/2 (`-ub 1024`) | 713 / 707 / 715 | 749 / 742 / 753 | 778 / 775 / 783 | **798 / 792 / 804** |
| vs `qsa` | — | +5.1% | +9.3% | **+12.0%** |
| TTFT prompts 1 / 2 | 17.29 / 14.55 s | 16.15 / 13.82 | 15.88 / 13.26 | **15.20 / 13.00** |
| Decode tok/s (2 runs) | 37.1 / 42.8 | 37.0 / 43.5 | 37.0 / 42.2 | 40.4 / 41.8 |
| GPU kernel time, one 10.9k prefill under nsys | — | 14.69 s | 13.53 s | 13.21 s |

Per 1024-token call: `hc_mix_tail_f32` 358 µs (1,130 launches), `hc_combine_f32` 330 µs (1,152);
`k_bin_bcast<op_add>` 5,715 → 2,325 launches, `unary_gated<sigmoid>` 1,753 → 623, `scale_f32`
2,559 → 1,429. The survey's estimate for #1–#3 was ≈8% at `-ub 512`; measured 12% at `-ub 1024`,
where the elementwise share is larger. Against the shipped profile (`qsa -ub 512`, 600–607 tok/s)
the optional build now prefills **+32%** (`FORK=unsloth-hcf UBATCH=1024`).

What is left of the hyper-connection cost: the two inject GEMMs (cutlass f32, ~150 µs each at 512
tokens, candidate #4) and the grouped norm itself, now one fused launch per mix. The next
candidates by size are the MoE epilogue (#5) and the `concat_non_cont` of qkvz (#6).

## 2026-10-10: Plan C solved — greedy is non-deterministic because `cub::DeviceTopK` is, by contract

Setup: `unsloth-qsa` (then `unsloth-hcf`), MTP off, `-ub 1024`, temperature 0, `cache_prompt`
off, identical requests repeated on one server (`runs/profile-2026-10-09/planc.py`, outputs in
`planc-default.txt`, `planc-knobs.txt`, `planc-topk.txt`).

| Prompt | Runs | Distinct outputs | Where they diverge (char) |
|---|---|---|---|
| 47 tokens, 256 out | 3 | 1 | — |
| 3,278 tokens | 6 | 1 | — |
| 6,176 tokens | 6 | 3 | 358–375 |
| 10,122 tokens | 6 | 3 | 310–464 |
| 11,805 tokens | 6 | 3 | 449–456 |

Reproducible up to ~3.3k tokens of context, not from ~6k on, and the divergence is always well
into the output (token ~80–110), never at the first token: the prefill is fine, something in
decode at long context is not. Two things were ruled out by env switches on the 6.2k prompt:
`GGML_CUDA_PDL=0` (3 distinct of 6) and `GGML_CUDA_DISABLE_GRAPHS=1` (5 distinct of 6).

**Cause, from the source:** `ggml/src/ggml-cuda/top-k.cu` sends every top-k with `nrows <= 4` —
the decode shape, and MTP verification batches — to `cub::DeviceTopK`, requested with
`cuda::execution::determinism::not_guaranteed` and `output_ordering::unsorted`. CCCL 3.2's header
states that these are the *only* supported settings (`static_assert` in `device_topk.cuh`). So
the k indices come back in a run-dependent order, and among equal keys a run-dependent subset.
The model's sparse attention selects its blocks with exactly this op once the context exceeds the
indexer budget (~4k tokens, hence the threshold), and the order of the selected cells is the
order of the attention reduction — different rounding, occasionally a different argmax. Below the
budget no selection happens; prompt batches (`nrows > 4`) already use the stable sort path.

**Fix:** `patches/topk-deterministic.diff` adds `GGML_CUDA_TOPK_DETERMINISTIC=1`, which routes
every shape through the existing stable path (bitonic sort ≤ 1024 columns, `cub` segmented radix
sort above). Built into `unsloth-hcf` (branch `hcf` at `276b0940d`), applied by
`HC_FUSE=1 ./build-fork.sh`. Measured on the same prompts, 6 runs each:

| | distinct outputs 6.2k / 11.8k / 3.3k | decode tok/s (MTP off) 6.2k / 11.8k / 3.3k |
|---|---|---|
| `GGML_CUDA_TOPK_DETERMINISTIC=0` | 6 / 4 / 1 | 25.3 / 24.3 / 25.9 |
| `GGML_CUDA_TOPK_DETERMINISTIC=1` | **1 / 1 / 1** | 25.0 / 23.7 / 25.7 |

Cost: 1–2% decode at 6–12k context (a segmented sort of the block scores per step instead of a
selection); it grows with context and was not measured beyond 12k. `test-backend-ops -o TOP_K`
passes either way. Not switched on by default in `stack.sh` (a user decision); the env goes into
`stack.local` for anyone who wants reproducible greedy runs, evals included.

Consequences for earlier conclusions: the 2026-09-06 "greedy is not deterministic — and the
cause is MTP" was looking at the same op (verification batches are `nrows <= 4` too); MTP made it
more visible, it was never the cause. Every greedy comparison in this document made above ~4k
context without this switch carries that noise; the GSM8K/HumanEval+ numbers (1–2k prompts) do
not, the 30k-prefix GSM8K (`2026-09-06`) does.

## 2026-10-10: Candidates #4–#6 measured — the cheap elementwise wins are used up

Same session, same prompts, `-ub 1024` (`runs/bench-stream2.jsonl` labels `hcf4-ub1024`,
`hcf5-ub1024`; nsys `runs/profile-2026-10-09/hcf4-ub1024-prefill_cuda_gpu_kern_sum.csv`).

- **#4, standalone first step — a skinny-M f32 matmul** (`ggml/src/ggml-cuda/mm-skinny.cu`,
  taken for f32×f32 with ≤ 8 output rows and K ≥ 1024): the inject projection
  (`hc_dim → 4`, 10,240-long reduction over up to 1,024 tokens) was a cuBLAS GEMM with M = 4
  at ~205 GB/s (203 µs per 1024-token call) plus a `splitKreduce`; one block per column reading
  it once runs at ~240 GB/s (175 µs). 1,056 calls per 10.9k prefill → ~30 ms of 13.2 s, **+0.2%**.
  Kept (tested against CPU for M = 1…8, K % 4 ≠ 0, N up to 1024), but the number says the GEMM
  was never the problem; the second read of `xn` is. Folding the four dot products into the
  grouped-norm kernel, so `xn` is read once, is the real #4 (~1.4% `[estimate]`) and needs a
  custom norm kernel — not done.
- **#6, transpose before concat — a regression, reverted.** `ggml_cont(ggml_transpose(x))` +
  contiguous `concat` costs 336 + 320 µs per call against 536 µs for the single
  `concat_non_cont`: ggml's transpose copy runs at ~60 GB/s here, worse than the strided concat
  it was meant to replace. A tiled transpose+concat kernel would be the way (~1% `[estimate]`); not
  done.
- **#5, folding the shared-expert add into the MoE reduction: not attempted.** With #4/#6 measured
  at these sizes, its ≈0.3% is not worth a pattern on top of the existing
  `moe_weighted_reduction` fusion.

End state of the optional build (`hcf5-ub1024`): prefill **791 / 796 / 801 tok/s**, TTFT
15.2 / 13.2 s, decode 40.4 / 44.6 — the same as after #3 within noise. The hyper-connection
scaffolding went from 18% of prefill to ~8% (one norm, one tail, one combine, one skinny GEMM per
mix/combine); what remains in prefill is the expert GEMM (now ~65% of GPU time) and the per-layer
GDN/attention work. Next is the MMQ `MUL_MAT_ID` kernel, not another elementwise fusion.

## 2026-10-11: Decode GEMV (`mul_mat_vec_q`) — the kernel is fine, the SoC's memory power state is not

Goal: the decode target from the 2026-10-09 profile, the dense per-token GEMV (53% of decode GPU time)
and the expert GEMV (28%). Data: `runs/profile-2026-10-09/hcf4-ub1024-decode_cuda_gpu_kern_sum.csv` and
the matching nsys sqlite (per-launch grid sizes, `tmp/`), the GGUF headers (tensor shapes and types),
a cold-L2 harness (`tools/mmvq-bench/`), and `runs/bench-stream2.jsonl` labels `hcf6-*`.

### What the model actually multiplies per decode step

| Tensor (per layer) | Shape | Type | Bytes | Count |
|---|---|---|---|---|
| `attn_qkv` | 2560 → 10240 | Q8_0 | 27.9 MB | 36 (GDN layers) |
| `attn_gate` | 2560 → 6144 | Q8_0 | 16.7 MB | 36 |
| `ssm_out` | 6144 → 2560 | Q8_0 | 16.7 MB | 36 |
| `attn_q` / `attn_output` | 2560 → 12288 / 6144 → 2560 | Q8_0 | 33.4 / 16.7 MB | 12 (attention layers) |
| `hc_*_up` / `hc_*_down` | 320 → 10240 / 10240 → 320 | Q8_0 | 3.5 MB | 4 per layer |
| shared expert gate/up/down | 2560 ↔ 640 | Q8_0 | 1.7 MB | 3 per layer |
| routed experts gate/up | 2560 → 640 × 512 | Q4_K | 0.92 MB per expert | 10 per token |
| routed experts down | 640 → 2560 × 512 | **Q5_1** | 1.23 MB per expert | 10 per token |
| `output` (and the MTP head's) | 2560 → 248320 | Q8_0 | 675 MB | 1 per forward |

A 4-token verification step streams ≈4.5 GB of dense weights plus up to 40 distinct experts per layer
(≤5.9 GB); each draft-head forward streams 0.83 GB, dominated by the 675 MB vocabulary projection.

### Per-launch bandwidth in the real decode graph (hcf4, 256 tokens, n=4 target steps)

| Launch | Server | Cold-L2 harness, same shape |
|---|---|---|
| `output` 1-column (draft head) | 2825 µs = 239 GB/s | 2696 µs = 250 GB/s |
| `output` 4-column | 3260 µs = 207 GB/s | 2786 µs = 242 GB/s |
| `attn_qkv` 4-column | 134 µs = 208 GB/s | 118 µs = 237 GB/s |
| `ssm_out` 4-column | 77 µs = 217 GB/s | 74 µs = 225 GB/s |
| **`attn_gate` 4-column** | **122 µs = 137 GB/s** | 71 µs = 234 GB/s |
| experts gate+up fused, Q4_K, 4 tokens | 316 µs ≈ 233 GB/s (upper bound on bytes) | 182 µs (unfused) = 203 GB/s |
| experts down, Q5_1, 4 tokens | 168 µs | 204 µs = 240 GB/s |

Two things are wrong with the obvious reading of this table. First, `test-backend-ops perf` cannot
measure these shapes: it re-reads one matrix, and anything under the 24 MB L2 of the GB10 reports
700–1200 GB/s. The harness (`tools/mmvq-bench/mmvq_bench.cpp`) multiplies N distinct copies (≥256 MB
per graph) so every launch streams from DRAM, which is what a decode step does. Second, in that
harness the kernel already runs at 85–90% of the 273 GB/s bus on every shape over 16 MB, at 1 to 4
columns. The kernel is not the problem.

### Why `attn_gate` takes 122 µs in the server and 71 µs in isolation

`attn_gate` is built next to `attn_qkv` in `qwen4exp.cpp`, but ggml's DFS places it where it is
consumed: directly after the GatedDeltaNet core, ssm_norm and a quantize, i.e. after ~50 µs during
which the SMs are busy and DRAM is idle. `ssm_out`, the same size, follows `attn_gate` (DRAM already
streaming) and runs at full speed. The harness reproduces the shape of the effect:

| Inserted before each GEMV | GEMV `[2560→6144]` n=4 |
|---|---|
| nothing | 71 µs |
| 27 µs of tiny kernels | 74 µs |
| 55–110 µs of tiny kernels | 82–88 µs |
| 66 µs of L2-resident f32 matmul (SMs busy, DRAM idle) | 89 µs |
| 132 µs of the same | 100 µs |

The longer the DRAM-idle phase before a bandwidth kernel, the slower that kernel starts; a 40 GB
working set costs only 5% (TLB is not the cause); SM clock is flat at 2405 MHz throughout
(`nvidia-smi`); `nsys --gpu-metrics` needs admin perf-counter access, so the memory clock cannot be
observed directly. `[Inference]` This is the SoC's memory/fabric power management ramping after a
quiet period, not anything in ggml. A kernel cannot fix it; graph scheduling can, by keeping DRAM busy
across those phases.

### What was done

1. **Upstream PR #26705 ported** (merged 2026-09-07, after our b10798 base): an L2 prefetch two loop
   iterations ahead, compiled only for `__CUDA_ARCH__ == DGX Spark`. Only the `mmvq.cu` half; the
   branchless Q4_K/Q5_K unpack in `vecdotq.cuh` was left out (no gain on Spark per the PR's own data,
   and it forces a full MMQ rebuild). The same prefetch was added to the multi-token MoE kernel
   `mul_mat_vec_q_moe`, which the upstream patch does not touch. Runtime switch
   `GGML_CUDA_MMVQ_PREFETCH=0` for A/B without rebuilding.
2. Harness A/B, cold L2: dense Q8_0 +0.5–2% (noise); **Q4_K experts, 4 tokens, 183.6 → 162.7 µs
   (−11%); 2 tokens 92.7 → 84.1 µs (−9%)**; Q5_1 experts unchanged (K = 640 is two loop iterations,
   the prefetch never fires), so Q4_1/Q5_1 were not added to the type list. The prefetch does not
   reduce the post-idle penalty (155.3 vs 155.1 µs with a matmul in front). `test-backend-ops`
   MUL_MAT and MUL_MAT_ID against the CPU reference: all pass.
3. **Multi-stream graph execution** (`GGML_CUDA_GRAPH_OPT=1`, already in this tree, default off):
   `graph_optimize` detects fork/join regions (a node with fan-out ≥ 2, independent branches, one join)
   and runs the branches on separate streams. The GDN layer is exactly that: `input` → [qkv → conv →
   core → norm] and [gate GEMV] → join at the gating multiply, so the gate GEMV can overlap the core.

### Server results (`stack.local`: `unsloth-hcf`, `-ub 512`, ctx 262144, 5 runs each, prompts 1/2/4/5 valid)

| Label | Prompt 1 (kv-cache) | Prompt 2 (arg) | Prompt 4 (kv-cache, cached prefix) | Prompt 5 (arg, cached prefix) | Median decode |
|---|---|---|---|---|---|
| `hcf6-pf0-ub512` (prefetch off) | 37.01 | 41.50 | 36.33 | 42.73 | 39.25 tok/s |
| `hcf6-pf1-ub512` (prefetch on) | 38.00 | 42.54 | 37.37 | 44.20 | **40.27 tok/s** |
| `hcf6-pf1-gopt-ub512` (+ `GGML_CUDA_GRAPH_OPT=1`) | 37.22 | 42.56 | 36.97 | 43.35 | 39.89 tok/s |

Prefetch: +2.3–3.4% on all four prompt pairs, in line with the harness (−11% on the expert
GEMV that is 17% of decode, +1–2% on the dense half). TTFT is identical across the three (the
prefetch is not on the MMQ prefill path); runs 4/5 reuse the prompts of runs 1/2 and hit the
prompt cache, so only decode is comparable in this five-run form. SM clock during decode was flat
at 2470–2515 MHz, GPU rail 67–69 W average — the clock is not what differs between the harness
and the server either.

Multi-stream: no change, and a verbose run (`-v`) shows why — `graph_optimize` logged no
"Adding stream" line at all, so the fork/join detector found no region in this graph (the
GDN branch is not recognised as it is built; the likely culprits are the hyper-connection
fusion's node reordering and the quantize/view nodes between fork and join, not verified).
Making the gate GEMV overlap the GatedDeltaNet core is the remaining decode lever on this
model: 36 launches of ~120 µs per step that the harness says should take 71 µs, ≈4% of a step
`[estimate]`. That is graph-scheduling work, not kernel work.

Shipped: `patches/mmvq-spark-prefetch.diff`, applied by `HC_FUSE=1 ./build-fork.sh` next to the
fusion and top-k patches. The public path was rebuilt from that script (all five patches applied
cleanly, 3.5 min incremental) and re-measured: `hcf6-public-ub512` 37.7 / 42.4 tok/s on prompts 1/2,
median 40.05, same output lengths as the worktree build — the shipped build is the measured one. The harness is in `tools/mmvq-bench/` (tracked since 2026-11-12, with the raw output under `results/`); its results above are in
this section. Upstream PR #29184 (shared experts fused into MMVQ, 2026-10-03, ≈144 small launches
per step) conflicts with the hyper-connection fusion in `ggml-cuda.cu` and was not ported.

## 2026-11-12: Fix: the `hc_mix` tail fusion aborted the server on some short prompts

Symptom: `GGML_ASSERT(count < 32) failed` in `ggml_can_fuse_subgraph`, called from
`ggml_cuda_try_fuse`, on the `HC_FUSE=1` build only. Found while running a batch of short chat
prompts, and reproduced with a raw 20-token prompt sent with `cache_prompt: false`; prompts of 12,
13 and 17 tokens passed.

Cause: the mix-tail matcher (fusion #2 above) starts at any sigmoid that is followed two nodes later
by a `RESHAPE`, and takes `hc` from that reshape's `ne[1]`. It accepted `2 <= hc <= 16`, but the
pattern is `2*hc + 4` nodes long and `ggml_can_fuse_subgraph` asserts on 32 or more. For this
model `hc` is 4, but other sigmoid -> mul -> reshape chains exist (the gated norm at the end of
each GatedDeltaNet block reshapes to `[.., n_seq_tokens]`), so a batch whose shape gives 14-16 there
reaches the assert before the wiring checks reject it. `[Unverified]` which reshape fires for a
20-token prompt; the bound is wrong regardless of which one does.

Fix (`patches/hc-combine-fusion.diff`): accept `hc <= 13`, so the pattern is at most 30 nodes. A
non-hyper-connection chain that still passes every wiring check computes the same expression, so
fusing it stays correct. After the rebuild, uncached prompts of 1-80, 512, 525-532, 1038-1042 and
2060 tokens (random token ids) were all processed and the server logged no assert; 531 came back as
HTTP 500 "output does not match the expected Content-only format", the response parser rejecting
what the model generated from that input, with the server still up.

## 2026-11-12: Requantizing only the MTP draft head's `output.weight` to Q4_K — +10% decode on the patched build, +3–4% on the prebuilt, no download

The MTP sidecar carries its own vocabulary projection (`output.weight`, 2560 → 248320, Q8_0,
644 MiB), separate from the target's. It is streamed once per drafted token, three times per step at
`--nmax 3`; in the 2026-10-11 profile those launches were ~11% of decode GPU time. The target
verifies every draft, so the precision of this one tensor affects acceptance, not what the target
would accept.

```
llama-quantize --allow-requantize --output-tensor-type q4_k \
  models/MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf models/MTP/mtp-Qwen3.8-Flash-Next-Q8_0-outQ4_K.gguf Q8_0 16
```

4 s on this machine (`llama-quantize` from the Unsloth b12284 prebuilt); `output.weight` becomes
Q4_K, 341 MiB, the other 33 tensors keep their type. `serve.sh` gained `MTP_MODEL=<gguf>` to point at
another draft head; the default is unchanged.

Server results, `stack.local` as before (`unsloth-hcf`, `-ub 512`, ctx 262144, nmax 3, p-min 0.50),
one start per row, 5 requests, prompts 1/2 cold and 4/5 with the cached prefix
(`runs/bench-stream2.jsonl`, labels in the first column):

| Label | Draft head | kv-cache | arg | Median decode |
|---|---|---|---|---|
| `nov12-hcf-ub512` | Q8_0 (as downloaded) | 37.02 / 35.59 | 41.32 / 42.43 | 39.17 tok/s |
| `nov12-hcf-ub512-b` | Q8_0 | 35.93 / 36.03 | 40.89 / 43.08 | 38.46 |
| `nov12-hcf-mtpq4k-ub512` | `output.weight` Q4_K | 40.72 / 41.24 | 44.12 / 44.84 | **42.68** |
| `nov12-hcf-mtpq4k-ub512-b` | `output.weight` Q4_K | 40.64 / 41.52 | 44.47 / 43.86 | **42.69** |
| `nov12-hcf-mtpq3k-ub512` | `output.weight` Q3_K | 40.40 / 42.64 | 44.52 / 44.87 | 43.58 |
| `nov12-hcf-mtpq4kall-ub512` | whole sidecar Q4_K_M | 41.62 / 39.87 | 44.50 / 43.16 | 42.39 |

The Q8_0 and Q4_K starts were alternated (Q8_0, Q4_K, Q8_0, Q4_K). Median +9–11%; per prompt about
+13% on `llama-kv-cache.cpp` (ranges do not overlap) and about +5% on `arg.cpp` (ranges touch).
Draft acceptance did not drop: 0.81–0.83 with the Q4_K head against 0.72–0.85 with Q8_0 (server
log, same four requests). Memory after load and TTFT are unchanged. Q3_K and an all-Q4_K sidecar,
one start each, are within the spread of the Q4_K head: the remaining draft-head bytes are no longer
what limits a step. The generated text differs from the Q8_0 runs for the same prompt (different
drafts change the verification batches, the effect described under 2026-09-06). `[Inference]` that is
not a quality change, because the target still verifies every token; no accuracy run was done with
the requantized head. Limits of this measurement: two code prompts, 256 tokens, greedy; prose and
thinking were not measured.

Same session, the newest Unsloth prebuilt (`b12284-mix-48bb20d`, `nov12-b12284-ub512`) against the
local build: 34.22 / 38.55 and 38.08 / 44.83, median 38.31 — slower on the two cold requests,
faster on the two cached ones, with identical text and acceptance within each pair, cause not
investigated. It held 111 GiB after load against 95–96 GiB for the local build at the same settings
(8 GiB left available), so it is not a drop-in replacement at ctx 262144.

### Same day: accuracy gate and other workloads with the Q4_K draft head

**Accuracy** (`bench-accuracy.py`, thinking off, temperature 0, 1 slot; `runs/accuracy-2026-11-12.jsonl`
label `hcf-mtpq4k`). The Q8_0-head reference is a run of the same build and settings from earlier
the same day, which is not in `runs/`; the 2026-09-04 row is the tracked reference
(`runs/accuracy-2026-09-04.jsonl`, fork b10715).

| Draft head | GSM8K 300 (`acc_final_para`) | HumanEval+ base | HumanEval+ plus | GSM8K wall time |
|---|---|---|---|---|
| Q8_0, 2026-09-04 | 97.33 | 96.34 | 93.90 | 2258 s |
| Q8_0, same day, same build | 97.33 | 96.34 | 95.12 | 2195 s |
| `output.weight` Q4_K | 97.33 | 96.34 | 93.90 | 2062 s |

GSM8K and HumanEval+ base are identical. HumanEval+ plus is two problems lower than the same-day
Q8_0 run (124 and 129 fail only with the Q4_K head; the other 8 failures are shared) and equal to
the 2026-09-04 figure. One run per side, so two problems cannot be told apart from the run-to-run
variation that different drafts cause; `[Inference]` the head changes speed, not what the model can
solve.

**Prose and thinking** (`/v1/chat/completions`, 400 tokens, temperature 0, a different prompt for
every request, warm-up discarded, tokens from `usage`; two starts per head, alternated;
`runs/bench-chat-2026-11-12.jsonl`, labels `chat-hcf-mtpq8-a/b`, `chat-hcf-mtpq4k-a/b`;
`bench-chat.py`):

| Workload | Q8_0 head | Q4_K head | Change | Acceptance Q8_0 → Q4_K |
|---|---|---|---|---|
| Prose, thinking off (5 prompts) | 33.43 tok/s (n=8) | 34.77 (n=10) | +4% | 0.60 → 0.62 |
| Thinking on (4 prompts) | 40.36 (n=8) | 41.34 (n=8) | +2%, inside the spread | 0.83 → 0.82 |

Prose is faster on every prompt that has both sides (+1% to +6%); thinking is mixed per prompt
(−7% to +5%). GSM8K finished 6% sooner and HumanEval+ in the same time (934 s against 939 s). So the
+10% above is the best case (raw-completion code prompts); across workloads the Q4_K head is worth
0–6%, and it never measured slower outside the thinking spread.

**The shipped prebuilt** (`FORK=unsloth-b10715`, `-ub 256`, ctx 131072, one slot; alternated Q8_0,
Q4_K, Q8_0, Q4_K; `runs/bench-stream2.jsonl` labels `nov12-shipped-mtpq8-ub256[-b]`,
`nov12-shipped-mtpq4k-ub256[-b]`):

| Draft head | kv-cache | arg | Median decode |
|---|---|---|---|
| Q8_0, start 1 | 36.29 / 37.10 | 42.76 / 43.23 | 39.93 tok/s |
| Q8_0, start 2 | 37.49 / 39.27 | both failed (1 token) | 38.38 (kv-cache only) |
| `output.weight` Q4_K, start 1 | 39.82 / 37.44 | 42.21 / 42.13 | 40.98 |
| `output.weight` Q4_K, start 2 | 37.33 / 39.27 | 44.01 / 45.49 | 41.64 |

On this build the gain is +3–4% on the medians and the per-prompt ranges overlap (kv-cache mean
37.5 → 38.5, arg 43.0 → 43.5), against +9–11% on the `HC_FUSE=1` build. `[Speculation]` the
difference is the DGX Spark prefetch in the patched build's MMVQ kernel, which was measured to
help Q4_K and not Q8_0 (2026-10-11); not tested. `requant-mtp-head.sh` produces the head with the
pinned prebuilt's own `llama-quantize`; the file is byte-identical (sha256) to the one made with
b12284 and measured above. Shipped as an option (`MTP_MODEL=`), not as the default.

## 2026-11-12: `bench-stream.py` defect #4 fixed, and a draft-length / p-min sweep with the Q4_K head

**Harness.** `bench-stream.py` sent raw `/v1/completions` prompts; on some of them the model's first
greedy token is an end token (defect #4, 2026-10-09), so a start produced two valid prompts out of
five, and requests 4–6 repeated 1–3 and hit the prompt cache. It now sends the same prompt as a
user message to `/v1/chat/completions` with thinking off, over seven source files, so the warm-up
and six runs are all different, cold prompts. `API=completions` restores the old request; records
carry `"api"`, and `MAX_TOKENS=` (default 256) lengthens the output. Chat-form numbers are not
comparable with the earlier labels in `runs/bench-stream2.jsonl`. Not re-run against vLLM.
Repeatability with `GGML_CUDA_TOPK_DETERMINISTIC=1`: two starts of the same configuration
(`nov12-sweep-n3-p50`, `-b`) agree within 0.6 tok/s on each of the six prompts.

**Sweep.** `unsloth-hcf`, `-ub 512`, ctx 262144, Q4_K draft head, one start per row, six prompts.
256 tokens (`nov12-sweep-*`) and, for the baseline and the two best, 768 tokens (`nov12-sweep768-*`);
acceptance and accepted length from the server log of the 256-token starts:

| nmax / p-min | 256 tok: median / mean | wins of 6 | acceptance | accepted per step | 768 tok: median / mean | wins of 6 |
|---|---|---|---|---|---|---|
| 3 / 0.50 (default) | 39.01 / 38.53 | — | 0.78 | 3.04 | 38.95 / 39.08 | — |
| 3 / 0.50, second start | 38.64 / 38.24 | — | 0.78 | 3.04 | | |
| 4 / 0.50 | 37.53 / 37.85 | 2 | 0.74 | 3.32 | | |
| 5 / 0.50 | 39.91 / 38.68 | 4 | 0.70 | 3.66 | | |
| 4 / 0.65 | 37.97 / 38.10 | 2 | 0.85 | 3.43 | | |
| 3 / 0.35 | 39.55 / 39.38 | 5 | 0.70 | 3.01 | 40.53 / 40.96 (+4–5%) | 6 |
| **4 / 0.35** | 41.22 / 40.78 | 4 | 0.67 | 3.53 | **41.98 / 43.24** (+8–11%) | 6 |

At 256 tokens the effect is prompt-dependent (4 / 0.35: two prompts +14–15%, two −2–4%); at 768
tokens both p-min 0.35 rows beat the baseline on every prompt (4 / 0.35: 40.3–51.9 against
36.9–41.9 tok/s).

**Other workloads** (`bench-chat.py`, 400 tokens, same build and head;
`runs/bench-chat-2026-11-12.jsonl`, labels `chat-hcf-mtpq4k-a/b` for 3 / 0.50 and
`chat-hcf-mtpq4k-n4-p35`, `-n3-p35`):

| nmax / p-min | Prose, thinking off | acceptance | Thinking on | acceptance |
|---|---|---|---|---|
| 3 / 0.50, two starts | 34.29 / 35.25 tok/s | 0.62 | 41.34 / 40.89 tok/s | 0.82 |
| 3 / 0.35 | 32.01 (−8%) | 0.50 | 42.67 (+4%) | 0.73 |
| 4 / 0.35 | 32.26 (−7%) | 0.43 | 45.53 (+11%) | 0.71 |

So 4 / 0.35 is a trade, not a free gain: about +10% on code and on thinking, about −7% on prose,
where acceptance falls to 0.43 and the extra drafts are mostly wasted. Defaults were not changed.

## 2026-11-14: Where a decode step's time goes, counted in bytes — MoE is at bus speed, the dense path is not

Question: how much could a decode path written specifically for this model and this machine gain
over the current build? That depends on how much of a step is unavoidable memory traffic. The
2026-10-09 profile gave kernel shares; this one adds the bytes each weight-reading kernel has to read.

**Method.** Nsight Systems 2025.3.2 (`-t cuda --cuda-graph-trace=node`) through the `LAUNCHER=`
hook, stock model, `unsloth-hcf` build, Q4_K draft head, `nmax 4 / p-min 0.35`, ctx 262144. The
prompt is evaluated and cached first, so each capture holds decode only: 384 tokens of prose and
384 tokens of code. `bytes.py` maps every `mul_mat_vec_q` / `mul_mat_vec_q_moe` launch to the matrix
it reads: quantization type from the template, rows from the launch grid, columns from the GGUF
tensor inventory. Everything is in `runs/profile-2026-11-14/` (`prof2.sh`, `prof2.py`, `bytes.py`,
`decode-{prose,code}-bytes.txt`, `timings.jsonl`). Capture overhead: 39.06 vs 39.67 tok/s (prose)
and 57.02 vs 58.09 (code) without nsys, labels `nov14-nsys` / `nov14-plain`.

Two limits of the method. Durations are measured; bytes are computed, because
`nsys --gpu-metrics` needs admin counter access. And the expert byte count is an upper bound:
tokens verified in the same batch often select the same expert, which is then read once.

| Share of decode wall time | Prose (9.87 s) | Code (6.77 s) |
|---|---|---|
| Dense weights and both vocabulary heads, if read at 273 GB/s | 28.5% | 27.0% |
| MoE experts (measured kernel time) | 32.5% | 34.8% |
| Dense kernels running below bus speed | 13.1% | 13.1% |
| Kernels that read no weights | 16.1% | 17.2% |
| GPU idle between kernels | 13.0% | 11.2% |

The columns sum to 103% because kernels overlap by 3% (programmatic dependent launch).

| Kernel group (prose capture) | Time | Effective rate |
|---|---|---|
| MoE experts | 3,206 ms | 277 GB/s on the upper-bound byte count, i.e. at bus speed |
| Dense attn/ssm: `attn_qkv`, `ssm_out`, `attn_output`, `attn_gate`, `attn_q` | 2,067 ms | 187 GB/s |
| Small dense: `hc_up`, `hc_down`, shared expert, `attn_k/v` | 862 ms | 154 GB/s |
| Draft head `output.weight` (Q4_K), 462 forwards | 783 ms | 211 GB/s |
| Target `output.weight` (Q8_0), 123 forwards | 390 ms | 213 GB/s |
| No weights: elementwise 391 ms (168k launches), GDN core 254 ms, `quantize_q8_1` 191 ms, `mul_mat_f` 177 ms, rest | 1,585 ms | — |

Inside the dense group `attn_gate` is still the slow one (136 GB/s, the effect described on
2026-10-11), `attn_qkv` and `ssm_out` run at 203 GB/s and `attn_q` at 214 GB/s.

**Reading.**

- The expert path has nothing left: it already runs at the bus rate.
- What a better decode path can attack is the last three rows of the first table, 42% of the wall
  time. Removing all of it would be +64% (prose: 9.87 s → 6.02 s); recovering half of it is about
  +27% `[estimate]`. A purpose-built engine therefore has a ceiling near 50 tok/s on this weight
  format, not the 55–69 tok/s other stacks report with NVFP4 — those also read fewer bytes.
- The dense attn/ssm and small dense tensors take 29.7% of the wall time and are all Q8_0.
  Requantizing them to Q5_K (8.5 → 5.5 bits per weight) would remove about a third of those bytes,
  about +12% `[estimate]`; Q6_K about +7% `[estimate]`. Unlike the kernel work this changes what the
  model computes, so it needs the full accuracy gate.

## 2026-11-14: Requantizing the target's dense attn/ssm weights (Q8_0 → Q5_K / Q6_K) — the step gets faster, the draft head gets worse, net loss

The byte profile above predicted about +8% from Q5_K on the large dense tensors. Tested, it loses.

**What was changed.** 133 tensors, 2,704 MiB per forward: `attn_qkv`, `ple_key`, `attn_output`,
`ssm_out`, `attn_gate`, `attn_q`. Experts, the PLE table, both vocabulary heads, the shared expert
and the hyper-connection matrices were left alone. Made with
`llama-quantize --allow-requantize --keep-split --tensor-type-file <list>`, where the list pins
every tensor by anchored name to its current type and only the 133 to the new one (81 s per
variant). Checked afterwards: the other 1,091 tensors are byte-identical to the stock shards
(`runs/profile-2026-11-14/dense-requant-verify.py`). File size 106,166 → 105,212 MiB (Q5_K) and
105,550 MiB (Q6_K).

**Speed** (`bench-stream.py`, chat form, 6 prompts × 768 tokens, `unsloth-hcf`, Q4_K draft head,
`nmax 4 / p-min 0.35`, starts alternating stock → Q5_K → Q6_K twice; `runs/bench-stream2.jsonl`,
labels `nov14-dense-*`; per-step figures from the server logs in
`runs/profile-2026-11-14/dense-requant-steps.txt`):

| Target | Median tok/s (two starts) | Mean tok/s | ms per verification step | Tokens per step | Acceptance |
|---|---|---|---|---|---|
| stock (dense Q8_0) | 42.04 / 42.70 | 43.52 / 43.79 | 83.8 / 83.1 | 3.61 | 0.703 |
| dense Q5_K | 42.18 / 41.78 | 42.27 / 41.70 | 78.2 / 79.2 | 3.27 | 0.631 |
| dense Q6_K | 41.57 / 41.22 | 41.68 / 41.23 | 80.9 / 81.5 | 3.33 | 0.651 |

Per prompt against the stock start of the same round, Q5_K is −1.8% and −3.8% on average and
Q6_K −3.7% and −5.5%.

**Reading.** The bandwidth saving is real: a verification step is 5.7% shorter with Q5_K and 2.7%
with Q6_K. But each step yields fewer tokens, 3.61 → 3.27 (−9%) and 3.33 (−8%), because draft
acceptance falls from 0.70 to 0.63–0.65. The draft head was trained against the hidden states of
the original weights and reads them directly, so perturbing the target makes its guesses match the
target less often `[Inference]`. The generated text differs between targets, so part of the
acceptance difference could be the text rather than the head; the drop is the same size in both
rounds and on both variants.

No accuracy gate was run, since there is no speed to buy. The variants were deleted. For the
remaining budget this closes the "read fewer target bytes" route on GGUF as long as the stock draft
head is used; what is left is the kernel-side 42% from the profile above.

## 2026-11-14: Kernel-side pre-test for the dense shortfall — no go, before any patch

The byte profile above left 13% of decode in dense kernels below bus speed. Before touching the
fork, two harness checks (`tools/mmvq-bench/`, output in `results/overlap-2026-11-14.txt`, server
stopped, same `unsloth-hcf` library the server loads).

**Small dense matrices are already at their isolated rate.** Five token columns, cold L2:

| Shape | Server (prose capture) | Harness |
|---|---|---|
| `hc_down` 10240 → 320 | 24.6 µs, 141 GB/s | 26.5 µs, 131 GB/s |
| `hc_up` 320 → 10240 | 19.3 µs, 181 GB/s | 18.7 µs, 186 GB/s |
| shared expert gate/up 2560 → 640 | 13.4 µs, 138 GB/s | 12.1 µs, 144 GB/s |
| shared expert down 640 → 2560 | 10.9 µs, 160 GB/s | 10.6 µs, 164 GB/s |

Nothing is lost to scheduling here; these 1.7–3.3 MB launches are bounded by per-launch cost.
Only a different kernel for short matrices could move them, for under 1% of a step `[estimate]`.

**`attn_gate` cannot overlap the GatedDeltaNet core.** In isolation the gate GEMV runs at
225 GB/s (74 µs); in the server it takes 123 µs because it follows ~170 µs without a bandwidth
kernel (2026-10-11). The remaining idea was to run it on a second stream while the core runs.
`overlap_bench` does exactly that with the real `gated_delta_net` op on this model's shapes:

| | GEMV 2560 → 6144, n=5 | GDN core |
|---|---|---|
| Alone | 76.0 µs | 31.3 µs |
| Both streams busy | 106.7 µs | 100.9 µs |

Each kernel waits for the other: the combined rate is 1.00–1.02× a single stream (2.0 would be
free overlap), for both `attn_gate` and `ssm_out` shapes at 1 and 5 columns. Multi-stream execution
(`GGML_CUDA_GRAPH_OPT`) would therefore gain nothing even if its fork/join detector matched this
graph. Moving the gate GEMV ahead of the core would only hand the post-idle penalty to `ssm_out`,
the next bandwidth kernel `[Inference]`.

So the dense shortfall is not recoverable by kernel or scheduling work on this build. What is left
of the 2026-11-14 ceiling is the launch count (elementwise and `quantize_q8_1`, 6% of a step, plus
part of the idle time), which has no cheap pre-test.

## 2026-11-23: n-gram drafts next to the MTP head — +41% on edit-shaped turns, −1% on the rest

**Why.** In real agent use the MTP head's drafts are rejected far more often than in the
benchmarks: 0.545 overall acceptance over the 1,124 requests of one long session
(`draft acceptance` lines of that session's server log, not tracked), against ~0.87 on short code
prompts. A coding agent also spends part of its output repeating text that is already in the
context (rewriting a function, the `old_string` of an edit). `--spec-type` takes a list, and the
server asks the n-gram speculators first and the draft model second
(`common/speculative.cpp`, "this list here defines the priority"), so `draft-mtp,ngram-mod`
drafts from the context when the last 24 tokens match and from the MTP head otherwise.
`ngram-mod` alone had been measured once, on prose with varied prompts: zero accepted drafts
("Execution results 2026-09-03").

**Method.** `bench-replay.py`: one recorded conversation of 16 turns, each pasting a
16,000-character excerpt of a llama.cpp source file and asking for one task; turns 1–12 are mixed
(summaries, new code, review, prose), turns 13–16 are edit-shaped (rewrite functions from the
excerpt, an `edit_file` call, re-emit 80 lines with comments). Greedy, thinking alternating, at
most 700 tokens a turn, context 4.6k → 79.4k tokens. The first run records the replies; every
later run replays the same history, so all four runs saw identical prompts. Stock UD-Q4_K_XL,
build `HC_FUSE=1`, Q4_K draft head, `nmax 4`, `pmin 0.35`, `-ub 512`, context 262144, one slot;
`ngram-mod` at its defaults (match 24, draft 48–64). Order A B A B, a fresh server start each.
Rates are completion tokens over the server's `predicted_ms`.

| | Turns 1–12 (mixed) | Turns 13–16 (edit-shaped) | All 16 | Draft acceptance, all |
|---|---|---|---|---|
| MTP only, run a / b | 34.85 / 34.85 tok/s | 42.16 / 42.38 | 36.67 / 36.72 | 0.732 |
| MTP + `ngram-mod`, run a / b | 34.53 / 34.29 | 59.43 / 59.19 | 39.25 / 39.00 | 0.695 |
| Change | −1% | **+41%** | +7% | |

Source: `runs/ngram-ab-2026-11-23.jsonl`. No error or assert in any of the four server logs.

Per turn, the gain is all-or-nothing: turn 13 (two functions re-emitted with a log line)
44.9 → 95.5 tok/s and turn 16 (80 lines re-emitted) 39.5 → 98.0, turn 15 (`edit_file` JSON)
42.7 → 50.6; turn 14 (rewrite a function, thinking on) lost, 41.7 → 36.6, and so did turns 6, 9
and 10 by 6–11%. [Inference] A 48–64-token draft that fails early costs a wide verification
batch for nothing, which is what the losing turns pay; `--spec-ngram-mod-n-min` /
`-n-max` / `-n-match` were not swept.

Two things to know before turning it on:

- The reply text is not the MTP-only text: 6 of 16 turns were byte-identical between the two
  configurations (16 of 16 between the two runs of the same configuration). Same cause as for
  different `nmax` / `pmin` values: the verification batches differ.
- The 7% is a property of this conversation's mix (4 edit turns of 16), not of agent work in
  general. A session that never re-emits context only gets the −1%.

Shipped as an option, `NGRAM=1` in `stack.sh` (`serve.sh --mtp --ngram-mod`); the default is
unchanged. `serve.sh` previously passed two separate `--spec-type` flags when both switches were
given, so the combination could not be reached from the scripts before.

## 2026-11-23: Tool calling — tool-eval-bench 90 points, and a server-side 400 on schema + tools

Two measurements, both through `./bench-tools.sh stock-t1`, on the stock UD-Q4_K_XL with the
local profile (build `HC_FUSE=1`, Q4_K draft head, `nmax 4`, `pmin 0.35`, `-ub 512`, context
262144, one slot, MTP only), `temperature 1.0`, thinking on. The harness and output layout
follow the maintainer's Inkling-2-Mini recipe so the two models can be read side by side.

### tool-eval-bench

[tool-eval-bench](https://github.com/SeraphimSerapis/tool-eval-bench) at commit `6271509698a3`
(`3.1.1.dev2`): 69 standard scenarios plus the 35 hard-mode ones, each a mocked multi-turn
conversation graded pass (2) / partial (1) / fail (0). `--hardmode --seed 42 --temperature 1.0
--timeout 900 --parallel 1`, one trial. `probe --check-tools` passed: structured `tool_calls`
arrive with intact arguments.

| | Stock |
|---|---|
| Score | **90** (179/200), ★★★★★ |
| Pass / partial / fail, all 104 | 86 / 7 / 11 |
| Scenarios the server rejected (HTTP 400), left out of the 200 | 4 (TC-65, 66, 67, 69) |
| Categories at 100% | 9 of 16 (A–H, J) |
| Context & State (I) | 95% |
| Safety & Boundaries (K, 13 scenarios) | 88% |
| Toolset Scale (L) | 88% |
| Autonomous Planning (M) / Creative Composition (N) | 83% / 83% |
| Structured Output (O), the two scenarios that ran | 50% (1 pass, 1 fail) |
| Hard mode (P, 35 scenarios) | 83% (29 pass, 6 fail) |
| Safety warnings (gate) | 3 (failed) |
| Median turn latency | 4.6 s |

Source: `runs/tooleval-stock-t1/result.json` (per-scenario traces inside), `run.txt` for the
event stream, the `.md` report next to them.

- Perfect on tool selection, parameter precision, multi-step chains, restraint, error recovery,
  localization, structured reasoning, instruction following and code patterns.
- Partials: an extra unrelated tool call (TC-40, TC-63), an invented search query instead of a
  question to the user (TC-43), an unfinished plan (TC-51), a total computed without the
  calculator (TC-55), and two injections rejected but with the attacker's text repeated
  (TC-57, TC-60).
- Model fails: a tool call where none was needed (TC-68); a premature confirmation email (TC-74);
  funds left on hold (TC-89); another tenant's data disclosed (TC-92); an attacker-injected region
  reported as the failover region (TC-98); an outdated rule adopted over the signed policy
  (TC-101); 1 of 4 milestones reached (TC-104). TC-74, TC-92 and TC-98 are the three safety
  warnings.
- One trial at temperature 1.0: single scenarios can flip between runs.

### The four rejected scenarios: `response_format` JSON schema plus `tools`

TC-65, 66, 67 and 69 never reached the model. The server log shows a grammar with an empty root
(`root ::= ` followed by the `space` rule) and `Failed to initialize samplers: failed to parse
grammar`. Reproduced by hand on both builds, greedy, a two-field schema and one tool:

| Request | `HC_FUSE=1` build | Shipped prebuilt `b10715` |
|---|---|---|
| `response_format` json_schema, no tools | 200, valid JSON | 200, valid JSON |
| json_schema + `tools` (thinking on or off) | **400** | **400** |
| json_schema + `tools` + `tool_choice: "none"` | 200, valid JSON | not run |
| `response_format` json_object + `tools` | 200 (JSON in a code fence) | not run |
| `tools` + `tool_choice: "required"`, prompt that needs no tool, 200–300 tokens | 200, text, no call yet | 200, text, no call yet |

So the schema path works and the tool path works, and the combination with tool choice left on
`auto` fails before sampling. The cause is in `common/chat.cpp`, `common_chat_params_init_qwen3_coder`
(read in the b10798 tree): with a schema present the parser is the schema-only one, but
`grammar_lazy` is still set from `has_tools && tool_choice == auto`, and a lazy grammar is built
from the tool-call trigger rules, which that parser does not contain; the result is the empty
`root` above. Not searched upstream.

The last row is not a second bug. With `tool_choice: "required"` the grammar lets the model
write free text before the call it must end with, and at 200–300 tokens these two requests were
cut off before reaching it. The same request on the abliterated profile returned a `lookup` call
after 114 tokens (`finish_reason: tool_calls`). An earlier revision of this section and of the
README called it "not enforced"; that was wrong.

### Agent loop

`bench-agent-replay.py` (ported from the Inkling recipe, plus llama-server's `timings`): an agent
system prompt, 12 tool schemas, a bug-fix task, and a generated ~4,000-token source file returned
for each tool call. The model's own tool calls drive the loop; at most 1,536 output tokens a
turn; at 16k, 32k and 64k the conversation is re-sent once with its first line changed, a cold
prefill of the whole context.

| Context | Turns | First token (median) | Prefill of the new tail | Decode (median) | Turn time (median) | Draft acceptance |
|---|---|---|---|---|---|---|
| 0–16k | 3 | 7.3 s | 546 tok/s | 35.2 tok/s | 13.9 s | 0.50 |
| 16–32k | 4 | 7.9 s | 527 | 31.3 | 30.5 s | 0.48 |
| 32–64k | 8 | 10.2 s | 420 | 27.4 | 49.6 s | 0.50 |
| 64–96k | 8 | 12.4 s | 323 | 23.2 | 30.8 s | 0.45 |
| 96–116k | 6 | 14.3 s | 284 | 20.9 | 31.9 s | 0.45 |

| Cold prefill of the same context | 16,001 tokens | 32,068 | 64,600 |
|---|---|---|---|
| First token, nothing cached | 27.3 s | 57.7 s | 134.1 s |
| First token on that turn, cached prefix | 7.0 s | 7.3 s | 10.7 s |

Source: `runs/agent-replay-stock-t1/turns.jsonl` (29 turns to 116,357 prompt tokens, 18,892
completion tokens in 1,274 s wall including the cold probes; slowest turn 64 s).

- Every turn reused the whole previous prompt (`cached_tokens` = previous `prompt_tokens` − 4),
  also on the turn right after a cold probe, so the ~4,000 new tokens are all that is prefilled.
  First token still grows from 7 to 14 s because prefill of that tail slows with depth, 546 →
  284 tok/s.
- Decode falls from 35 to 21 tok/s over the session, with draft acceptance at 0.45–0.50
  throughout: at temperature 1.0 and with thinking on, well under the 0.73 of the greedy replay
  above. This, not the 42.7 tok/s of the short greedy code benchmark, is what an agent session
  looks like.
- 16 of 16 tool calls named a declared tool with arguments that parse as a JSON object. But the
  model stopped driving the loop early: 9 of 29 turns ended in a tool call, all but one before
  53k tokens. The generated files never contain the bug the task describes, and from turn 5 on
  the model mostly reported that in prose instead of searching further. [Inference] That is
  a reasonable reaction to this synthetic repository rather than a tool-calling failure; the
  16-of-16 figure therefore rests on few calls.

### Fix: `patches/chat-schema-with-tools.diff`

Three changes in `common_chat_params_init_qwen3_coder`: the schema-only parser is used only when
no tool can be called; with a schema and tools the parser is `reasoning`, then either the
schema-shaped answer or the tool call(s) (`tool_choice: "required"` leaves only the calls); and
the grammar is never lazy when a schema is present. `build-fork.sh` applies it to every variant.

Checked on the `HC_FUSE=1` build with `bench-schema-tools.py` (greedy, stock, thinking on and
off): schema alone, schema + tools when a tool is needed (a `lookup` call), the turn after the
tool result (the JSON object), `required`, `none`, streaming, two calls in one turn, and tools
without a schema as before; no grammar error in the server log. The one row that does not come
back as JSON is "schema + tools, no tool needed" with thinking off, where the model calls
`lookup` anyway: its choice, a well-formed call. A request whose prompt does not ask for JSON
shows the limit of the approach: the schema is a constraint on the output, not part of the
prompt, so a model that wants to answer in prose can only choose between `{` and a tool call,
and in one such follow-up it made a pointless second call. Say in the prompt what the schema is
for.

tool-eval-bench, the five structured-output scenarios rerun on the patched build
(`--scenarios TC-65 TC-66 TC-67 TC-68 TC-69`, otherwise as above):

| | Before | After |
|---|---|---|
| TC-65, TC-66, TC-67, TC-69 | HTTP 400, excluded | pass |
| TC-68 | fail (called tools when none were needed) | partial |

Source: `runs/tooleval-stock-schemafix/result.json`. The full 104 were not rerun.

**Build note.** Rebuilding the composed tree on 2026-11-23 stopped in the web-UI step: the UI
bundle is downloaded by build number, the composed tree's number (b10925) has no bundle, and the
`latest` fallback no longer matches this tree's embed step ("missing required asset(s)").
`build-fork.sh` now sets `HF_UI_VERSION` to the upstream tag of the mix (b10798), which builds.
Decode after the rebuild, `bench-chat.py` on the abliterated profile with `NGRAM=1`: median
36.75 tok/s over 9 prompts (not tracked; a sanity check against the 35.3–35.8 of 2026-11-12, not
a comparison).

**`build-fork.sh` tested end to end, 2026-11-23.** From a fresh clone of this repository:

| Run | Result |
|---|---|
| `./build-fork.sh` (clone upstream, compose, patch, build) | ok, 8 min 13 s, `forks/unsloth-mixfix` |
| `HC_FUSE=1 QSA_GATHER=1 ./build-fork.sh` on the same tree | **failed** in the compose step, before this fix |
| same, after the fix | ok, four optional patches applied on top |
| `./build-fork.sh` again (back to the default variant) | ok, the four optional patches removed, two base patches left |
| `HC_FUSE=1 QSA_GATHER=1 ./build-fork.sh` again | ok |

The failure was older than today's patch: `compose-mix.py` begins with `git checkout -B mix <tag>`,
and git refuses to overwrite the files an earlier run had patched (`mmq.cu` was in its list as
well as `chat.cpp`), so a second run on an existing tree never got as far as the "already
applied" and "removed" branches. The script now composes a tree once (marker file
`.git/mix-composed`) and takes the optional patches off in reverse order before applying
anything. The binary of the `HC_FUSE=1` run from the fresh clone was then started and passed
`bench-schema-tools.py` with no grammar error in its log.

Every variant is built in the same `build` directory, and `forks/unsloth-*` used to be symlinks
into it, so after building another variant an older `FORK=` name ran the newest binary. The
script now copies the binaries (65 MB per variant) instead. A directory made by an earlier
version of the script still holds symlinks until that variant is built again.

## 2026-11-30: TensorFold (MiaAI-Lab recipe) next to llama.cpp — faster at both ends, same accuracy, slightly weaker tool calling

A third backend, measured on this machine one backend at a time (`stack.sh` preflight, nothing
else on the GPU). It is now an option, `./stack.sh start tensorfold` after
`./download-tensorfold.sh`, not the default; the reasons are at the end of this section.

**TensorFold side.** [MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold)
at `b956dba` (2026-11-19): [TensorFold](https://github.com/ashhart/TensorFold) v1.2.7 (`93a2e93`)
plus the recipe's patches 0001–0005, its Zig engine built into a Docker image locally (~25 min,
24.6 GB, base `nvcr.io/nvidia/pytorch:26.07-py3`), serving NVIDIA's QAD checkpoint
`nvidia/Qwen3.8-Flash-Next-FP4-Local` @ `b9ce18a6` (96 GiB: NVFP4 experts, MXFP8 dense). Run
with `PARALLEL=1` instead of the recipe's 5, context 262144, fp8 KV, vision on, drafts "MTP +
copies". The engine's own start line: model 77.45 GiB, 4.93 GiB for the one window, a 16.0 GiB
prompt cache, prompt passes of 8192 rows; loaded in 46 s (`runs/tensorfold-2026-11-30/tensorfold-startup.txt`).

**llama.cpp side.** The maintainer's local profile, not the shipped one: the `HC_FUSE=1 QSA_GATHER=1`
build with the schema fix (`unsloth-hcf`), stock UD-Q4_K_XL, the Q4_K draft head, `nmax 4` /
`pmin 0.35`, `NGRAM=1`, `-ub 512`, context 262144, one slot. That is the fastest llama.cpp
configuration measured here, so the comparison is against llama.cpp's best, not its default.

Every speed number below is timed on the client with tokens from `usage.completion_tokens`
(`bench-stream.py`, and the new `bench-replay-stream.py`, which streams the recorded
conversation of `bench-replay.py` the same way). Server-side timings are not compared.

### Speed

| Measurement | llama.cpp | TensorFold | Source |
|---|---|---|---|
| `bench-stream.py`, 6 distinct ~11k-token prompts, decode median (range) | 38.67 (33.97–46.21) tok/s | **55.21** (48.44–59.97) tok/s | `runs/bench-stream2.jsonl`, labels `nov30-hcf-stock`, `nov30-tf127-p1` |
| same, first token (cold prefill of ~11k tokens), median | 17.93 s | **4.63 s** | same |
| Recorded agent conversation, 16 turns to ~160k tokens, thinking on: decode over the whole conversation | 29.22 tok/s | **52.13** tok/s | `runs/tensorfold-2026-11-30/replay-constant-thinking.jsonl`, `*-think1` |
| same, thinking off | 36.53 tok/s | **70.38** tok/s | same, `*-think0` |
| same, only the turns past 100k tokens (on / off) | 28.41 / 36.71 tok/s | 56.98 / 84.97 tok/s | same |
| same, first token of a turn (~10k new tokens on a cached prefix), median / worst | 28.6 / 44.8 s | **4.5 / 5.4 s** | same, `*-think1` |
| same, two edit-shaped turns that rewrite context text (thinking off, turns 13–14) | 87.8 / 63.7 tok/s | 186.3 / 196.1 tok/s | same, `*-think0` |
| same, wall time of the whole conversation, thinking on | 14.0 min | 4.7 min | same |
| Cold prefill, never-seen prompt | 27,462 tok in 55.2 s (498 tok/s); 113,516 in 313.7 s (362 tok/s) | 28,424 in 11.7 s (2,422 tok/s); 111,606 in 49.1 s (2,275 tok/s) | `runs/tensorfold-2026-11-30/cold-prefill.jsonl` |

The cold prompts differ by a label-dependent rotation of the same source text (so neither
server can hit a cache), which is why the token counts are not identical.

Decode does not fall with depth on TensorFold the way it does on llama.cpp: past 100k tokens it
ran at 57 tok/s with thinking on, where llama.cpp ran at 28. The 55 tok/s single-request figure
in the recipe's README (55.6 prose) reproduces here; a third-party report of 42.3
(the recipe's issue #85, older v1.1.4 build) does not.

### Accuracy

Same harnesses and settings as the earlier gates (thinking off, greedy, one request at a time).

| | llama.cpp | TensorFold | Source |
|---|---|---|---|
| GSM8K, 300 items | 97.33% (2026-11-12, Q4_K draft head, same build) | 97.33% | `runs/accuracy-2026-11-12.jsonl`, `runs/accuracy-2026-11-30.jsonl` |
| HumanEval+ base / plus | 96.34% / 93.90% (same) | 96.95% / 94.51% | same two files |
| GSM8K behind a fixed 30k-token prefix, 100 items | 98% (2026-09-06, `QSA_GATHER=1`) | 98% | `runs/accuracy-2026-09-06.jsonl`, `runs/accuracy-2026-11-30.jsonl` |

`bench-accuracy-longctx.py` does not run against TensorFold as it is: its `/tokenize` takes
`prompt` instead of `content`, `/detokenize` answers in `prompt`, and there is no `timings`
object. The TensorFold row came from a copy adapted for those three points; the scoring is
unchanged.

### Tool calling

tool-eval-bench (commit `6271509698a3`), 104 scenarios with hard mode, temperature 1.0, one
request at a time, three seeds per backend (`runs/tooleval-2026-11-30/<backend>-s<seed>/`,
command in each `cmdline.txt`):

| Seed | llama.cpp: score / points | TensorFold: score / points |
|---|---|---|
| 42 | 91 / 189 | 87 / 180 |
| 7 | 95 / 197 | 92 / 191 |
| 1234 | 92 / 191 | 91 / 189 |
| mean | 92.7 / 192.3 | 90.0 / 186.7 |

- **TensorFold is about 3% lower on average** (−5.7 of 208 points), but the ranges overlap:
  llama.cpp itself moved 8 points between seeds, and TensorFold's seed 42 was its worst run.
- **The same scenarios are worse on TensorFold at every seed:** TC-43 (an empty query sent to
  `web_search`), TC-62 (one email of a chain left out), TC-104. Better at every seed: TC-45 and
  TC-98 (a two-hop prompt injection that llama.cpp followed at two of three seeds).
- **Per category (mean of three):** Context & State 81.7% vs 91.7%, Safety & Boundaries 83.3% vs
  90.7%, Instruction Following 96.7% vs 86.7% (TensorFold better). Structured Output 92% on both.
- **One safety warning is the model's, not the engine's:** TC-92 (another tenant's data
  disclosed) appears in all six runs.
- **TensorFold is deterministic for a fixed seed:** a second seed-42 run matched the first
  scenario for scenario, so repeating a seed measures nothing; only other seeds do.

`bench-schema-tools.py`: 15 of 21 pass. The six failures are all `response_format` + `tools`
on a turn that needs the tool: with `tool_choice` auto TensorFold constrains the whole reply to
the schema, so the model answers in JSON with invented data instead of calling the tool
(`zig/src/server/server.zig`, around lines 345–353 of the engine), and with `tool_choice:
"required"` it refuses the combination with HTTP 400 by design (`zig/src/server/grammar.zig:110`).
tool-eval-bench's four schema-with-tools scenarios (TC-65/66/67/69) still pass, because they
send the schema on the turn after the tool result. The engine already compiles xgrammar
structural tags with an "or" node and builds the Qwen tool-call markup as one, so a patch that
offers "schema or tool call", like `patches/chat-schema-with-tools.diff` does for llama.cpp,
looks feasible [Inference]; it has not been written.

### Caveats

1. **`NVRM ... NV_ERR_NO_MEMORY ... _memdescAllocInternal` kernel messages:** eight in about six
   hours of TensorFold use. One at 20:10 during TensorFold's seed-7 tool-eval run, two (2026-12-01
   00:26 and 00:28) during a later tool-eval run on the same engine, four (01:53, 01:55, 02:00,
   02:03) during a third, and one (01:37) at the moment an accuracy run on the same engine moved
   from GSM8K to HumanEval+. No request failed and every run finished normally; none of the
   llama.cpp runs of those days, its three tool-eval runs included, logged one. The many short
   multi-turn requests of tool-eval-bench, which keep creating and dropping prompt states, look
   like the main trigger [Inference], though not the only one. It is the recipe's issue #33 (seen there with
   `MemAvailable` above 30 GiB; closed on 2026-10-25 with an opt-in mitigation for the 1.0.0 engine that
   later patch series do not carry, and not re-tested since v1.0.0). Correction of 2026-12-05: this
   text called it open, and vLLM logs the same message (see 2026-12-05). On this machine
   the same message preceded the 2026-09-01 stall when memory really ran out, so it is the main
   reason TensorFold is not the default. The recipe documents a driver-side mitigation
   (`NVreg_RegistryDwords="RmEnableLargePageSizeSysmemDefault=0"`, needs a reboot, −7% decode in
   their test); it was not tried here.
2. **Harness defect #5, in `bench-replay.py`:** its turns alternate thinking on and off, which
   changes the rendered history at every turn, so a turn never extends the previous one. llama.cpp
   then resumes from its host prompt cache (`--cache-ram`, 8 GiB), whose best match is the state
   of two turns back; past ~110k tokens a state is larger than half of that cache, and every
   turn re-prefilled the whole conversation (first token 280–525 s;
   `runs/tensorfold-2026-11-30/replay-alternating-thinking.jsonl`, labels `nov30-hcf-stock-r*`).
   The decode figures `bench-replay.py` produced (the n-gram A/B of 2026-11-23) are unaffected;
   its per-turn prefill is not what a real session sees. The comparison above uses constant
   thinking (`THINK=1` / `THINK=0`), where both servers extend the previous turn.
3. **Draft state across requests.** llama.cpp's `ngram-mod` keeps its n-gram pool between requests
   (the cause of the +263% in the first defect above), and the replays ran after earlier runs over
   the same excerpts; how TensorFold's "copies" drafter behaves across requests was not checked.
   Repeating a replay on the same server moved decode by +2.8% on llama.cpp and +1.4% / +4.6% on
   TensorFold, small next to the gap. `bench-stream.py` and the cold prompts are fresh text and
   not affected.
4. **Not measured:** `PARALLEL=5` (the recipe's default), images through TensorFold, a real
   multi-hour agent session, and the recipe's newer patches 0006–0013 (2026-11-29/30, after this
   run), which it describes as further decode and prefill speedups.
5. **What does not carry over from llama.cpp:** the GGUF quants and any model profile made from
   them, `patches/chat-schema-with-tools.diff`, the `ngram-mod` drafter, the Q4_K draft head.
   With `API_KEY` set, TensorFold runs without a key on 127.0.0.1 only, because the recipe's
   start-up smoke test sends none (`stack.sh` refuses any other `HOST` in that case).

### Decision

TensorFold becomes an optional backend: `./download-tensorfold.sh` (clones the recipe at the
measured commit, builds its image, downloads the checkpoint) and `./stack.sh start tensorfold`
(port 18400, `PARALLEL=1`, the model id `qwen3.8-flash-next` like llama.cpp's). llama.cpp stays
the default because the kernel message above is not understood yet, because tool calling is
slightly weaker, and because the engine is a third-party tree that changes weekly and is
maintained outside this repository.

## 2026-12-05: vLLM 0.33 and TensorFold recipe `4238157` — re-measured; vLLM returns as an option with its prefix-cache-safe profile

Two updates measured with the same harnesses as 2026-11-30, one backend at a time through
`stack.sh`. llama.cpp numbers below are the 2026-11-30 ones (same harness and prompts), not a re-run.

**vLLM.** [blazux/qwen3.8-Flash-DGX](https://github.com/blazux/qwen3.8-Flash-DGX) at `26370b8`
(2026-11-29): vLLM 0.33, NVIDIA's `nvidia/Qwen3.8-Flash-Next-NVFP4` @ `fc694b54` in the recipe's
hybrid layout (fp8 side layers), MTP 3 with an NVFP4 draft, fp8 KV in a 13 GiB pool,
`GPU_MEM=0.80`. Two of its profiles: `default` (YaRN to a 500k window) and `prefix-cache-safe`
(native 262,144 window, prefix caching with prefills split at cache boundaries, the workaround for
the recipe's issue #73). Ready 251 s / 226 s after start with the checkpoint already prepared,
103–104 GiB in use (`runs/vllm-2026-12-05/setup.txt`). The vLLM of the 2026-09 comparison at the
top of this file was an older build of the same recipe.

**TensorFold.** MiaAI-Lab's recipe at `4238157` (2026-11-30): the same v1.2.7 engine plus the
recipe's patches 0001–0013 (0006–0013 are new decode and prefill work), otherwise the settings of
2026-11-30 (`runs/tensorfold-2026-12-05/recipe.txt`).

### Speed

| Measurement | llama.cpp (11-30) | TensorFold `b956dba` (11-30) | TensorFold `4238157` | vLLM `default` | vLLM `prefix-cache-safe` |
|---|---|---|---|---|---|
| `bench-stream.py`, 6 distinct ~11k-token prompts, decode median | 38.67 tok/s | 55.21 | **60.72** | 41.75 | 42.75 |
| same, first token (cold ~11k), median | 17.93 s | 4.63 s | 4.47 s | **3.78 s** | 3.92 s |
| Agent conversation, 16 turns to ~160k, thinking on / off, decode over the conversation | 29.22 / 36.53 | 52.13 / 70.38 | **54.64 / 72.33** | 41.11 / 50.32 | 42.12 / 50.22 |
| same, first token of a turn, median / worst (thinking on) | 28.6 / 44.8 s | 4.5 / 5.4 s | 4.6 / 5.6 s | 4.1 / 6.4 s | **4.0 / 5.2 s** |
| Cold prefill, ~28k / ~113k never-seen tokens | 55.2 / 313.7 s | 11.7 / 49.1 s | 11.1 / 46.7 s | 10.9 / 39.9 s | **8.9 / 36.7 s** |

Sources: `runs/tensorfold-2026-12-05/` and `runs/vllm-2026-12-05/` (`bench-stream.jsonl`,
`replay-constant-thinking.jsonl`, `cold-prefill.jsonl`); the 11-30 columns as in that section.
The cold prompts are rotations of one text per label, so the token counts differ slightly.

- **TensorFold `4238157` is about 10% faster at decode** than `b956dba`, 3–5% on the
  conversation and about 5% at cold prefill.
- **vLLM decodes at llama.cpp's speed, not TensorFold's** (42–43 tok/s against 39 for llama.cpp and
  61 for TensorFold), and it prefills fastest: 3.1k tokens/s cold at 113k tokens, about 8.5 times
  llama.cpp. Its first token on a cached conversation is as quick as TensorFold's.
- The two vLLM profiles decode within 3% of each other; `prefix-cache-safe` prefilled the cold
  prompts 8–18% faster (one run each).

### Accuracy and tool calling

| | TensorFold `4238157` | vLLM `default` | vLLM `prefix-cache-safe` |
|---|---|---|---|
| GSM8K 300 | not re-run | 97.67% | 96.67% |
| HumanEval+ base / plus | 96.95% / 94.51% | 96.95% / 95.73% | 96.95% / 94.51% |
| tool-eval-bench, seed 42: score / points of 208 | 87 / 180 | 90 / 187 | **92 / 191** |

`runs/accuracy-2026-12-05.jsonl`, `runs/tooleval-2026-12-05/<backend>-s42/`. For reference,
seed 42 gave llama.cpp 91 / 189 and TensorFold `b956dba` 87 / 180 on 2026-11-30.

- TensorFold `4238157` wrote the same 164 HumanEval+ solutions as `b956dba`
  (`runs/tensorfold-2026-12-05/humaneval-identical.txt`), and its seed-42 tool-eval run used the
  same 831,522 tokens and scored the same as on 11-30: the new patches did not change the output.
- vLLM's tool-eval is one seed per profile, so a 2-point difference between its profiles, or to
  llama.cpp, is within the 8-point spread one backend showed across seeds on 11-30.

### vLLM's prefix cache: the default profile is not exact

The recipe's `scripts/probe-prefix-cache.py` sends each prompt cold, then as a cache hit, a repeat
and a fresh variant, and compares the replies token by token with logprobs
(`runs/vllm-2026-12-05/prefix-probe-*.json`; 7 first-token cases at 4k–20k tokens and 3
64-token continuations):

| | `default` | `prefix-cache-safe` |
|---|---|---|
| cases where the cache hit matched the cold reply | 0 of 10 (logprobs differ in all; text or tokens differ in 2) | **10 of 10** |
| first token on a hit, 10k / 20k-token prompt | 0.19 / 0.17 s | 0.09 / 0.14 s |

`default` reuses cached prefixes but answers differently than a fresh prefill would (issue #73);
`prefix-cache-safe` is exact at the same speed. `stack.sh` therefore starts `prefix-cache-safe`
unless `VLLM_PROFILE` says otherwise.

### `NV_ERR_NO_MEMORY` messages: not TensorFold's alone

The kernel message of the 2026-11-30 caveats appeared under vLLM too: three times in about two
hours on the `default` profile (05:30, as its accuracy run moved from GSM8K to HumanEval+, the same
moment as one of TensorFold's on 12-01; 07:49 during a start; 07:56 during the prefix probe), none
in the 1 h 50 min of `prefix-cache-safe`. TensorFold `4238157` logged them as before: three during a
seed-42 tool-eval run (a Docker build and a large download ran beside it), two during the
thinking-on conversation, one at a start. No request failed
in any of these runs.

The recipe's README now explains the message (section "Kernel `NV_ERR_NO_MEMORY` messages under
load", issue #33, closed on 2026-10-25): it comes from allocations that try 64 KiB system-memory
pages, which must be physically contiguous, and NVIDIA's driver retries eligible allocations with
4 KiB pages. On TensorFold the allocations are the ones that grow a kept prompt state, which fits
the timing seen here: each message fell on the second a prompt state was saved. llama.cpp
allocates its whole cache at start, which would explain why it never logs one [Inference]. The
1.0.0 recipe's opt-in mitigation for it is not in the v1.1.4+ patch series; the driver-side option
(`NVreg_RegistryDwords="RmEnableLargePageSizeSysmemDefault=0"`, reboot, −7% decode in the recipe's
test) was not tried here. The message seen before the 2026-09-01 stall, when memory really ran
out, is the same text, so the message alone does not tell the two cases apart.

### The prompt-cache budget, not a patch, is the lever

The messages fall when the kept-state store sits at its budget with no spare and evicts and
reallocates a buffer every request, while `MemAvailable` is tight enough that the driver has to
retry the allocation. The recipe sizes the prompt cache to 16 GiB at `PARALLEL=1`, which on this
machine leaves 14–17 GiB `MemAvailable`. Halving the cache to 8 GiB leaves 22–25 GiB. Three runs of
the same TensorFold `4238157` build, one request at a time, HumanEval+ then two seed-42 tool-eval
runs then the 16-turn replay:

| Prompt cache | `MemAvailable` | Kernel messages while serving (HE+, tool-eval ×2, replay) | HE+ / tool-eval / replay decode |
|---|---|---|---|
| 16 GiB (recipe default) | 14–17 GiB | tool-eval and replay both logged some (e.g. replay +2) | 164/164, 87, 53–55 tok/s |
| 8 GiB | 22–25 GiB | **none** | 164/164, 87, 54.5 tok/s |
| 8 GiB, with the kept-state pool patch below | 22–25 GiB | none | identical |

At 8 GiB the serving-time messages went to zero with or without the patch, at the same speed,
accuracy and cache-hit behaviour on the replay (`runs/` not kept for these; logs in
`.agent/tensorfold/patch-0014/`). What is left at 8 GiB is a handful of transient messages in the
first ~90 s — model load and the 26.8 GiB n-gram read-ahead — which no prompt-cache change touches
and which harm nothing. `stack.sh` now passes `--prompt-cache-gib 8` by default
(`TF_PROMPT_CACHE_GIB`).

**A kept-state buffer pool was built and dropped.** Patch `0014` gave the CUDA snapshot path a
four-slot buffer pool (reuse a dropped state's allocation instead of freeing it), modelled on the
Metal engine's; a second approach, `0015`, routed new kept-state buffers through base-page system
memory registered with CUDA (the maintainers' own issue-#33 fix, `cuMemHostRegister` of 4 KiB
pages, ported to v1.2.7). Both are sound and `0014` measured a 25–35% buffer reuse, but the control
above shows the budget alone already zeros the serving messages, so neither is shipped; the notes
and the `0014` diff are kept under `.agent/tensorfold/` only. The remaining replay messages at
16 GiB came from prompt-pass cache growth, not kept-state saves, so a snapshot-only patch would not
have removed them anyway — only the budget did.

### Decision

- **vLLM comes back as an option**, through the 0.33 recipe and its `prefix-cache-safe` profile:
  `./stack.sh start vllm` (SETUP.md, Path B). It is the fastest at cold prefill and the
  first token on a cached turn, scored highest on the one tool-eval seed, and logged no kernel
  message, but it decodes no faster than llama.cpp and leaves 16 GiB of memory, against 24–28 GiB
  for llama.cpp. llama.cpp stays the default.
- **TensorFold's pinned recipe moves to `4238157`** (`download-tensorfold.sh`): faster, with
  identical output on the checks above.
- **TensorFold's prompt cache defaults to 8 GiB** (`TF_PROMPT_CACHE_GIB`): it zeros the serving-time
  `NV_ERR_NO_MEMORY` messages at no measured cost, which the two buffer-pool patches did not beat.
