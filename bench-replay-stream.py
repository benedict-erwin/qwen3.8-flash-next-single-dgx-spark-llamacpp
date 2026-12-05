#!/usr/bin/env python3
"""Recorded coding-agent conversation, streamed, timed on the client: valid across backends.

The 16 turns of bench-replay.py (a pasted llama.cpp source excerpt + one task per turn), but
measured the way bench-stream.py measures: TTFT is the wall time to the first content or
reasoning delta, decode is (usage.completion_tokens - 1) / (total - TTFT), so llama.cpp,
vLLM and TensorFold are timed identically. Greedy, at most MAX_TOKENS (700) per turn.

  CH=36000   excerpt characters per turn; 36000 grows the conversation to ~160k tokens
             (16 distinct regions of long files), 16000 is bench-replay.py's ~80k shape.
  THINK=1|0  thinking on (or off) for every turn. THINK=alt keeps bench-replay.py's
             alternation, which changes the rendered history at every turn and therefore
             breaks prefix reuse between turns: on llama.cpp every turn past ~110k tokens
             then re-prefills the whole conversation (OPTIMIZATION.md, 2026-11-30).
  SAVE=<f>   also append every reply (reasoning and text) to <f>.

The first run against an empty transcript file records the replies; every later run, on any
backend, replays that exact history, so all of them see byte-identical prompts. The excerpts
are read from ./llama.cpp (SETUP.md, "Re-running the benchmarks"); the numbers in
OPTIMIZATION.md used commit 0ba6499c3 of it, and runs/tensorfold-2026-11-30/ holds the
transcripts they replayed.

usage: [API_KEY=..] [CH=36000] [THINK=1] bench-replay-stream.py <port> <label> <out.jsonl> <transcript.json>
       [API_KEY=..] bench-replay-stream.py --cold <port> <label> <out.jsonl> <chars>[,<chars>..]
--cold sends one never-seen prompt per size (source text rotated by a label-dependent
offset), so its TTFT is a cold prefill on either backend.
"""
import sys, os, json, time, hashlib, urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "llama.cpp") + "/"
HOST = os.environ.get("HOST", "127.0.0.1")
H = {"Content-Type": "application/json"}
if os.environ.get("API_KEY"): H["Authorization"] = "Bearer " + os.environ["API_KEY"]
CH = int(os.environ.get("CH", "16000"))
MAXTOK = int(os.environ.get("MAX_TOKENS", "700"))
THINK = os.environ.get("THINK", "alt")              # alt (as bench-replay.py) | 0 | 1; see the docstring
FILES = ["src/llama-context.cpp", "src/llama-sampler.cpp", "src/llama-kv-cache.cpp", "src/llama-model-loader.cpp",
         "src/llama-vocab.cpp", "src/llama-grammar.cpp", "src/llama-memory-recurrent.cpp", "src/llama-adapter.cpp",
         "src/llama-batch.cpp", "src/llama-chat.cpp", "src/llama-mmap.cpp", "src/llama-quant.cpp"]
TASKS = [  # (thinking, instruction) -- identical to bench-replay.py
 (False, "Summarize in a short paragraph what this part of the file is responsible for, then list the three functions I should read first."),
 (True,  "Write a new C++ helper function that fits this file's style and validates its main input arguments, returning false with a logged reason on failure. Output only the code."),
 (False, "Explain to a teammate, in plain prose, one subtle behaviour in this code that could surprise a caller."),
 (True,  "Propose a concrete refactor of the longest function shown here. Give the plan as numbered steps, then the rewritten function."),
 (False, "Write a unified diff that adds a debug log line at the entry of two functions in this excerpt."),
 (True,  "Is there a possible bug or unchecked edge case in this excerpt? Reason about it, then state your conclusion and a fix."),
 (False, "Write a unit test (plain C++ with assert) for one function from this excerpt."),
 (True,  "Compare this file's error handling with the earlier files in this conversation and recommend one convention to adopt everywhere."),
 (False, "Write a short commit message and a changelog entry for the change you proposed two turns ago."),
 (True,  "Write a Python script that scans this source file and prints every function longer than 60 lines."),
 (False, "Describe, step by step in prose, what happens at runtime when the first function in this excerpt is called."),
 (True,  "Give me the next three actions you would take as a coding agent on this codebase, each with the exact shell command, and explain why."),
 (False, "Apply a change: output the complete first two functions of this excerpt with one debug log line added at each entry. Full code, no elisions."),
 (True,  "Rewrite the longest function in this excerpt so that every early-return path logs its reason. Output the complete function, unchanged lines included."),
 (False, "Produce one edit_file tool call as JSON with the keys path, old_string and new_string that renames one local variable in the first function of this excerpt. old_string must be the exact original text of that function."),
 (True,  "Output the first 80 lines of this excerpt again with a one-line comment added above every function definition and nothing else changed."),
]
FILES += FILES[:4]
OFFS = [2000] * 12 + [20000] * 4                     # as bench-replay.py
if CH > 16000:   # deep mode: only files long enough for the excerpt, 16 distinct regions
    DEEP = [("src/llama-context.cpp", 2000), ("src/llama-sampler.cpp", 2000), ("src/llama-kv-cache.cpp", 2000),
            ("src/llama-model-loader.cpp", 2000), ("src/llama-vocab.cpp", 2000), ("src/llama-grammar.cpp", 2000),
            ("src/llama-model.cpp", 2000), ("common/chat.cpp", 2000), ("common/arg.cpp", 2000),
            ("tools/server/server-context.cpp", 2000), ("src/llama-quant.cpp", 2000), ("src/llama-vocab.cpp", 80000),
            ("src/llama-context.cpp", 60000), ("src/llama-sampler.cpp", 60000), ("src/llama-kv-cache.cpp", 50000),
            ("common/arg.cpp", 100000)]
    FILES = [f for f, _ in DEEP]; OFFS = [o for _, o in DEEP]
SYS = ("You are a coding agent working inside a C++ repository. The user pastes file excerpts as tool results. "
       "Be direct and concrete; write code when asked.")


def model_id(port):
    try:
        req = urllib.request.Request(f"http://{HOST}:{port}/v1/models", headers=H)
        return json.load(urllib.request.urlopen(req, timeout=30))["data"][0]["id"]
    except Exception:
        return "default"


def stream(port, model, msgs, think, max_tokens):
    body = {"model": model, "messages": msgs, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": think}}
    req = urllib.request.Request(f"http://{HOST}:{port}/v1/chat/completions", json.dumps(body).encode(), H)
    t0 = time.perf_counter(); ttft = None; usage = {}; finish = None; text = []; reason = []; timings = None; chunks = 0
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            if not raw.startswith(b"data: "): continue
            c = raw[6:].strip()
            if c == b"[DONE]": break
            try: d = json.loads(c)
            except Exception: continue
            if d.get("error"): raise RuntimeError(json.dumps(d["error"])[:300])
            if d.get("usage"): usage = d["usage"]
            if d.get("timings"): timings = d["timings"]
            ch = (d.get("choices") or [{}])[0]
            if ch.get("finish_reason"): finish = ch["finish_reason"]
            dl = ch.get("delta") or {}
            a, b = dl.get("content") or "", dl.get("reasoning_content") or dl.get("reasoning") or ""  # vLLM 0.33: "reasoning"
            if a or b:
                if ttft is None: ttft = time.perf_counter() - t0
                chunks += 1; text.append(a); reason.append(b)
    total = time.perf_counter() - t0
    n = usage.get("completion_tokens") or 0
    dec = (n - 1) / (total - ttft) if ttft and n > 1 and total > ttft else 0.0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    rec = {"prompt_tokens": usage.get("prompt_tokens"), "cached_tokens": cached, "completion_tokens": n,
           "finish": finish, "ttft_s": round(ttft or 0, 3), "total_s": round(total, 2), "decode_tps": round(dec, 2),
           "chunks": chunks}
    if timings:   # llama.cpp only; kept as a cross-check, never compared across backends
        rec["srv_decode_tps"] = round(timings.get("predicted_per_second", 0), 2)
        rec["srv_prefill_n"] = timings.get("prompt_n"); rec["srv_prefill_ms"] = timings.get("prompt_ms")
        rec["draft_n"] = timings.get("draft_n"); rec["draft_n_accepted"] = timings.get("draft_n_accepted")
    if not ttft or not n: rec["FAILED"] = True
    return rec, "".join(text), "".join(reason)


def cold(port, label, out, sizes):
    """One never-seen prompt per size: TTFT is the cold prefill. The text is rotated by a
    label-dependent offset so no two labels share a prefix (no prompt-cache hit)."""
    model = model_id(port)
    blob = "".join(open(ROOT + f, errors="replace").read() for f in
                   ["src/llama-model.cpp", "src/llama-vocab.cpp", "common/chat.cpp", "common/arg.cpp",
                    "tools/server/server-context.cpp", "src/llama-sampler.cpp", "src/llama-context.cpp"])
    for k, chars in enumerate(sizes):
        off = (int(hashlib.sha256(f"{label}{k}".encode()).hexdigest(), 16) % 50000) + 1000
        body = (blob[off:] + blob[:off])[:chars]
        msgs = [{"role": "user", "content": f"Run {label}-{k}. Here is source code:\n```cpp\n{body}\n```\n\nSummarize it in three sentences."}]
        rec, _, _ = stream(port, model, msgs, False, 128)
        rec.update({"label": label, "kind": "cold", "chars": chars})
        if rec.get("prompt_tokens") and rec["ttft_s"]:
            rec["prefill_tps_ttft"] = round((rec["prompt_tokens"] - (rec.get("cached_tokens") or 0)) / rec["ttft_s"], 1)
        open(out, "a").write(json.dumps(rec) + "\n"); print("[cold]", json.dumps(rec), flush=True)


def main():
    if sys.argv[1] == "--cold":
        port, label, out, sizes = sys.argv[2:6]
        return cold(port, label, out, [int(x) for x in sizes.split(",")])
    port, label, out, tpath = sys.argv[1:5]
    model = model_id(port)
    hist = json.load(open(tpath)) if os.path.exists(tpath) else []
    record = not hist
    msgs = [{"role": "system", "content": SYS}]
    tot_n = tot_s = 0
    for i, (think, task) in enumerate(TASKS):
        if THINK in ("0", "1"): think = THINK == "1"    # constant mode: consecutive turns share their prefix
        src = open(ROOT + FILES[i], errors="replace").read()
        off = OFFS[i]
        assert len(src) >= off + CH or CH == 16000, f"{FILES[i]} too short for CH={CH}"
        msgs.append({"role": "user", "content": f"[tool result: read {FILES[i]}]\n```cpp\n{src[off:off + CH]}\n```\n\n{task}"})
        rec, text, reason = stream(port, model, msgs, think, MAXTOK)
        rec.update({"label": label, "turn": i + 1, "thinking": think, "ch": CH,
                    "sha": hashlib.sha256((reason + "\x00" + text).encode()).hexdigest()[:12]})
        open(out, "a").write(json.dumps(rec) + "\n"); print("[turn]", json.dumps(rec), flush=True)
        if not rec.get("FAILED"):
            tot_n += rec["completion_tokens"] - 1; tot_s += rec["total_s"] - rec["ttft_s"]
        if os.environ.get("SAVE"): open(os.environ["SAVE"], "a").write(json.dumps({"turn": i + 1, "reasoning": reason, "text": text}) + "\n")
        if record: hist.append(text if text.strip() else "(still working on it)")
        msgs.append({"role": "assistant", "content": hist[i]})
    if record: json.dump(hist, open(tpath, "w"))
    print(f"TOTAL {label}: {tot_n} tokens, decode {tot_n / tot_s:.2f} tok/s over the whole conversation" if tot_s else "TOTAL: no valid turn")


main()
