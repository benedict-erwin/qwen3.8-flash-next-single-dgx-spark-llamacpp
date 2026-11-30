#!/usr/bin/env python3
"""Recorded coding-agent conversation for A/B runs of server settings (llama.cpp).

16 turns: every turn pastes a 16,000-character excerpt of a llama.cpp source file as a tool
result and asks for one piece of work (12 mixed tasks, then 4 edit-shaped ones whose reply
repeats text from the context); thinking alternates, greedy, at most 700 tokens a turn, the
context grows to ~80k tokens. The first run records the assistant replies into the transcript;
later runs replay that exact history, so every configuration sees byte-identical prompts.
Decode rate, draft counts and prefill come from llama-server's own `timings`.

Read the per-turn prefill with care: alternating thinking changes the rendered history at
every turn, so a turn never extends the previous one and llama-server resumes from its host
prompt cache instead, usually the state of two turns back. Each turn therefore prefills about
two turns of new text, and beyond ~110k tokens (states larger than half of --cache-ram) it
prefills the whole conversation. Decode figures are unaffected. For first-token times that a
real session would see, use bench-replay-stream.py with THINK=1 or THINK=0
(OPTIMIZATION.md, 2026-11-30).

usage: API_KEY=... bench-replay.py <port> <label> <out.jsonl> <transcript.json>
Needs the upstream checkout in ./llama.cpp (SETUP.md) for the excerpts."""
import sys, os, json, time, hashlib, urllib.request
port, label, out, tpath = sys.argv[1:5]
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "llama.cpp") + "/"
H = {"Content-Type": "application/json"}
if os.environ.get("API_KEY"): H["Authorization"] = "Bearer " + os.environ["API_KEY"]
CH = 16000
FILES = ["src/llama-context.cpp", "src/llama-sampler.cpp", "src/llama-kv-cache.cpp", "src/llama-model-loader.cpp",
         "src/llama-vocab.cpp", "src/llama-grammar.cpp", "src/llama-memory-recurrent.cpp", "src/llama-adapter.cpp",
         "src/llama-batch.cpp", "src/llama-chat.cpp", "src/llama-mmap.cpp", "src/llama-quant.cpp"]
TASKS = [  # (thinking, instruction)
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
 # turns 13-16: edit-shaped work, where the reply repeats text that is already in the context
 (False, "Apply a change: output the complete first two functions of this excerpt with one debug log line added at each entry. Full code, no elisions."),
 (True,  "Rewrite the longest function in this excerpt so that every early-return path logs its reason. Output the complete function, unchanged lines included."),
 (False, "Produce one edit_file tool call as JSON with the keys path, old_string and new_string that renames one local variable in the first function of this excerpt. old_string must be the exact original text of that function."),
 (True,  "Output the first 80 lines of this excerpt again with a one-line comment added above every function definition and nothing else changed."),
]
FILES += FILES[:4]
OFFS = [2000] * 12 + [20000] * 4
SYS = ("You are a coding agent working inside a C++ repository. The user pastes file excerpts as tool results. "
       "Be direct and concrete; write code when asked.")
hist = json.load(open(tpath)) if os.path.exists(tpath) else []
record = not hist
msgs = [{"role": "system", "content": SYS}]
tot_n = tot_ms = dn = da = 0
for i, (think, task) in enumerate(TASKS):
    src = open(ROOT + FILES[i], errors="replace").read()[OFFS[i]:OFFS[i] + CH]
    msgs.append({"role": "user", "content": f"[tool result: read {FILES[i]}]\n```cpp\n{src}\n```\n\n{task}"})
    body = {"model": "x", "messages": msgs, "max_tokens": 700, "temperature": 0, "stream": False,
            "chat_template_kwargs": {"enable_thinking": think}}
    t0 = time.time()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), H)
    d = json.load(urllib.request.urlopen(req, timeout=1200))
    wall = time.time() - t0
    m = d["choices"][0]["message"]; tim = d.get("timings", {}); u = d["usage"]
    text = m.get("content") or ""
    full = (m.get("reasoning_content") or "") + "\x00" + text
    rec = {"label": label, "turn": i + 1, "thinking": think, "prompt_tokens": u["prompt_tokens"],
           "completion_tokens": u["completion_tokens"], "cache_n": tim.get("cache_n"), "finish": d["choices"][0]["finish_reason"],
           "gen_ms": tim.get("predicted_ms"), "decode_tps": round(tim.get("predicted_per_second", 0), 2),
           "prefill_n": tim.get("prompt_n"), "prefill_ms": tim.get("prompt_ms"),
           "draft_n": tim.get("draft_n"), "draft_n_accepted": tim.get("draft_n_accepted"),
           "wall_s": round(wall, 2), "sha": hashlib.sha256(full.encode()).hexdigest()[:12]}
    open(out, "a").write(json.dumps(rec) + "\n"); print("[turn]", json.dumps(rec), flush=True)
    tot_n += u["completion_tokens"]; tot_ms += tim.get("predicted_ms", 0)
    dn += tim.get("draft_n") or 0; da += tim.get("draft_n_accepted") or 0
    if record: hist.append(text if text.strip() else "(still working on it)")
    msgs.append({"role": "assistant", "content": hist[i]})
if record: json.dump(hist, open(tpath, "w"))
print(f"TOTAL {label}: {tot_n} tok in {tot_ms/1000:.1f}s = {tot_n/tot_ms*1000:.2f} tok/s, acceptance {da/max(dn,1):.3f}")
