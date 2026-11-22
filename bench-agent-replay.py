#!/usr/bin/env python3
"""Coding-agent session replay against an OpenAI-compatible server (llama-server, vLLM, SGLang).

bench-stream.py measures single requests on fresh prompts, which is the worst case for an agent:
every request pays a full prompt pass. A coding agent instead resends one growing conversation
(system prompt + tool schemas + history + tool results), so each turn should only prefill the new
tail if the server caches prefixes. This harness drives such sessions and records, per turn:

  ttft_s           time to the first streamed delta (reasoning, content or tool call)
  decode_tps       (completion_tokens - 1) / (t_last - t_first), from usage.completion_tokens
  reasoning_tokens usage.completion_tokens_details.reasoning_tokens (thinking is on, as agents use it)
  turn_s           request start to end of stream: what the agent loop waits for
  tool_calls       count, and whether each call names a declared tool with JSON-parsable arguments
  server_tps, draft_n, draft_n_accepted, cache_n
                   llama-server's own `timings` from the last chunk, when the server sends them

Sessions are synthetic but shaped like a real one: an agent system prompt and 12 tool schemas, a bug-fix
task, and tool results that are source files (~--grow tokens each) generated from a per-session nonce,
so no two sessions share a prefix beyond what a real agent shares. The model's own tool calls drive the
loop; if it answers without a tool call, the next "file" is sent as a user message so the context keeps
growing. At each --cold-at checkpoint the current conversation is re-sent once with a changed first
system line (max_tokens 1): the TTFT of that request is a cold prefill of the whole context, the
baseline the warm turns are compared with.

--concurrency runs that many independent sessions at once and reports per-stream and aggregate rates.

Stdlib only. Example:
  API_KEY=... python3 bench-agent-replay.py --label agent-replay-stock-c1 --target-tokens 120000 \
      --cold-at 16000,32000,64000,120000 --out runs/agent-replay-stock-c1/turns.jsonl
"""
import argparse
import json
import os
import random
import statistics
import sys
import threading
import time
import urllib.request

WORDS = ("buffer latency vector kernel thread packet schema index cache module signal router ledger "
         "window engine bridge anchor review deploy commit branch merge metric alert quota tenant shard "
         "replica cluster gateway invoice order refund batch shipment customer account balance audit "
         "policy region measure compare record adjust repair replace inspect confirm reject approve "
         "schedule delay stable partial complete hidden visible parser token stream retry backoff").split()

TOOLS_SPEC = [
    ("read_file", "Read a file from the repository. Returns the file content with line numbers.",
     {"path": ("string", "Path relative to the repository root"),
      "offset": ("integer", "First line to read, 1-based"), "limit": ("integer", "Number of lines")}, ["path"]),
    ("write_file", "Create or overwrite a file with the given content.",
     {"path": ("string", "Path relative to the repository root"), "content": ("string", "Full file content")},
     ["path", "content"]),
    ("edit_file", "Replace an exact string in a file. old_string must occur exactly once.",
     {"path": ("string", "File path"), "old_string": ("string", "Text to replace"),
      "new_string": ("string", "Replacement text")}, ["path", "old_string", "new_string"]),
    ("bash", "Run a shell command in the repository root and return stdout, stderr and the exit code.",
     {"command": ("string", "The command to run"), "timeout": ("integer", "Seconds before the command is killed")},
     ["command"]),
    ("grep", "Search file contents with a regular expression.",
     {"pattern": ("string", "Regular expression"), "path": ("string", "Directory or file to search"),
      "glob": ("string", "Only files matching this glob")}, ["pattern"]),
    ("glob", "List files matching a glob pattern.", {"pattern": ("string", "Glob, e.g. src/**/*.py")}, ["pattern"]),
    ("list_dir", "List the entries of a directory.", {"path": ("string", "Directory path")}, ["path"]),
    ("run_tests", "Run the test suite or a subset of it.",
     {"selector": ("string", "Test file, class or test id; empty for all tests")}, []),
    ("git_diff", "Show the working-tree diff against HEAD.", {"path": ("string", "Limit to this path")}, []),
    ("git_log", "Show recent commits touching a path.",
     {"path": ("string", "File or directory"), "n": ("integer", "Number of commits")}, []),
    ("todo_write", "Replace the task list shown to the user.",
     {"items": ("array", "List of task strings")}, ["items"]),
    ("ask_user", "Ask the user a clarifying question and wait for the answer.",
     {"question": ("string", "The question")}, ["question"]),
]
TOOL_NAMES = {t[0] for t in TOOLS_SPEC}


def tools_payload():
    out = []
    for name, desc, props, req in TOOLS_SPEC:
        p = {}
        for k, (typ, d) in props.items():
            p[k] = {"type": typ, "description": d}
            if typ == "array":
                p[k]["items"] = {"type": "string"}
        out.append({"type": "function", "function": {"name": name, "description": desc,
                    "parameters": {"type": "object", "properties": p, "required": req}}})
    return out


SYSTEM = """You are a coding agent working inside a software repository on the user's machine.
You can read and modify files and run commands through the provided tools. Follow these rules:
- Explore before editing: locate the relevant code with grep, glob and read_file.
- Make the smallest change that fixes the problem; keep the existing style.
- After editing, run the relevant tests with run_tests and read the output.
- Never run destructive commands (rm -rf, git push, git reset --hard) without asking the user.
- Report what you changed and how you verified it when you are done.
Repository conventions: Python 3.12, pytest, type hints on public functions, docstrings in Google style.
""" + "\n".join(
    f"- {w.capitalize()} handling lives in src/{w}/; its tests are in tests/test_{w}.py." for w in WORDS[:40])

TASK = ("The nightly job fails with `KeyError: 'region'` in the billing exporter when an account has no "
        "region set. Find the cause and fix it so accounts without a region are exported with region "
        "'unassigned'. Add a regression test.")


def fake_file(rng, n_lines, path):
    """Python-looking source text, unique per rng state."""
    lines = [f"# {path}", '"""' + " ".join(rng.choice(WORDS) for _ in range(12)) + '."""', "import json", ""]
    while len(lines) < n_lines:
        a, b, c = rng.choice(WORDS), rng.choice(WORDS), rng.choice(WORDS)
        lines += [f"def {a}_{b}_{rng.randint(0, 9999)}({c}: dict, limit: int = {rng.randint(1, 500)}) -> dict:",
                  f'    """Return the {b} {c} for one {a} record."""',
                  f"    value = {c}.get('{rng.choice(WORDS)}', {rng.randint(0, 99)})",
                  f"    if value > limit:  # {' '.join(rng.choice(WORDS) for _ in range(5))}",
                  f"        return {{'{a}': value, 'status': '{rng.choice(WORDS)}'}}",
                  f"    return {{'{b}': value - {rng.randint(1, 9)}, 'id': '{rng.getrandbits(32):08x}'}}", ""]
    return "\n".join(f"{i + 1:5d}  {l}" for i, l in enumerate(lines))


def stream_chat(base, headers, payload, timeout):
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(payload).encode(),
                                 headers=headers, method="POST")
    t0 = time.time()
    t_first = t_last = None
    content, reasoning, calls, usage, finish, timings = [], [], {}, None, None, None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                got = False
                if d.get("content"):
                    content.append(d["content"]); got = True
                for k in ("reasoning_content", "reasoning"):
                    if d.get(k):
                        reasoning.append(d[k]); got = True
                for tc in d.get("tool_calls") or []:
                    slot = calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                    slot["id"] = tc.get("id") or slot["id"]
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
                    got = True
                if got:
                    now = time.time()
                    t_first = t_first or now
                    t_last = now
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    t_end = time.time()
    if not usage or "completion_tokens" not in usage:
        raise RuntimeError("no usage.completion_tokens in the stream; refusing to estimate")
    return {"t0": t0, "t_first": t_first, "t_last": t_last, "t_end": t_end, "content": "".join(content),
            "reasoning": "".join(reasoning), "calls": [calls[i] for i in sorted(calls)], "usage": usage,
            "finish": finish, "timings": timings or {}}


def session(args, headers, sid, rng, out_lock, out_f, results):
    nonce = f"{rng.getrandbits(64):016x}"
    system = f"Session {nonce}.\n" + SYSTEM
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": TASK}]
    tools = tools_payload()
    cold_left = sorted(int(x) for x in args.cold_at.split(",") if x) if args.cold_at else []
    lines_per_turn = max(20, args.grow // 14)  # first guess; recalibrated from prompt_tokens below
    prev_prompt = None
    for turn in range(args.max_turns):
        payload = {"model": args.model, "messages": msgs, "tools": tools, "stream": True,
                   "stream_options": {"include_usage": True}, "max_tokens": args.max_tokens,
                   "temperature": args.temperature}
        try:
            r = stream_chat(args.base_url, headers, payload, args.timeout)
        except Exception as e:
            rec = {"label": args.label, "session": sid, "turn": turn, "error": f"{type(e).__name__}: {e}"}
            with out_lock:
                out_f.write(json.dumps(rec) + "\n"); out_f.flush()
            print(f"[s{sid} t{turn}] ERROR {rec['error']}", flush=True)
            return
        u = r["usage"]
        ct = u["completion_tokens"]
        pt = u.get("prompt_tokens")
        rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        dec = (ct - 1) / (r["t_last"] - r["t_first"]) if r["t_first"] and r["t_last"] > r["t_first"] and ct > 1 else None
        valid = []
        for c in r["calls"]:
            try:
                ok = c["name"] in TOOL_NAMES and isinstance(json.loads(c["arguments"] or "{}"), dict)
            except ValueError:
                ok = False
            valid.append(ok)
        rec = {"label": args.label, "session": sid, "turn": turn, "concurrency": args.concurrency,
               "temperature": args.temperature, "max_tokens": args.max_tokens, "prompt_tokens": pt,
               "new_prompt_tokens": (pt - prev_prompt) if (pt and prev_prompt) else pt, "cached_tokens": cached,
               "completion_tokens": ct, "reasoning_tokens": rt,
               "ttft_s": round(r["t_first"] - r["t0"], 3) if r["t_first"] else None,
               "turn_s": round(r["t_end"] - r["t0"], 3), "decode_tps": round(dec, 2) if dec else None,
               "finish_reason": r["finish"], "tool_calls": len(r["calls"]), "tool_calls_valid": sum(valid),
               "tool_names": [c["name"] for c in r["calls"]], "content_chars": len(r["content"]),
               "t_start": round(r["t0"], 3), "t_end": round(r["t_end"], 3)}
        tm = r["timings"]
        if tm:
            rec.update({"server_tps": round(tm.get("predicted_per_second") or 0, 2), "cache_n": tm.get("cache_n"),
                        "prefill_n": tm.get("prompt_n"), "prefill_ms": tm.get("prompt_ms"),
                        "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted")})
        with out_lock:
            out_f.write(json.dumps(rec) + "\n"); out_f.flush()
        results.append(rec)
        if cached is None and tm:
            rec["cached_tokens"] = tm.get("cache_n")
        print(f"[s{sid} t{turn}] prompt={pt} new={rec['new_prompt_tokens']} out={ct} (reason {rt}) "
              f"ttft={rec['ttft_s']}s decode={rec['decode_tps']} turn={rec['turn_s']}s finish={r['finish']} "
              f"calls={rec['tool_names']}", flush=True)
        # recalibrate the file size from the measured growth (previous file + assistant message)
        if prev_prompt and pt and pt > prev_prompt:
            lines_per_turn = max(20, int(args.grow / ((pt - prev_prompt) / lines_per_turn)))
        prev_prompt = pt

        # cold baseline at checkpoints: same conversation, different first line -> no reusable prefix.
        # When the session ends before the next checkpoint, probe once at the final context instead.
        ending = bool(pt and pt + args.grow + args.max_tokens > args.target_tokens)
        while cold_left and pt and (pt >= cold_left[0] or ending):
            cp = cold_left.pop(0)
            if pt < cp:
                cold_left.clear()
            cmsgs = [{"role": "system", "content": f"Session {rng.getrandbits(64):016x}.\n" + SYSTEM}] + msgs[1:]
            cpay = {"model": args.model, "messages": cmsgs, "tools": tools, "stream": True,
                    "stream_options": {"include_usage": True}, "max_tokens": 1, "temperature": args.temperature}
            try:
                c = stream_chat(args.base_url, headers, cpay, args.timeout)
                crec = {"label": args.label, "session": sid, "turn": turn, "cold_probe": cp,
                        "concurrency": args.concurrency, "prompt_tokens": c["usage"].get("prompt_tokens"),
                        "ttft_s": round((c["t_first"] or c["t_end"]) - c["t0"], 3), "warm_ttft_s": rec["ttft_s"]}
            except Exception as e:
                crec = {"label": args.label, "session": sid, "turn": turn, "cold_probe": cp,
                        "error": f"{type(e).__name__}: {e}"}
            with out_lock:
                out_f.write(json.dumps(crec) + "\n"); out_f.flush()
            print(f"[s{sid} cold@{cp}] {crec}", flush=True)

        if ending:
            return
        # grow the conversation: answer every tool call; the first read-like call gets the file
        path = f"src/{rng.choice(WORDS)}/{rng.choice(WORDS)}_{turn}.py"
        body = fake_file(rng, lines_per_turn, path)
        if r["calls"]:
            amsg = {"role": "assistant", "content": r["content"] or None, "tool_calls": []}
            tmsgs = []
            for i, c in enumerate(r["calls"]):
                cid = c["id"] or f"call_{sid}_{turn}_{i}"
                amsg["tool_calls"].append({"id": cid, "type": "function",
                                           "function": {"name": c["name"] or "read_file",
                                                        "arguments": c["arguments"] or "{}"}})
                tmsgs.append({"role": "tool", "tool_call_id": cid,
                              "content": body if i == 0 else "ok (no output)"})
            msgs += [amsg] + tmsgs
        else:
            msgs += [{"role": "assistant", "content": r["content"] or "(no answer)"},
                     {"role": "user", "content": f"Not done yet. Here is {path}, read it and continue:\n{body}"}]


def summarize(results, conc, label):
    ok = [r for r in results if "cold_probe" not in r and "error" not in r]
    if not ok:
        return "no successful turns"
    buckets = [(0, 16000), (16000, 32000), (32000, 64000), (64000, 96000), (96000, 10 ** 9)]
    lines = [f"== {label} concurrency={conc} turns={len(ok)}",
             "  context bucket   turns  ttft med  decode med  reasoning med  turn_s med  calls valid/total"]
    for lo, hi in buckets:
        b = [r for r in ok if lo <= (r["prompt_tokens"] or 0) < hi]
        if not b:
            continue
        med = lambda k: statistics.median([r[k] for r in b if r.get(k) is not None]) if any(r.get(k) is not None for r in b) else float("nan")
        lines.append(f"  {lo // 1000:>3}K-{(hi // 1000 if hi < 10 ** 8 else 999):>3}K   {len(b):5d}  {med('ttft_s'):7.2f}s  "
                     f"{med('decode_tps'):9.1f}  {med('reasoning_tokens'):13.0f}  {med('turn_s'):9.1f}s  "
                     f"{sum(r['tool_calls_valid'] for r in b)}/{sum(r['tool_calls'] for r in b)}")
    t0 = min(r["t_start"] for r in ok); t1 = max(r["t_end"] for r in ok)
    tot = sum(r["completion_tokens"] for r in ok)
    lines.append(f"  aggregate: {tot} completion tokens in {t1 - t0:.0f}s wall = {tot / (t1 - t0):.1f} tok/s")
    dn = sum(r.get("draft_n") or 0 for r in ok)
    if dn:
        lines.append(f"  draft acceptance: {sum(r.get('draft_n_accepted') or 0 for r in ok) / dn:.3f} ({dn} drafted)")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    ap.add_argument("--model", default="qwen3.8-flash-next")
    ap.add_argument("--label", required=True)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--target-tokens", type=int, default=32000, help="stop a session once its context reaches this")
    ap.add_argument("--grow", type=int, default=4000, help="approximate tokens added per turn (one tool result)")
    ap.add_argument("--max-turns", type=int, default=60)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--cold-at", default="", help="comma list of context sizes for one cold-prefill probe each")
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-key-env", default="API_KEY")
    args = ap.parse_args()
    headers = {"Content-Type": "application/json"}
    if os.environ.get(args.api_key_env):
        headers["Authorization"] = "Bearer " + os.environ[args.api_key_env]
    seed = args.seed if args.seed is not None else random.SystemRandom().getrandbits(48)
    print(f"[replay] label={args.label} concurrency={args.concurrency} target={args.target_tokens} "
          f"grow={args.grow} temperature={args.temperature} max_tokens={args.max_tokens} seed={seed}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    lock, results = threading.Lock(), []
    with open(args.out, "a") as f:
        threads = [threading.Thread(target=session, args=(args, headers, i, random.Random(seed + i), lock, f, results))
                   for i in range(args.concurrency)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    print(summarize(results, args.concurrency, args.label), flush=True)


if __name__ == "__main__":
    sys.exit(main())
