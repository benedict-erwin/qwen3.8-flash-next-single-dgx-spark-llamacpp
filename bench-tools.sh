#!/usr/bin/env bash
# Tool-calling measurements against the running llama-server (start it with stack.sh first):
#
#   1. tool-eval-bench (https://github.com/SeraphimSerapis/tool-eval-bench): 69 standard + 35
#      hard-mode mocked multi-turn scenarios, graded pass / partial / fail.
#   2. bench-agent-replay.py: one coding-agent session driven by the model's own tool calls,
#      context growing to TARGET tokens, with cold-prefill probes on the way.
#
# Usage: API_KEY=<key> ./bench-tools.sh <suffix>      e.g. ./bench-tools.sh stock-t1
#   writes runs/tooleval-<suffix>/{probe.txt,cmdline.txt,run.txt,result.json,<report>.md}
#          runs/agent-replay-<suffix>/{turns.jsonl,replay.txt}
#   TEMP=1.0 SEED=42 TARGET=120000 COLD_AT=16000,32000,64000   override the defaults
#   SKIP_TOOLEVAL=1 / SKIP_REPLAY=1                             run one half only
#
# tool-eval-bench is not vendored. Install it once (the numbers in OPTIMIZATION.md used
# commit 6271509698a3):
#   mkdir -p tmp/tooleval && cd tmp/tooleval
#   git clone https://github.com/SeraphimSerapis/tool-eval-bench && git -C tool-eval-bench checkout 6271509698a3
#   python3 -m venv .venv && .venv/bin/pip install ./tool-eval-bench
# or point TEB= at another install.
#
# --parallel 1: this recipe runs one slot (README, "Server slots"), so parallel scenarios would
# only queue behind each other and run into the per-turn timeout.
set -u
cd "$(dirname "$0")" || exit 1
SUF=${1:?usage: $0 <suffix>}
HOST=${HOST:-127.0.0.1}; PORT=${PORT:-18080}; U=http://$HOST:$PORT
MODEL=${MODEL_ID:-qwen3.8-flash-next}
TEMP=${TEMP:-1.0}; SEED=${SEED:-42}
TARGET=${TARGET:-120000}; COLD_AT=${COLD_AT:-16000,32000,64000}
TEB=${TEB:-$PWD/tmp/tooleval/.venv/bin/tool-eval-bench}
KEYARG=(); [ -n "${API_KEY:-}" ] && KEYARG=(--api-key "$API_KEY")
T0=$(date +%s)
say() { echo "[$(date -u +%T) +$(( ($(date +%s) - T0) / 60 ))m] $*"; }

curl -sf ${API_KEY:+-H "Authorization: Bearer $API_KEY"} "$U/v1/models" >/dev/null ||
  { echo "no server at $U (or wrong API_KEY) -- ./stack.sh start llamacpp first" >&2; exit 1; }

if [ "${SKIP_TOOLEVAL:-0}" != 1 ]; then
  [ -x "$TEB" ] || { echo "tool-eval-bench not found at $TEB -- see the header of this script" >&2; exit 1; }
  dir="$PWD/runs/tooleval-$SUF"; mkdir -p "$dir"
  work=$(dirname "$(dirname "$(dirname "$TEB")")")   # reports land in <work>/runs
  say "tool-eval-bench probe --check-tools"
  (cd "$work" && "$TEB" probe --check-tools --base-url "$U" --model "$MODEL" "${KEYARG[@]}") 2>&1 | tee "$dir/probe.txt"
  args=(run --hardmode --seed "$SEED" --temperature "$TEMP" --timeout 900 --parallel 1 --base-url "$U"
        --model "$MODEL" --backend llamacpp --no-live --label "tooleval-$SUF" --json-file "$dir/result.json")
  echo "tool-eval-bench ${args[*]}" | sed "s#$PWD#<repo>#g" > "$dir/cmdline.txt"
  say "tool-eval-bench run"
  before=$(find "$work/runs" -name '*.md' 2>/dev/null | sort)
  (cd "$work" && "$TEB" "${args[@]}" "${KEYARG[@]}") > "$dir/run.txt" 2>&1
  say "tool-eval-bench exit $?"
  comm -13 <(echo "$before") <(find "$work/runs" -name '*.md' 2>/dev/null | sort) |
    while read -r f; do cp "$f" "$dir/"; done
  # keep machine-specific paths out of the tracked results
  sed -i "s#$PWD#<repo>#g; s#$HOME#~#g; s#$(hostname)#<host>#g" "$dir"/*.txt "$dir"/*.json "$dir"/*.md 2>/dev/null
  tail -n 40 "$dir/run.txt"
fi

if [ "${SKIP_REPLAY:-0}" != 1 ]; then
  label=agent-replay-$SUF; mkdir -p "runs/$label"
  say "agent replay to $TARGET tokens"
  python3 bench-agent-replay.py --base-url "$U/v1" --model "$MODEL" --label "$label" --temperature "$TEMP" \
    --concurrency 1 --target-tokens "$TARGET" --cold-at "$COLD_AT" --timeout 1800 \
    --out "runs/$label/turns.jsonl" 2>&1 | tee -a "runs/$label/replay.txt"
fi
say "done"
