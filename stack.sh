#!/usr/bin/env bash
# Start/stop either inference stack for Qwen3.8-Flash-Next, one at a time.
#
#   ./stack.sh start llamacpp   # fork Unsloth + MTP  (recommended)
#   VISION=0 ./stack.sh start llamacpp   # text-only; by default images work once ./download-mmproj.sh ran
#   ./stack.sh start vllm       # vLLM NVFP4 container
#   ./stack.sh start tensorfold # TensorFold NVFP4 container (MiaAI-Lab recipe)
#   Every backend serves on PORT (default 18080); they never run together, so one client address fits all.
#   ./stack.sh start llamacpp --clock-cap   # same, with the GPU clock capped at 2200 MHz (sudo)
#   ./stack.sh start llamacpp --model=NAME  # serve the GGUF named by MODEL_NAME=<path> in stack.local
#   ./stack.sh stop
#   ./stack.sh status
#   ./stack.sh help             # every command, flag and env var, with what each needs
#
# Refuses to start when memory is short or Ollama is holding a model: the two
# stacks need 88-112 GiB of the 121.7 GiB unified pool, and loading one next to
# a resident Ollama model is what caused the NVRM stall -> watchdog panic on
# 2026-09-01 (Decision #4).
set -uo pipefail
cd "$(dirname "$0")"

# Personal defaults: plain KEY=value lines in ./stack.local (gitignored). A variable
# already set in the environment wins, so `CTX=131072 ./stack.sh start` still
# overrides the file. Anything serve.sh or llama-server reads from the environment
# can go here (FORK, CTX, UBATCH, LLAMA_ARG_N_PARALLEL, API_KEY, HOST, ...).
LOCAL_VARS=()
if [ -f stack.local ]; then
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%%#*}"; line="${line#"${line%%[![:space:]]*}"}"; line="${line%"${line##*[![:space:]]}"}"
    [ -z "$line" ] && continue
    k="${line%%=*}"; v="${line#*=}"
    case "$k" in *[!A-Za-z0-9_]*|'') echo "!! stack.local: cannot parse '$line'" >&2; exit 2 ;; esac
    v="${v%\"}"; v="${v#\"}"; v="${v%\'}"; v="${v#\'}"
    if [ -z "${!k+x}" ]; then export "$k=$v"; LOCAL_VARS+=("$k=$v"); fi
  done < stack.local
fi

# Same HOST contract as serve.sh, so health checks probe whatever we bound to.
HOST="${HOST:-127.0.0.1}"
if [ "$HOST" = "tailscale" ]; then
  HOST=$(tailscale ip -4 2>/dev/null | head -1)
  [ -n "$HOST" ] || { echo "cannot resolve the tailscale IP" >&2; exit 1; }
fi
export HOST
API_KEY="${API_KEY:-}"
export API_KEY
# Health checks must present the key too, or they 401 and we wait out the timeout
# on a server that is actually up.
AUTH=(); [ -n "$API_KEY" ] && AUTH=(-H "Authorization: Bearer $API_KEY")
# One port for whichever backend is up: they never run together here, so every
# backend binds the same PORT and a client needs only one address. Each backend
# still takes its own override (LC_PORT / VL_PORT / TF_PORT) for the rare case.
PORT="${PORT:-18080}"
LC_PORT="${LC_PORT:-$PORT}"
VL_PORT="${VL_PORT:-$PORT}"
VL_NAME=qwen38-flash
TF_PORT="${TF_PORT:-$PORT}"
TF_NAME=qwen38-flash-next-tf   # the recipe's CONTAINER_NAME
NEED_LC=95      # GiB available required (88 resident + margin)
NEED_VL_MARGIN=3  # GiB on top of the vLLM recipe's own boot check (MemTotal x GPU_MEM free), for its host side
NEED_TF=107     # the recipe's own figure for a 262144-token window (its start.sh checks again)
CAP_DEFAULT=2200  # MHz; the knee measured by agjs/gb10-clock-cap and tonyd2wild (see help)

avail() { awk '/^MemAvailable:/{printf "%.0f",$2/1048576}' /proc/meminfo; }
used_gib() { awk '/^MemTotal:/{t=$2}/^MemFree:/{f=$2}/^Buffers:/{b=$2}/^Cached:/{c=$2}/^SReclaimable:/{s=$2}END{printf "%.0f",(t-f-b-c-s)/1048576}' /proc/meminfo; }
# Only OUR llama-server: the binary name at the start of the command line, bound to
# LC_PORT. A bare `pgrep -x llama-server` also matched the llama-server processes
# Ollama spawns for its own models (other ports), so status reported "running" and
# stop killed an Ollama worker while our server was not even up.
lc_pid() { pgrep -f -- "^[^ ]*/llama-server .*--port $LC_PORT( |$)" | head -1; }
# Anchored: docker's name filter matches substrings, and "qwen38-flash" is a prefix of
# the TensorFold container's name.
vl_up()  { docker ps -q --filter "name=^${VL_NAME}\$" | grep -q .; }
tf_up()  { docker ps -q --filter "name=^${TF_NAME}\$" | grep -q .; }

ollama_models() {
  # `grep -c` already prints 0 and exits 1, so `|| echo 0` would emit a second
  # line and break the arithmetic. Count with wc -l on non-blank lines instead.
  local n=0 h c
  for h in 127.0.0.1:11434 127.0.0.1:11435; do
    c=$(OLLAMA_HOST=$h ollama ps 2>/dev/null | tail -n +2 | grep -c '[^[:space:]]')
    n=$(( n + ${c:-0} ))
  done
  echo "$n"
}

# One line of GPU state for status: current clock, power on the GPU rail, temperature,
# and whether a clock cap is currently limiting it. nvidia-smi only flags the cap
# ("Applications Clocks Setting", event-reason bit 0x2) while the GPU is under load
# and the cap is what limits it; at idle a cap is invisible from userspace, so
# status says "idle, cap not observable" instead of claiming either way.
gpu_line() {
  command -v nvidia-smi >/dev/null || { echo "n/a (nvidia-smi missing)"; return; }
  local q cur max pw tc reason
  q=$(nvidia-smi --query-gpu=clocks.gr,clocks.max.gr,power.draw,temperature.gpu,clocks_event_reasons.active \
        --format=csv,noheader,nounits 2>/dev/null) || { echo "n/a"; return; }
  IFS=, read -r cur max pw tc reason <<<"$q"
  cur=${cur// /}; max=${max// /}; pw=${pw// /}; tc=${tc// /}; reason=${reason// /}
  # bit 0x2 = applications clocks setting (what -lgc / -ac report while limiting)
  if [ $(( reason & 2 )) -ne 0 ]; then
    echo "${cur} MHz (max ${max}), ${pw} W, ${tc} C -- clock cap active"
  elif [ $(( reason & 1 )) -ne 0 ]; then
    echo "${cur} MHz (max ${max}), ${pw} W, ${tc} C -- idle, cap not observable"
  else
    echo "${cur} MHz (max ${max}), ${pw} W, ${tc} C"
  fi
}

check_clock_cap() {
  local mhz=$1
  case "$mhz" in
    ''|*[!0-9]*) echo "!! --clock-cap wants a whole number of MHz, got '$mhz'"; return 1 ;;
  esac
  if [ "$mhz" -lt 1000 ] || [ "$mhz" -gt 3003 ]; then
    echo "!! --clock-cap=$mhz is outside 1000-3003 MHz (GB10 max clock is 3003)"; return 1
  fi
}

apply_clock_cap() {
  local mhz=$1
  echo ">> capping the GPU clock at ${mhz} MHz (sudo nvidia-smi -lgc 0,${mhz}; password prompt follows)"
  sudo nvidia-smi -lgc 0,"$mhz" >/dev/null || { echo "!! clock cap failed; nothing started"; return 1; }
  echo ">> cap set; it does not survive a reboot. Undo: ./stack.sh stop --clock-reset"
}

reset_clock_cap() {
  echo ">> restoring the default GPU clocks (sudo nvidia-smi -rgc; password prompt follows)"
  sudo nvidia-smi -rgc >/dev/null && echo ">> clocks restored" || echo "!! clock reset failed"
}

preflight() {
  local need=$1 a m
  if [ -n "$(lc_pid)" ] || vl_up || tf_up; then
    echo "!! another stack is still running -- run ./stack.sh stop first"; return 1
  fi
  m=$(ollama_models)
  if [ "$m" -gt 0 ]; then
    echo "!! Ollama is holding $m model(s). Release them first:"
    echo "     ollama stop <name>    or    sudo systemctl stop ollama"
    return 1
  fi
  a=$(avail)
  if [ "$a" -lt "$need" ]; then
    echo "!! only ${a} GiB available, need >= ${need} GiB"; return 1
  fi
  echo ">> preflight ok (${a} GiB available, Ollama holds no model)"
}

wait_ready() {
  local port=$1 max=$2 t=0
  while [ "$t" -lt "$max" ]; do
    curl -sf "${AUTH[@]}" "http://$HOST:$port/v1/models" >/dev/null 2>&1 && return 0
    sleep 5; t=$((t+5))
  done
  return 1
}

usage() { echo "usage: $0 {start [llamacpp|vllm|tensorfold] [--clock-cap[=MHZ]] [--model=NAME] | stop [--clock-reset] | status | help}"; }

# Model profiles: MODEL_<name>=<path> lines (stack.local or environment), picked with --model=<name>.
model_profiles() { local v names=(); for v in $(compgen -v MODEL_); do names+=("${v#MODEL_}"); done; echo "${names[*]}"; }

# Profile name of a model path, or nothing when no MODEL_<name> points at it.
model_profile_of() { local v; for v in $(compgen -v MODEL_); do [ "${!v}" = "$1" ] && { echo "${v#MODEL_}"; return; }; done; }

help() {
  cat <<HELP
$(usage)

Commands
  start [llamacpp|vllm|tensorfold]
                         Start one backend (default llamacpp). Runs a preflight first and
                         refuses when another backend is up, when Ollama holds a model, or
                         when less than 95 GiB (llamacpp) / 101 GiB (vllm: MemTotal x the
                         profile's GPU_MEM + 3) / 107 GiB (tensorfold) is available.
                         Needs: the model files from download-parts.sh (+ download-mtp.sh),
                         the fork from download-fork.sh; for vllm the vllm-dgx recipe after
                         './flash setup prefix-cache-safe' (SETUP.md, Path B);
                         for tensorfold what download-tensorfold.sh sets up.
  stop                   Stop whichever backend is running and wait until memory is back.
  status                 Which backend is up and with which options, whether /metrics answers,
                         Ollama's loaded models, free memory, GPU clock.
  help                   This text.

Flags
  --clock-cap[=MHZ]      (start) Cap the GPU clock before launching, default ${CAP_DEFAULT} MHz.
                         Decode on GB10 is memory-bandwidth bound, so the cap costs about
                         1% decode and 4-8% cold prefill while cutting GPU-rail power by
                         roughly a third and peak temperature by ~12 C (community
                         measurements, vLLM; not yet re-measured on this recipe).
                         Needs: sudo (you will be asked for your password). Does not survive
                         a reboot. Undo with 'stop --clock-reset' or 'sudo nvidia-smi -rgc'.
  --clock-reset          (stop) Restore the default GPU clocks after stopping. Needs: sudo.
  --model=NAME           (start llamacpp) Serve the GGUF that MODEL_NAME=<path> points at,
                         instead of the default. Define the names in stack.local (see below);
                         'status' lists them and shows which model is loaded. Unknown names
                         and missing files are refused before anything starts.
  -h, --help             Same as 'help'.

Environment (all backends)
  PORT=18080             The port every backend serves on (they never run together, so one
                         client address fits all). LC_PORT / VL_PORT / TF_PORT override it
                         for a single backend.

Environment (start llamacpp; all optional, defaults are the measured profile)
  VISION=0               Text-only. Default: the vision projector loads whenever
                         models/mmproj/mmproj-BF16.gguf exists (./download-mmproj.sh).
  MTP=0                  Disable speculative decoding (diagnostics only, decode ~24 tok/s).
  NMAX=3  PMIN=0.50      Speculative draft length and confidence threshold.
  MTP_MODEL=<gguf>       Another MTP draft head, e.g. the lighter one ./requant-mtp-head.sh writes.
  NGRAM=1                Add the n-gram lookup drafter next to the MTP head: much faster when a
                         reply repeats text from the context (file rewrites), ~1% slower
                         otherwise (OPTIMIZATION.md, 2026-11-23). Default: off.
  METRICS=0              No Prometheus /metrics endpoint. Default: on (counters only; README,
                         "Metrics for a dashboard").
  UBATCH=256             Physical batch; 256 avoids the CUDA prefill crash on the prebuilt fork.
  FORK=<name>            Which build under forks/ to run (unsloth-mixfix, unsloth-qsa, ...).
  CTX=131072             Context length passed to serve.sh (262144 = the model's native max).
  MODEL=<path>           Another GGUF to serve (first shard of a split). Default: the
                         UD-Q4_K_XL download under models/. The MTP head stays the same.
  HOST=127.0.0.1         Bind address; 'tailscale' resolves the tailnet IP. API_KEY=<key>
                         turns on bearer auth; stack.sh presents it in its own health checks.
  LLAMA_ARG_N_PARALLEL=1 One slot: a strict one-request queue (see README).

Environment (start vllm; README, "Optional backend: vLLM")
  VLLM_PROFILE=prefix-cache-safe
                         A profile of vllm-dgx/profiles/ (./flash profiles). The recipe's own
                         default answers cache hits differently from a fresh prefill.
  GPU_MEM=0.80           Override the profile's share of memory (the preflight follows it).
  VL_HF_CACHE=<dir>      Checkpoint cache, default models/hf-cache.
  HOST, API_KEY          As for llama.cpp: the port is bound to HOST, and API_KEY becomes
                         vLLM's key. The container is started with --restart no.

Environment (start tensorfold; README, "Optional backend: TensorFold")
  TF_PORT=<PORT>         Override the shared PORT for TensorFold only (the recipe's own default is 8888).
  PARALLEL=1             Requests decoded at once. 1 leaves a 16 GiB prompt cache for long
                         multi-turn sessions; the recipe's default 5 leaves 3-5 GiB.
  SERVED_NAME=qwen3.8-flash-next
                         Model id in /v1/models, the same as llama.cpp's, so one client
                         config fits both backends.
  TF_HF_CACHE=<dir>      Where download-tensorfold.sh put the checkpoint (models/hf-cache).
  TF_PROMPT_CACHE_GIB=8  Prompt-cache budget passed as --prompt-cache-gib. Default 8 (the recipe would
                         size it to 16 at PARALLEL=1); 16 ran the cache full and the kernel logged
                         NV_ERR_NO_MEMORY under tight memory, 8 did not, same speed (OPTIMIZATION.md
                         2026-12-05). Empty lets the recipe size it; your own --prompt-cache-gib in
                         TF_ARGS wins over this.
  TF_ARGS="..."          Extra engine arguments, appended to the recipe's (e.g. TF_ARGS="--kv-cache bf16").
  Anything else the recipe's scripts/config.sh reads (CONTEXT, THINKING, VISION, KV_DTYPE,
  TF_FLASHNEXT_*, ...) passes through from the environment or stack.local.
  API_KEY is not applied to it: the recipe's start check sends no key. With API_KEY set,
  stack.sh therefore refuses a HOST other than 127.0.0.1.

Personal defaults      Put KEY=value lines in ./stack.local (gitignored, never committed)
                       and they apply to every start; an explicit environment variable
                       still wins. 'status' lists what the file contributed. Example:
                         FORK=unsloth-qsa
                         CTX=262144
                         UBATCH=512
                         LLAMA_ARG_N_PARALLEL=1
                         API_KEY=...        # chmod 600 stack.local if you keep the key here
                       Model profiles for --model=NAME go here too, one MODEL_<name> each:
                         MODEL_q3=models/UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00004.gguf
HELP
}

# ---- argument parsing: subcommand first, then its positional + flags in any order ----
cmd="${1:-status}"; shift 2>/dev/null || true
BACKEND=""; CAP=""; RESET=0; PROFILE=""
for arg in "$@"; do
  case "$arg" in
    llamacpp|vllm|tensorfold) BACKEND=$arg ;;
    --clock-cap)     CAP=$CAP_DEFAULT ;;
    --clock-cap=*)   CAP=${arg#--clock-cap=}; check_clock_cap "$CAP" || exit 2 ;;
    --clock-reset)   RESET=1 ;;
    --model=*)       PROFILE=${arg#--model=}
                     case "$PROFILE" in ''|*[!A-Za-z0-9_]*) echo "!! --model wants a profile name (letters, digits, _), got '$PROFILE'"; exit 2 ;; esac ;;
    -h|--help)       cmd=help ;;
    *) echo "!! unknown argument '$arg'"; usage; exit 2 ;;
  esac
done

case "$cmd" in
help|-h|--help) help ;;
start)
  [ -n "$CAP" ] && [ "$RESET" = 1 ] && { echo "!! --clock-reset belongs to stop"; exit 2; }
  [ -n "$PROFILE" ] && [ "${BACKEND:-llamacpp}" != llamacpp ] && { echo "!! --model belongs to start llamacpp"; exit 2; }
  case "${BACKEND:-llamacpp}" in
  llamacpp)
    if [ -n "$PROFILE" ]; then
      pv="MODEL_$PROFILE"
      [ -n "${!pv:-}" ] || { echo "!! no model profile '$PROFILE' -- add MODEL_$PROFILE=<path> to stack.local (defined: $(pl=$(model_profiles); echo "${pl:-none}"))"; exit 2; }
      export MODEL="${!pv}"
    fi
    if [ -n "${MODEL:-}" ] && [ ! -f "$MODEL" ]; then echo "!! model file not found: $MODEL"; exit 2; fi
    preflight "$NEED_LC" || exit 1
    [ -z "$CAP" ] || apply_clock_cap "$CAP" || exit 1
    echo ">> starting llama.cpp fork + MTP (port $LC_PORT), ~45s${MODEL:+, model ${PROFILE:-$MODEL}}"
    # -ub 256: the CUDA backend aborts in cublasGemmEx on some prefill batch
    # sizes (367 and 512 seen in a 300-600 sweep; upstream is affected too).
    # Capping the physical batch at 256 avoided every size in 1-600.
    # See OPTIMIZATION.md, 2026-09-04 (the CUDA crash during prefill).
    # Vision projector: on whenever models/mmproj is present (./download-mmproj.sh),
    # VISION=0 forces text-only. Costs ~1 GiB; MTP is unaffected (OPTIMIZATION.md 2026-09-05).
    VIS=(); [ "${VISION:-auto}" != 0 ] && [ -f models/mmproj/mmproj-BF16.gguf ] && VIS=(--vision)
    # NMAX / PMIN override the measured defaults (3 / 0.50) for speculative sweeps; MTP=0 disables
    # speculative decoding entirely (diagnostics only -- decode drops to ~24 tok/s).
    # p-min 0.50 has been the default since 2026-09-06: +10% decode over 0.75 on matched prompts,
    # every emitted token is still the target's own choice (it verifies every draft). The text is not
    # guaranteed byte-identical across NMAX/PMIN values: verification batches differ, so near-ties can
    # resolve differently. PMIN=0.75 restores the old behaviour.
    SPEC=(--mtp --nmax "${NMAX:-3}" --pmin "${PMIN:-0.50}"); [ "${MTP:-1}" = 0 ] && SPEC=()
    # NGRAM=1 adds the n-gram lookup drafter next to the MTP head (text copied from the context).
    [ "${NGRAM:-0}" = 1 ] && SPEC+=(--ngram-mod)
    UBATCH="${UBATCH:-256}" BUILD=fork PORT="$LC_PORT" nohup ./serve.sh "${SPEC[@]}" "${VIS[@]}" > runs/serve-current.log 2>&1 &
    if wait_ready "$LC_PORT" 300; then
      echo ">> READY  http://$HOST:$LC_PORT/v1  (used $(used_gib) GiB, available $(avail) GiB)"
    else
      echo "!! not ready in time; see runs/serve-current.log"; tail -12 runs/serve-current.log; exit 1
    fi ;;
  vllm)
    [ -x vllm-dgx/flash ] || { echo "!! vllm-dgx/ is missing or predates the vLLM 0.33 recipe (SETUP.md, Path B)"; exit 2; }
    # prefix-cache-safe: the recipe's default profile reuses cached prefixes whose replies differ from a
    # fresh prefill (its issue #73); this one splits prefills at cache boundaries and matched in our probes.
    VL_PROFILE="${VLLM_PROFILE:-prefix-cache-safe}"
    VL_PFILE="vllm-dgx/profiles/$VL_PROFILE.env"
    [ -f "$VL_PFILE" ] || { echo "!! no vLLM profile '$VL_PROFILE' (vllm-dgx/flash profiles)"; exit 2; }
    # vLLM claims GPU_MEM of the whole pool (the profile's, else the recipe's 0.80: 97 GiB of 121.7)
    VL_GM="${GPU_MEM:-$(sed -n 's/^GPU_MEM=//p' "$VL_PFILE" | tail -1)}"
    NEED_VL=$(awk -v g="${VL_GM:-0.80}" -v m="$NEED_VL_MARGIN" '/^MemTotal/ {n = $2 / 1048576 * g + m; printf "%d", (n == int(n)) ? n : int(n) + 1}' /proc/meminfo)
    preflight "$NEED_VL" || exit 1
    [ -z "$CAP" ] || apply_clock_cap "$CAP" || exit 1
    # The recipe's container would publish the port on every interface and restart unless stopped, so it
    # could come back after a reboot next to another backend. stack.sh binds it to HOST like the other
    # backends (the recipe's PORT takes ADDRESS:PORT) and adds, after the profile's own DOCKER_EXTRA:
    # --restart no, and the API key (VLLM_API_KEY) when one is set.
    VL_BIND="$HOST"; case "$VL_BIND" in *:*) VL_BIND="[$VL_BIND]" ;; esac
    VL_DX="$(sed -n 's/^DOCKER_EXTRA=//p' "$VL_PFILE" | tail -1) --restart no${API_KEY:+ -e VLLM_API_KEY=$API_KEY}"
    case "$HOST" in
      127.0.0.1|localhost|::1) ;;
      *) [ -n "${API_KEY:-}" ] || echo "!! no API_KEY: $HOST:$VL_PORT answers anyone who can reach that address" ;;
    esac
    echo ">> starting vLLM (profile $VL_PROFILE, $VL_BIND:$VL_PORT), ~5-15 min"
    (cd vllm-dgx && HF_CACHE="${VL_HF_CACHE:-$PWD/../models/hf-cache}" PORT="$VL_BIND:$VL_PORT" NAME="$VL_NAME" \
       DOCKER_EXTRA="$VL_DX" nohup ./flash serve "$VL_PROFILE") > runs/serve-current.log 2>&1 &
    if wait_ready "$VL_PORT" 1500; then
      docker update --restart=no "$VL_NAME" >/dev/null 2>&1 || true
      echo ">> READY  http://$HOST:$VL_PORT/v1  (used $(used_gib) GiB, available $(avail) GiB)"
    else
      echo "!! not ready in time"; docker logs "$VL_NAME" 2>&1 | tail -15; exit 1
    fi ;;
  tensorfold)
    [ -x tensorfold/start.sh ] || { echo "!! tensorfold/ is missing -- run ./download-tensorfold.sh first (SETUP.md, Path C)"; exit 2; }
    case "$HOST" in
      127.0.0.1|localhost|::1) ;;
      *) [ -n "$API_KEY" ] && { echo "!! HOST=$HOST with API_KEY set: TensorFold runs without a key here (the recipe's start check sends none), so stack.sh serves it on 127.0.0.1 only"; exit 2; } ;;
    esac
    preflight "$NEED_TF" || exit 1
    [ -z "$CAP" ] || apply_clock_cap "$CAP" || exit 1
    export HF_CACHE="${TF_HF_CACHE:-$PWD/models/hf-cache}"
    # The recipe downloads inside its container with HF_HOME on HF_CACHE, where the usual
    # token file is not; pass it as HF_TOKEN (needed only for gated additions, never printed).
    if [ -z "${HF_TOKEN:-}" ] && [ -s "$HOME/.cache/huggingface/token" ]; then
      HF_TOKEN=$(cat "$HOME/.cache/huggingface/token"); export HF_TOKEN
    fi
    echo ">> starting TensorFold (port $TF_PORT), ~1 min${API_KEY:+ (without API_KEY, 127.0.0.1 only)}"
    # start.sh returns once the server answered a smoke test; the server keeps running in its container.
    # TF_ARGS: extra tensorfold-native serve arguments, split on whitespace.
    read -ra TFA <<< "${TF_ARGS:-}"
    # Prompt cache default 8 GiB (the recipe sizes it to 16 at PARALLEL=1). At 16 GiB it runs full with no
    # spare and the driver logs NV_ERR_NO_MEMORY retrying 64 KiB sysmem pages while MemAvailable is tight;
    # 8 GiB leaves headroom and measured identical speed and accuracy (OPTIMIZATION.md, 2026-12-05). Set
    # TF_PROMPT_CACHE_GIB= (empty) to let the recipe size it, or pass your own --prompt-cache-gib in TF_ARGS.
    TF_PCACHE="${TF_PROMPT_CACHE_GIB-8}"
    case " ${TFA[*]} " in *" --prompt-cache-gib "*) ;; *) [ -n "$TF_PCACHE" ] && TFA=(--prompt-cache-gib "$TF_PCACHE" "${TFA[@]}") ;; esac
    if (cd tensorfold && HOST="$HOST" PORT="$TF_PORT" PARALLEL="${PARALLEL:-1}" \
          SERVED_NAME="${SERVED_NAME:-qwen3.8-flash-next}" ./start.sh "${TFA[@]}") > runs/serve-tensorfold.log 2>&1; then
      echo ">> READY  http://$HOST:$TF_PORT/v1  (used $(used_gib) GiB, available $(avail) GiB)"
    else
      echo "!! TensorFold did not come up; see runs/serve-tensorfold.log"
      sed 's/\x1b\[[0-9;]*m//g' runs/serve-tensorfold.log | tail -15; exit 1
    fi ;;
  esac ;;
stop)
  [ -n "$CAP" ] && { echo "!! --clock-cap belongs to start"; exit 2; }
  [ -n "$PROFILE" ] && { echo "!! --model belongs to start"; exit 2; }
  p=$(lc_pid); [ -n "$p" ] && { kill "$p"; echo ">> llama-server ($p) stopped"; }
  vl_up && { docker rm -f "$VL_NAME" >/dev/null; echo ">> container $VL_NAME removed"; }
  if tf_up; then
    if [ -x tensorfold/stop.sh ]; then (cd tensorfold && PORT="$TF_PORT" ./stop.sh >/dev/null)
    else docker stop -t 30 "$TF_NAME" >/dev/null; docker rm -f "$TF_NAME" >/dev/null; fi
    echo ">> container $TF_NAME removed"
  fi
  for _ in $(seq 1 40); do [ -z "$(lc_pid)" ] && ! vl_up && ! tf_up && break; sleep 3; done
  sleep 2; echo ">> $(avail) GiB available now"
  if [ "$RESET" = 1 ]; then reset_clock_cap; fi ;;
status)
  if [ -n "$CAP" ] || [ "$RESET" = 1 ] || [ -n "$PROFILE" ]; then echo "!! status takes no flags"; exit 2; fi
  p=$(lc_pid)
  if [ -n "$p" ]; then
    echo "llama.cpp : running (pid $p, port $LC_PORT)"
    m=$(sed -n 's/^\[serve\] model=//p' runs/serve-current.log 2>/dev/null | head -1)
    if [ -n "$m" ]; then n=$(model_profile_of "$m"); echo "model     : ${n:+$n -- }$m"; fi
    # What this server was started with (second [serve] line of the log), and whether the
    # Prometheus endpoint really answers -- it is on by default, so stack.local never lists it.
    o=$(sed -n 's/^\[serve\] build=//p' runs/serve-current.log 2>/dev/null | head -1)
    if [ -n "$o" ]; then
      echo "options   : $(echo "build=$o" | grep -oE '(config|nmax|pmin|ctx|vision)=[^ ]+' | tr '\n' ' ')"
    fi
    mc=$(curl -s -o /dev/null -m 3 -w '%{http_code}' "${AUTH[@]}" "http://$HOST:$LC_PORT/metrics" 2>/dev/null)
    case "$mc" in
      200) echo "metrics   : on  (GET http://$HOST:$LC_PORT/metrics)" ;;
      501) echo "metrics   : off (started with METRICS=0 or before it became the default)" ;;
      *)   echo "metrics   : no answer (HTTP ${mc:-none})" ;;
    esac
  else
    echo "llama.cpp : stopped"
  fi
  if vl_up; then
    echo "vLLM      : running (port $VL_PORT, restart policy $(docker inspect -f '{{.HostConfig.RestartPolicy.Name}}' "$VL_NAME" 2>/dev/null))"
  else echo "vLLM      : stopped"; fi
  if tf_up; then
    echo "TensorFold: running (port $TF_PORT)"
    # The served folder (a snapshot, or a view the recipe builds over one) and the window settings.
    tc=$(docker inspect -f '{{range .Config.Cmd}}{{.}} {{end}}' "$TF_NAME" 2>/dev/null)
    ck=$(echo "$tc" | sed -n 's/.* serve \([^ ]*\).*/\1/p')
    [ -n "$ck" ] && echo "checkpoint: ${ck##*/}"
    echo "options   : $(echo "$tc" | grep -oE -- '--(context|parallel|kv-cache) [^ ]+' | tr '\n' ' ')"
  elif [ -d tensorfold ]; then echo "TensorFold: stopped"
  fi
  echo "Ollama    : $(ollama_models) model(s) loaded"
  echo "memory    : $(avail) GiB available of 121"
  echo "GPU       : $(gpu_line)"
  if [ -f stack.local ]; then
    shown=(); for kv in "${LOCAL_VARS[@]}"; do case "$kv" in API_KEY=*) shown+=("API_KEY=<set>") ;; MODEL_*) ;; *) shown+=("$kv") ;; esac; done
    echo "local     : ${shown[*]:-(all overridden by the environment)}"
  fi
  pl=$(model_profiles)
  if [ -n "$pl" ]; then echo "profiles  : $pl (start llamacpp --model=NAME)"; fi ;;
*) usage; exit 2 ;;
esac
