#!/usr/bin/env bash
# Build the Unsloth llama.cpp prebuilt's exact source composition from scratch, plus the
# one-line MMQ fix (upstream PR #27044, issue #27792) that stops the prefill crash in
# MUL_MAT_ID -- so the server can run at the default -ub instead of -ub 256.
#
#   ./build-fork.sh                      # ~15 min on GB10; stop the server first if RAM is tight
#   FORK=unsloth-mixfix UBATCH=512 ./stack.sh start llamacpp
#
#   QSA_GATHER=1 ./build-fork.sh         # also applies patches/unsloth-pr165-qsa-gather.diff:
#   FORK=unsloth-qsa UBATCH=512 ./stack.sh start llamacpp
# The second patch is the port of Unsloth PR #165 (decode attention over the top-k cells only)
# extended to MTP verification batches; measured on GB10 it cuts the verification step 12-13%
# at 32k-64k context and does nothing below 24k (see OPTIMIZATION.md 2026-09-06). Optional.
#
#   HC_FUSE=1 QSA_GATHER=1 ./build-fork.sh   # also applies patches/hc-combine-fusion.diff:
#   FORK=unsloth-hcf UBATCH=1024 ./stack.sh start llamacpp
# The third patch fuses the hyper-connection combine (REPEAT, SCALE, sigmoid, SCALE, MUL, ADD over
# the residual) into one CUDA kernel and reorders the graph so the chain is contiguous; +5% prefill
# at -ub 1024 (OPTIMIZATION.md 2026-10-09/10). Written against the QSA tree, so it needs
# QSA_GATHER=1. Also applies patches/topk-deterministic.diff: with GGML_CUDA_TOPK_DETERMINISTIC=1
# in the environment the sparse-attention block selection uses a stable sort instead of
# cub::DeviceTopK, which makes greedy output reproducible beyond ~4k context (-1..2% decode).
# And patches/mmvq-spark-prefetch.diff: the L2 prefetch of upstream PR #26705 (DGX Spark only) in the
# decode GEMV, extended to the multi-token MoE kernel; +2.3-3.4% decode on matched prompts
# (OPTIMIZATION.md 2026-10-11). GGML_CUDA_MMVQ_PREFETCH=0 turns it off at runtime. Optional.
#
# Every variant also gets patches/chat-schema-with-tools.diff: without it a request that carries
# response_format (JSON schema) together with tools is answered HTTP 400 "failed to parse grammar";
# with it the reply is either a tool call or the answer in that schema (OPTIMIZATION.md 2026-11-23).
#
# How: the fork's release tag is a manifest, not a tree. CI assembles upstream <tag> + the
# PR commits pinned in scripts/unsloth/pr-set.json (merged in order). patches/compose-mix.py
# reproduces that composition on a full upstream clone; then the patch is applied and the
# tree is built with the flags that matter on GB10 (CUB 3.2, native sm_121a only).
# Measured 2026-09-06: at -ub 512 the 1..600 ubatch sweep that crashed the prebuilt at 367 and
# 512 runs clean; b10798 base: TTFT 21.1 s / 39.0 tok/s vs the shipped 26.2 s / 36.7 tok/s.
set -euo pipefail
cd "$(dirname "$0")"

TAG="${TAG:-b10798-mix-659e406}"        # fork release tag: its pr-set.json defines the mix (b10798: +6% decode vs b10715, measured)
UPSTREAM_TAG="${TAG%%-*}"               # b10715
QSA_GATHER="${QSA_GATHER:-0}"
HC_FUSE="${HC_FUSE:-0}"
[ "$HC_FUSE" = 1 ] && [ "$QSA_GATHER" != 1 ] && { echo "HC_FUSE=1 needs QSA_GATHER=1 (the patch is written against that tree)" >&2; exit 2; }
OUT="forks/${FORK_OUT:-$([ "$HC_FUSE" = 1 ] && echo unsloth-hcf || { [ "$QSA_GATHER" = 1 ] && echo unsloth-qsa || echo unsloth-mixfix; })}"
MANIFEST="forks/src-manifest-$TAG"
SRC="forks/src-mix-$UPSTREAM_TAG"
PATCH=patches/mmq-ids-tail-padding.patch
PATCH_QSA=patches/unsloth-pr165-qsa-gather.diff
PATCH_HCF=patches/hc-combine-fusion.diff
PATCH_TOPK=patches/topk-deterministic.diff   # applied with HC_FUSE=1: GGML_CUDA_TOPK_DETERMINISTIC=1 (OPTIMIZATION.md 2026-10-10)
PATCH_CHAT=patches/chat-schema-with-tools.diff   # always applied: response_format + tools (OPTIMIZATION.md 2026-11-23)
PATCH_PF=patches/mmvq-spark-prefetch.diff    # applied with HC_FUSE=1: mmvq L2 prefetch on GB10 (OPTIMIZATION.md 2026-10-11)

command -v nvcc >/dev/null || { echo "nvcc not found: install the CUDA toolkit first (13.0 was used here)" >&2; exit 1; }
[ -d "$MANIFEST/.git" ] || git clone -q --depth 1 --branch "$TAG" https://github.com/unslothai/llama.cpp "$MANIFEST"
[ -d "$SRC/.git" ] || git clone -q https://github.com/ggml-org/llama.cpp "$SRC"   # full clone: merges need history

# Compose once per tree. compose-mix.py starts with `git checkout -B mix <tag>`, which refuses to
# run over the patched files, so a second run (another variant on the same tree) must not repeat it.
if [ "$(cat "$SRC/.git/mix-composed" 2>/dev/null)" = "$TAG" ]; then
  echo "[mix] $SRC already holds $TAG, reusing it (delete the directory to compose from scratch)"
else
  ( cd "$SRC" && git config merge.conflictStyle diff3 \
    && python3 "../../patches/compose-mix.py" "$UPSTREAM_TAG" "../../$MANIFEST/scripts/unsloth/pr-set.json" "../../$MANIFEST/scripts/unsloth/additive_merge.py" )
  echo "$TAG" > "$SRC/.git/mix-composed"
fi

( cd "$SRC"
  put() {   # put <patch> <note shown when it does not apply>
    if git apply --check "../../$1" 2>/dev/null; then git apply "../../$1"; echo "[patch] applied $1"
    elif git apply --reverse --check "../../$1" 2>/dev/null; then echo "[patch] already applied $1"
    else echo "!! $1 does not apply; $2" >&2; exit 1; fi
  }
  drop() {  # drop <patch>: take it out again if an earlier run of another variant put it in
    if git apply --reverse --check "../../$1" 2>/dev/null; then git apply --reverse "../../$1"; echo "[patch] removed $1"; fi
  }
  # Optional patches stack (QSA, then HC fusion, top-k, prefetch), so they come off in reverse
  # order before anything is applied.
  if [ "$HC_FUSE" != 1 ]; then drop "$PATCH_PF"; drop "$PATCH_TOPK"; drop "$PATCH_HCF"; fi
  if [ "$QSA_GATHER" != 1 ]; then drop "$PATCH_QSA"; fi
  put "$PATCH"      "upstream may have fixed or moved the line"
  put "$PATCH_CHAT" "it was written against mix b10798-mix-659e406"
  if [ "$QSA_GATHER" = 1 ]; then put "$PATCH_QSA" "it was written against mix b10798-mix-659e406"; fi
  if [ "$HC_FUSE" = 1 ]; then
    put "$PATCH_HCF"  "it was written against the QSA tree of mix b10798-mix-659e406"
    put "$PATCH_TOPK" "it needs the HC fusion tree"
    put "$PATCH_PF"   "it needs the HC fusion tree"
  fi
  # The web UI bundle is downloaded at build time, by build number. A composed tree has a build
  # number no bundle exists for, and the "latest" fallback no longer matches this tree's embed
  # step (the build stopped with "missing required asset(s)" on 2026-11-23), so pin the bundle
  # of the upstream tag the mix is based on.
  export HF_UI_VERSION="${HF_UI_VERSION:-$UPSTREAM_TAG}"
  cmake -B build -S . -DGGML_CUDA=ON -DGGML_CUDA_CUB_3DOT2=ON \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native -DLLAMA_CURL=OFF
  cmake --build build -j"${JOBS:-8}" --target llama-server )

mkdir -p "$OUT"
# Copy, not symlink: every variant is built in the same build directory, so links would make an
# older FORK= name run whichever variant was built last. serve.sh puts the fork directory first
# in LD_LIBRARY_PATH, which wins over the build path recorded in the binary.
cp -a --remove-destination "$SRC"/build/bin/. "$OUT"/
echo "llama.cpp version: mix $TAG composed locally ($(git -C "$SRC" rev-parse --short HEAD)) + $PATCH + $PATCH_CHAT$([ "$QSA_GATHER" = 1 ] && echo " + $PATCH_QSA")$([ "$HC_FUSE" = 1 ] && echo " + $PATCH_HCF + $PATCH_TOPK + $PATCH_PF")" > "$OUT/BUILD_INFO.txt"
LD_LIBRARY_PATH="$PWD/$OUT" "$OUT/llama-server" --version 2>&1 | head -1
echo "FORK READY -> $OUT   (use: FORK=$(basename "$OUT") UBATCH=512 ./stack.sh start llamacpp)"
