#!/usr/bin/env bash
# Fetch the optional TensorFold backend: MiaAI-Lab's recipe at the commit measured here, its
# Docker image (TensorFold's Zig engine + the recipe's patches, built locally) and NVIDIA's
# FP4 QAD checkpoint (96 GiB). ./stack.sh start tensorfold serves it afterwards.
#
#   ./download-tensorfold.sh          # ~25 min image build + ~2-3 h download on a fresh machine
#
# Re-runnable: the recipe's own scripts/prepare.sh skips an image that is already built and a
# checkpoint that is already complete, and verifies the checkpoint either way.
#   TF_RECIPE_REF=<commit>    another recipe commit (default: the one measured in OPTIMIZATION.md)
#   TF_HF_CACHE=<dir>         where the checkpoint goes (default models/hf-cache, gitignored).
#                             Kept apart from ~/.cache/huggingface on purpose: other projects'
#                             containers often leave that tree owned by root, and the recipe's
#                             in-container download then fails with "Permission denied".
# An HF token is optional (the checkpoint is public); HF_TOKEN, or the file
# ~/.cache/huggingface/token, is passed on so the download is not rate-limited.
set -uo pipefail
cd "$(dirname "$0")"

REPO=https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold.git
REF="${TF_RECIPE_REF:-4238157bcddc62d38cdab876be2eea94c8cca8aa}"   # 2026-11-30, TensorFold v1.2.7 + patches 0001-0013
DIR=tensorfold

command -v docker >/dev/null || { echo "docker is not installed (SETUP.md, Path C)" >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo "cannot talk to the docker daemon (is your user in the docker group?)" >&2; exit 1; }

if [ ! -d "$DIR/.git" ]; then
  echo "[get ] recipe $REPO"
  git clone -q "$REPO" "$DIR" || exit 1
fi
if [ -n "$(git -C "$DIR" status --porcelain --untracked-files=no)" ]; then
  echo "!! $DIR has local changes; leaving it as it is (git -C $DIR status)" >&2; exit 1
fi
git -C "$DIR" cat-file -e "$REF^{commit}" 2>/dev/null || git -C "$DIR" fetch -q origin || exit 1
git -C "$DIR" -c advice.detachedHead=false checkout -q --detach "$REF" || exit 1
echo "[ok  ] recipe at $(git -C "$DIR" log -1 --format='%h %ad %s' --date=short)"

export HF_CACHE="${TF_HF_CACHE:-$PWD/models/hf-cache}"
mkdir -p "$HF_CACHE"
if [ -z "${HF_TOKEN:-}" ] && [ -s "$HOME/.cache/huggingface/token" ]; then
  HF_TOKEN=$(cat "$HOME/.cache/huggingface/token"); export HF_TOKEN
fi
(cd "$DIR" && ./scripts/prepare.sh) || { echo "!! the recipe's prepare.sh failed (output above)" >&2; exit 1; }
echo "TENSORFOLD READY -> ./stack.sh start tensorfold"
