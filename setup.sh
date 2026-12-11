#!/usr/bin/env bash
# Fetch everything the serve needs. Resumable: re-run it after a session dies.
set -euo pipefail

cd /content

# ---- llama.cpp b13002, CUDA 12.8 x64 ---------------------------------------
# Colab ships CUDA 13. This build is linked against CUDA 12.8, and libggml-cuda.so
# is dlopen'ed -- so a missing libcudart.so.12 never shows up in ldd llama-server.
# Instead the CUDA backend silently fails to register and ggml falls back to the
# CPU backend, which still answers 200 on /v1/models at ~1.2 tok/s.
BASE=https://github.com/ggml-org/llama.cpp/releases/download/b13002
if [ ! -x /content/llama/llama-server ]; then
  curl -L --retry 5 -o /tmp/llama-bin.tar.gz \
    "$BASE/llama-b13002-bin-ubuntu-cuda-12.8-x64.tar.gz"
  mkdir -p /content/llama
  tar -xzf /tmp/llama-bin.tar.gz -C /content/llama --strip-components=1
  chmod +x /content/llama/llama-server
fi
if [ ! -f /content/llama/libcudart.so.12 ]; then
  curl -L --retry 5 -o /tmp/llama-cudart.tar.gz \
    "$BASE/cudart-llama-b13002-bin-ubuntu-cuda-12.8-x64.tar.gz"
  # this tarball has a top-level directory: without --strip-components the
  # .so.12 files land one level too deep and the loader still misses them.
  tar -xzf /tmp/llama-cudart.tar.gz -C /content/llama --strip-components=1
fi
[ -f /content/llama/libcudart.so.12 ] || { echo "libcudart.so.12 missing"; exit 1; }

# ---- the model (2 shards) --------------------------------------------------
HF_BASE=https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main
MODEL1=/content/ad-iq2xxs-00001-of-00002.gguf
MODEL2=/content/ad-iq2xxs-00002-of-00002.gguf
EXPECT1=11619170592
EXPECT2=11520258240
if [ ! -f "$MODEL1" ] || [ "$(stat -c%s "$MODEL1")" != "$EXPECT1" ]; then
  curl -L -C - --retry 8 -o "$MODEL1" \
    "$HF_BASE/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf"
fi
[ "$(stat -c%s "$MODEL1")" = "$EXPECT1" ] || { echo "model shard 1 size mismatch"; exit 1; }
if [ ! -f "$MODEL2" ] || [ "$(stat -c%s "$MODEL2")" != "$EXPECT2" ]; then
  curl -L -C - --retry 8 -o "$MODEL2" \
    "$HF_BASE/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf"
fi
[ "$(stat -c%s "$MODEL2")" = "$EXPECT2" ] || { echo "model shard 2 size mismatch"; exit 1; }

# ---- cloudflared -----------------------------------------------------------
if [ ! -x /content/cloudflared ]; then
  curl -L --retry 5 -o /content/cloudflared \
    https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
  chmod +x /content/cloudflared
fi

# ---- sanity: CUDA must be registered, not silently swapped for the CPU ------
DEV=$(LD_LIBRARY_PATH=/content/llama:/usr/local/cuda/lib64:/usr/lib64-nvidia \
  /content/llama/llama-cli --list-devices 2>&1 || true)
echo "$DEV"
echo "$DEV" | grep -q 'CUDA0' || {
  echo "FAIL: no CUDA device registered -- the serve would run on the CPU"
  LD_LIBRARY_PATH=/content/llama ldd /content/llama/libggml-cuda.so | grep 'not found' || true
  exit 1
}
