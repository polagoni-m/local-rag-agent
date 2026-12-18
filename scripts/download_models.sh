#!/usr/bin/env bash
# Download the two GGUF models from public Hugging Face URLs (no account or token needed)
# at pinned revisions, then verify SHA-256 checksums.
# Usage: bash scripts/download_models.sh [data_dir]   (default: ~/data/rag, outside the repo)
set -euo pipefail
DATA_DIR="${1:-$HOME/data/rag}"
mkdir -p "$DATA_DIR/models"
cd "$DATA_DIR/models"

QWEN_REV=bb5d59e06d9551d752d08b292a50eb208b07ab1f   # Qwen/Qwen2.5-7B-Instruct-GGUF (Apache-2.0)
NOMIC_REV=0188c9bf409793f810680a5a431e7b899c46104c  # nomic-ai/nomic-embed-text-v1.5-GGUF (Apache-2.0)

fetch() {  # repo revision file
  [ -f "$3" ] && return 0
  curl -fL --retry 3 -o "$3.part" "https://huggingface.co/$1/resolve/$2/$3"
  mv "$3.part" "$3"
}
fetch Qwen/Qwen2.5-7B-Instruct-GGUF "$QWEN_REV" qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
fetch Qwen/Qwen2.5-7B-Instruct-GGUF "$QWEN_REV" qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf
fetch nomic-ai/nomic-embed-text-v1.5-GGUF "$NOMIC_REV" nomic-embed-text-v1.5.Q8_0.gguf

sha256sum -c - <<'SUMS'
dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db  qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a  qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf
3e24342164b3d94991ba9692fdc0dd08e3fd7362e0aacc396a9a5c54a544c3b7  nomic-embed-text-v1.5.Q8_0.gguf
SUMS
