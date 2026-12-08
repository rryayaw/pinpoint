# Usage: source env.sh   (run from anywhere)
# Keeps every download, cache and temp file inside the project folder,
# so deleting the folder removes everything.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-${(%):-%x}}")" && pwd)"
export PROJECT_ROOT
CACHE="$PROJECT_ROOT/.cache"

export HF_HOME="$CACHE/huggingface"          # Hugging Face datasets/models
export TORCH_HOME="$CACHE/torch"             # torchvision / torch.hub weights
export YOLO_CONFIG_DIR="$CACHE/ultralytics"  # Ultralytics settings
export PIP_CACHE_DIR="$CACHE/pip"            # pip downloads
export UV_CACHE_DIR="$CACHE/uv"              # uv downloads
export UV_PYTHON_INSTALL_DIR="$CACHE/python"  # uv-managed Python interpreter (the venv is built on it)
export MPLCONFIGDIR="$CACHE/matplotlib"      # matplotlib font cache
export TMPDIR="$CACHE/tmp"                   # temp files
export PYTORCH_ENABLE_MPS_FALLBACK=1         # run unsupported MPS ops on CPU instead of crashing

mkdir -p "$HF_HOME" "$TORCH_HOME" "$YOLO_CONFIG_DIR" "$PIP_CACHE_DIR" \
         "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$MPLCONFIGDIR" "$TMPDIR"

# Activate the venv if it exists
[ -f "$PROJECT_ROOT/.venv/bin/activate" ] && source "$PROJECT_ROOT/.venv/bin/activate"
echo "env ready: PROJECT_ROOT=$PROJECT_ROOT"
