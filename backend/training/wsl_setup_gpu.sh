#!/usr/bin/env bash
# One-time setup inside WSL (Ubuntu) so TensorFlow can use the laptop's NVIDIA GPU.
#   bash backend/training/wsl_setup_gpu.sh
# Do NOT install an NVIDIA driver inside Ubuntu: WSL uses the Windows driver.
set -euo pipefail

PROJECT="$(cd "$(dirname "$0")/.." && pwd)"     # /mnt/c/Users/.../ai-finalproject/backend
WORK="$HOME/leafcare"                            # Linux disk: much faster than /mnt/c
VENV="$HOME/leafcare-venv"

echo "== 1. System packages"
if ! dpkg -s python3-venv python3-pip unzip >/dev/null 2>&1; then
    sudo apt-get update -y
    sudo apt-get install -y python3-venv python3-pip unzip
fi

echo "== 2. Python environment with TensorFlow + CUDA"
python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install "tensorflow[and-cuda]" scikit-learn matplotlib

echo "== 3. Data (unzipped on the Linux disk)"
mkdir -p "$WORK/datasets"
for name in stage1_leaf stage2_health stage3_disease; do
    if [ ! -d "$WORK/datasets/$name" ]; then
        echo "unzipping $name ..."
        unzip -q "$PROJECT/training/datasets/$name.zip" -d "$WORK/datasets"
    fi
done
du -sh "$WORK/datasets"/*

echo "== 4. GPU check"
"$VENV/bin/python" - <<'EOF'
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow", tf.__version__)
print("GPU found:", gpus)
if gpus:
    x = tf.random.normal((2048, 2048))
    print("GPU maths works:", float(tf.reduce_sum(tf.matmul(x, x))) != 0)
else:
    print("No GPU: check that 'nvidia-smi' works inside Ubuntu.")
EOF
