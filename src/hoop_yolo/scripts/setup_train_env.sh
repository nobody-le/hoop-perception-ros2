#!/usr/bin/env bash
# Create a training-only venv. The ROS 2 inference node does not need torch.
set -euo pipefail

VENV="${VENV:-$HOME/venvs/hoop}"
python3 -m venv --system-site-packages "$VENV"
source "$VENV/bin/activate"
python -m pip install --upgrade pip
# RTX 5060 (Blackwell) needs CUDA 12.8+ wheels.
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install ultralytics onnx onnxsim
# Keep the venv internally consistent with NumPy 2; this avoids shadowing
# system NumPy 1.x modules (matplotlib/scipy/opencv) from --system-site-packages.
python -m pip install --upgrade "numpy>=2" "opencv-python>=4.12" "matplotlib>=3.9" "scipy>=1.14" "ml-dtypes>=0.5.4"

echo
echo "Training venv: $VENV"
echo "Activate with: source $VENV/bin/activate"
echo "Check GPU: python -c 'import torch; print(torch.cuda.is_available())'"
