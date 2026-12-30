#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --target /tmp/ped2-tools uv
  export PATH="/tmp/ped2-tools/bin:$PATH"
fi
uv venv --python 3.12 /tmp/ped2-runtime
source /tmp/ped2-runtime/bin/activate
uv pip install torch==2.6.0+cpu --index-url https://download.pytorch.org/whl/cpu
uv pip install numpy==2.2.6 pandas==2.2.3 scipy==1.15.3 scikit-learn==1.6.1 pillow==11.2.1
python -u build_site.py
python -m unittest -v
