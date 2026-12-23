#!/bin/bash
set -e
if [[ $(id -u) -eq 0 ]]; then exec runuser -u admin -- bash "$0" "$@"; fi
source "$(dirname "$0")/common.sh"
"$PYTHON" -m pip install --no-deps torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu
"$PYTHON" -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple stable-baselines3==2.4.1 gymnasium==1.0.0 numpy==1.26.4 scipy==1.13.1 numba==0.61.2 matplotlib==3.9.4 PyYAML==6.0.2 pillow==11.1.0 sympy==1.13.1 filelock typing_extensions networkx jinja2 fsspec
