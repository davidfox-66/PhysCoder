#!/bin/bash
# The method's environment (conda env "physcoder") and, separately, vLLM's (a uv venv), as used for the paper's runs.
#     bash setup_env.sh physcoder        # the method, the evaluation and the harness (needs CUDA 13 and a C++ compiler)
#     bash setup_env.sh vllm <dir>       # vLLM 0.33.0 in a venv at <dir>, to serve the agent's model
set -euo pipefail
case "${1:-}" in
physcoder)
    # bubblewrap jails the agent's sessions; nvdiffrast is built against torch's CUDA.
    conda create -y -n physcoder -c conda-forge python=3.11 bubblewrap "cuda-nvcc=13.0" "cuda-cudart-dev=13.0" "cuda-version=13.0" \
        "cuda-cccl=13.0" "cuda-libraries-dev=13.0" pip ffmpeg
    eval "$(conda shell.bash hook)"
    conda activate physcoder
    python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
    python -m pip install numpy==2.3.5 scipy==1.17.1 cmaes==0.13.1 open3d==0.20.0 scikit-learn==1.8.0 trimesh==4.11.4 \
        pycocotools==2.0.11 opencv-python==4.11.0.86 pillow==12.1.1 coacd==1.0.14 pyransac3d==0.7.0 mujoco==3.6.0 \
        matplotlib==3.10.8 imageio==2.37.3 av==17.0.0 pandas==3.0.1 threadpoolctl==3.5.0 ninja==1.13.0 setuptools==80.10.2
    CUDA_HOME=$CONDA_PREFIX python -m pip install --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast.git@v0.4.0"
    ;;
vllm)
    dir=${2:?"give the venv's folder"}
    uv venv --python 3.12 "$dir"
    source "$dir/bin/activate"
    uv pip install "vllm[flashinfer]==0.33.0" --extra-index-url https://wheels.vllm.ai/0.33.0/cu130 \
        --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
    ;;
*)
    echo "usage: bash setup_env.sh physcoder | vllm <dir>" >&2; exit 2 ;;
esac
