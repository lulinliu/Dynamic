#!/usr/bin/env bash
# make_env.sh [ENV_DIR] -- the Python env for H3 training / caching / probe on the TAMU DGX H200 nodes (replaces the dev box's
# /mnt/localssd/ctxprior_20261016/h3_venv, whose package list is not in the snapshot). Lives in user scratch: a torch env is ~50k files and
# the lab project is near its 100M file limit.
#   diffusers   git 7ecb1e1b (2026-10-15) = the commit h3_train_k.py was ported to (MiniMaxH3Transformer3DModel, modular_pipelines.minimax_h3)
#   torch       2.14.1 + cu126 (the lab's working envs on these nodes use cu126 wheels; cu130 would need a newer driver)
#   transformers 5.20.2, peft 0.21.2, accelerate 1.15.0 (releases of the same weeks; Qwen3-VL text encoder, LoRA layer classes)
#   av, opencv-python-headless, ftfy, pillow, numpy (cache builder, labels); deepspeed is NOT installed (only --strategy deepspeed uses it)
set -euo pipefail
ENV=${1:-/scratch/user/zzh021015_tamu.edu/envs/h3probe}
export PIP_CACHE_DIR=/scratch/user/zzh021015_tamu.edu/cache/pip
python3 -m venv "$ENV"
"$ENV/bin/pip" install -q --upgrade pip wheel setuptools
"$ENV/bin/pip" install -q torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu126
"$ENV/bin/pip" install -q "diffusers @ git+https://github.com/huggingface/diffusers@7ecb1e1b4fe500be7fb7381a7bb79a24d7fa3941" \
    transformers==5.20.2 peft==0.21.2 accelerate==1.15.0 safetensors av opencv-python-headless ftfy pillow numpy
"$ENV/bin/pip" freeze > "$ENV/freeze.txt"
"$ENV/bin/python" -c "import torch, diffusers, transformers, peft; from diffusers import MiniMaxH3Transformer3DModel, AutoencoderKLMiniMaxH3; \
from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep; \
print('ENV_OK torch', torch.__version__, 'cuda', torch.version.cuda, 'diffusers', diffusers.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
