#!/usr/bin/env python3
"""dl_vjepa.py -- V-JEPA 2 ViT-g (HF facebook/vjepa2-vitg-fpc64-384) -> models/facebook__vjepa2-vitg-fpc64-384 (config + safetensors only, ~4 GB,
3 files). Network download only (no compute); resumable."""
import os
from huggingface_hub import snapshot_download
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
p = snapshot_download('facebook/vjepa2-vitg-fpc64-384', local_dir=DW + '/models/facebook__vjepa2-vitg-fpc64-384',
                      allow_patterns=['config.json', 'model.safetensors', 'video_preprocessor_config.json', 'README.md'], max_workers=2)
print('VJEPA_DONE', p, flush=True)
