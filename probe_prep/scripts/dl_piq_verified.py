#!/usr/bin/env python3
"""dl_piq_verified.py -- Physics-IQ Verified (HF Anates-Labs-Research/Physics-IQ-Verified, gated 'auto'; uses the user's HF token) -> data/physiq/
physics-IQ-benchmark-verified/, only what the V2V protocol (h3eval_ctx/PROTOCOL.md) and the motion analysis need:
  split-videos/conditioning/30FPS (context source), switch-frames, full-videos/take-{1,2}/30FPS (the real future + the second take = physical
  variance), split-videos/testing/16FPS + video-masks/real/16FPS (the official scorer's inputs at 16 FPS). ~5 GB, ~1.6k files. Resumable."""
from huggingface_hub import snapshot_download
DW = '/scratch/project/prj-02-phai-lab/lulin/Dynamic_World'
p = snapshot_download('Anates-Labs-Research/Physics-IQ-Verified', repo_type='dataset', local_dir=DW + '/data/physiq/physics-IQ-benchmark-verified',
                      allow_patterns=['README.md', 'split-videos/conditioning/30FPS/*', 'switch-frames/*', 'full-videos/take-1/30FPS/*', 'full-videos/take-2/30FPS/*',
                                      'split-videos/testing/16FPS/*', 'video-masks/real/16FPS/*'], max_workers=8)
print('PIQ_VERIFIED_DONE', p, flush=True)
