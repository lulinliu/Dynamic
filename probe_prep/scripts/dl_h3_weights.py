"""dl_h3_weights.py -- MiniMax-H3 at the revision the mt3 project used (HF 42ed227, README section 4.1) into
Dynamic_World/models/MiniMaxAI__MiniMax-H3 (same folder name as the dev box's /mnt/localssd/bl_H3/models/MiniMaxAI__MiniMax-H3).
Only what the probe pipeline loads:
  transformer/              the FL2VA DiT (the node runner passes --variant fl2va -> subfolder 'transformer'; transformer_ref is not needed)
  vae/                      H3-VisualVAE (cache builder: video latents + the keyframe 'cond')
  text_encoder/ processor/ tokenizer/   Qwen3-VL-32B H3-Encoder (cache builder: the 4 prompt embeddings)
  scheduler/ audio_scheduler/ audio_vae/ model_index.json modular_model_index.json   (pipeline metadata; audio_vae is 0.6 GB)
FL2VA/ and Ref2VA/ (duplicate per-variant trees) and transformer_ref/ are skipped. Re-running resumes."""
import os, sys, time
from huggingface_hub import snapshot_download

REV = '42ed227ee7df40d41602854ae760620d6eb651fe'
OUT = sys.argv[1] if len(sys.argv) > 1 else '/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/models/MiniMaxAI__MiniMax-H3'
ALLOW = ['transformer/*', 'vae/*', 'text_encoder/*', 'processor/*', 'tokenizer/*', 'scheduler/*', 'audio_scheduler/*', 'audio_vae/*',
         'model_index.json', 'modular_model_index.json', 'README.md', 'LICENSE']
t0 = time.time()
for attempt in range(5):
    try:
        p = snapshot_download('MiniMaxAI/MiniMax-H3', revision=REV, local_dir=OUT, allow_patterns=ALLOW, max_workers=8)
        print('H3_DOWNLOAD_DONE', p, '%.0f s' % (time.time() - t0), flush=True); break
    except Exception as e:
        print('attempt', attempt, 'failed:', repr(e)[:500], flush=True); time.sleep(60)
else:
    sys.exit(1)
