#!/usr/bin/env python3
"""h_prefix_r2b_core.py -- session 5: helpers added in r2b (PREREG_h_interaction_probe_r2_ADD4.md) for the smoke r2b and the static full extraction r2;
h_prefix_r2_core.py (handed over) is imported, not changed. No torch at import time.
  set_flags / check_flags   every precision and determinism flag set EXPLICITLY per stage (A encode, B memory + rollouts) and read back, so a stage
                            B resumed alone runs with exactly the flags it has after stage A in one process (r2 set only the TF32 flags in B and
                            inherited deterministic / benchmark from A)
  encode_nograd             an encode call under torch.no_grad(); an output that still carries a graph stops
  env_identity              torch / CUDA / cuDNN / GPU, PyAV and its FFmpeg libraries, diffusers: part of the run identity, so a resumed run
                            cannot mix software or GPU types
  encoder_identity          the VAE folder (every file: bytes and sha256) and the encoder code; folder_listing (names, bytes, mtime) for folders
                            too large to hash in a job (the H3 transformer)
  provenance                session index, job id, host and the flags read back, written into every part
  beyond_summary            the decoder packets consumed beyond frame 16 for one clip: count and frame range (reported; supports the isolation of the
                            DECODED prefix only -- it cannot exclude the original encoder's look-ahead)
  build_index               the extraction index: every clip of the fixed list in its order, the 83 validation IDs with their four flags, none
                            dropped or replaced; a clip without a valid body keeps its ID with empty slots"""
import os, socket
import h_prefix_r2_core as R2

STAGE_FLAGS = {'A': dict(matmul_tf32=False, cudnn_tf32=True, cudnn_deterministic=True, cudnn_benchmark=False),
               'B': dict(matmul_tf32=True, cudnn_tf32=True, cudnn_deterministic=True, cudnn_benchmark=False)}


def read_flags(backends):
    return dict(matmul_tf32=bool(backends.cuda.matmul.allow_tf32), cudnn_tf32=bool(backends.cudnn.allow_tf32), cudnn_deterministic=bool(backends.cudnn.deterministic),
                cudnn_benchmark=bool(backends.cudnn.benchmark))


def set_flags(backends, stage):
    f = STAGE_FLAGS[stage]
    backends.cuda.matmul.allow_tf32 = f['matmul_tf32']; backends.cudnn.allow_tf32 = f['cudnn_tf32']; backends.cudnn.deterministic = f['cudnn_deterministic']; backends.cudnn.benchmark = f['cudnn_benchmark']
    return check_flags(backends, stage)


def check_flags(backends, stage):
    got = read_flags(backends)
    if got != STAGE_FLAGS[stage]: raise R2.Refused('stage %s flags %s != %s' % (stage, got, STAGE_FLAGS[stage]))
    return got


def encode_nograd(torch, fn, *a):
    with torch.no_grad(): r = fn(*a)
    if getattr(r, 'requires_grad', False) or getattr(r, 'grad_fn', None) is not None: raise R2.Refused('an encode output carries a gradient graph')
    return r


def env_identity(torch, av=None, diffusers=None):
    d = dict(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()))
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0); d.update(gpu=p.name, gpu_capability='%d.%d' % (p.major, p.minor), gpu_memory=int(p.total_memory))
    if av is not None: d.update(pyav=getattr(av, '__version__', None), ffmpeg={k: '.'.join(str(x) for x in v) for k, v in sorted(getattr(av, 'library_versions', {}).items())})
    if diffusers is not None: d['diffusers'] = diffusers.__version__
    return d


def encoder_identity(vae_dir, code_files):
    files = {}
    for f in sorted(os.listdir(vae_dir)):
        p = os.path.join(vae_dir, f)
        if os.path.isfile(p): files[f] = dict(bytes=os.path.getsize(p), sha256=R2.sha256_file(p))
    if not files: raise R2.Refused('empty encoder folder: %s' % vae_dir)
    return dict(vae_dir=vae_dir, vae_files=files, code={os.path.basename(c): R2.sha256_file(c) for c in code_files})


def folder_listing(d):
    return {f: dict(bytes=os.path.getsize(os.path.join(d, f)), mtime=int(os.path.getmtime(os.path.join(d, f)))) for f in sorted(os.listdir(d)) if os.path.isfile(os.path.join(d, f))}


def provenance(session, flags):
    return dict(session=session, job=os.environ.get('SLURM_JOB_ID'), host=socket.gethostname(), flags=flags)


def beyond_summary(trace):
    b = list(trace.get('packets_beyond_prefix', []))
    return dict(count=len(b), first=min(b) if b else None, last=max(b) if b else None)


def build_index(split, clips, stems, sources, slots, val_flags=None, val_clip=None):
    """clips / stems in the fixed list order; validation: every stem keeps its ID (val_clip) and its four flags; a missing slot entry -> Refused"""
    if len(set(stems)) != len(stems): raise R2.Refused('a stem twice in the index')
    rows = []
    for c, s in zip(clips, stems):
        if s not in slots: raise R2.Refused('no slots recorded for %s' % s)
        r = dict(clip=int(c), stem=s, source=sources[s], slots=list(slots[s]), no_valid_body=len(slots[s]) == 0)
        if split == 'val':
            if val_clip[s] != int(c): raise R2.Refused('validation ID of %s: %s != %s' % (s, val_clip[s], c))
            r.update(flags=dict(val_flags[s]))
        rows.append(r)
    return dict(split=split, n=len(rows), rows=rows)
