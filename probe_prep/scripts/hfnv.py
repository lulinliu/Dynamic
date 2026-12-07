"""hfnv.py -- helpers for the public HF dataset nvidia/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes.
Tars of every modality hold whole run folders in LEXICOGRAPHIC order of the run name '<scene>_<hash>_<seed>' (videos-billiards-00005.tar starts at
seed '1448', the next at '1538'), so the shard holding a run is found from the first member name of each shard (range request of 512 bytes)."""
import json, os, tarfile, time, urllib.request, functools

RID = 'nvidia/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes'
BASE = 'https://huggingface.co/datasets/%s/resolve/main/' % RID
API = 'https://huggingface.co/api/datasets/%s/tree/main/' % RID
SCENES = ['billiards', 'bowling', 'dominoes', 'objects_falling', 'obstruction', 'rolling_ramp_objects', 'rolling_ramp_obstruct', 'towers', 'wrecking_ball']


@functools.lru_cache(None)
def _tok():
    p = os.path.join(os.environ.get('HF_HOME', os.path.expanduser('~/.cache/huggingface')), 'token')
    return open(p).read().strip() if os.path.exists(p) else None


def _req(url, rng=None):
    h = {'Authorization': 'Bearer ' + _tok()} if _tok() else {}
    if rng: h['Range'] = 'bytes=%d-%d' % rng
    return urllib.request.Request(url, headers=h)


@functools.lru_cache(None)
def shards(mod, scene):
    t = json.load(urllib.request.urlopen(_req(API + '%s/%s' % (mod, scene)), timeout=120))
    return sorted(x['path'] for x in t if x['path'].endswith('.tar'))


@functools.lru_cache(None)
def first_run(path):
    for k in range(5):
        try:
            h = urllib.request.urlopen(_req(BASE + path, (0, 511)), timeout=60).read()
            return tarfile.TarInfo.frombuf(h, 'utf-8', 'surrogateescape').name.split('/')[0]
        except Exception:
            time.sleep(5 * (k + 1))
    raise RuntimeError('header read failed: ' + path)


def shards_for(mod, scene, runs):
    """the shard paths that hold the given runs (binary search on the first member of each shard)"""
    S = shards(mod, scene); need = set()
    for r in (min(runs), max(runs)):
        lo, hi = 0, len(S) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if first_run(S[mid]) <= r: lo = mid
            else: hi = mid - 1
        need.add(lo)
    return [S[i] for i in range(min(need), max(need) + 1)]


def stream(path, tries=4, local_root=None):
    """yield (TarInfo, bytes) for every regular member of a shard, streamed (nothing stored); the caller filters.
    A local copy at <local_root or $SEG_LOCAL>/<path> is read instead when it exists (dl_seg_shards.sh).
    A network failure restarts the shard and skips the members already yielded."""
    lr = local_root or os.environ.get('SEG_LOCAL')
    if lr and os.path.exists(os.path.join(lr, path)):
        with tarfile.open(os.path.join(lr, path), mode='r|') as tf:
            for m in tf:
                if m.isfile(): yield m, tf.extractfile(m).read()
        return
    done = 0
    for k in range(tries):
        try:
            resp = urllib.request.urlopen(_req(BASE + path), timeout=300); n = 0
            with tarfile.open(fileobj=resp, mode='r|') as tf:
                for m in tf:
                    if not m.isfile(): continue
                    n += 1
                    if n <= done: continue
                    yield m, tf.extractfile(m).read(); done = n
            return
        except GeneratorExit:
            raise
        except Exception as e:
            print('stream retry', path, k, repr(e)[:200], flush=True); time.sleep(20 * (k + 1))
    raise RuntimeError('stream failed: ' + path)
