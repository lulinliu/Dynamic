#!/usr/bin/env python3
"""build_captions.py -- H3-format captions for the mt3 subset clips + the cache builders' input files. CPU, no model.

The original NVIDIA captions (h3cap_nv_v2c) came from a Qwen3-VL-32B pass with simulator facts (cdiag/nvwisa/code/nvcap_pool.py ->
nvcap_post.py -> nvcap_fix.py), a GPU job not reproduced here. FALLBACK used instead (caption_version 'h3cap_nv_hf1'):
  body   = the dataset's own VLM caption of the SELECTED camera (captions/<run>/<cam>.json, Qwen3-VL-30B-A3B 'long'), minus sentences with
           nvcap_post's banned words (simulation / rendering / video / clip / footage / gravity / units / camera moves ...)
  setup  = nvcap_post.setup_from: the leading sentences before the first impact word (hit / collide / topple / bounce / scatter ...)
  t2va / i2va (+ _setup) = wisacap h3rules.assemble(STYLE, body + STATIC, soundscape) exactly as nvcap_post; soundscape = nvcap_post's NEUTRAL
           line (the dataset has no sound description; the original used the VLM's soundscape)
Writes data/nvsynth/mt3sub/captions/: captions_h3_hf.jsonl (nv_text_encode.py --jsonl), cap_{t2v,i2v,t2v_setup,i2v_setup}.json + setup_ok.json
(h3c_cache_nv_vae.py's required caption args; that VAE-only pass loads but does not use them), entries.tsv (stem, clip stem, rate 1.0), stems.txt."""
import os, sys, re, json, collections
DW = '/scratch/project/prj-02-phai-lab/lulin/Dynamic_World'
sys.path.insert(0, DW + '/mt3-motion-inference-20261124/deps/rtc_20261017/cdiag/wisacap/code'); import h3rules as HR
SUB = DW + '/data/nvsynth/mt3sub'; META = DW + '/data/nvsynth/meta'; OUT = SUB + '/captions'
# --- constants and setup rule copied from cdiag/nvwisa/code/nvcap_post.py (that file runs main() at import) ---
STYLE = '3D CG, photorealistic rendering, real-time footage'; STATIC = 'The camera holds a static shot throughout.'
NEUTRAL = 'A faint, steady room tone continues throughout the video.'
IMP = r'(hit|hits|hitting|strike|strikes|striking|struck|collide|collides|colliding|collision|smash|smashes|smashing|crash|crashes|crashing|knock|knocks|knocking|' \
      r'knocked|topple|topples|toppling|impact|impacts|contact|bounce|bounces|bouncing|scatter|scatters|scattering|tumble|tumbles|tumbling|land|lands|landing|' \
      r'collapse|collapses|collapsing|shatter|shatters)'
IMPACT = re.compile(r'\b%s\b' % IMP, re.I)
BAN = re.compile(r'\b(slow[- ]motion|time[- ]lapse|simulation|simulated|rendering|rendered|CG|video|clip|footage|gravity|kilograms?|kg|meters?|velocity|pans?|panning|zoom|zooms|tracking shot)\b', re.I)
def sents(t): return [x for x in re.split(r'(?<=[.!?])\s+', t.strip()) if x.strip()]
def setup_from(body, f):
    keep = []
    for s in sents(body):
        if s.startswith('The camera'): continue
        ev = re.search(r'\b(at about \d+(?:\.\d)? seconds|at the start)\b', s, re.I); imp = IMPACT.search(s)
        if not ev:
            if imp: break
            keep.append(s); continue
        if imp: break
        keep.append(s); break
    return ' '.join(keep).strip()


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = set(l.strip() for l in open(SUB + '/runs.txt') if l.strip()); man = {}
    for l in open(SUB + '/manifest.jsonl'):
        r = json.loads(l)
        if r['run'] in runs: man[r['stem']] = r   # the subset only (the manifest also holds smoke-test runs outside train_mt3_nv.txt)
    caps = {}
    for f in os.listdir(META):
        if f.startswith('captions_'): caps.update(json.load(open(os.path.join(META, f))))
    rows, cnt = [], collections.Counter()
    for stem, r in sorted(man.items()):
        c = caps.get(r['run'], {}).get(r['camera'], {}); raw = (c.get('long') or '').strip()
        kept = [s for s in sents(raw) if not BAN.search(s)]; core = ' '.join(kept).strip(); cnt['dropped_sentences'] += len(sents(raw)) - len(kept)
        if not core: cnt['empty_body'] += 1; core = 'Several objects rest in the scene.'
        sb = setup_from(core, dict(scene=r['scene'], contact=None))
        t2, i2 = HR.assemble(STYLE, core + ' ' + STATIC, NEUTRAL); t2s, i2s = HR.assemble(STYLE, (sb + ' ' + STATIC).strip(), NEUTRAL)
        ok = bool(sb) and not IMPACT.search(sb); cnt['setup_usable'] += ok
        rows.append(dict(stem=stem, scene=r['scene'], camera=r['camera'], caption_h3_t2va=t2, caption_h3_i2va=i2, caption_h3_t2va_setup=t2s,
                         caption_h3_i2va_setup=i2s, setup_usable=ok, body=core, setup_body=sb, physics=c.get('physics', ''), source_vlm=c.get('vlm'),
                         caption_version='h3cap_nv_hf1'))
    with open(OUT + '/captions_h3_hf.jsonl', 'w') as f:
        for x in rows: f.write(json.dumps(x, ensure_ascii=False) + '\n')
    for k, nm in (('caption_h3_t2va', 't2v'), ('caption_h3_i2va', 'i2v'), ('caption_h3_t2va_setup', 't2v_setup'), ('caption_h3_i2va_setup', 'i2v_setup')):
        json.dump({x['stem']: x[k] for x in rows}, open('%s/cap_%s.json' % (OUT, nm), 'w'), ensure_ascii=False)
    json.dump({x['stem']: x['setup_usable'] for x in rows}, open(OUT + '/setup_ok.json', 'w'))
    open(OUT + '/entries.tsv', 'w').write(''.join('%s\t%s\t1.0\n' % (x['stem'], x['stem']) for x in rows))
    open(OUT + '/stems.txt', 'w').write(''.join(x['stem'] + '\n' for x in rows))
    print('CAPTIONS', len(rows), dict(cnt)); print('example t2va:', rows[0]['caption_h3_t2va'][:600]); print('example setup:', rows[0]['caption_h3_t2va_setup'][:400])


if __name__ == '__main__':
    main()
