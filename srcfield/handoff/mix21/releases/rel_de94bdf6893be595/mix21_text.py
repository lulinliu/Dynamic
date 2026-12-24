#!/usr/bin/env python3
"""mix21/mix21_text.py -- session 1 (2026-12-20): per-sample MiniMax-H3 text for the mix21 round.

(1) PROMPT: the official no-keyframe T2VA presentation (MiniMax-H3 skills/h3-prompt-writing references/base-en.txt; the same assembly as
    cdiag/wisacap/code/h3rules.assemble's t2va branch): three English fields separated by a blank line,
        integrated_multimodal_description: [Shot 1] <style>, <body>
        overall_soundscape: <soundscape>
        non_diegetic_music: N/A
    single shot, no <Picture 1>, no start-reference instruction, no future event, no absolute time or speed numbers. lint() enforces it.
(2) ENCODING: the pipeline's OWN t2va text path (MiniMaxH3Blocks().get_workflow('t2va'): before_encode -- skipped without a keyframe --
    then MiniMaxH3TextEncoderStep: tokenizer(prompt, add_special_tokens=False), Qwen3-VL conditioner, hidden_states[text_encoder_layer],
    tags = components.text_tag), bf16. encode_direct() re-implements the same three lines to cross-check the pipeline call bitwise.
(3) LAYOUT: H3's packed sequence depends on the text length N: S = N + 8420, audio rows N .. N + 355, video rows vs = N + 356 .. N + 8419
    (8064 = 32 x 252, no keyframe rows), and the media rotary clock is offset by N. TextSwitch.set() rebuilds, per sample, everything that
    holds the layout: rig.prm / lay / vi / ai / ti / vs / S, model.lay (the mirror's lay: vs, vi_cpu, ai_cpu, position ids) and model.geo
    (PC.geometry: the absolute times of the R rows) -- train_short.Model builds geo ONCE (train_short.py:429), which would silently put R rows
    N - N0 off the latent clock. check_R_clock() asserts, per forward, that every R row's time equals the time of its latent (NC - 1 + k).
Pure functions here are CPU-testable (selftest); GPU parts are exercised by text_check.py."""
import os, sys, re, json, hashlib
import torch

NC, NL, P, NF, LH, LW = 5, 32, 252, 107, 24, 42
N_AUDIO_ROWS = 356
STYLES = ('Live-action', 'Live-action, slow-motion footage', '3D CG, photorealistic rendering', '3D CG', '2D-animated')
MAX_TOKENS = 256

FUTURE = r'\b(will|would|is about to|are about to|about to|going to|begins? to|starts? to|prepares? to|soon|later|eventually|then|next(?! to)|after that|until|by the end|finally)\b'
OUTCOME = (r'\b(hit|hits|hitting|strike|strikes|striking|struck|collide|collides|colliding|collision|impact|impacts|contact|contacts|knock|knocks|knocked|knocking|'
           r'topple|topples|toppling|fall over|falls over|collapse|collapses|collapsing|break|breaks|breaking|broke|shatter|shatters|shattering|burst|bursts|bursting|'
           r'splash|splashes|splashing|crash|crashes|crashing|bounce|bounces|bouncing|land|lands|landing|scatter|scatters|scattering|tumble|tumbles|tumbling|'
           r'spill|spills|spilling|explode|explodes|exploding|explosion|melt|melts|melting|ignite|ignites|igniting)\b')
BANNED = (r'\b(video|clip|footage shows|footage|simulation|simulated|rendering|rendered|scene captures|showcasing|demonstrating|highlighting|'
          r'first frame|last frame|mesmerizing|captivating|stunning)\b')
NUMBERS = r'(\d+(\.\d+)?\s*(s|sec|secs|second|seconds|ms|fps|m/s|km/h|mph|mm|cm|m|meters?|kg|%)\b)|\bat about\b|\b\d+(\.\d+)?\b'
REF = r'<\s*Picture|\[Shot\s*[2-9]|\bPicture 1\b'


def assemble_t2va(style, body, soundscape):
    """-> the official three-field T2VA prompt (style + body in field 1; music N/A)"""
    style, body, snd = (style or '').strip(), (body or '').strip(), (soundscape or '').strip()
    if not style:                                                                                    # c1 v4: no verifiable style (WISA) -> no style prefix, body as written
        return 'integrated_multimodal_description: [Shot 1] %s\n\noverall_soundscape: %s\n\nnon_diegetic_music: N/A' % (body, snd)
    if body and body[0].isupper() and not body.split()[0].isupper(): body = body[0].lower() + body[1:]
    return 'integrated_multimodal_description: [Shot 1] %s, %s\n\noverall_soundscape: %s\n\nnon_diegetic_music: N/A' % (style, body, snd)


def lint(style, body, soundscape, mode=None, domain=None):
    """-> list of problems (empty = usable). The style word 'rendering' in '3D CG, photorealistic rendering' is the official style token, so the
    banned-word check runs on body and soundscape only. mode='c1' (annot_s2_c1 rows, user-allowed c1 v4): style exactly '3D CG' for NV and '' for
    WISA (only source-verifiable style), body 20..65 words, soundscape exactly 'N/A'; every other check unchanged. mode='c1e' (user 2026-12-21,
    ADD5 camera-claim edits): as 'c1', except that the camera sentence is optional (an unverifiable camera statement may be omitted, never turned
    into 'static'); if a camera sentence is present it must be the last one."""
    pr = []
    if mode in ('c1', 'c1e'):
        want = {'nv': '3D CG', 'wisa': ''}.get(domain)
        if want is None or (style or '').strip() != want: pr.append('c1 style %r for domain %r (want %r)' % (style, domain, want))
        if (soundscape or '').strip() != 'N/A': pr.append('c1 soundscape not N/A')
    elif style not in STYLES: pr.append('style %r not in the H3 style list' % (style,))
    for name, t in (('body', body), ('soundscape', soundscape)):
        t = (t or '').strip()
        if not t: pr.append('%s empty' % name); continue
        if not all(32 <= ord(c) < 127 for c in t): pr.append('%s not printable ASCII' % name)
        for lab, rx in (('future', FUTURE), ('outcome', OUTCOME), ('banned', BANNED), ('number', NUMBERS), ('reference', REF)):
            m = re.search(rx, t, re.I)
            if m: pr.append('%s %s word %r' % (name, lab, m.group(0)))
    nw = len((body or '').split())
    lo, hi = (20, 65) if mode in ('c1', 'c1e') else (40, 120)
    if not lo <= nw <= hi: pr.append('body %d words (%d..%d)' % (nw, lo, hi))
    if body and not re.search(r'[Tt]he camera [^.]*\.\s*$', body.strip()) and not (mode == 'c1e' and not re.search(r'[Tt]he camera\b', body)): pr.append('body does not end with the camera sentence')
    if soundscape and len(re.findall(r'[.!?](\s|$)', soundscape.strip())) > 2: pr.append('soundscape more than 2 sentences')
    return pr


# ------------------------------------------------------------------ encoding (GPU)
class Encoder:
    """the pipeline's own t2va text path"""
    def __init__(self, model_dir, dev='cuda'):
        from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3Blocks
        from diffusers.modular_pipelines import SequentialPipelineBlocks
        wf = MiniMaxH3Blocks().get_workflow('t2va').sub_blocks; self.names = [n for n in ('before_encode', 'text_encoder') if n in wf]
        if 'text_encoder' not in self.names: raise RuntimeError('t2va workflow has no text_encoder block: %s' % list(wf))
        self.pe = SequentialPipelineBlocks.from_blocks_dict({n: wf[n] for n in self.names}).init_pipeline(model_dir)
        self.pe.load_components(dtype=torch.bfloat16); self.pe.to(torch.device(dev)); self.dev = torch.device(dev)
        c = self.pe; self.text_tag = int(c.text_tag); self.layer = int(c.text_encoder_layer)

    @torch.no_grad()
    def encode(self, prompt):
        st = self.pe(prompt=prompt)
        e = st.get('prompt_embeds'); t = st.get('text_token_tags')
        e = e[0] if e.dim() == 3 else e
        return e.detach().cpu(), t.detach().cpu().long()

    @torch.no_grad()
    def encode_direct(self, prompt):
        from diffusers.modular_pipelines.minimax_h3.encoders import get_qwen3vl_prompt_embeds
        c = self.pe; ids = c.tokenizer(prompt, add_special_tokens=False)['input_ids']
        e = get_qwen3vl_prompt_embeds(c.text_encoder, c.processor, ids, {}, text_encoder_layer=c.text_encoder_layer, device=self.dev, dtype=c.text_encoder.dtype)
        return e[0].detach().cpu(), torch.full((len(ids),), c.text_tag, dtype=torch.long), ids

    def n_tokens(self, prompt): return len(self.pe.tokenizer(prompt, add_special_tokens=False)['input_ids'])


# ------------------------------------------------------------------ layout
def layout_for(tags, video_tag=0, audio_tag=2):
    """H3's own build_packed_sequence for N text rows (T2VA, no keyframe) + the invariants, CPU tensors"""
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import audio_latent_num_frames
    tags = torch.as_tensor(tags).reshape(-1).long(); N = int(tags.numel())
    pos, tg, vi, ai, ti, ncond, _ = MiniMaxH3PrepareLayoutStep.build_packed_sequence(tags, NL, LH, LW, audio_latent_num_frames(NF), (1, 2, 2), 2, audio_tag, video_tag, ())
    S = int(pos.shape[0]); vs = int(vi[0])
    assert ncond == 0, 'keyframe rows present'
    assert ai.numel() == N_AUDIO_ROWS and torch.equal(ai, torch.arange(N, N + N_AUDIO_ROWS)), 'audio rows'
    assert vi.numel() == NL * P == 8064 and vs == N + N_AUDIO_ROWS and torch.equal(vi, torch.arange(vs, vs + NL * P)), 'video rows must be 8064 contiguous rows at N + 356'
    assert S == N + 8420 and torch.equal(ti, torch.arange(N)) and torch.equal(tg[ti], tags) and bool((tg[vi] == video_tag).all()) and bool((tg[ai] == audio_tag).all()), 'layout'
    return dict(position_ids=pos, token_tags=tg, video_indices=vi, audio_indices=ai, text_indices=ti, N=N, S=S, vs=vs)


def latent_times(lay):
    """absolute rotary time of each of the 32 latents (from the video rows' position ids)"""
    vp = lay['position_ids'][lay['video_indices']].double().view(NL, P, 3)
    assert bool((vp[:, :, 0] == vp[:, :1, 0]).all()), 'time differs inside a latent'
    return vp[:, 0, 0].clone()


def check_R_clock(R, rig):
    """every R row k (1..27) sits at the absolute time of latent NC - 1 + k of the CURRENT layout (float32 compare, as RenderH3 casts)"""
    if R is None or not len(R['src']): return 0
    tt = latent_times(dict(position_ids=rig.lay['position_ids'].cpu(), video_indices=rig.vi)).float()
    want = tt[NC - 1 + R['ki'].cpu().long()]; got = R['pos'][:, 0].detach().float().cpu()
    if not torch.equal(got, want): raise AssertionError('R rows are off the latent clock: max |dt| %.6g' % float((got - want).abs().max()))
    src = R['src'].cpu().long()
    if not bool(((src >= (NC - 1) * P) & (src < NC * P)).all()): raise AssertionError('R carrier rows are not on the last context latent')
    return int(len(src))


class TextSwitch:
    """sets the per-sample text on the rig and on everything that caches the layout (model.lay, model.geo); records what it set"""
    def __init__(self, rig, model=None, PC=None):
        self.rig, self.model, self.PC = rig, model, PC
        self.extra = {k: v for k, v in (model.lay.items() if model is not None else []) if k not in ('position_ids', 'token_tags', 'video_indices', 'audio_indices', 'text_indices', 'vs', 'vi_cpu', 'ai_cpu')}
        self.cur = None

    def set(self, prm, tags, key=None):
        rig, dev = self.rig, self.rig.dev
        prm = torch.as_tensor(prm); prm = prm[0] if prm.dim() == 3 else prm
        if prm.shape[0] != torch.as_tensor(tags).numel() or prm.shape[0] < 1: raise ValueError('prm rows %d vs tags %d' % (prm.shape[0], torch.as_tensor(tags).numel()))
        L = layout_for(tags); vtag = int(rig.lay['token_tags'][rig.vs]) if getattr(rig, 'lay', None) is not None else 0
        rig.prm = prm.to(dev, torch.bfloat16)[None]
        rig.lay = dict(position_ids=L['position_ids'].to(dev), token_tags=L['token_tags'].to(dev), video_indices=L['video_indices'].to(dev), audio_indices=L['audio_indices'].to(dev),
                       text_indices=L['text_indices'].to(dev))
        rig.vi, rig.ai, rig.ti, rig.vs, rig.S = L['video_indices'], L['audio_indices'], L['text_indices'], L['vs'], L['S']
        assert int(rig.na_rows) == N_AUDIO_ROWS and int(rig.lay['token_tags'][rig.vs]) == vtag, 'audio rows / video tag changed'
        if self.model is not None:
            m = self.model; m.lay = dict(rig.lay, vs=rig.vs, vi_cpu=rig.vi, ai_cpu=rig.ai, **self.extra); m.geo = self.PC.geometry(rig.lay, rig.vs)
            tt = latent_times(dict(position_ids=L['position_ids'], video_indices=L['video_indices']))
            assert [float(x) for x in tt] == m.geo['tt'], 'model.geo times differ from the layout'
            if getattr(m, 'R', None) is not None: assert m.R.rig[0] is rig and m.R.vtag == vtag, 'RenderH3 is bound to another rig'
        self.cur = dict(key=key, N=L['N'], S=L['S'], vs=L['vs'], prm_sha=hashlib.sha256(prm.detach().float().cpu().numpy().tobytes()).hexdigest()[:16])   # 1740658: prm may live on the GPU
        return self.cur

    def check_mirror_inputs(self):
        """the mirror must read THIS sample's layout and prompt"""
        m, rig = self.model, self.rig
        assert m.lay['vs'] == rig.vs and m.lay['position_ids'] is rig.lay['position_ids'] and m.lay['text_indices'] is rig.lay['text_indices'], 'mirror lay is stale'
        return True


# ------------------------------------------------------------------ CPU self-test
def selftest():
    ok = []
    def case(n, g, info=''): ok.append((n, bool(g))); print('%s %s %s' % ('ok' if g else 'FAIL', n, info), flush=True)
    body = ('a static wide shot at a slightly high angle frames a wooden table under soft light. Three red dominoes stand upright in a row near the centre, '
            'and a small blue ball rests at the left edge beside the first domino. A white wall fills the background. The camera holds a static shot throughout.')
    snd = 'A faint, steady room tone continues.'
    p = assemble_t2va('3D CG, photorealistic rendering', body, snd)
    case('t2va_three_fields', p.split('\n\n')[0].startswith('integrated_multimodal_description: [Shot 1] 3D CG, photorealistic rendering, a static') and p.split('\n\n')[1].startswith('overall_soundscape: ')
         and p.split('\n\n')[2] == 'non_diegetic_music: N/A' and p.count('\n\n') == 2)
    case('lint_clean_ok', lint('3D CG, photorealistic rendering', body, snd) == [], lint('3D CG, photorealistic rendering', body, snd))
    bads = dict(future=body.replace('rests at', 'is about to roll from'), outcome=body.replace('stand upright', 'topple'), number=body.replace('Three', '3'),
                time=body.replace('soft light.', 'soft light at about 2.0 seconds.'), banned=body.replace('frames a', 'video of a'), picture=body.replace('a wooden', '<Picture 1> a wooden'),
                nocamera=body.replace(' The camera holds a static shot throughout.', ''))
    for k, b in bads.items(): case('lint_refuses_%s' % k, lint('3D CG, photorealistic rendering', b, snd) != [], lint('3D CG, photorealistic rendering', b, snd)[:2])
    case('lint_refuses_style', lint('cinematic', body, snd) != [])
    case('lint_refuses_empty', lint('3D CG', '', snd) != [] and lint('3D CG', body, '') != [])
    try:
        L1 = layout_for(torch.ones(1, dtype=torch.long)); L2 = layout_for(torch.ones(97, dtype=torch.long))
        case('layout_S_vs_rule', (L1['S'], L1['vs'], L2['S'], L2['vs']) == (8421, 357, 8517, 453))
        t1, t2 = latent_times(L1), latent_times(L2); case('clock_shift_N_minus_N0', float((t2 - t1 - 96.0).abs().max()) <= 1e-9, float((t2 - t1 - 96.0).abs().max()))   # float64 rounding of N + span
        case('hw_grid_independent_of_N', torch.equal(L1['position_ids'][L1['video_indices']][:, 1:], L2['position_ids'][L2['video_indices']][:, 1:]))
        import types
        rig = types.SimpleNamespace(dev=torch.device('cpu'), lay=None, vs=None, na_rows=N_AUDIO_ROWS)
        ts = TextSwitch(rig); ts.set(torch.randn(97, 8), torch.ones(97, dtype=torch.long)); S_long = rig.S; pos_long = rig.lay['position_ids'].clone()
        ts.set(torch.randn(5, 8), torch.ones(5, dtype=torch.long)); S_short = rig.S
        ts.set(torch.randn(97, 8), torch.ones(97, dtype=torch.long)); case('long_short_long_layout', S_long == rig.S == 8517 and S_short == 8425 and torch.equal(pos_long, rig.lay['position_ids']))
        tt = latent_times(dict(position_ids=rig.lay['position_ids'], video_indices=rig.vi)).float()
        R = dict(src=torch.tensor([(NC - 1) * P + 7, (NC - 1) * P + 7]), ki=torch.tensor([1, 27]), pos=torch.stack([torch.tensor([float(tt[NC]), 0., 0.]), torch.tensor([float(tt[NC + 26]), 0., 0.])]))
        case('R_clock_ok', check_R_clock(R, rig) == 2)
        R2 = dict(R, pos=R['pos'].clone()); R2['pos'][:, 0] -= 92.0
        try: check_R_clock(R2, rig); case('R_clock_refuses_stale_geo', False)
        except AssertionError: case('R_clock_refuses_stale_geo', True)
    except ImportError as e: case('layout_import', False, str(e))
    bad = [n for n, g in ok if not g]
    print('MIX21TEXT_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True); return not bad


if __name__ == '__main__':
    sys.exit(0 if selftest() else 3)
