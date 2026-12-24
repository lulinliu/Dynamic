#!/usr/bin/env python3
"""probe_report.py OUT.html TEXT.json -- the report page of probe_h3.py (runs/lpd-probe/{sim-a,sim-b,gen}/result.json): heatmaps layer x noise,
layer profiles, tables. TEXT.json holds the prose ({"lead": html, "sections": {key: html}}); the numbers and figures come from the results.
Standard library only (login node: text / json)."""
import os, sys, json, html
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))); PR = DW + '/runs/lpd-probe'


def load():
    sim = {}; meta = None
    for nm in ('sim-a', 'sim-b'):
        p = '%s/%s/result.json' % (PR, nm)
        if os.path.exists(p): r = json.load(open(p)); sim.update(r['sigma']); meta = r
    gp = PR + '/gen/result.json'; gen = json.load(open(gp)) if os.path.exists(gp) else None
    return sim, meta, gen


def fin(v): return v is not None and v == v and abs(v) < 1e30


CSS = """
:root{--bg:#fcfcfb;--card:#ffffff;--fg:#0b0b0b;--mut:#52514e;--faint:#8a8880;--line:#e2e0d9;--acc:#2a78d6;--ring:#eb6834;
--q0:#eef4fc;--q1:#cde2fb;--q2:#b7d3f6;--q3:#9ec5f4;--q4:#6da7ec;--q5:#3987e5;--q6:#256abf;--q7:#184f95;--q8:#0d366b;
--s0:#9ec5f4;--s1:#6da7ec;--s2:#3987e5;--s3:#256abf;--s4:#184f95;--s5:#0d366b;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#1a1a19;--card:#222221;--fg:#f0efec;--mut:#c3c2b7;--faint:#8f8e86;--line:#3a3a37;--acc:#3987e5;--ring:#d95926;
--q0:#1f2630;--q1:#0d366b;--q2:#104281;--q3:#184f95;--q4:#256abf;--q5:#3987e5;--q6:#6da7ec;--q7:#9ec5f4;--q8:#cde2fb;
--s0:#184f95;--s1:#256abf;--s2:#3987e5;--s3:#6da7ec;--s4:#9ec5f4;--s5:#cde2fb;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#1a1a19;--card:#222221;--fg:#f0efec;--mut:#c3c2b7;--faint:#8f8e86;--line:#3a3a37;--acc:#3987e5;--ring:#d95926;
--q0:#1f2630;--q1:#0d366b;--q2:#104281;--q3:#184f95;--q4:#256abf;--q5:#3987e5;--q6:#6da7ec;--q7:#9ec5f4;--q8:#cde2fb;
--s0:#184f95;--s1:#256abf;--s2:#3987e5;--s3:#6da7ec;--s4:#9ec5f4;--s5:#cde2fb;color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.7 -apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB","Microsoft YaHei","Noto Sans CJK SC",sans-serif}
.wrap{max-width:1040px;margin:0 auto;padding-block:32px 80px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
h1{font-size:27px;line-height:1.25;margin:0 0 8px;text-wrap:balance}h2{font-size:20px;margin:48px 0 6px;padding-top:20px;border-top:1px solid var(--line);text-wrap:balance}
h3{font-size:15.5px;margin:26px 0 4px}p,li{max-width:74ch}p{margin:9px 0}.lead{color:var(--mut)}.meta{color:var(--faint);font-size:13px}
.key{background:var(--card);border:1px solid var(--line);border-left:3px solid var(--acc);border-radius:8px;padding:12px 18px;margin:18px 0}
.key li{margin:5px 0}
figure{margin:18px 0 6px}figcaption{color:var(--mut);font-size:13px;margin-top:6px;max-width:80ch}
.fig{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 14px 10px;overflow-x:auto}
svg{display:block;max-width:none}svg text{font:11px -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;fill:var(--mut)}
svg .ttl{font-size:12.5px;font-weight:600;fill:var(--fg)}svg .ax{stroke:var(--line);stroke-width:1}svg .gl{stroke:var(--line);stroke-width:1;stroke-dasharray:2 3}
.q0{fill:var(--q0)}.q1{fill:var(--q1)}.q2{fill:var(--q2)}.q3{fill:var(--q3)}.q4{fill:var(--q4)}.q5{fill:var(--q5)}.q6{fill:var(--q6)}.q7{fill:var(--q7)}.q8{fill:var(--q8)}.qn{fill:none;stroke:var(--line)}
.bst{fill:none;stroke:var(--ring);stroke-width:2}
.l0{stroke:var(--s0)}.l1{stroke:var(--s1)}.l2{stroke:var(--s2)}.l3{stroke:var(--s3)}.l4{stroke:var(--s4)}.l5{stroke:var(--s5)}.ln{fill:none;stroke-width:2}
.f0{fill:var(--s0)}.f1{fill:var(--s1)}.f2{fill:var(--s2)}.f3{fill:var(--s3)}.f4{fill:var(--s4)}.f5{fill:var(--s5)}
.ref{stroke:var(--faint);stroke-width:1;stroke-dasharray:5 4}
.tw{overflow-x:auto}table{border-collapse:collapse;font-size:13.5px;font-variant-numeric:tabular-nums;margin:10px 0}
th,td{text-align:left;padding:6px 14px 6px 0;border-bottom:1px solid var(--line);vertical-align:top;white-space:nowrap}th{color:var(--mut);font-weight:600;font-size:12px}
td.n,th.n{text-align:right}code{font-family:var(--mono);font-size:.92em}
#tip{position:fixed;pointer-events:none;background:var(--fg);color:var(--bg);font-size:12px;padding:4px 8px;border-radius:5px;display:none;z-index:9;white-space:nowrap}
.hc{cursor:crosshair}
"""
JS = """
const tip=document.getElementById('tip');
document.addEventListener('mousemove',e=>{const t=e.target.closest('[data-tip]');if(!t){tip.style.display='none';return;}tip.textContent=t.dataset.tip;tip.style.display='block';
const w=tip.offsetWidth;tip.style.left=Math.min(window.innerWidth-w-8,e.clientX+12)+'px';tip.style.top=(e.clientY+14)+'px';});
"""


def heat(title, sigs, vals, lo, hi, higher=True, fmt='%.3f', unit='', note=''):
    """vals[sigma][layer] -> an SVG heatmap, layers on x, noise levels on y; the best layer of every row gets a ring"""
    L = len(vals[sigs[0]]); cw, ch, x0, y0 = 15, 22, 64, 26; W = x0 + L * cw + 150; Hh = y0 + len(sigs) * ch + 34; o = ['<svg width="%d" height="%d" viewBox="0 0 %d %d" role="img" aria-label="%s">' % (W, Hh, W, Hh, html.escape(title))]
    o.append('<text class="ttl" x="%d" y="14">%s</text>' % (x0, html.escape(title)))
    for i, s in enumerate(sigs):
        row = vals[s]; ok = [v for v in row if fin(v)]; bl = None
        if ok: bl = max(range(L), key=lambda l: (row[l] if higher else -row[l]) if fin(row[l]) else -1e30)
        o.append('<text x="%d" y="%d" text-anchor="end">σ %s</text>' % (x0 - 8, y0 + i * ch + 15, ('%.2f' % float(s)).rstrip('0').rstrip('.') if float(s) < 1 else '1.0'))
        for l, v in enumerate(row):
            if not fin(v): o.append('<rect class="qn" x="%d" y="%d" width="%d" height="%d"/>' % (x0 + l * cw, y0 + i * ch, cw - 1, ch - 1)); continue
            t = (v - lo) / (hi - lo) if hi > lo else 0.0; t = t if higher else 1 - t; q = min(8, max(0, int(t * 8.999)))
            o.append('<rect class="q%d hc" x="%d" y="%d" width="%d" height="%d" data-tip="第 %d 层 · σ %s · %s%s"/>' % (q, x0 + l * cw, y0 + i * ch, cw - 1, ch - 1, l, s.rstrip('0').rstrip('.') if '.' in s else s, fmt % v, unit))
        if bl is not None:
            o.append('<rect class="bst" x="%d" y="%d" width="%d" height="%d" rx="2"/>' % (x0 + bl * cw, y0 + i * ch, cw - 1, ch - 1))
            o.append('<text x="%d" y="%d">最好：第 %d 层 %s</text>' % (x0 + L * cw + 8, y0 + i * ch + 15, bl, fmt % row[bl]))
    yb = y0 + len(sigs) * ch
    for l in range(0, L, 5): o.append('<text x="%d" y="%d" text-anchor="middle">%d</text>' % (x0 + l * cw + cw // 2, yb + 13, l))
    o.append('<text x="%d" y="%d">层（0 = 进第 1 个 block 之前）</text>' % (x0, yb + 29))
    lx = x0 + L * cw - 200
    for q in range(9): o.append('<rect class="q%d" x="%d" y="%d" width="12" height="8"/>' % (q, lx + q * 12, yb + 21))
    a_, b_ = (lo, hi) if higher else (hi, lo); o.append('<text x="%d" y="%d" text-anchor="end">%s</text><text x="%d" y="%d">%s%s</text>' % (lx - 4, yb + 29, fmt % a_, lx + 112, yb + 29, fmt % b_, ('  ' + note) if note else ''))
    o.append('</svg>'); return '\n'.join(o)


def lines(title, sigs, vals, ylab, refs=(), fmt='%.2f', lo=None, hi=None):
    """vals[sigma][layer] -> layer profiles, one line per noise level (ordered blue steps), direct labels at the right end"""
    L = len(vals[sigs[0]]); x0, y0, pw, ph = 52, 30, 720, 250; W, Hh = x0 + pw + 150, y0 + ph + 40; allv = [v for s in sigs for v in vals[s] if fin(v)] + [r[1] for r in refs]
    lo = min(allv) if lo is None else lo; hi = max(allv) if hi is None else hi; pad = (hi - lo) * 0.06; lo, hi = lo - pad, hi + pad
    X = lambda l: x0 + pw * l / (L - 1); Y = lambda v: y0 + ph * (1 - (v - lo) / (hi - lo)); o = ['<svg width="%d" height="%d" viewBox="0 0 %d %d" role="img" aria-label="%s">' % (W, Hh, W, Hh, html.escape(title))]
    o.append('<text class="ttl" x="%d" y="14">%s</text>' % (x0, html.escape(title)))
    for k in range(5):
        v = lo + (hi - lo) * k / 4; o.append('<line class="gl" x1="%d" y1="%.1f" x2="%d" y2="%.1f"/><text x="%d" y="%.1f" text-anchor="end">%s</text>' % (x0, Y(v), x0 + pw, Y(v), x0 - 6, Y(v) + 4, fmt % v))
    for l in range(0, L, 5): o.append('<text x="%.1f" y="%d" text-anchor="middle">%d</text>' % (X(l), y0 + ph + 15, l))
    o.append('<text x="%d" y="%d">层</text><text x="%d" y="%d">%s</text>' % (x0 + pw + 6, y0 + ph + 15, x0, y0 - 4, html.escape(ylab)))
    for nm, v in refs: o.append('<line class="ref" x1="%d" y1="%.1f" x2="%d" y2="%.1f"/><text x="%d" y="%.1f">%s %s</text>' % (x0, Y(v), x0 + pw, Y(v), x0 + pw + 6, Y(v) + 4, html.escape(nm), fmt % v))
    ends = []
    for i, s in enumerate(sigs):
        pts = [(X(l), Y(v)) for l, v in enumerate(vals[s]) if fin(v)]; o.append('<polyline class="ln l%d" points="%s"/>' % (i, ' '.join('%.1f,%.1f' % p for p in pts)))
        for l, v in enumerate(vals[s]):
            if fin(v): o.append('<circle class="hc" cx="%.1f" cy="%.1f" r="6" fill="transparent" data-tip="σ %s · 第 %d 层 · %s"/>' % (X(l), Y(v), s.rstrip('0').rstrip('.') if '.' in s else s, l, fmt % v))
        ends.append([pts[-1][1], i, s])
    ends.sort()
    for k in range(1, len(ends)):
        if ends[k][0] - ends[k - 1][0] < 12: ends[k][0] = ends[k - 1][0] + 12
    lx = x0 + pw + 6
    for y, i, s in ends: o.append('<rect class="f%d" x="%d" y="%.1f" width="10" height="3"/><text x="%d" y="%.1f">σ %s</text>' % (i, lx, y - 1, lx + 14, y + 4, s.rstrip('0').rstrip('.') if float(s) < 1 else '1.0'))
    o.append('</svg>'); return '\n'.join(o)


def fig(svg, cap): return '<figure><div class="fig">%s</div><figcaption>%s</figcaption></figure>' % (svg, cap)


def main():
    outp, tx = sys.argv[1], json.load(open(sys.argv[2])); sim, meta, gen = load(); sigs = sorted(sim, key=lambda s: -float(s)); L = meta['layers']; zero = meta['zero']
    B = lambda s, l, fs, k: (sim[s]['layers'][l] if l >= 0 else sim[s]['vae'])['body'][fs].get(k)
    C = lambda s, l, fs, k: (sim[s]['layers'][l] if l >= 0 else sim[s]['vae'])['clip'][fs].get(k)
    tr = lambda fs: {s: [B(s, l, fs, 'traj')['ade68_c'] for l in range(L)] for s in sigs}
    sub = lambda fs, key: {s: [B(s, l, fs, 'traj')[key] for l in range(L)] for s in sigs}
    bk = lambda fs, k: {s: [B(s, l, fs, k) for l in range(L)] for s in sigs}
    rv = lambda fs, k: {s: [C(s, l, fs, 'rev_auc')[k] for l in range(L)] for s in sigs}
    ev = lambda fs: {s: [C(s, l, fs, 'event_auc') for l in range(L)] for s in sigs}
    rng = lambda d, lo=None, hi=None: (min(v for s in d for v in d[s] if fin(v)) if lo is None else lo, max(v for s in d for v in d[s] if fin(v)) if hi is None else hi)
    S = tx['sections']; o = ['<title>H3 物理探针报告</title><meta name="claude:viewport-fit-sides" content="cover"><style>%s</style><div id="tip"></div><div class="wrap">' % CSS]
    o.append('<h1>%s</h1><p class="meta">%s</p><div class="lead">%s</div>' % (tx['title'], tx['meta'], tx['lead'])); o.append('<div class="key">%s</div>' % tx['key'])
    o.append('<h2>1　论文做了什么，我们怎么搬到 H3 上</h2>' + S['paper'])
    o.append('<h2>2　怎么测的</h2>' + S['setup'])
    # ---- trajectory
    o.append('<h2>3　未来轨迹：哪一层最会“算”物理</h2>' + S['traj'])
    tc, tf_ = tr('ctx'), tr('fut'); lo = min(rng(tc)[0], rng(tf_)[0]); hi = zero
    o.append(fig(heat('未来轨迹误差，从上下文 token 读（token；越深越好）', sigs, tc, lo, hi, higher=False, unit=' token', note='不动 %.2f' % zero), S['cap_traj_ctx']))
    o.append(fig(heat('未来轨迹误差，从未来 token 读（token）', sigs, tf_, lo, hi, higher=False, unit=' token', note='不动 %.2f' % zero), S['cap_traj_fut']))
    refs = [('不动', zero)] + [(k, v) for k, v in tx.get('refs', [])]
    o.append(fig(lines('未来轨迹误差随层的变化，从上下文 token 读', sigs, tc, 'token（越低越好）', refs, hi=zero), S['cap_traj_line']))
    o.append(fig(lines('未来轨迹误差随层的变化，从未来 token 读', sigs, tf_, 'token（越低越好）', refs, hi=zero), S['cap_traj_line2']))
    o.append(S['traj2'])
    mv, tg = sub('ctx', 'moving'), sub('ctx', 'triggered'); o.append(fig(heat('已经在动的物体：轨迹误差（上下文 token）', sigs, mv, *rng(mv), higher=False, unit=' token'), S['cap_moving']))
    o.append(fig(heat('上下文里静止、之后被撞动的物体：轨迹误差（上下文 token）', sigs, tg, *rng(tg), higher=False, unit=' token'), S['cap_trig']))
    # ---- other body targets
    o.append('<h2>4　其它物理量：看见的运动、会不会动、深度</h2>' + S['other'])
    for fs, nm in (('ctx', '上下文 token'), ('fut', '未来 token')):
        d = bk(fs, 'move_auc'); o.append(fig(heat('这个物体之后会不会动（AUC，%s）' % nm, sigs, d, 0.5, rng(d)[1]), S['cap_move_' + fs]))
    d = bk('ctx', 'hist_r2'); o.append(fig(heat('已经看见的运动（前 16 帧的位移，R²，上下文 token）', sigs, d, max(0.0, rng(d)[0]), rng(d)[1]), S['cap_hist']))
    d = bk('ctx', 'depth_r2'); o.append(fig(heat('深度（第 16 帧，R²，上下文 token）', sigs, d, max(0.0, rng(d)[0]), rng(d)[1]), S['cap_depth']))
    # ---- clip level
    o.append('<h2>5　整段视频层面：时间倒放和“会不会发生碰撞”</h2>' + S['clip'])
    for fs, nm in (('ctx', '上下文'), ('fut', '未来')):
        d = rv(fs, 'auc'); o.append(fig(heat('正放还是倒放（AUC，%s部分的 token 平均）' % nm, sigs, d, 0.5, 1.0), S['cap_rev_' + fs]))
    d = ev('ctx'); o.append(fig(heat('之后有没有静止物体被撞动（AUC，上下文部分）', sigs, d, 0.5, rng(d)[1]), S['cap_event']))
    # ---- summary table
    o.append('<h2>6　汇总：每个噪声强度下最好的层</h2>' + S['table'])
    rows = [('未来轨迹误差，上下文 token', lambda s, l: B(s, l, 'ctx', 'traj')['ade68_c'], False, '%.2f'), ('未来轨迹误差，未来 token', lambda s, l: B(s, l, 'fut', 'traj')['ade68_c'], False, '%.2f'),
            ('会不会动 AUC，上下文 token', lambda s, l: B(s, l, 'ctx', 'move_auc'), True, '%.3f'), ('看见的运动 R²', lambda s, l: B(s, l, 'ctx', 'hist_r2'), True, '%.3f'), ('深度 R²', lambda s, l: B(s, l, 'ctx', 'depth_r2'), True, '%.3f'),
            ('倒放 AUC，上下文', lambda s, l: C(s, l, 'ctx', 'rev_auc')['auc'], True, '%.3f'), ('倒放 AUC，未来', lambda s, l: C(s, l, 'fut', 'rev_auc')['auc'], True, '%.3f'), ('碰撞事件 AUC，上下文', lambda s, l: C(s, l, 'ctx', 'event_auc'), True, '%.3f')]
    o.append('<div class="tw"><table><tr><th>指标</th>' + ''.join('<th class="n">σ %s</th>' % (s.rstrip('0').rstrip('.') if float(s) < 1 else '1.0') for s in sigs) + '<th class="n">输入 latent（σ 最高一档）</th><th class="n">第 0 层</th></tr>')
    for nm, f, hgh, fm in rows:
        cells = []
        for s in sigs:
            vs = [f(s, l) for l in range(L)]; ok = [l for l in range(L) if fin(vs[l])]; bl = (max if hgh else min)(ok, key=lambda l: vs[l]) if ok else None
            cells.append('<td class="n">%s</td>' % ('第 %d 层 · %s' % (bl, fm % vs[bl]) if bl is not None else '—'))
        v_, z_ = f(sigs[0], -1), f(sigs[0], 0); o.append('<tr><td>%s</td>%s<td class="n">%s</td><td class="n">%s</td></tr>' % (nm, ''.join(cells), fm % v_ if fin(v_) else '—', fm % z_ if fin(z_) else '—'))
    o.append('</table></div>')
    # ---- generated videos
    if gen is not None:
        gs = sorted(gen['sigma'], key=lambda s: -float(s)); G = lambda s, l, fs, t, k: (gen['sigma'][s]['layers'][l] if l >= 0 else gen['sigma'][s]['vae'])[fs][t].get(k)
        o.append('<h2>7　论文的 verifier 搬到我们自己的成片上</h2>' + S['gen'])
        for t, nm, key in (('err', '两个版本里谁的物体位置更准（成对准确率，未来部分）', 'cap_gen_err'), ('err_res', '同上，但把 PSNR 能解释的部分先去掉', 'cap_gen_res'), ('psnr', '两个版本里谁的 PSNR 更高（成对准确率）', 'cap_gen_psnr')):
            d = {s: [G(s, l, 'fut', t, 'pair') for l in range(gen['layers'])] for s in gs}; o.append(fig(heat(nm, gs, d, 0.5, max(0.75, rng(d)[1])), S[key]))
        o.append('<div class="tw"><table><tr><th>噪声</th><th class="n">输入 latent</th><th class="n">最好的层</th><th class="n">成对准确率</th><th class="n">去掉 PSNR 后</th><th class="n">按探针 18 选 1 的位置误差</th><th class="n">尺子场景：成对准确率</th></tr>')
        for s in gs:
            vs = [G(s, l, 'fut', 'err', 'pair') or 0 for l in range(gen['layers'])]; bl = max(range(len(vs)), key=lambda l: vs[l])
            o.append('<tr><td>σ %s</td><td class="n">%.3f</td><td class="n">第 %d 层</td><td class="n">%.3f</td><td class="n">%.3f</td><td class="n">%.2f</td><td class="n">%s</td></tr>' % (s.rstrip('0').rstrip('.'), G(s, -1, 'fut', 'err', 'pair') or 0, bl, vs[bl], G(s, bl, 'fut', 'err_res', 'pair') or 0, G(s, bl, 'fut', 'err', 'pick'), ('%.3f' % G(s, bl, 'fut', 'err', 'pair_ruler')) if G(s, bl, 'fut', 'err', 'pair_ruler') else '—'))
        o.append('</table></div>' + S['gen2'])
    # ---- read-out heads on the frozen H3 (probe_h3.py --xlayers): sim24 (the 24 fps set of the state rows) and sim30x (the 30 fps set)
    X = {}
    for nm in ('sim24', 'sim30x'):
        p = '%s/%s/result.json' % (PR, nm)
        if os.path.exists(p):
            r = json.load(open(p))
            for sg, v in r['sigma'].items():
                if v.get('extra'): X[(nm, sg)] = (r, v)
    if X:
        cols = [k for k in (('sim24', '1.000'), ('sim24', '0.850'), ('sim30x', '1.000')) if k in X]; cn = {'sim24': '24 fps 集', 'sim30x': '30 fps 集'}
        lin = lambda k, l: X[k][1]['layers'][l]['body']['ctx']['traj']['ade68_c']; ex = lambda k, key: X[k][1]['extra'].get(key)
        bestlin = lambda k: min(lin(k, l) for l in range(X[k][0]['layers']))
        rows = [('不动', lambda k: X[k][0]['zero']), ('线性，单层（最好的一层）', bestlin), ('线性，第 36 层', lambda k: lin(k, 36)), ('线性，第 36 层 + 看见的运动', lambda k: ex(k, 'lin+hist_l36')), ('线性，第 24 + 36 + 42 层', lambda k: ex(k, 'multi_lin')),
                ('小 MLP，第 36 层', lambda k: ex(k, 'mlp_l36')), ('小 MLP，第 24 + 36 + 42 层', lambda k: ex(k, 'mlp_multi')), ('小 MLP，只给看见的运动（不用 H3）', lambda k: ex(k, 'mlp_hist_only')), ('<b>小 MLP，三层 + 看见的运动</b>', lambda k: ex(k, 'mlp_multi+hist'))]
        o.append('<h2>8　读出头：冻结的 H3 上换一个读法能到哪</h2>' + S['readout'])
        o.append('<div class="tw"><table><tr><th>读法（H3 全程冻结，测试集轨迹误差，token）</th>' + ''.join('<th class="n">%s · σ %s</th>' % (cn[k[0]], k[1].rstrip('0').rstrip('.') if float(k[1]) < 1 else '1.0') for k in cols) + '</tr>')
        for nm, f in rows: o.append('<tr><td>%s</td>%s</tr>' % (nm, ''.join('<td class="n">%s</td>' % (('%.2f' % f(k)) if fin(f(k)) else '—') for k in cols)))
        for nm, vals in tx.get('readout_refs', []): o.append('<tr><td>%s</td>%s</tr>' % (nm, ''.join('<td class="n">%s</td>' % (vals.get('%s|%s' % k) or '—') for k in cols)))
        o.append('</table></div>' + S['readout2'])
        Y = {}
        for nm, cands in (('ro24t', ('ro24t',)), ('ro30t', ('ro30t',)), ('ro30x4t', ('ro30x4t',))):
            for c_ in cands:
                p_ = '%s/%s/result.json' % (PR, c_)
                if os.path.exists(p_) and nm not in Y: Y[nm] = json.load(open(p_))['sigma']['1.000']['extra']
        if Y and 'readout3' in S:
            cn2 = {'ro24t': '24 fps · 521 段', 'ro30t': '30 fps · 521 段', 'ro30x4t': '30 fps · 3,221 段'}; c2 = [k for k in cn2 if k in Y]; mid = lambda e: [k for k in e if k.startswith('set2_l')][0]
            r2_ = [('逐物体 MLP，只给看见的运动（不用 H3）', lambda e: e.get('mlp_hist_only')), ('逐物体 MLP，H3 三层 + 看见的运动', lambda e: e.get('mlp_multi+hist')), ('<b>物体互相注意，只给看见的运动（不用 H3）</b>', lambda e: e.get('set_hist_only')),
                   ('物体互相注意，H3 三层和运动拼成一个输入', lambda e: e.get('set_multi+hist')), ('物体互相注意，运动一路 + H3 三层另走一路（64 维瓶颈）', lambda e: e.get('set2_multi+hist')), ('物体互相注意，运动一路 + H3 三层另走一路（256 维瓶颈）', lambda e: e.get('set2w_multi+hist')),
                   ('物体互相注意，运动一路 + H3 第 36 层另走一路（64 维瓶颈）', lambda e: e.get(mid(e))),
                   ('不给看见的运动：逐物体 MLP，只用 H3 三层', lambda e: e.get('mlp_multi')), ('不给看见的运动：物体互相注意，只给位置', lambda e: e.get('set_pos_only')),
                   ('不给看见的运动：物体互相注意，位置 + H3 三层（256 维瓶颈）', lambda e: e.get('set2w_multi_pos')), ('不给看见的运动：物体互相注意，位置 + H3 三层（64 维瓶颈）', lambda e: e.get('set2_multi_pos'))]
            o.append('<h3>物体之间互相注意</h3>' + S['readout3'] + '<div class="tw"><table><tr><th>读出头（H3 全程冻结，σ 1.0，测试集轨迹误差，token）</th>' + ''.join('<th class="n">%s</th>' % cn2[k] for k in c2) + '</tr>')
            for nm, f in r2_: o.append('<tr><td>%s</td>%s</tr>' % (nm, ''.join('<td class="n">%s</td>' % (('%.2f' % f(Y[k])) if f(Y[k]) is not None and fin(f(Y[k])) else '—') for k in c2)))
            for nm, vals in tx.get('readout3_refs', []): o.append('<tr><td>%s</td>%s</tr>' % (nm, ''.join('<td class="n">%s</td>' % (vals.get(k) or '—') for k in c2)))
            o.append('</table></div>' + S.get('readout4', ''))
        p_ = '%s/ro30x4w/result.json' % PR
        if os.path.exists(p_) and 'readout5' in S:
            rw = json.load(open(p_)); e = rw['sigma']['1.000']['extra']; mid = [k for k in e if k.startswith('set2_l') and k.endswith('+hist')][0]
            r3_ = [('不预测（当它不动）', (rw['zero'], rw['zero_moving'], rw['zero_triggered'], e['zero_hit1'], e['zero_hit05']))] + [(nm, tuple(e[k + x] for x in ('', '_moving', '_triggered', '_hit1', '_hit05'))) for nm, k in (
                ('逐物体 MLP，只给看见的运动', 'mlp_hist_only'), ('逐物体 MLP，只用 H3 第 36 层', 'mlp_l36'), ('逐物体 MLP，H3 三层 + 运动', 'mlp_multi+hist'), ('物体互相注意，只给位置', 'set_pos_only'),
                ('<b>物体互相注意，只给看见的运动</b>', 'set_hist_only'), ('物体互相注意，运动 + H3 第 36 层（两路）', mid), ('不给运动：物体互相注意，位置 + H3 三层', 'set2w_multi_pos'))]
            o.append('<h3>按物体类别拆开，以及换算成“落在 1 个 token 内的比例”</h3>' + S['readout5'] + '<div class="tw"><table><tr><th>读出头（30 fps，3,221 段训练，σ 1.0）</th><th class="n">误差 · 全部</th><th class="n">已经在动</th><th class="n">被撞动</th><th class="n">1 个 token 内</th><th class="n">0.5 个 token 内</th></tr>')
            for nm, v in r3_: o.append('<tr><td>%s</td>%s</tr>' % (nm, ''.join('<td class="n">%.2f</td>' % x for x in v)))
            o.append('</table></div>' + S.get('readout6', ''))
    o.append('<h2>9　对我们架构的含义</h2>' + S['impl']); o.append('<h2>10　局限</h2>' + S['limits'])
    o.append('</div><script>%s</script>' % JS); open(outp, 'w').write('\n'.join(o)); print('REPORT', outp, os.path.getsize(outp), 'bytes; sigmas', sigs, 'gen', gen is not None and sorted(gen['sigma']))


if __name__ == '__main__': main()
