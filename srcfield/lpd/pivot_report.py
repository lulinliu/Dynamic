#!/usr/bin/env python3
"""pivot_report.py OUT.html -- the case for moving the LPD state from dense trajectories to INTERACTION EVENTS (2026-12-08).
Reads runs/lpd-probe/{ro30x4k,ro30x4kw,ro30ev,ro30sel}/result.json, runs/lpd-evalgt/_sd30/*/sd_*.json and docs/pivot_assets/index.json;
the other numbers are the ones logged in logs/lpd_jobs.txt / HANDOFF.md (quoted with their run). System python3, no numpy."""
import os, sys, json, glob, html
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_report as PR
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
CSS2 = """
.ca{fill:var(--acc)}.cb{fill:var(--ring)}.cg{fill:var(--faint)}.cd{fill:var(--s4)}.ce{fill:var(--s0)}
.la{stroke:var(--acc)}.lb{stroke:var(--ring)}.lg{stroke:var(--faint)}.ld{stroke:var(--s4)}.le{stroke:var(--s0)}
svg .v{fill:var(--fg);font-variant-numeric:tabular-nums}svg .lab{fill:var(--fg)}
.two{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media (max-width:760px){.two{grid-template-columns:1fr}}.two>*{min-width:0}
.shot{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px;overflow-x:auto}.shot img,.shot video{display:block;width:100%;min-width:900px;height:auto;border-radius:4px}
details{margin:12px 0}summary{cursor:pointer;padding:6px 0}
.tag{display:inline-block;font-size:11.5px;padding:1px 8px;border-radius:9px;border:1px solid var(--line);color:var(--mut);margin-right:6px}
.ok{border-color:var(--acc);color:var(--acc)}.no{border-color:var(--ring);color:var(--ring)}
td.w{white-space:normal;min-width:220px}
"""
E = html.escape


def ex(name): return json.load(open('%s/runs/lpd-probe/%s/result.json' % (DW, name)))['sigma']['1.000']['extra']


def hbar(title, rows, vmax, fmt='%.2f', ref=None, w=640, lab=250):
    """rows: (label, value, class, tip). One horizontal bar per row, the value written at its end; ref = (value, text) dashed line."""
    bh, gap, top = 20, 9, 30; H = top + len(rows) * (bh + gap) + 22; pw = w - lab - 70; s = ['<svg viewBox="0 0 %d %d" width="%d" height="%d" role="img" aria-label="%s"><text class="ttl" x="0" y="14">%s</text>' % (w, H, w, H, E(title), E(title))]
    for i, (l, v, c, tip) in enumerate(rows):
        y = top + i * (bh + gap); x1 = lab + pw * max(v, 0) / vmax
        s.append('<text class="lab" x="%d" y="%d" text-anchor="end">%s</text><path class="%s hc" data-tip="%s" d="M%d %d H%.1f a4 4 0 0 1 4 4 V%d a4 4 0 0 1 -4 4 H%d Z"/><text class="v" x="%.1f" y="%d">%s</text>' % (lab - 10, y + 14, E(l), c, E(tip or '%s: %s' % (l, fmt % v)), lab, y, max(x1 - 4, lab), y + bh - 4, lab, x1 + 10, y + 14, fmt % v))
    s.append('<line class="ax" x1="%d" y1="%d" x2="%d" y2="%d"/>' % (lab, top - 6, lab, H - 20))
    if ref: x = lab + pw * ref[0] / vmax; s.append('<line class="ref" x1="%.1f" y1="%d" x2="%.1f" y2="%d"/><text x="%.1f" y="%d" text-anchor="middle">%s</text>' % (x, top - 6, x, H - 20, x, H - 6, E(ref[1])))
    return ''.join(s) + '</svg>'


def gbar(title, groups, series, vals, vmax, fmt='%.2f', ref=None, w=680, h=270, ylab=''):
    """vertical grouped bars: vals[g][s]; series = (name, class); legend on top, every bar labelled."""
    L, T, B = 44, 54, 40; pw, ph = w - L - 12, h - T - B; gw = pw / len(groups); bw = min(34, (gw - 18) / len(series) - 2); s = ['<svg viewBox="0 0 %d %d" width="%d" height="%d" role="img" aria-label="%s"><text class="ttl" x="0" y="14">%s</text>' % (w, h, w, h, E(title), E(title))]; x = 0
    for n, c in series: s.append('<rect class="%s" x="%d" y="26" width="11" height="11" rx="2"/><text class="lab" x="%d" y="36">%s</text>' % (c, x, x + 16, E(n))); x += 26 + 12 * len(n)
    for k in range(5):
        v = vmax * k / 4; y = T + ph * (1 - k / 4); s.append('<line class="gl" x1="%d" y1="%.1f" x2="%d" y2="%.1f"/><text x="%d" y="%.1f" text-anchor="end">%s</text>' % (L, y, w - 12, y, L - 6, y + 4, ('%.1f' % v) if vmax < 10 else ('%.0f' % v)))
    if ylab: s.append('<text x="0" y="%d">%s</text>' % (T - 8, E(ylab)))
    for gi, g in enumerate(groups):
        x0 = L + gi * gw + (gw - len(series) * (bw + 2)) / 2; s.append('<text class="lab" x="%.1f" y="%d" text-anchor="middle">%s</text>' % (L + gi * gw + gw / 2, h - B + 18, E(g)))
        for si, (n, c) in enumerate(series):
            v = vals[gi][si]
            if v is None: continue
            bh_ = ph * min(v, vmax) / vmax; xx = x0 + si * (bw + 2); y = T + ph - bh_
            s.append('<path class="%s hc" data-tip="%s" d="M%.1f %.1f V%.1f a4 4 0 0 1 4 -4 H%.1f a4 4 0 0 1 4 4 V%.1f Z"/><text class="v" x="%.1f" y="%.1f" text-anchor="middle">%s</text>' % (c, E('%s，%s：%s' % (g, n, fmt % v)), xx, T + ph, y + 4, xx + bw - 4, T + ph, xx + bw / 2, y - 4, fmt % v))
    if ref: y = T + ph * (1 - ref[0] / vmax); s.append('<line class="ref" x1="%d" y1="%.1f" x2="%d" y2="%.1f"/><text x="%d" y="%.1f" text-anchor="end">%s</text>' % (L, y, w - 12, y, w - 14, y - 5, E(ref[1])))
    return ''.join(s) + '</svg>'


def lines(title, xs, series, vmax, xlab, ylab, w=680, h=290):
    """series: (name, class, values). 2 px lines, end labels, a hover point per value."""
    L, T, B, R = 44, 30, 40, 150; pw, ph = w - L - R, h - T - B; X = lambda i: L + pw * i / (len(xs) - 1); Y = lambda v: T + ph * (1 - v / vmax); s = ['<svg viewBox="0 0 %d %d" width="%d" height="%d" role="img" aria-label="%s"><text class="ttl" x="0" y="14">%s</text>' % (w, h, w, h, E(title), E(title))]
    for k in range(5): v = vmax * k / 4; s.append('<line class="gl" x1="%d" y1="%.1f" x2="%d" y2="%.1f"/><text x="%d" y="%.1f" text-anchor="end">%.2f</text>' % (L, Y(v), L + pw, Y(v), L - 6, Y(v) + 4, v))
    for i, x in enumerate(xs):
        if i % 2 == 0: s.append('<text x="%.1f" y="%d" text-anchor="middle">+%d</text>' % (X(i), h - B + 16, x))
    s.append('<text x="%.1f" y="%d" text-anchor="middle">%s</text><text x="0" y="%d">%s</text>' % (L + pw / 2, h - 6, E(xlab), T - 8, E(ylab))); ends = []
    for n, c, v in series:
        s.append('<polyline class="ln %s" points="%s"/>' % (c, ' '.join('%.1f,%.1f' % (X(i), Y(a)) for i, a in enumerate(v))))
        for i, a in enumerate(v): s.append('<circle class="hc" data-tip="%s" cx="%.1f" cy="%.1f" r="7" fill="transparent"/>' % (E('%s，+%d 帧：%.2f' % (n, xs[i], a)), X(i), Y(a)))
        ends.append([Y(v[-1]), n, v[-1]])
    ends.sort()
    for i in range(1, len(ends)): ends[i][0] = max(ends[i][0], ends[i - 1][0] + 13)
    for y, n, v in ends: s.append('<text class="lab" x="%d" y="%.1f">%s %.2f</text>' % (L + pw + 8, y + 4, E(n), v))
    return ''.join(s) + '</svg>'


def pool_ev():
    """the event confusion of the generated videos (eval_gt EVALGT_STILL, jobs sd2-*): None until those jobs have run"""
    out = {}
    for arm in ('base', 'true'):
        fs = glob.glob('%s/runs/lpd-evalgt/_sd30/sd2-%s-*/ev_*.json' % (DW, arm))
        if not fs: return None
        tot, vae, seeds, pc = dict(tp=0, fn=0, fp=0, tn=0), dict(tp=0, fn=0, fp=0, tn=0), {}, {}
        for f in fs:
            d = json.load(open(f)); ev = d['ev']
            for k in tot: tot[k] += sum(ev[a_][k] for a_ in d['arms']); vae[k] += ev['vae'][k]
            for k, x in ev.get('_seeds', {}).items(): seeds[k] = seeds.get(k, 0) + x
            pc.update(ev.get('_per_clip', {}))
        out[arm] = dict(tot=tot, vae=vae, seeds=seeds, pc=pc, n=len(fs))
    return out


def pool_sd():
    out = {}; names = [os.path.basename(d)[len('sd-base-'):] for d in glob.glob(DW + '/runs/lpd-evalgt/_sd30/sd-base-*') if os.path.exists(d + '/sd_' + os.path.basename(d) + '.json') and os.path.exists(d.replace('sd-base-', 'sd-true-') + '/sd_' + os.path.basename(d).replace('base', 'true') + '.json')]
    for arm in ('base', 'true'):
        agg = {}
        for nm in names:
            for g, v in json.load(open('%s/runs/lpd-evalgt/_sd30/sd-%s-%s/sd_sd-%s-%s.json' % (DW, arm, nm, arm, nm)))['sd'].items():
                a = agg.setdefault(g, {})
                for k, x in v.items(): a[k] = a.get(k, 0) + x
        out[arm] = {g: dict(n=a['n'], found_all=a['n_found_all'] / a['n'], hit1=a['sum_hit1'] / a['n'] / 4, spread=a['sum_spread'] / max(a['n_found_all'], 1), bias=a['sum_bias'] / max(a['n_found_all'], 1), same1=a['n_same1'] / max(a['n_found_all'], 1), spread_all=a['sum_spread_anyfound'] / a['n']) for g, a in agg.items()}
    return out, len(names)


DIAG = """<svg viewBox="0 0 760 210" width="760" height="210" role="img" aria-label="一个被撞动的物体的时间线：事件之前是外推，事件决定之后走哪一条">
<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="currentColor"/></marker></defs>
<g style="color:var(--mut)" fill="none" stroke="currentColor" stroke-width="1.5">
<rect x="10" y="60" width="150" height="50" rx="6"/><line x1="160" y1="85" x2="330" y2="85" marker-end="url(#ar)"/>
<path d="M352 85 C 440 85, 520 40, 640 30" marker-end="url(#ar)"/><path d="M352 85 C 440 85, 520 85, 640 85" marker-end="url(#ar)" stroke-dasharray="4 4"/><path d="M352 85 C 440 85, 520 130, 640 145" marker-end="url(#ar)" stroke-dasharray="4 4"/></g>
<circle cx="341" cy="85" r="10" fill="var(--ring)"/>
<text class="lab" x="85" y="82" text-anchor="middle">上下文（17 帧）</text><text x="85" y="98" text-anchor="middle">位置、速度看得见</text>
<text class="lab" x="245" y="74" text-anchor="middle">外推</text><text x="245" y="104" text-anchor="middle">H3 已经会（前 0.4 秒命中 0.95）</text>
<text class="lab" x="341" y="62" text-anchor="middle">事件</text><text x="341" y="118" text-anchor="middle">谁、何时、速度怎么变</text>
<text class="lab" x="650" y="34">真实的那一条</text><text x="650" y="89">候选</text><text x="650" y="149">候选</text>
<text x="500" y="180" text-anchor="middle">事件定了，后面又是外推；事件没定，单条预测只能落在几条中间</text>
<text class="lab" x="341" y="200" text-anchor="middle" style="fill:var(--ring)">把 DiT 的隐藏状态对齐到这里</text></svg>"""


def main():
    out = sys.argv[1]; k = ex('ro30x4k'); kw = ex('ro30x4kw'); ev = ex('ro30ev'); sel = ex('ro30sel'); sd, nsd = pool_sd(); fr = list(range(4, 69, 4)); cur = lambda o, t: [o['%s_hit1_f%02d' % (t, f)] for f in fr]
    B = []; A = B.append
    A('<h1>为什么把状态的单位从“轨迹”换成“相互作用事件”</h1><p class="meta">LPD-DiT · MiniMax H3（冻结）· 30 fps 仿真集，测试 73 段 · 2026-12-08 · 单次运行，没有误差条</p>')
    A('<p class="lead">昨晚到今早的探针和读出头实验，把“H3 已经懂物理、只是没用上”这个前提推翻了一大半，同时指出了它具体缺什么：不是物体怎么继续动，而是物体之间什么时候、怎样相互作用。这一页把证据摆出来，说明为什么接下来专门对齐碰撞和相互作用，以及这条线以后怎么延伸到非刚体、流体和烟花。</p>')
    b, t = sd['base'], sd['true']
    A('<div class="key"><ul>'
      '<li><b>H3 会外推，不会相互作用。</b>已经在动的物体，只从 H3 读就能把误差从 3.36 降到 1.88；原本静止、后来被撞动的物体，所有读法都弱，而它们只占动态物体的 %.1f%%，在按物体平均的损失里被淹掉。</li>' % (100.0 * ev['n_trig'] / (ev['n_trig'] + ev['n_mov']))
      + '<li><b>预测在事件之前是准的。</b>上下文后第 4 帧命中 %.2f，第 68 帧只剩 %.2f。上下文结束 1.3 秒以后才开始动的物体，单条预测不如“不预测”。</li>' % (k['set_hist_only_hit1_f04'], k['set_hist_only_hit1_f68'])
      + '<li><b>未来不是一条，是几条。</b>一条预测命中 %.2f；8 条候选里最接近真值的那条 %.2f；头自己排第一的那条只有 %.2f。缺的是“选哪一条”的信息，也就是事件的结果。</li>' % (k['set_hist_only_hit1'], k['setk8_hist_min_hit1'], k['setk4_hist_top_hit1'])
      + '<li><b>现在运动一半由噪声决定。</b>冻结的 H3 同一段换 4 个噪声种子，同一个物体的位置平均相差 %.2f 个 token（四个种子都找到它的那些），只有 %.0f%% 的情况四个种子落在 1 个 token 之内；这个散布和“种子平均离真值”的偏差一样大。</li>' % (b['all_le68']['spread'], 100 * b['all_le68']['same1'])
      + '<li><b>这个位置文献里是空的。</b>有人读碰撞量、有人把隐藏状态对齐到稠密轨迹、有人在 DiT 外面做接触模块；没找到把 DiT 隐藏状态对齐到事件变量、并验证它被生成用上的工作。</li></ul></div>')
    # 1
    A('<h2>1. 原来的前提哪里不成立</h2><p>项目的第三层目标原本是：DiT 里已经有物理知识，只是没读出来、没用上，所以去优化读法。实测如下（预测位置离真值不超过 1 个 token 就算命中，1 token = 32 px，只看位置）。</p>')
    A(PR.fig(hbar('预测命中率（30 fps，3,221 段训练，σ = 1）', [('不预测（当它不动）', k['zero_hit1'], 'cg', ''), ('只从 H3 第 36 层读', 0.424, 'ca', 'ro30x4w'), ('只给看见的运动，逐物体', 0.432, 'ca', 'ro30x4w'), ('位置 + 运动，物体互相注意', k['set_hist_only_hit1'], 'cd', ''), ('再加 H3 第 36 层特征', 0.492, 'cd', 'ro30x4w')], 1.0, ref=(1.0, '真实视频 1.0')),
                '只从 H3 读，比“不动”多 0.10。读法从线性换到 MLP、从一层换到三层、给 H3 训 LoRA，都没有把这个数明显抬高。'))
    A('<div class="tw"><table><tr><th>试过的办法</th><th>结果（轨迹误差，token，越低越好）</th><th>说明</th></tr>'
      '<tr><td>给 H3 训 LoRA 来读状态</td><td>2.11，冻结 H3 + 小读出头 2.10</td><td class="w">24 fps，521 段。LoRA 没有让 H3 多懂什么</td></tr>'
      '<tr><td>在互相注意的头上加 H3 特征</td><td>1.60 → 1.62（一层）/ 1.70（三层）</td><td class="w">3,221 段。位置、运动、物体关系之外，特征不再加分</td></tr>'
      '<tr><td>状态改成三维、给真深度</td><td>1.97 → 2.07 / 2.04</td><td class="w">521 段。缺的不是深度</td></tr>'
      '<tr><td>给精确的二维运动</td><td>1.95</td><td class="w">521 段。缺的也不是读得不准</td></tr>'
      '<tr><td>让 H3 特征来挑候选</td><td>命中 %.3f → %.3f / %.3f</td><td class="w">521 段，见第 5 节</td></tr>' % (sel['setk4_hist_c0.1_top_hit1'], sel['setk4_sel36_c0.1_top_hit1'], sel['setk4_selM_c0.1_top_hit1'])
      + '<tr><td>加数据（521 → 3,221 段）</td><td>1.86 → 1.60</td><td class="w">唯一一直有效的杠杆</td></tr></table></div>')
    # 2
    A('<h2>2. 缺的是相互作用，不是外推</h2><p>把测试物体分成两类：上下文里已经在动的，和上下文里静止、之后才被撞动的。</p>')
    A(PR.fig(gbar('轨迹误差，按物体类别（3,221 段，σ = 1）', ['已经在动', '被撞动'], [('不预测', 'cg'), ('只给运动，逐物体', 'ce'), ('只从 H3 第 36 层读', 'ca'), ('只给位置，互相注意', 'cb'), ('位置 + 运动，互相注意', 'cd')], [[3.357, 1.760, 1.882, 2.647, 1.577], [2.010, 1.825, 1.469, 1.339, 1.167]], 3.6, ylab='token'),
                '已经在动的物体：给它自己的运动就够，物体之间互相注意只多降 10%。被撞动的物体：自己的运动没用（1.83，接近不预测的 2.01），只看位置关系反而到 1.34，互相注意把它降了 36%。增益来自相互作用。'))
    A('<p>探针那边是同一个结论：从 H3 隐藏状态读“之后有没有静止物体被撞动”，AUC 只有 0.70–0.79，是所有量里最差的；被撞动物体的轨迹误差只降 19%。</p>')
    # 3
    A('<h2>3. 预测在事件之前是准的，错出在之后</h2>')
    A(PR.fig(lines('命中率随时间（3,221 段；按物体 × 帧合并）', fr, [('不预测', 'lg', cur(k, 'zero')), ('一条轨迹', 'ld', cur(k, 'set_hist_only')), ('4 条里最好的', 'la', cur(k, 'setk4_hist_min')), ('8 条里最好的', 'lb', cur(k, 'setk8_hist_min'))], 1.0, '上下文结束后的帧数（30 fps）', '落在 1 个 token 内的比例'),
                '一条轨迹在前 0.4 秒几乎全中（0.95 → 0.72），之后一路掉到 0.23。多给几条候选，掉得慢得多：差别出在中途发生了什么，而不是起步时的速度。'))
    A(PR.fig(DIAG, '一个物体的未来可以拆成“外推段”和“事件”。外推段 H3 自己就会；事件（接触）决定之后走哪一条，这是现在没人预测好的部分。'))
    # 4
    r = lambda o, h, c, z: o['%s_%s' % (h, c)] / z['zero_%s' % c]
    A('<h2>4. 事件本身：谁被撞、什么时候</h2><p>只看上下文里静止的测试物体（802 个，其中 164 个之后被撞动）。按它开始动的时间分三组，误差除以“不预测”的误差：1 表示和不预测一样，大于 1 表示还不如不预测。</p>')
    cols = ['on_le16', 'on_20_36', 'on_40p']
    A(PR.fig(gbar('被撞动的物体：误差 ÷ 不预测的误差，按开始动的时间', ['+16 帧以内（70 个）', '+20 到 +36 帧（27 个）', '+40 帧以后（40 个）'], [('只从 H3 读（521 段）', 'ca'), ('互相注意（521 段）', 'ce'), ('互相注意（3,221 段）', 'cd'), ('8 条里最好的（3,221 段）', 'cb')],
                  [[r(ev, 'mlp_l36', c, ev), r(ev, 'set_hist_only', c, ev), r(kw, 'set_hist_only', c, kw), r(kw, 'setk8_hist_min', c, kw)] for c in cols], 2.4, ref=(1.0, '和不预测一样'), ylab='比值', w=820),
                '上下文一结束就被撞的物体，各种读法都能把误差减半。越晚才被撞的越差：+40 帧以后才开始动的，单条预测全部不如“不预测”，加 6 倍数据也一样。每组物体不多，单次运行，只能看趋势。'))
    row = lambda n, o, h: '<tr><td>%s</td><td class="n">%.3f</td><td class="n">%.1f</td><td class="n">%.2f</td><td class="n">%.2f</td></tr>' % (n, o[h + '_hit_auc'], o[h + '_onset_err_fr'], o[h + '_onset_pred_share'], o[h + '_false_move_share'])
    A('<div class="tw"><table><tr><th>读法</th><th class="n">谁会被撞（AUC）</th><th class="n">开始动的时间差多少帧</th><th class="n">被撞的里预测出“会动”的比例</th><th class="n">没被撞却预测“会动”的比例</th></tr>'
      + row('只给它自己的运动，逐物体（521 段）', ev, 'mlp_hist_only') + row('只从 H3 第 36 层读（521 段）', ev, 'mlp_l36') + row('位置 + 运动，互相注意（521 段）', ev, 'set_hist_only') + row('位置 + 运动，互相注意（3,221 段）', kw, 'set_hist_only') + row('8 条候选里最好的（3,221 段）', kw, 'setk8_hist_min') + '</table></div>')
    A('<p>最好的单条读法，也只说得出 63% 的被撞物体“会动”，开始动的时间平均差 17 帧（0.56 秒）。H3 的特征倾向于多报：说中 72%，但把 42% 没被撞的物体也说成会动。事件的“有没有”和“什么时候”，就是现在最弱的一环。</p>')
    # 5
    A('<h2>5. 未来是几种可能，缺的是“选哪一种”</h2>')
    A(PR.fig(hbar('每个物体给 K 条候选轨迹（3,221 段，σ = 1）', [('一条轨迹', k['set_hist_only_hit1'], 'cd', ''), ('4 条，头自己排第一的', k['setk4_hist_top_hit1'], 'cg', ''), ('4 条里最接近真值的', k['setk4_hist_min_hit1'], 'ca', ''), ('8 条里最接近真值的', k['setk8_hist_min_hit1'], 'cb', ''), ('不给运动：一条', k['set_pos_only_hit1'], 'cd', ''), ('不给运动：8 条里最好的', k['setk8_pos_min_hit1'], 'cb', '')], 1.0),
                '候选里有对的那条（0.73），但头从位置和速度里挑不出来（0.47，比只出一条还差）。事件定了，事件相关的数也跟着准：8 条里最好的那条，“谁会被撞”的 AUC 是 %.2f，开始动的时间只差 %.1f 帧。' % (kw['setk8_hist_min_hit_auc'], kw['setk8_hist_min_onset_err_fr'])))
    A('<p>两点要打折：这是每个物体各自挑最好的一条，比整段一起挑乐观；任何不确定性都会让“多猜几条”变好。试过让 H3 的特征只负责挑（521 段），没有帮助（%.3f 对 %.3f）；那次用的是一个上下文 latent 上按掩码平均的特征，数据也少，所以只能说“这种读法挑不出来”。</p>' % (sel['setk4_sel36_c0.1_top_hit1'], sel['setk4_hist_c0.1_top_hit1']))
    # 6
    A('<h2>6. 同一段换噪声：一半的错来自噪声，一半来自漏掉的事件</h2><p>同一段视频、同样的 17 帧上下文，只换去噪的噪声种子（4 个），用仿真真值在成片里找每个物体，看四个种子把它放在哪。两组各 %d 个评测作业、同一批片段。</p>' % nsd)
    A('<div class="tw"><table><tr><th></th><th class="n">物体 × 帧</th><th class="n">四个种子都找到</th><th class="n">种子之间的散布（token）</th><th class="n">种子平均离真值（token）</th><th class="n">四个种子都在 1 token 内</th><th class="n">命中率（每个种子）</th></tr>'
      + ''.join('<tr><td>%s</td><td class="n">%d</td><td class="n">%.2f</td><td class="n">%.2f</td><td class="n">%.2f</td><td class="n">%.2f</td><td class="n">%.3f</td></tr>' % (n, x['n'], x['found_all'], x['spread'], x['bias'], x['same1'], x['hit1']) for n, x in (('冻结 H3，全部动态物体', b['all_le68']), ('给真状态的 LoRA，全部动态物体', t['all_le68']), ('冻结 H3，真实位移 ≥ 1 token 的', b['moved_le68']), ('给真状态的 LoRA，真实位移 ≥ 1 token 的', t['moved_le68']))) + '</table></div>')
    A('<p>冻结 H3 的误差里，“种子之间的散布”和“种子平均离真值的偏差”差不多一样大：一半的错是噪声带来的，换个种子就换一种错法。给了真状态以后散布变小、四个种子一致的比例上升，但没有我事先估的那么多（估的是散布降到 0.7 倍以下，实际约 %.2f 倍）：即使状态是对的，Render 也只是部分跟随，噪声仍然能挪动物体。另外，散布只在四个种子都找到物体时才算得出，最离谱的那些成片（物体不见了、镜头变了）不在里面。</p>' % (t['all_le68']['spread'] / b['all_le68']['spread']))
    pa = DW + '/srcfield/docs/pivot_assets'; idx = json.load(open(pa + '/index.json')) if os.path.exists(pa + '/index.json') else []
    for key, nm, note in (('billiards_452790ee_1453', '台球：四个种子四种结果', '冻结 H3 的四个种子里，有的凭空多出几十个球，有的连镜头和场地都换了。给了真状态后，四个种子都和真实视频一致。这是“噪声决定运动”的例子。'), ('dominoes_v_dominoes_21b8d802_1521', '多米诺：四个种子一样，但都错', '冻结 H3 的四个种子里，骨牌都没有倒：球停在第一块骨牌前，连锁根本没开始。四个种子很一致，但一致地漏掉了事件。给了真状态后四个种子里骨牌都倒了，但倒下去的样子各不相同，画面也糊。这是“事件没发生”的例子，换种子救不回来。')):
        f = next((x for x in idx if key in x), None)
        if not f: continue
        A('<h3>%s</h3><p>%s</p><figure><div class="shot"><img src="pivot_assets/base__%s" alt="冻结 H3，四个噪声种子"></div><figcaption><b>冻结 H3。</b>列：真实视频、噪声种子 1、2、3、0。行：上下文后第 24、48、68 帧。绿圈是物体在正确位置上被找到，黄圈是找到但偏了，红圈是没找到。</figcaption></figure>' % (nm, note, f))
        A('<figure><div class="shot"><img src="pivot_assets/true__%s" alt="给真状态的 LoRA，四个噪声种子"></div><figcaption><b>同一段，给了真状态。</b>列和行同上。</figcaption></figure>' % f)
    vi = {}
    for f_ in sorted(glob.glob(pa + '/vid/index*.json')):
        for v in json.load(open(f_)):
            if v['file'] not in vi or 'ci' in v: vi[v['file']] = v
    vi = sorted(vi.values(), key=lambda v: (v['scene'], v['file'])); EV = pool_ev(); cn = dict(billiards='台球', dominoes='多米诺', bowling='保龄球', wrecking_ball='撞球', towers='积木塔', objects_falling='落物', obstruction='障碍', rolling_ramp_objects='斜坡', rolling_ramp_obstruct='斜坡 + 障碍')
    vn = {'billiards_1453.mp4': '噪声决定运动：上排四个种子是四种结果，有的凭空多出几十个球，有的连镜头和场地都换了；下排四个种子都和真实视频一致。', 'dominoes_1521.mp4': '事件被漏掉：上排四个种子里骨牌都没有倒；下排都倒了，但倒下去的样子各不相同，画面也糊。', 'bowling_1450.mp4': '事件被编出来：真实视频里那组立着的物体一直没被碰到；上排有的种子把它们撞散了，有的多出一个飞来的球和不存在的物体；下排四个种子里它们都立着，只有前面两个小物体的位置略有不同。'}
    if EV:
        rc_ = lambda c: c['tp'] / max(c['tp'] + c['fn'], 1); fa_ = lambda c: c['fp'] / max(c['fp'] + c['tn'], 1); sb_, st_ = EV['base']['seeds'], EV['true']['seeds']
        A('<h3>成片里的事件：发生了没有</h3><p>不看物体被放到哪，只问一件事：上下文里静止的物体，到了某一帧还在不在原地。真实视频里它离开了原地，就算那一帧“有事件”；成片里它也离开了，就算说中。这样量不受外观画得像不像的影响。</p>'
          '<div class="tw"><table><tr><th></th><th class="n">真实有事件的，成片也有</th><th class="n">真实没事件的，成片却有</th></tr>'
          + ''.join('<tr><td>%s</td><td class="n">%.2f</td><td class="n">%.2f</td></tr>' % (n, rc_(c), fa_(c)) for n, c in (('真实视频过一遍编解码（量法的自检）', EV['base']['vae']), ('冻结 H3（4 个种子合计）', EV['base']['tot']), ('给真状态的 LoRA（4 个种子合计）', EV['true']['tot']))) + '</table></div>'
          + '<p>按种子看：真实有事件的那些“物体 × 帧”，冻结 H3 四个种子都说中的占 %.2f，四个种子都漏掉的占 %.2f；给真状态后是 %.2f 和 %.2f。真实没有事件的，冻结 H3 至少有一个种子编出事件的占 %.2f，给真状态后 %.2f。</p>' % (sb_['true_all'] / max(sb_['n_true'], 1), sb_['true_none'] / max(sb_['n_true'], 1), st_['true_all'] / max(st_['n_true'], 1), st_['true_none'] / max(st_['n_true'], 1), sb_['stay_any'] / max(sb_['n_stay'], 1), st_['stay_any'] / max(st_['n_stay'], 1)))
    def tags(c):                                                             # my thresholds, written on the page
        if c is None: return ['没有可判的物体']
        rec = [t / c['n_true'] for t in c['tp']] if c['n_true'] >= 5 else None; fal = [f / c['n_stay'] for f in c['fp']] if c['n_stay'] >= 5 else None; o = []
        if rec and sum(rec) / len(rec) < 0.5: o.append('漏掉事件')
        if fal and sum(fal) / len(fal) > 0.2: o.append('编出事件')
        if (rec and max(rec) - min(rec) > 0.3) or (fal and max(fal) - min(fal) > 0.3): o.append('种子说法不一')
        return o or ['事件大体对']
    if vi:
        A('<h3>视频：同一段，真实视频和 4 个噪声种子并排（共 %d 段）</h3><p>每段视频是 2 行 5 列。上排是冻结的 H3，下排是给了真状态的 LoRA。列依次是真实视频、噪声种子 1、2、3、0。左上角写 ctx 的是上下文帧（所有版本相同），+N 是上下文之后的第 N 帧。视频静音、循环，点开可以拖动逐帧看。</p>' % len(vi))
        pcb = EV['base']['pc'] if EV else {}; groups = {}
        for v in vi: groups.setdefault(tags(pcb.get(str(v.get('ci')))) [0] if EV else '已核对', []).append(v)
        if EV: A('<p>下面按冻结 H3 的表现自动分组（阈值是我定的：真实有事件的“物体 × 帧”说中不到一半算“漏掉事件”；真实没事件的有两成以上被画成有事件算“编出事件”；四个种子之间相差 0.3 以上算“种子说法不一”）。一段可以同时属于几类，这里按第一类归组，标签全部写出。每组默认折叠。</p><div class="tw"><table><tr><th>分组</th><th class="n">段数</th></tr>%s</table></div>' % ''.join('<tr><td>%s</td><td class="n">%d</td></tr>' % (k_, len(x)) for k_, x in groups.items()))
        for gk, gv in groups.items():
            if EV: A('<details%s><summary><b>%s</b>（%d 段）</summary>' % (' open' if gk in ('漏掉事件', '编出事件') and len(gv) <= 8 else '', gk, len(gv)))
            for v in gv:
                c = pcb.get(str(v.get('ci'))); ex_ = ''
                if EV and c: ex_ = ' 标签：%s。冻结 H3 四个种子说中事件的比例 %s，编出事件的比例 %s。' % ('、'.join(tags(c)), ' / '.join('%.2f' % (t / max(c['n_true'], 1)) for t in c['tp']) if c['n_true'] else '无事件', ' / '.join('%.2f' % (f / max(c['n_stay'], 1)) for f in c['fp']) if c['n_stay'] else '无')
                A('<figure><div class="shot"><video controls muted loop playsinline preload="%s" src="pivot_assets/vid/%s"></video></div><figcaption>%s（%s）。%s%s</figcaption></figure>' % ('metadata' if len(vi) <= 8 else 'none', v['file'], cn.get(v['scene'], v['scene']), v['stem'].split('_')[-1], vn.get(v['file'], '上排冻结 H3，下排给真状态。' + ('' if EV else '这一段我没有逐帧核对过。')), ex_))
            if EV: A('</details>')
    A('<p>两个场景对应两种错法。台球是方差：同一个开头，噪声不同就生成不同的物理。多米诺是偏差：不管什么噪声，相互作用都没有发生。表里“散布”和“偏差”差不多大，说的就是这两种错各占一半。状态要同时管这两件事：把事件定下来（消掉方差），并且定对（消掉偏差）。现在最不准的正是事件，这就是转向的理由。</p>')
    # 7
    A('<h2>7. 别人做到哪了</h2><p>下面是调研代理读全文后的整理（通过摘要工具读的，引用前要对着 PDF 再核一遍）。</p><div class="tw"><table><tr><th>论文</th><th>已经做了什么</th><th>没做什么</th></tr>'
      '<tr><td>Does Physics Live in the Activations?<br>2610.03154</td><td class="w">冻结的 Wan / CogVideoX / Open-Sora 上用线性探针读碰撞量（动量、夹角、碰撞前后速度）</td><td class="w">两个球都已经在动；没读“谁会被撞、什么时候”；没有训练时的对齐</td></tr>'
      '<tr><td>PhysisForcing 2606.28128<br>VideoREPA</td><td class="w">把 DiT 中间一层对齐到 CoTracker 轨迹、V-JEPA 2 的关系矩阵</td><td class="w">对齐目标是稠密运动，没有事件变量，没验证是否被用上</td></tr>'
      '<tr><td>FORCE 2611.00023</td><td class="w">每对物体一个可编辑的潜变量，用仿真反事实打分</td><td class="w">slot 模型，不是视频 DiT；二维弹簧系统，明确排除接触</td></tr>'
      '<tr><td>MotionCore 2611.08904</td><td class="w">显式接触模块，也在 MiniMax-H3 上</td><td class="w">模块在 DiT 外面</td></tr>'
      '<tr><td>Seriality Gap 2607.13031</td><td class="w">论证并行去噪算不了连锁碰撞、自回归可以（理论 + 从头训的硬球实验）</td><td class="w">没在预训练生成器上按连锁位置拆误差，没看隐藏状态</td></tr>'
      '<tr><td>PhysCtrl、Particle Forcing 等</td><td class="w">仿真器当老师，训动力学或粒子状态，再条件化或蒸馏进视频模型</td><td class="w">监督的是整条轨迹或粒子，相互作用没有单独处理</td></tr></table></div>')
    A('<p><span class="tag no">不主张</span>“用仿真教动力学”和“并行去噪算不了连锁”，这两句已经有人说了。<span class="tag ok">空着的</span>把 DiT 隐藏状态对齐到事件变量；读“谁被撞、何时、下一个是谁”的探针；验证这些变量被生成用上；把被撞动的物体单独评测；按噪声种子拆偏差和方差；多条候选状态喂给视频生成器。</p>')
    # 8
    A('<h2>8. 接下来怎么做：对齐事件</h2>'
      '<h3>对齐什么</h3><ul><li><b>有没有</b>：这个静止的物体接下来会不会被撞。</li><li><b>什么时候</b>：离接触还有多久。</li><li><b>和谁</b>：接触的是哪一对物体。</li><li><b>结果</b>：接触后速度的方向和大小怎么变，接着带动谁。</li></ul>'
      '<h3>为什么不是继续对齐轨迹</h3><ul><li>轨迹的大部分是外推，H3 已经会；被撞动的物体只占 %.1f%%，按物体平均的损失学不到它。</li><li>事件是稀疏的几个数，却决定之后整条轨迹（第 3、5 节）。</li><li>事件可以从任何视频的点轨迹里自动标出来：速度突变就是发生了接触。所以标签不依赖仿真器，仿真只负责精确评测。</li></ul>' % (100.0 * ev['n_trig'] / (ev['n_trig'] + ev['n_mov']))
      + '<h3>放在 DiT 的哪里</h3><ul><li>读和对齐都放在第 33–42 层：探针显示未来还是纯噪声时，预测是在这几层才写进未来 token 的。</li><li>时机是去噪的第 12–25 步（σ 0.95 → 0.7）：再往后画面布局已经定了。</li><li>Evolve 出几条候选，DiT 在循环里用它看到的画面去选、去修正；选定的事件再写回去约束 Render。</li></ul>'
      '<h3>先做的五个实验，和各自的判据</h3><div class="tw"><table><tr><th>实验</th><th>量什么</th><th>判据</th></tr>'
      '<tr><td>1. 事件探针</td><td class="w">H3 每一层 × 每个噪声强度，逐 token 读“谁被撞、何时”；特征改成对 5 个上下文 latent 做注意力</td><td class="w">某层 AUC ≥ 0.85：H3 里有可对齐的材料；否则这部分知识要靠训练补</td></tr>'
      '<tr><td>2. 事件头</td><td class="w">互相注意的头直接预测事件，被撞物体加权，输出多条候选</td><td class="w">被撞物体说中“会动”从 0.63 到 ≥ 0.80，误报 ≤ 0.15；+40 帧那组低于“不预测”</td></tr>'
      '<tr><td>3. 对齐进 DiT</td><td class="w">LoRA + 第 33–42 层的事件对齐损失，对照组是同预算的稠密轨迹对齐</td><td class="w">被撞物体的成片命中率和种子散布，事件对齐要好于轨迹对齐</td></tr>'
      '<tr><td>4. 因果性</td><td class="w">改一个事件（拿掉撞击者、让碰撞晚发生），看成片跟不跟</td><td class="w">被改的物体跟着变，其余不变</td></tr>'
      '<tr><td>5. 真实视频的事件标签</td><td class="w">用 CoTracker 的点轨迹检测事件，先在仿真片段上对着真值量准确率</td><td class="w">事件检出的精确率和召回率都 ≥ 0.8，才拿去标真实视频</td></tr></table></div>')
    # 9
    A('<h2>9. 以后怎么延伸到非刚体、流体、烟花</h2><p>把“事件”的定义放宽一步就能覆盖：<b>事件 = 外推（搬运已有内容）解释不了的那个时刻和位置</b>，加上它的原因和结果。刚体碰撞只是其中一种。下面是设计，还没有任何实验。</p>'
      '<div class="tw"><table><tr><th>现象</th><th>事件是什么</th><th>标签从哪来</th><th>状态里放什么</th><th>难点</th></tr>'
      '<tr><td>刚体碰撞</td><td class="w">接触：谁、何时、速度怎么变</td><td class="w">点轨迹的速度突变（仿真真值或 CoTracker）</td><td class="w">物体 token + 事件</td><td class="w">遮挡、小物体</td></tr>'
      '<tr><td>布、软体、铰接</td><td class="w">接触，加上形变开始：同一物体上的点相对距离开始变</td><td class="w">点轨迹两两距离的变化</td><td class="w">每个物体多个点 token</td><td class="w">需要稠密的点；形变是连续的，事件边界要定阈值</td></tr>'
      '<tr><td>断裂、破碎</td><td class="w">原来一起动的一组点，分成几组</td><td class="w">轨迹分组的变化</td><td class="w">事件带“分成几块、各自速度”</td><td class="w">碎片数不固定</td></tr>'
      '<tr><td>倒水、泼溅</td><td class="w">新内容出现、汇合、消失</td><td class="w">轨迹的新生和消失，加上搬运解释不了的残差</td><td class="w">源：位置、时间、速率、方向分布</td><td class="w">透明、反光处跟踪器不稳</td></tr>'
      '<tr><td>烟花、爆炸</td><td class="w">一个点在某一刻变成很多条新轨迹，速度呈放射状</td><td class="w">一簇同时新生的轨迹</td><td class="w">事件带分布参数：中心、时刻、速度分布、数量；每一颗火星交给 DiT</td><td class="w">本身就是随机的，只能对齐分布，不能对齐单条</td></tr>'
      '<tr><td>烟、火</td><td class="w">持续的源，加上被气流带走</td><td class="w">没有稳定可跟的点，只能用搬运残差</td><td class="w">源场</td><td class="w">点跟踪基本失效，是这张表里最没把握的一行</td></tr></table></div>'
      '<ul><li><b>两个通用的事件检测器</b>：点轨迹的不连续（速度突变、新生、消失、分组变化），和搬运残差（把上一帧内容按运动搬过来后，解释不了的部分）。后者我们之前的搬运式 Render 已经有现成的量。</li>'
      '<li><b>分工不变</b>：状态只说什么时候、在哪、哪一类、结果大概怎么分布；外观和细节由 DiT 生成。越随机的现象，越依赖第 5 节的多候选。</li>'
      '<li><b>顺序</b>：仿真刚体 → 真实视频里的刚体（CoTracker 标事件）→ 可变形物体 → 有新内容出现的现象。每一步过了判据再走下一步。</li>'
      '<li><b>评测</b>：真实视频没有仿真真值，用事件层面的量（发生时间差多少、数量对不对）加肉眼看；WISA 的 17 类物理现象可以按这张表归类。</li></ul>')
    # 10
    A('<h2>10. 第一轮实验结果（12 月 8 日晚跑完）</h2><p>第 8 节的五个实验加上 I2V 基线都跑了一遍。判据是事先写下的，下面逐条对照。单次运行；CoTracker 那个实验第一次因为脚本 bug 失败，修好后重跑的。</p>'
      '<div class="tw"><table><tr><th>实验</th><th>结果</th><th>对照判据</th></tr>'
      '<tr><td>1a 事件探针（线性，逐层）</td><td class="w">未来全是噪声时，从上下文 token 直接读“谁会被撞”：第 39 层 AUC 0.89（第 3 层 0.81，输入 latent 0.66）。从未来 token 读：第 3 层 0.52，第 40 层 0.88。“什么时候”读不准，差 17–21 帧</td><td class="w"><span class="tag ok">达到</span>判据是某层 ≥ 0.85。比我估的高（估 0.72–0.80）：H3 里线性地有“谁会被撞”，没有“何时”</td></tr>'
      '<tr><td>1b 逐 token 读 5 个上下文 latent</td><td class="w">不给运动：1.99（只给位置 2.67；按掩码平均的 H3 特征 1.80）。给运动：1.64（同一个头不加 token 是 1.78）</td><td class="w"><span class="tag no">没达到</span>估的是不给运动时好于平均特征（&lt; 1.75）。给了运动以后 token 有小增益</td></tr>'
      '<tr><td>2 事件头</td><td class="w">被撞物体权重 1 / 5 / 20：AUC 0.91 / 0.93 / 0.88；说中“会动”0.69 / 0.90 / 0.93；误报 0.06 / 0.18 / 0.43。轨迹误差随权重变差：1.66 / 1.78 / 1.90（不加事件目标 1.60）。+40 帧才动的那组仍不如不预测（0.50–0.56 对 0.35）</td><td class="w"><span class="tag no">差一点</span>判据是说中 ≥ 0.80 且误报 ≤ 0.15：权重 1 误报够低但说中不够，权重 5 说中够但误报 0.18。晚发生的事件仍然没解决</td></tr>'
      '<tr><td>3 事件对齐进 DiT</td><td class="w">成片命中率：冻结 H3 0.200，只训 LoRA 0.208，轨迹对齐 0.195，事件对齐 0.213（写入真状态的是 0.331）。成片里事件说中 / 误报：只训 LoRA 0.70 / 0.10，轨迹对齐 0.73 / 0.10，事件对齐 0.59 / 0.06</td><td class="w"><span class="tag no">没达到</span>三组命中率一样。按类别看：被撞物体在成片里动起来的比例，冻结 H3 0.43，只训 LoRA 0.64，轨迹对齐 0.66，事件对齐 0.45；静止物体被画成动了的比例 0.30 / 0.09 / 0.09 / 0.06。事件对齐让成片更保守，增益其实来自 LoRA 微调本身</td></tr>'
      '<tr><td>4 改事件看成片</td><td class="w">只看被撞动的物体、真实视频里它已经离开原地的那些帧（1,330 行）：成片里它也离开的比例，不给状态 0.43，给真状态 0.91，把它的状态改成“不动”0.66，改成晚 16 帧 0.77</td><td class="w"><span class="tag no">没达到</span>估的是改成不动后 ≤ 0.25。状态说“不动”，成片里三分之二仍然动了。可能的原因有两个，还分不开：撞击者按原路径过来时 H3 自己把碰撞画了出来；或者撞击者只是挡住了那个位置</td></tr>'
      '<tr><td>5 CoTracker 事件标签</td><td class="w">对着仿真真值：物体轨迹误差 2.09 token（不动 3.16），只有 69% 的运动物体在第 16 帧取得到跟踪点。事件：精确率 0.79，召回率 0.42（取得到点的物体里 0.60）；检出的事件开始时间只差 4.4 帧。不用掩码的网格版：召回 0.37–0.42，精确率 0.14–0.28</td><td class="w"><span class="tag no">没达到</span>判据是精确率和召回率都 ≥ 0.8。轨迹误差比我估的（0.3–0.8）差很多，原因还没查。检出的事件时间是准的，漏得多</td></tr><tr><td>成片里的事件（续写）</td><td class="w">说中 / 误报：冻结 H3 0.70 / 0.28；给真状态 0.84 / 0.10；真实视频过编解码 0.98 / 0.004</td><td class="w"><span class="tag ok">符合预期</span>量法自检通过</td></tr>'
      '<tr><td>I2V 基线（只给第 16 帧）</td><td class="w">命中率 0.110（续写 0.144）；事件说中 0.59，误报 0.45（续写 0.70 / 0.28）；静止物体里有 41–51% 被画成动了；真实有事件时四个种子都说中的只有 0.24（续写 0.48）；种子散布 1.35（续写 1.49）</td><td class="w"><span class="tag no">一半符合</span>事件更不可靠、编出来的更多，符合；但“散布更大”没出现，偏差变大了（1.77 对 1.47）</td></tr></table></div>'
      '<p><b>这一轮改变了什么。</b>第一，H3 的隐藏状态里其实线性地带着“谁会被撞”（0.89），比我之前说的多；缺的是“什么时候”和“之后怎么动”。第二，把隐藏状态往事件上对齐（实验 3）没有改变成片，而把状态直接写进去的那条路（载体 token）能把成片里的事件说中率从 0.70 提到 0.84、误报从 0.28 降到 0.10。所以“对齐”这个做法本身不够，事件要像状态一样写进去。第三，事件头已经能把“谁会被撞”预测到 0.93，下一步是把它的输出接到写入那条路上，看成片里的事件跟不跟。第四，实验 4 提醒了一件事：写进去的状态说“不动”，成片里大多数被撞物体仍然动了，所以“状态决定事件”现在还不成立，要先分清是 H3 自己补出了碰撞，还是量法把遮挡算了进去。</p>')
    A('<h2>11. 局限</h2><ul><li>全部是仿真数据、一个模型（H3）、单次运行。第 4 节每组只有 14–70 个物体。</li><li>读出头用的是 σ = 1、按掩码平均的特征；“H3 特征没用”只对这种读法和这个数据量成立。</li><li>第 5 节的“最好的一条”是事后挑的上限，不是能直接拿到的性能。</li><li>第 6 节的两组不只差一个状态：给真状态的那组还训了 LoRA，没有“训了 LoRA 但不给状态”的 30 fps 对照。</li><li>事件对齐本身还没有任何实验；第 8 节的判据是事先写下的，不是结果。</li><li>第 9 节整节是设想。</li></ul>')
    A('<p class="meta">数据：runs/lpd-probe/{ro30x4w, ro30x4k, ro30x4kw, ro30ev, ro30sel}，runs/lpd-evalgt/_sd30，runs/lpd-sd30。生成脚本 srcfield/lpd/pivot_report.py。</p>')
    page = '<title>转向相互作用事件的论证</title><meta name="claude:viewport-fit-sides" content="cover"><style>%s%s</style><div class="wrap">%s</div><div id="tip"></div><script>%s</script>' % (PR.CSS, CSS2, '\n'.join(B), PR.JS)
    open(out, 'w').write(page); print('wrote', out, len(page))


if __name__ == '__main__': main()
