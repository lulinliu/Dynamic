#!/usr/bin/env python3
"""viz_page.py VIZDIR -- the web page for the videos of viz_videos.py (user 2026-12-07: a video viz html, pushed to a Hugging Face static Space).
Reads VIZDIR/viz.json, writes VIZDIR/space/{index.html, README.md} and copies the mp4 files next to them. Standard library only."""
import os, sys, json, shutil, html

SCENE = dict(billiards='台球', bowling='保龄球', dominoes='多米诺', towers='塔倒塌')
PANEL = ['真实视频', '不带状态', '真值状态 + bridge LoRA', '预测状态 + bridge LoRA']
NOTE = {'nv_billiards_452790ee_1453': '看球原来的位置：不带状态时球基本不动；两个带状态的版本球走到了对的地方，原位置没有留下阴影。',
        'nv_towers_ecfea2a3_1488': '真实视频里整座塔向左倒下。不带状态时塔一动不动；真值状态下塔倒了、构件落地，但构件发虚、没有正确的转动；预测状态下塔半倒，有白色拖影。'}
OVERALL = [('不带状态（原适配器）', 23.32, 4.32), ('不带状态（普通微调 LoRA）', 23.17, 4.51), ('真值状态 + 原适配器', 23.33, 3.70), ('真值状态 + bridge LoRA', 24.58, 3.70),
           ('预测状态 + 原适配器', 22.50, 4.03), ('预测状态 + bridge LoRA', 23.29, 3.98)]

CSS = """
:root{--bg:#f6f5f1;--card:#ffffff;--fg:#1c1b19;--mut:#6b6860;--line:#dedbd2;--acc:#b4451f;--good:#1f7a4d;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
@media (prefers-color-scheme:dark){:root{--bg:#15161a;--card:#1e2026;--fg:#ecebe6;--mut:#9a9890;--line:#33363f;--acc:#f08a5d;--good:#5fcf95;color-scheme:dark}}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB","Microsoft YaHei","Noto Sans CJK SC",sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:28px max(16px,env(safe-area-inset-right,0px)) 80px max(16px,env(safe-area-inset-left,0px))}
h1{font-size:26px;line-height:1.25;margin:0 0 6px;letter-spacing:-.01em;text-wrap:balance}
h2{font-size:19px;margin:44px 0 4px;padding-top:18px;border-top:1px solid var(--line)}
h3{font-size:15px;margin:0;font-weight:600}
p{margin:8px 0;max-width:70ch}.lead{color:var(--mut);margin-bottom:18px}
.cols{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:28px;align-items:start;margin-top:20px}
@media (max-width:860px){.cols{grid-template-columns:1fr}}
.quad{display:grid;grid-template-columns:1fr 1fr;gap:6px;max-width:440px}
.quad div{border:1px solid var(--line);background:var(--card);border-radius:6px;padding:10px 12px;font-size:13px;line-height:1.4}
.quad b{display:block;font-size:14px}.quad span{color:var(--mut)}
.quad .hl{border-color:var(--acc)}
table{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px 10px 6px 0;border-bottom:1px solid var(--line);vertical-align:top}
th{font-weight:600;color:var(--mut);font-size:12px;letter-spacing:.04em}
td.n,th.n{text-align:right;padding-right:0;padding-left:10px;white-space:nowrap}
.tw{overflow-x:auto}
.bar{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);margin:26px 0 0;padding:10px 0;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
button{font:inherit;font-size:13px;color:var(--fg);background:var(--card);border:1px solid var(--line);border-radius:6px;padding:6px 12px;cursor:pointer}
button:hover{border-color:var(--acc)}button[aria-pressed=true]{background:var(--acc);border-color:var(--acc);color:#fff}
.bar .sp{color:var(--mut);font-size:12.5px;margin:0 2px 0 10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin-top:16px}
.card header{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:baseline;margin-bottom:10px}
.stem{font-family:var(--mono);font-size:12px;color:var(--mut);overflow-wrap:anywhere}
video{display:block;width:100%;height:auto;aspect-ratio:1344/768;background:#000;border-radius:6px}
.note{font-size:13.5px;margin:10px 0 2px;max-width:none}
.best{color:var(--good);font-weight:600}
.foot{color:var(--mut);font-size:13px;margin-top:40px;border-top:1px solid var(--line);padding-top:14px}
code{font-family:var(--mono);font-size:.92em}
"""

JS = """
const vids=[...document.querySelectorAll('video')];let rate=1;
function setRate(r){rate=r;vids.forEach(v=>v.playbackRate=r);document.querySelectorAll('[data-rate]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.rate===r)));}
document.querySelectorAll('[data-rate]').forEach(b=>b.addEventListener('click',()=>setRate(+b.dataset.rate)));
document.getElementById('playall').addEventListener('click',()=>vids.forEach(v=>{v.playbackRate=rate;v.play().catch(()=>{});}));
document.getElementById('pauseall').addEventListener('click',()=>vids.forEach(v=>v.pause()));
document.getElementById('restart').addEventListener('click',()=>vids.forEach(v=>{v.currentTime=0;}));
vids.forEach(v=>v.addEventListener('play',()=>{v.playbackRate=rate;}));
document.querySelectorAll('[data-step]').forEach(b=>b.addEventListener('click',()=>{const v=document.getElementById(b.dataset.v);v.pause();v.currentTime=Math.max(0,Math.min(v.duration||0,v.currentTime+(+b.dataset.step)/24));}));
const io=new IntersectionObserver(es=>es.forEach(e=>{if(!e.isIntersecting)e.target.pause();}),{threshold:0.05});vids.forEach(v=>io.observe(v));
setRate(1);
"""


def f(v, d=2): return '—' if v is None else ('%.' + str(d) + 'f') % v


def main():
    vd = sys.argv[1]; z = json.load(open(vd + '/viz.json')); sp = vd + '/space'; os.makedirs(sp, exist_ok=True); assert z['grid'] == [2, 2] and len(z['panels']) == 4, z['grid']
    L = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">',
         '<title>LPD-DiT 成片对比</title><style>%s</style></head><body><div class="wrap">' % CSS,
         '<h1>状态对了，画面就对吗？LPD-DiT 成片对比</h1>',
         '<p class="lead">MiniMax H3 续写 NVIDIA 物理仿真片段：前 17 帧（0–16）给定，后 90 帧生成。每段视频是同一片段的四个版本，放在一个四宫格里同步播放。</p>',
         '<div class="cols"><div><h3>四宫格里各是什么</h3><div class="quad" style="margin-top:10px">',
         '<div><b>真实视频</b><span>左上 · real video</span></div><div><b>不带状态</b><span>右上 · no state。H3 自己续写</span></div>',
         '<div class="hl"><b>真值状态 + bridge LoRA</b><span>左下 · TRUE state。物体轨迹用仿真器真值</span></div><div class="hl"><b>预测状态 + bridge LoRA</b><span>右下 · PREDICTED state。轨迹由状态模型从前 17 帧预测</span></div></div>',
         '<p style="font-size:13.5px;color:var(--mut)">带状态的两个版本：先按状态把第 16 帧里的物体沿轮廓逐像素搬到新位置，得到一段粗视频；H3 在高噪声阶段被钉在粗视频上，最后几步由加了 LoRA 的 H3 把它修成真实画面。</p></div>',
         '<div><h3>73 段测试片段的总体数字</h3><div class="tw"><table style="margin-top:8px"><tr><th>版本</th><th class="n">PSNR</th><th class="n">物体位置误差</th></tr>']
    for nm, p, a in OVERALL: L.append('<tr><td>%s</td><td class="n">%s</td><td class="n">%s</td></tr>' % (nm, ('<span class="best">%.2f</span>' % p) if p == max(x[1] for x in OVERALL) else '%.2f' % p, '%.2f' % a))
    L += ['</table></div><p style="font-size:13px;color:var(--mut)">物体位置误差的单位是 token（1 token = 32 px），是 90 帧上累计偏差的平均。真实视频用同一方法量出来是 3.64，所以它在总体上分辨不出更细的差别；下面四个场景里这把尺子是准的。</p></div></div>',
          '<div class="bar"><button id="playall">全部播放</button><button id="pauseall">全部暂停</button><button id="restart">回到开头</button><span class="sp">速度</span>',
          '<button data-rate="0.25">0.25×</button><button data-rate="0.5">0.5×</button><button data-rate="1">1×</button></div>']
    seen = []
    for i, v in enumerate(z['videos']):
        sc = v['scene']; shutil.copyfile('%s/%s' % (vd, v['file']), '%s/%s' % (sp, v['file']))
        if sc not in seen:
            seen.append(sc); L.append('<h2>%s</h2>' % html.escape(SCENE.get(sc, sc)))
        k = sum(1 for u in z['videos'][:i] if u['scene'] == sc) + 1; vid = 'v%d' % i; best = max(a['psnr'] for a in v['arms'])
        L.append('<section class="card"><header><h3>%s · 片段 %d</h3><span class="stem">%s</span></header>' % (html.escape(SCENE.get(sc, sc)), k, html.escape(v['stem'])))
        L.append('<video id="%s" src="%s" controls loop muted playsinline preload="metadata"></video>' % (vid, html.escape(v['file'])))
        L.append('<div style="display:flex;gap:8px;margin:10px 0 4px"><button data-v="%s" data-step="-1">◀ 上一帧</button><button data-v="%s" data-step="1">下一帧 ▶</button></div>' % (vid, vid))
        if v['stem'] in NOTE: L.append('<p class="note">%s</p>' % html.escape(NOTE[v['stem']]))
        L.append('<div class="tw"><table><tr><th>版本</th><th class="n">PSNR</th><th class="n">物体位置误差（token）</th></tr>')
        L.append('<tr><td>%s</td><td class="n">—</td><td class="n">%s（测量下限）</td></tr>' % (PANEL[0], f(v['real_obj_ade'])))
        for a, nm in zip(v['arms'], PANEL[1:]):
            L.append('<tr><td>%s</td><td class="n">%s</td><td class="n">%s</td></tr>' % (nm, ('<span class="best">%s</span>' % f(a['psnr'])) if a['psnr'] == best else f(a['psnr']), f(a['obj_ade'])))
        L.append('</table></div></section>')
    L += ['<p class="foot">每个场景取真实运动量最大的 2 段测试片段（塔倒塌在测试集里只有 2 段）。视频为 1344 × 768、24 fps、107 帧；画面左上角是版本名，右上角是帧号，带 (given) 的是给定的上下文帧。PSNR 只在生成的 90 帧上计算。</p>',
          '</div><script>%s</script></body></html>' % JS]
    open(sp + '/index.html', 'w').write('\n'.join(L))
    open(sp + '/README.md', 'w').write('---\ntitle: LPD-DiT video comparison\nemoji: 🎱\ncolorFrom: gray\ncolorTo: red\nsdk: static\npinned: false\n---\n\nSide-by-side videos: real / no state / true state + bridge LoRA / predicted state + bridge LoRA (MiniMax H3 continuing NVIDIA physics clips).\n')
    print('PAGE_DONE', sp, sorted(os.listdir(sp)))


if __name__ == '__main__': main()
