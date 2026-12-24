#!/usr/bin/env python3
"""montage.py OUT ARM[,ARM...] CELL[,CELL...] [FRAMES] -- stills from the sheet.mp4 of several sampling arms (runs/lpd-s1/<arm>/sheet.mp4, 8 cells
of 'real | generated', see sample.write_sheet) side by side: one PNG per cell, rows = real + one per arm, columns = the frames. CPU job."""
import os, sys
import numpy as np, cv2, av
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))); S1 = os.environ.get('LPD_S1', DW + '/runs/lpd-s1'); h, w = 192, 336
out, arms, cells = sys.argv[1], sys.argv[2].split(','), [int(c) for c in sys.argv[3].split(',')]
frames = [int(f) for f in (sys.argv[4] if len(sys.argv) > 4 else '16,30,50,70,90,106').split(',')]


def stills(arm):
    c = av.open('%s/%s/sheet.mp4' % (S1, arm)); got = {}
    for t, fr in enumerate(c.decode(video=0)):
        if t in frames: got[t] = fr.to_ndarray(format='rgb24')
    c.close(); assert sorted(got) == sorted(frames), (arm, sorted(got)); return got


os.makedirs(out, exist_ok=True); S = {a: stills(a) for a in arms}
for j in cells:
    y0, x0 = (j // 2) * h, (j % 2) * 2 * w; rows = []
    for lab, arm, off in [('real', arms[0], 0)] + [(a, a, w) for a in arms]:
        tiles = []
        for t in frames:
            im = S[arm][t][y0:y0 + h, x0 + off:x0 + off + w].copy(); cv2.putText(im, '%s  f%d' % (lab, t), (4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 60, 60), 1, cv2.LINE_AA); tiles.append(im)
        rows.append(np.concatenate(tiles, 1))
    im = np.concatenate(rows, 0); p = '%s/cell%d.png' % (out, j); assert cv2.imwrite(p, im[..., ::-1]); print(p, im.shape, flush=True)
