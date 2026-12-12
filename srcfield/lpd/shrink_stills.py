#!/usr/bin/env python3
"""shrink_stills.py SRC DST [WIDTH] -- the annotated seed stills of eval_gt's dump (runs/lpd-evalgt/_sd30/sd-{base,true}-*/<scene>_<clip>.jpg, 6720 px wide) that exist
for BOTH arms, downscaled to WIDTH px for the report page -> DST/{base,true}__<file>.jpg + index.json. CPU, seconds."""
import os, sys, glob, json, cv2
src, dst, w = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2240
os.makedirs(dst, exist_ok=True); out = []
for d in sorted(glob.glob(src + '/sd-base-*')):
    t = d.replace('sd-base-', 'sd-true-')
    for f in sorted(glob.glob(d + '/*.jpg')):
        g = t + '/' + os.path.basename(f)
        if not os.path.exists(g): continue
        for arm, p in (('base', f), ('true', g)):
            im = cv2.imread(p); h = round(im.shape[0] * w / im.shape[1]); cv2.imwrite('%s/%s__%s' % (dst, arm, os.path.basename(f)), cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 82])
        out.append(os.path.basename(f))
json.dump(out, open(dst + '/index.json', 'w')); print('SHRINK_DONE', len(out), 'pairs ->', dst)
