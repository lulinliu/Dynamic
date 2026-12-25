#!/usr/bin/env python3
"""dw016_wisa/dw016_screen.py -- session 3 (2026-12-24): person / face screen for dw016_first (runs in the piq_scorer_par20 env: OpenCV 4.13 ships the
Haar cascades; h3probe's OpenCV 5 does not). Same detectors and parameters as mix21_resid_s3/viz21_screen.py: Haar frontal face (default + alt2), Haar
profile face (image and mirror), HOG default people detector (weight > 0.3), on each full-resolution sheet frame <dir>/<idx>_<frame>.jpg. Any detection
= hit. Usage: <dir> <list of idx> <out json>. CPU."""
import os, sys, json
import cv2
cv2.setNumThreads(1)
SHEET_FR = (0, 8, 16, 20, 25, 32, 45, 65, 85, 106)


def main(d, lf, of):
    cd = cv2.data.haarcascades; F = [cv2.CascadeClassifier(cd + n) for n in ('haarcascade_frontalface_default.xml', 'haarcascade_frontalface_alt2.xml')]
    P = cv2.CascadeClassifier(cd + 'haarcascade_profileface.xml'); assert all(not c.empty() for c in F + [P])
    hog = cv2.HOGDescriptor(); hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector()); out = {}
    for i in [l.strip() for l in open(lf) if l.strip()]:
        hits = []; n = 0
        for k in SHEET_FR:
            im = cv2.imread(os.path.join(d, '%s_%03d.jpg' % (i, k))); assert im is not None, (i, k); n += 1
            g = cv2.equalizeHist(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
            nf = sum(len(c.detectMultiScale(g, 1.1, 4, minSize=(20, 20))) for c in F)
            npf = len(P.detectMultiScale(g, 1.1, 4, minSize=(20, 20))) + len(P.detectMultiScale(cv2.flip(g, 1), 1.1, 4, minSize=(20, 20)))
            r, w = hog.detectMultiScale(im, winStride=(8, 8), padding=(8, 8), scale=1.05); nh = int(sum(1 for x in (list(w) if len(w) else []) if float(x) > 0.3))
            if nf or npf or nh: hits.append(dict(frame=k, face=int(nf), profile=int(npf), person=nh))
        out[str(int(i))] = dict(frames=n, hits=hits)
    json.dump(out, open(of, 'w'), indent=1, sort_keys=True)
    print('DW016_SCREEN_DONE', json.dumps(dict(clips=len(out), hit=sum(1 for v in out.values() if v['hits']), cv2=cv2.__version__)), flush=True); return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3]))
