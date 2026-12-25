#!/usr/bin/env python3
"""dw016_wisa/dw016_screen_r3.py -- session 3 (2026-12-24): face boxes for MASKING in the dw016 r3 sheets (piq_scorer_par20 env: OpenCV 4.13 with the
Haar cascades). Nothing is excluded here. Per sheet frame <dir>/<idx>_<frame>.jpg: Haar frontal face (default + alt2, union), Haar profile face (image and
mirror, mirrored boxes mapped back), all at scaleFactor 1.1, minNeighbors 4, minSize 20 px (same parameters as viz21_screen.py); the HOG default people
detector (weight > 0.3) is only counted. Output {idx: {boxes: {frame: [[x, y, w, h], ...]}, n_face_boxes, hog_person}}. Usage: <dir> <idx list> <out json>."""
import os, sys, json
import cv2
cv2.setNumThreads(1)
SHEET_FR = (0, 8, 16, 20, 25, 32, 45, 65, 85, 106)


def main(d, lf, of):
    cd = cv2.data.haarcascades; F = [cv2.CascadeClassifier(cd + n) for n in ('haarcascade_frontalface_default.xml', 'haarcascade_frontalface_alt2.xml')]
    P = cv2.CascadeClassifier(cd + 'haarcascade_profileface.xml'); assert all(not c.empty() for c in F + [P])
    hog = cv2.HOGDescriptor(); hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector()); out = {}
    for i in [l.strip() for l in open(lf) if l.strip()]:
        boxes = {}; nh = 0
        for k in SHEET_FR:
            im = cv2.imread(os.path.join(d, '%s_%03d.jpg' % (i, k))); assert im is not None, (i, k); W = im.shape[1]
            g = cv2.equalizeHist(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)); bx = []
            for c in F: bx += [list(map(int, b)) for b in c.detectMultiScale(g, 1.1, 4, minSize=(20, 20))]
            bx += [list(map(int, b)) for b in P.detectMultiScale(g, 1.1, 4, minSize=(20, 20))]
            bx += [[W - int(x) - int(w), int(y), int(w), int(h)] for (x, y, w, h) in P.detectMultiScale(cv2.flip(g, 1), 1.1, 4, minSize=(20, 20))]
            if bx: boxes[str(k)] = bx
            r, w = hog.detectMultiScale(im, winStride=(8, 8), padding=(8, 8), scale=1.05); nh += int(sum(1 for x in (list(w) if len(w) else []) if float(x) > 0.3))
        out[str(int(i))] = dict(boxes=boxes, n_face_boxes=sum(len(v) for v in boxes.values()), hog_person=nh)
    json.dump(out, open(of, 'w'), sort_keys=True)
    print('DW016_SCREEN_R3_DONE', json.dumps(dict(clips=len(out), with_face_boxes=sum(1 for v in out.values() if v['n_face_boxes']), cv2=cv2.__version__)), flush=True); return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3]))
