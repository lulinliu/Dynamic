"""Run offline with python -m unittest test_windows."""
import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from extract_abc import frames, manifest
from make_windows import make_windows


class Windows(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d = Path(temp.name)
        self.source = self.d / "sources.csv"
        self.out = self.d / "test.csv"
        self.clip = np.broadcast_to(np.arange(128, dtype=np.uint8)[:, None, None, None],
                                    (128, 16, 32, 3)).copy()
        np.save(self.d / "clip.npy", self.clip)
        self.write()

    def write(self, rows=None):
        with self.source.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow("id,event,rig,view,split,category,path,fps,frames,onset_lo,onset_hi".split(","))
            w.writerows(rows or [["s","e","r","a","train","hit","clip.npy",24,128,24,25]])

    def test_rgb_boundaries(self):
        rows = make_windows(self.source, self.out, paired=True)
        self.assertEqual([r["phase"] for r in rows], ["pre","near","post"])
        for row, end in zip(rows, (18, 24, 31)):
            x, y = frames(row)
            self.assertEqual(x[:, 0, 0, 0].tolist(), list(range(end-16, end+1)))
            self.assertEqual(y[:, 0, 0, 0].tolist(), list(range(end+1, end+91)))
            self.assertFalse(np.shares_memory(x, y))
        self.assertNotIn("onset_lo", manifest(self.out)[0])

    def test_no_padding(self):
        self.write([["s","e","r","a","train","hit","clip.npy",24,107,22,22]])
        rows = make_windows(self.source, self.out)
        self.assertEqual([r["phase"] for r in rows], ["pre"])
        with self.assertRaisesRegex(ValueError, "no eligible"):
            make_windows(self.source, self.d / "empty.csv", paired=True)
        audit = (self.d / "empty.audit.csv").read_text()
        self.assertEqual(audit.count("insufficient_future"), 2)
        self.assertIn("incomplete_triplet", audit)

    def test_group_isolation(self):
        for event, rig in [("e","other"),("other","r")]:
            self.write([["s","e","r","a","train","hit","clip.npy",24,128,24,25],
                        ["z",event,rig,"b","test","hit","clip.npy",24,128,24,25]])
            with self.assertRaisesRegex(ValueError, "overlaps"):
                make_windows(self.source, self.out)

    def test_video_decoder(self):
        target = self.d / "clip.avi"
        writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"MJPG"), 24, (32,16))
        self.assertTrue(writer.isOpened())
        for f in self.clip:
            writer.write(f)
        writer.release()
        row = dict(path=target, start=4, fps=24, id="decoder")
        x, y = frames(row)
        self.assertEqual((len(x),len(y)), (17,90))
        self.assertAlmostEqual(x[-1].mean(), 20, delta=1)
        self.assertAlmostEqual(y[0].mean(), 21, delta=1)
        self.assertAlmostEqual(y[-1].mean(), 110, delta=1)
        with self.assertRaisesRegex(ValueError, "fps"):
            frames(dict(row, fps=30))


if __name__ == "__main__":
    unittest.main()
