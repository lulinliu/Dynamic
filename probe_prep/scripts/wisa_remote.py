#!/usr/bin/env python3
"""wisa_remote.py index | fetch LIST -- WISA-80K videos without downloading the 128 x ~3.5 GB zips.
The videos are only in the HF revision dddbd568 of qihoo360/WISA-80K (data/videos/<i>.zip; the current main has the annotation json only).
A zip is read through HTTP range requests (RangeFile): zipfile reads the end record and the central directory (a few hundred KB per zip),
and a member is read from its own byte range.
  index        -> data/wisa/zip_index.tsv: video_name, zip, compressed size, file size (all 128 central directories)
  fetch LIST   -> data/wisa/raw/<video_name> for the names in LIST (one per line), grouped by zip; skips files already present"""
import io, os, sys, csv, time, zipfile, urllib.request, concurrent.futures as cf
REV = 'dddbd5683581c2ebf0b463e2b1c3342b2094bfb3'
URL = 'https://huggingface.co/datasets/qihoo360/WISA-80K/resolve/%s/data/videos/%%d.zip' % REV
OUT = '/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/data/wisa'; NZIP = 128
RAW = os.environ.get('WISA_RAW', OUT + '/raw')   # fetch target (another set: data/wisa/x2/raw); the zip index stays data/wisa/zip_index.tsv


class RangeFile(io.RawIOBase):
    def __init__(self, url, block=1 << 20):
        self.url, self.pos, self.block, self.cache = url, 0, block, {}
        for k in range(5):
            try:
                r = urllib.request.urlopen(urllib.request.Request(url, headers={'Range': 'bytes=0-0'}), timeout=120)
                self.size = int(r.headers['Content-Range'].split('/')[-1]); self.url = r.geturl(); return   # keep the resolved CDN url
            except Exception as e:
                err = e; time.sleep(5 * (k + 1))
        raise err
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off; return self.pos
    def _get(self, a, b):
        for k in range(6):
            try:
                return urllib.request.urlopen(urllib.request.Request(self.url, headers={'Range': 'bytes=%d-%d' % (a, b)}), timeout=300).read()
            except Exception as e:
                err = e; time.sleep(5 * (k + 1))
        raise err
    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0: return b''
        if n > 4 * self.block: d = self._get(self.pos, self.pos + n - 1); self.pos += n; return d
        out = b''
        while n > 0:
            bi = self.pos // self.block
            if bi not in self.cache:
                if len(self.cache) > 64: self.cache.clear()
                self.cache[bi] = self._get(bi * self.block, min(self.size, (bi + 1) * self.block) - 1)
            blk = self.cache[bi]; o = self.pos - bi * self.block; d = blk[o:o + n]; out += d; self.pos += len(d); n -= len(d)
        return out
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


def index_one(i):
    zf = zipfile.ZipFile(RangeFile(URL % i))
    return [(os.path.basename(z.filename), i, z.compress_size, z.file_size) for z in zf.infolist() if not z.is_dir()]


def main():
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == 'index':
        rows = []
        with cf.ThreadPoolExecutor(8) as ex:
            for r in ex.map(index_one, range(NZIP)): rows += r
        with open(OUT + '/zip_index.tsv', 'w') as f:
            f.write('video_name\tzip\tcompress_size\tfile_size\n'); f.writelines('%s\t%d\t%d\t%d\n' % r for r in rows)
        print('WISA_INDEX', len(rows), 'members in', NZIP, 'zips', flush=True)
    elif sys.argv[1] == 'fetch':
        want = [l.strip() for l in open(sys.argv[2]) if l.strip()]; idx = {r['video_name']: int(r['zip']) for r in csv.DictReader(open(OUT + '/zip_index.tsv'), delimiter='\t')}
        os.makedirs(RAW, exist_ok=True); byzip = {}
        for w in want:
            if not os.path.exists('%s/%s' % (RAW, w)): byzip.setdefault(idx[w], []).append(w)
        def one(i):
            zf = zipfile.ZipFile(RangeFile(URL % i)); names = {os.path.basename(z.filename): z.filename for z in zf.infolist()}; n = 0
            for w in byzip[i]:
                d = zf.read(names[w]); tmp = '%s/.%s.part' % (RAW, w); open(tmp, 'wb').write(d); os.replace(tmp, '%s/%s' % (RAW, w)); n += 1
            return i, n
        with cf.ThreadPoolExecutor(8) as ex:
            for i, n in ex.map(one, sorted(byzip)): print('zip', i, 'fetched', n, flush=True)
        print('WISA_FETCH_DONE', sum(len(v) for v in byzip.values()), flush=True)


if __name__ == '__main__':
    main()
