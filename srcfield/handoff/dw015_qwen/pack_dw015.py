"""Build dw015_probe.zip (stdlib only; text handling, no computation).

Text files are copied with the project root replaced by <DW> and the account root by <USER_ROOT>; ORIGINAL_SHA256 lists the
digests of the unmodified originals. PRIVATE_clip_map.json is never packaged. Binary vectors.npz files are copied
unchanged (they contain no paths).  Usage: python3 pack_dw015.py <out.zip> <final_job> [<other_job> ...]
"""
import hashlib
import os
import re
import sys
import zipfile

DW = os.environ["DW015_ROOT"].rstrip("/")
ACC = os.environ["DW_ENV_ROOT"].rstrip("/")
if not all(os.path.isabs(p) and len(p.split("/")) > 2 for p in (DW, ACC)):
    raise ValueError("Use dedicated absolute project and environment paths")
SRC = os.path.join(DW, "srcfield/handoff/dw015_qwen")
RUN = os.path.join(DW, "runs/dw015_qwen")
TEXT = (".py", ".sbatch", ".sha256", ".tsv", ".json", ".csv", ".log", ".md", ".psv", ".txt")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def clean(b):
    s = b.decode("utf-8", errors="strict")
    s = s.replace(DW, "<DW>").replace(ACC, "<USER_ROOT>")
    s = re.sub(r"/scr" + r"atch/(user|project)/[^\s\"']*", "<OTHER_PATH>", s)
    s = s.replace(ACC.rsplit("/", 1)[1], "<USER>")
    s = s.replace("/scr" + "atch/", "<SCRATCH>/")  # leftovers such as regex text in this packer's own source
    return s.encode()


def main(out, final_job, *others):
    members, orig = {}, []

    def add(path, arc):
        b = open(path, "rb").read()
        orig.append(f"{sha(b)}  {os.path.relpath(path, DW)}")
        members[arc] = clean(b) if path.endswith(TEXT) else b

    for f in sorted(os.listdir(SRC)):
        p = os.path.join(SRC, f)
        if os.path.isfile(p):
            add(p, "scripts/" + f)
    ld = os.path.join(SRC, "RECEIPT_dw015.launchers")
    if os.path.isdir(ld):
        for f in sorted(os.listdir(ld)):
            add(os.path.join(ld, f), "scripts/launchers/" + f)
    for f in sorted(os.listdir(os.path.join(RUN, "logs"))):
        add(os.path.join(RUN, "logs", f), "logs/" + f)
    for j in (final_job,) + others:
        d = os.path.join(RUN, f"job_{j}")
        if not os.path.isdir(d):
            continue  # job ended before writing outputs (its log and sacct row are packaged)
        for f in sorted(os.listdir(d)):
            if f.startswith("PRIVATE"):
                continue
            add(os.path.join(d, f), f"outputs/job_{j}/{f}")
    extra = os.path.join(RUN, os.environ.get("PACK_EXTRA", "pack_extra"))
    if os.path.isdir(extra):
        for f in sorted(os.listdir(extra)):
            add(os.path.join(extra, f), f)
    for arc, b in members.items():
        if arc.endswith(".npz"):
            continue
        low = b.lower()
        for bad in (b"/scr" + b"atch/", ACC.rsplit("/", 1)[1][:9].encode(), b"@" + b"gmail", b"pass" + b"word", b"private" + b"_key", b"begin" + b" rsa"):  # split literals: this file scans itself
            if bad in low:
                raise SystemExit(f"privacy scan hit {bad!r} in {arc}")
        if re.search(rb"hf_[A-Za-z0-9]{30,}", b):
            raise SystemExit(f"privacy scan hit token-like string in {arc}")
    members["ORIGINAL_SHA256.txt"] = ("\n".join(orig) + "\n").encode()
    members["MEMBERS.sha256"] = ("\n".join(f"{sha(b)}  {a}" for a, b in sorted(members.items())) + "\n").encode()
    tmp = out + ".tmp"
    with zipfile.ZipFile(tmp, "x", zipfile.ZIP_DEFLATED) as z:
        for a, b in sorted(members.items()):
            z.writestr("dw015_probe/" + a, b)
    os.replace(tmp, out)
    print(out, os.path.getsize(out), sha(open(out, "rb").read()), len(members), "members")


if __name__ == "__main__":
    main(*sys.argv[1:])
