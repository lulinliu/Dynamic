"""Align fixed length windows to audited event onsets without reading labels at inference."""
import argparse
import csv
import os
from pathlib import Path

from extract_abc import KEYS, manifest


def make_windows(inputs, output, offset=6, paired=False):
    if offset <= 0:
        raise ValueError("positive offset required")
    with inputs.open(encoding="utf-8-sig", newline="") as f:
        source = list(csv.DictReader(f))
    if not source or len(set(r["id"] for r in source)) != len(source):
        raise ValueError("empty or repeated source id")
    rows, audit, groups = [], [], {}
    for r in source:
        for key in ("event", "rig"):
            if groups.setdefault((key, r[key]), r["split"]) != r["split"]:
                raise ValueError(key + " overlaps train/test")
        low, high, n = (int(r[k]) for k in ("onset_lo", "onset_hi", "frames"))
        if not 0 <= low <= high < n:
            raise ValueError(f'{r["id"]} onset outside recording')
        # The middle is for the near diagnostic only. Pre must end strictly before
        # the earliest possible onset. Post follows the latest possible onset.
        ends = {"pre": low - offset, "near": (low + high) // 2, "post": high + offset}
        valid = {phase: (16 <= end and end + 90 < n) for phase, end in ends.items()}
        for phase, end in ends.items():
            reason = ("insufficient_history" if end < 16 else
                      "insufficient_future" if end + 90 >= n else
                      "incomplete_triplet" if paired and not all(valid.values()) else "kept")
            new_id = r["id"] + "_" + phase
            audit.append([new_id, r["event"], r["view"], phase, low, high, end, end+90, reason])
            if reason == "kept":
                path = os.path.relpath(inputs.parent / r["path"], output.parent)
                row = {k: r[k] for k in KEYS if k != "phase"}
                rows.append(dict(row, id=new_id, phase=phase, start=end - 16, path=path,
                                 fps=r["fps"], sha256=r.get("sha256", "")))
    report = output.with_suffix(".audit.csv")
    if report.exists() or output.exists():
        raise FileExistsError("choose new output and audit paths")
    with report.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id","event","view","phase","onset_lo","onset_hi","prefix_end","target_end","status"])
        w.writerows(audit)
    if not rows:
        raise ValueError(f"no eligible windows, see {report}")
    with output.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[*KEYS, "path", "start", "fps", "sha256"])
        w.writeheader()
        w.writerows(rows)
    return manifest(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--offset", type=int, default=6)
    p.add_argument("--paired", action="store_true", help="only complete pre/near/post triplets")
    a = p.parse_args()
    rows = make_windows(a.source, a.output, a.offset, a.paired)
    for split in ("train", "test"):
        for phase in ("pre", "near", "post"):
            subset = [r for r in rows if r["split"] == split and r["phase"] == phase]
            print(split, phase, "rows", len(subset), "events", len({r["event"] for r in subset}))
