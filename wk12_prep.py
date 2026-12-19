"""
wk12_prep.py - turns the wk12 labelling into a pool of small work units.

The 24 shards of wk12_label.sh started hours apart, so the last ones would
finish a day after the first while freed cores sat idle. Every (game file,
shard) pair has its own label file and resumes on its own, so each pair is
a unit any worker can take (wk12_pool.sh). Run once, after the games are
finished and with no labelling running:

  - every snapshot data/wk12/snap/NAME_SHARD.pgn becomes a hard link to the
    finished data/wk12/NAME.pgn (the snapshots were prefixes of it, so game
    numbering and label_all's resume are unchanged, and no space is used);
  - units already labelled to their last game get labels/NAME_SHARD.complete;
  - data/wk12/units.txt lists the rest, most games left first, so the
    longest units start first and the tail stays short.
"""

import glob
import os

import numpy as np

from label_all import LABEL

SHARDS = 24
units = []
for pgn in sorted(glob.glob("data/wk12/*.pgn")):
    name = os.path.basename(pgn)[:-4]
    with open(pgn) as f:
        games = sum(line.startswith("[Event ") for line in f)
    for shard in range(SHARDS):
        snap = f"data/wk12/snap/{name}_{shard}.pgn"
        if os.path.exists(snap):
            os.remove(snap)
        os.link(pgn, snap)
        total = len(range(shard, games, SHARDS))
        out = f"data/wk12/labels/{name}_{shard}.bin"
        done = 0
        if os.path.exists(out) and os.path.getsize(out) >= LABEL.itemsize:
            n = os.path.getsize(out) // LABEL.itemsize
            last = int(np.fromfile(out, dtype=LABEL, count=n)["game"][-1])
            done = last + 1
        if done >= total:
            open(out[:-4] + ".complete", "w").close()
        else:
            units.append((total - done, f"{name}_{shard}"))

units.sort(reverse=True)
with open("data/wk12/units.txt", "w") as f:
    f.writelines(f"{unit}\n" for _, unit in units)
print(f"{len(units)} units left, {sum(n for n, _ in units):,} games; "
      f"largest {units[0][0] if units else 0} games")
