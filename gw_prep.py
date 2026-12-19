"""
gw_prep.py - the labelling of the gauntlet-engine games (data/gw/, from
gw_gen.sh) as a pool of work units for gw_pool.sh, as wk12_prep.py did for
wk12 but without snapshot copies: it runs after the games are finished, so
the workers label the game files themselves.

A unit is (game file, shard): label_all.py --shard S/24 takes every 24th
game of the file, and each unit has its own label file
(data/gw/labels/NAME_S.bin), which label_all resumes. Units already labelled
to their last game get NAME_S.complete; data/gw/units.txt lists the rest,
most games left first, so the longest start first and the tail stays short.
Run with no labelling running.
"""

import glob
import os

import numpy as np

from label_all import LABEL

SHARDS = 24
os.makedirs("data/gw/labels", exist_ok=True)
units = []
for pgn in sorted(glob.glob("data/gw/*.pgn")):
    name = os.path.basename(pgn)[:-4]
    with open(pgn) as f:
        games = sum(line.startswith("[Event ") for line in f)
    for shard in range(SHARDS):
        total = len(range(shard, games, SHARDS))
        out = f"data/gw/labels/{name}_{shard}.bin"
        done = 0
        if os.path.exists(out) and os.path.getsize(out) >= LABEL.itemsize:
            n = os.path.getsize(out) // LABEL.itemsize
            done = int(np.fromfile(out, dtype=LABEL, count=n)["game"][-1]) + 1
        if done >= total:
            open(out[:-4] + ".complete", "w").close()
        else:
            units.append((total - done, f"{name}_{shard}"))

units.sort(reverse=True)
with open("data/gw/units.txt", "w") as f:
    f.writelines(f"{unit}\n" for _, unit in units)
print(f"{len(glob.glob('data/gw/*.pgn'))} game files, {len(units)} units left, "
      f"{sum(n for n, _ in units):,} games; largest {units[0][0] if units else 0} games")
