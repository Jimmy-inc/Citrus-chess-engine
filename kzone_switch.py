"""
kzone_switch.py - how often each bucket router switches heads in real play (Dec 8).
The search compares sibling moves' values; when siblings are routed to different
heads, part of the difference it sees is the heads' disagreement, not the moves.

For positions sampled from match PGNs it reports, per router:
  split     share of positions whose legal moves lead to positions in more than
            one bucket
  minority  mean share of a position's moves whose result is outside the
            majority bucket
  change    share of consecutive same-side positions (ply t -> t+2) in
            different buckets
Edges: pieces 10 / 20; kzone and random at the 1/3 and 2/3 quantiles of the
first 200k yardstick positions (close to the training sample's).
    python kzone_switch.py data/citrus_vs_lc0_s1.pgn data/citrus_vs_lc0_s2.pgn
"""
import random
import sys

import chess
import chess.pgn
import numpy as np
import torch

import kzone
from encoding_v2 import encode_board
from train_v2 import EVAL_RECORD, expand

ROUTERS = [("pieces", 5), ("kzone", 3), ("kzone", 5), ("kzone", 7),
           ("attack", 3), ("attack", 5), ("attack", 7), ("random", 5)]


def planes(boards):
    return torch.cat([encode_board(b).float() for b in boards])


def main():
    random.seed(1)
    yard = np.array(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r"))
    xy = torch.from_numpy(expand(yard, 400.0)[0]).float()
    edges = {}
    for r, n in ROUTERS:
        if r == "pieces":
            edges[(r, n)] = torch.tensor([10.0, 20.0])
        else:
            edges[(r, n)] = torch.quantile(kzone.score(xy, r, n), torch.tensor([1 / 3, 2 / 3]))
    games = []
    for path in sys.argv[1:]:
        with open(path) as f:
            while (g := chess.pgn.read_game(f)) is not None:
                games.append(list(g.mainline()))
    stats = {k: [0, 0.0, 0, 0, 0] for k in ROUTERS}       # split, minority, positions, changes, pairs
    n_pos = 0
    for nodes in games:
        boards = [n.board() for n in nodes]
        seq = planes(boards)
        for k in ROUTERS:
            b = kzone.bucket(kzone.score(seq, *k), edges[k])
            stats[k][3] += int((b[2:] != b[:-2]).sum())
            stats[k][4] += max(0, len(b) - 2)
        for bd in boards[::6]:
            if bd.is_game_over():
                continue
            kids = []
            for mv in bd.legal_moves:
                c = bd.copy(stack=False)
                c.push(mv)
                kids.append(c)
            xk = planes(kids)
            n_pos += 1
            for k in ROUTERS:
                b = kzone.bucket(kzone.score(xk, *k), edges[k])
                cnt = torch.bincount(b, minlength=3)
                stats[k][0] += int((cnt > 0).sum() > 1)
                stats[k][1] += 1 - cnt.max().item() / len(b)
                stats[k][2] += 1
    print(f"{len(games)} games, {n_pos} positions with all their moves")
    print(f"  {'router':12s} {'edges':>17s} {'split':>8s} {'minority':>9s} {'change t->t+2':>14s}")
    for k in ROUTERS:
        s = stats[k]
        name = f"{k[0]}" + (f" n={k[1]}" if k[0] in ("kzone", "attack") else "")
        e = edges[k]
        print(f"  {name:12s} {e[0]:8.3f}/{e[1]:8.3f} {s[0] / s[2]:8.1%} {s[1] / s[2]:9.1%} {s[3] / max(1, s[4]):14.1%}")


if __name__ == "__main__":
    main()
