"""
train_nnue.py - train a small NNUE evaluation, (768 -> H) x 2 -> 1, on
Stockfish eval records (fishtest).

The network

  inputs   768 one-hot features per point of view: 2 colours (mine,
           theirs) x 6 piece types x 64 squares. Each side sees the board
           from its own end (squares flipped vertically for Black), so the
           first layer is one weight matrix used twice
  layer 1  the "feature transformer": the sum of the weight rows of the
           pieces on the board, plus a bias - an accumulator of H numbers per
           side. This is the layer an engine updates incrementally: a quiet
           move changes two rows, a capture three
  SCReLU   clamp to 0..1, then square
  output   [side to move's accumulator, other side's] -> 1 number y. The eval
           in centipawns is y * K; sigmoid(y) is the expected score

The target is an expected score: (1 - wdl) * sigmoid(cp / K) + wdl * result,
where result is the game's outcome (1, 0.5, 0) from the side to move. The
loss is the squared difference from sigmoid(y).

Data handling

  quiet only   positions where the side to move is in check, or where
               Stockfish's move was a capture or promotion, are dropped. An
               alpha-beta engine only calls the evaluation in quiet positions
               (quiescence search resolves captures first), and a static eval
               cannot see a capture's outcome anyway
  scale fix    each fishtest test's evals are multiplied by pooled / ratio
               from data/scale_drift.json (scale_drift.py), putting all ~105
               tests on one scale. Mates (+-3000) are left alone. --no-scale-fix
               turns it off
  in memory    all kept records are loaded into RAM (about 70 bytes each)
               and batches are drawn at random; reading at random from the
               network file system would be far too slow at this speed
  held out     the last 1% (at most 200,000) of the last file, the same
               positions train_v2.py holds out, so numbers line up with ft12
               and ft24

Validation reports, every --eval-every steps, the value error in the same
form as train_v2.py's (mean |tanh(cp_net / 400) - tanh(cp_sf / 400)| over
the first 10,240 positions) on the held-out fishtest positions and on the
Lichess yardstick (--val), plus the loss on the held-out positions.

Usage:
    python train_nnue.py --self-test --data data/fishtest/ft_b1_0.bin
    python train_nnue.py --data 'data/fishtest/ft_b*_?.bin' \\
        --val data/evals_d22_valtail.bin --out checkpoints/nnue256 --hidden 256

Options:
    --data        glob of record files, or a comma-separated list (kept in
                  order; the last file's tail is held out); .result files
                  beside them are needed only for --wdl          (required)
    --val         Lichess-style records for the yardstick            (optional)
    --out         checkpoint prefix                    (default checkpoints/nnue)
    --hidden      accumulator width H                              (default 256)
    --K           centipawns per unit of y                         (default 400)
    --wdl         weight of the game result in the target          (default 0.0)
    --batch       positions per step                             (default 16384)
    --steps       total steps                                   (default 300000)
    --lr          peak learning rate, AdamW                        (default 1e-3)
    --lr-min      end of the cosine decay                          (default 1e-5)
    --warmup      steps of linear warmup                          (default 1000)
    --eval-every  steps between validations                       (default 5000)
    --limit       load at most this many records per file, for tests
    --no-scale-fix
    --self-test   check the check/capture filters against python-chess and
                  the features against mirrored positions, then exit
"""

import glob
import json
import math
import os
import queue
import sys
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_v2 import EVAL_RECORD

MATE = 3000
VAL_POSITIONS = 200_000
YARDSTICK = 10_240          # train_v2.assess: 20 batches of 512
QA, QB = 255, 64            # quantisation planned for the engine
OUT_CLIP = 127 / QB         # output weights must fit int8 after x QB


def arg(name, default=None, cast=str):
    if name in sys.argv:
        return cast(sys.argv[sys.argv.index(name) + 1])
    return default


# ------------------------------------------------------------ attack tables
# Squares are python-chess's: 0 = a1, 7 = h1, 63 = h8. Index 64 is a padding
# square that is always empty.

def _on(f, r):
    return 0 <= f < 8 and 0 <= r < 8


def _table(offsets):
    t = np.full((64, 8), 64, dtype=np.int64)
    for s in range(64):
        f, r = s % 8, s // 8
        hits = [(f + df) + 8 * (r + dr) for df, dr in offsets if _on(f + df, r + dr)]
        t[s, :len(hits)] = hits
    return t


KNIGHT = _table([(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)])
KING = _table([(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)])
ORTHO = [(1, 0), (-1, 0), (0, 1), (0, -1)]
DIAG = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
RAYS = np.full((64, 8, 7), 64, dtype=np.int64)
for _s in range(64):
    for _d, (_df, _dr) in enumerate(ORTHO + DIAG):
        _f, _r = _s % 8, _s // 8
        for _k in range(7):
            _f, _r = _f + _df, _r + _dr
            if not _on(_f, _r):
                break
            RAYS[_s, _d, _k] = _f + 8 * _r
# PAWN_FROM[c, s]: squares where a pawn of colour c (0 white, 1 black) would
# attack s.
PAWN_FROM = np.full((2, 64, 2), 64, dtype=np.int64)
for _s in range(64):
    _f, _r = _s % 8, _s // 8
    for _c, _dr in ((0, -1), (1, 1)):       # a white pawn sits one rank below
        _hits = [(_f + _df) + 8 * (_r + _dr) for _df in (-1, 1) if _on(_f + _df, _r + _dr)]
        PAWN_FROM[_c, _s, :len(_hits)] = _hits


def in_check(pieces, stm):
    """Is the side to move in check? pieces (n, 64) int8, stm (n,) 1 = White."""
    n = len(pieces)
    rows = np.arange(n)
    P = np.concatenate([pieces, np.zeros((n, 1), dtype=pieces.dtype)], axis=1)
    white = stm == 1
    king = np.argmax(P == np.where(white, 6, 12)[:, None], axis=1)
    en = np.where(white, 6, 0)[:, None]          # enemy codes are 1..6 + en
    check = (P[rows[:, None], KNIGHT[king]] == 2 + en).any(1)
    check |= (P[rows[:, None], KING[king]] == 6 + en).any(1)
    check |= (P[rows[:, None], PAWN_FROM[white.astype(np.int64), king]] == 1 + en).any(1)
    for d in range(8):
        vals = P[rows[:, None], RAYS[king, d]]
        first = vals[rows, np.argmax(vals != 0, axis=1)]
        slider = 4 if d < 4 else 3                # rook for lines, bishop for diagonals
        check |= (first == slider + en[:, 0]) | (first == 5 + en[:, 0])
    return check


def noisy_move(r):
    """Was the stored move a capture (en passant included) or a promotion?"""
    rows = np.arange(len(r))
    frm, to = r["from_sq"].astype(np.int64), r["to_sq"].astype(np.int64)
    target = r["pieces"][rows, to]
    mover = r["pieces"][rows, frm]
    white = r["stm"] == 1
    enemy = np.where(white, target >= 7, (target >= 1) & (target <= 6))
    pawn = (mover == 1) | (mover == 7)
    en_passant = pawn & (frm % 8 != to % 8) & (target == 0)
    return enemy | en_passant | (r["promo"] != 0)


# ------------------------------------------------------------------- data

def test_factors(path, n, drift):
    """Per-record scale factor pooled / ratio for one fishtest file."""
    from scale_drift import tests_of
    fac = np.ones(n, dtype=np.float32)
    by_test = {t["test"]: t["ratio"] for t in drift["tests"]}
    for tid, _, lo, hi in tests_of(path, "logs", "data/fishtest/lists"):
        ratio = by_test.get(tid)
        if ratio and np.isfinite(ratio):
            fac[lo:min(hi, n)] = drift["pooled"] / ratio
    return fac


def has_results(path):
    return os.path.exists(path[:-4] + ".result")


def load(paths, scale_fix, limit=0, chunk=1_000_000):
    sizes = [len(np.memmap(p, dtype=EVAL_RECORD, mode="r")) for p in paths]
    n_val = min(VAL_POSITIONS, sizes[-1] // 100)
    total = sum(min(s, limit) if limit else s for s in sizes)
    pieces = np.empty((total, 64), dtype=np.int8)
    stm = np.empty(total, dtype=np.int8)
    cp = np.empty(total, dtype=np.int16)
    res = np.empty(total, dtype=np.int8)
    drift = json.load(open("data/scale_drift.json")) if scale_fix else None
    k = seen = dropped_check = dropped_noisy = 0
    t0 = time.time()
    for i, (path, size) in enumerate(zip(paths, sizes)):
        recs = np.memmap(path, dtype=EVAL_RECORD, mode="r")
        # Lichess evals have no game results: zeros stand in (main() refuses
        # --wdl without them), and only fishtest tests get a scale factor.
        results = (np.memmap(path[:-4] + ".result", dtype=np.int8, mode="r")
                   if has_results(path) else np.zeros(size, dtype=np.int8))
        n = size - n_val if i == len(paths) - 1 else size
        if limit:
            n = min(n, limit)
        fix = scale_fix and "fishtest" in path
        fac = test_factors(path, size, drift)[:n] if fix else None
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            r = np.array(recs[s:e])
            check = in_check(r["pieces"], r["stm"])
            noisy = noisy_move(r) & ~check
            keep = ~check & ~noisy
            c = r["cp"].astype(np.float32)
            if fix:
                plain = np.abs(c) < MATE
                c[plain] = np.clip(np.round(c[plain] * fac[s:e][plain]), -MATE + 1, MATE - 1)
            m = int(keep.sum())
            pieces[k:k + m] = r["pieces"][keep]
            stm[k:k + m] = r["stm"][keep]
            cp[k:k + m] = c[keep]
            res[k:k + m] = np.asarray(results[s:e])[keep]
            k += m
            seen += e - s
            dropped_check += int(check.sum())
            dropped_noisy += int(noisy.sum())
        print(f"  loaded {os.path.basename(path)}: {k:,} kept of {seen:,} "
              f"({time.time() - t0:.0f}s)", flush=True)
    print(f"dropped: in check {dropped_check / seen:.1%}, capture or promotion "
          f"{dropped_noisy / seen:.1%}; kept {k:,}", flush=True)
    last = np.memmap(paths[-1], dtype=EVAL_RECORD, mode="r")
    return (pieces[:k], stm[:k], cp[:k], res[:k]), np.array(last[-n_val:])


# ---------------------------------------------------------------- network

def features(pieces, stm):
    """
    Feature indices for both points of view, (B, 64) each, 768 = empty.

    From a side's point of view a piece's index is
        (0 if it is that side's own piece else 1) * 384 + type * 64 + square,
    with the square flipped vertically (sq ^ 56) when that side is Black.
    """
    p = pieces.long()
    sq = torch.arange(64, device=p.device)
    empty = p == 0
    piece_white = p <= 6
    ptype = (p - 1) % 6
    white = (stm == 1)[:, None]
    us = (piece_white != white).long() * 384 + ptype * 64 + torch.where(white, sq, sq ^ 56)
    them = (piece_white == white).long() * 384 + ptype * 64 + torch.where(white, sq ^ 56, sq)
    return us.masked_fill(empty, 768), them.masked_fill(empty, 768)


class NNUE(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.hidden = hidden
        # Row 768 is the padding row for empty squares; it stays zero.
        self.ft = nn.Parameter(torch.randn(769, hidden) * 0.1)
        self.ft_bias = nn.Parameter(torch.zeros(hidden))
        self.out = nn.Linear(2 * hidden, 1)
        with torch.no_grad():
            self.ft[768].zero_()

    def forward(self, pieces, stm):
        us, them = features(pieces, stm)
        a = F.embedding_bag(us, self.ft, mode="sum", padding_idx=768) + self.ft_bias
        b = F.embedding_bag(them, self.ft, mode="sum", padding_idx=768) + self.ft_bias
        x = torch.cat([a, b], dim=1).clamp(0, 1).square()
        return self.out(x).squeeze(1)


# --------------------------------------------------------------- self-test

def mirror(r):
    """Colours swapped, board flipped, other side to move: the same position."""
    m = r.copy()
    p = r["pieces"].reshape(-1, 8, 8)[:, ::-1].reshape(-1, 64)
    m["pieces"] = np.where(p == 0, 0, np.where(p <= 6, p + 6, p - 6))
    m["stm"] = 1 - r["stm"]
    return m


def self_test(path, n=20000):
    import chess
    from mine_hard import board_of
    recs = np.array(np.memmap(path, dtype=EVAL_RECORD, mode="r")[:n])
    check, noisy = in_check(recs["pieces"], recs["stm"]), noisy_move(recs)
    bad_check = bad_noisy = 0
    for i, r in enumerate(recs):
        board = board_of(r)
        move = chess.Move(int(r["from_sq"]), int(r["to_sq"]), int(r["promo"]) or None)
        bad_check += check[i] != board.is_check()
        bad_noisy += noisy[i] != (board.is_capture(move) or move.promotion is not None)
    print(f"in check: {check.mean():.1%} of {n:,}, {bad_check} disagree with python-chess")
    print(f"capture or promotion: {noisy.mean():.1%}, {bad_noisy} disagree with python-chess")

    t = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    us, them = features(t(recs["pieces"]), t(recs["stm"]))
    mus, mthem = features(t(mirror(recs)["pieces"]), t(mirror(recs)["stm"]))
    same = lambda a, b: (a.sort(1).values == b.sort(1).values).all(1)
    # The mirrored position is the same game for the other colour, so each
    # side's view must be identical.
    ok_mirror = (same(us, mus) & same(them, mthem)).float().mean().item()
    # Passing the move swaps the two views.
    flipped = recs.copy()
    flipped["stm"] = 1 - recs["stm"]
    fus, fthem = features(t(flipped["pieces"]), t(flipped["stm"]))
    ok_swap = (same(us, fthem) & same(them, fus)).float().mean().item()
    counts = (us != 768).sum(1) == torch.from_numpy((recs["pieces"] != 0).sum(1))
    print(f"features: mirror-identical {ok_mirror:.2%}, views swap on a pass {ok_swap:.2%}, "
          f"one feature per piece {counts.float().mean().item():.2%}")
    net = NNUE(32)
    with torch.no_grad():
        y, my = net(t(recs["pieces"]), t(recs["stm"])), net(t(mirror(recs)["pieces"]), t(mirror(recs)["stm"]))
    print(f"net output on mirrored positions: max difference {float((y - my).abs().max()):.2e}")
    passed = (bad_check == 0 and bad_noisy == 0 and ok_mirror == 1 and ok_swap == 1
              and counts.all() and float((y - my).abs().max()) < 1e-4)
    print("PASS" if passed else "FAIL")
    sys.exit(0 if passed else 1)


# ------------------------------------------------------------------ train

@torch.no_grad()
def predict(model, pieces, stm, device, batch=65536):
    out = []
    for i in range(0, len(pieces), batch):
        out.append(model(torch.from_numpy(np.ascontiguousarray(pieces[i:i + batch])).to(device),
                         torch.from_numpy(np.ascontiguousarray(stm[i:i + batch])).to(device)).float().cpu())
    return torch.cat(out).numpy()


def value_error(y, cp_sf, K):
    return float(np.abs(np.tanh(y * K / 400) - np.tanh(cp_sf.astype(np.float32) / 400)).mean())


def _pin(t):
    return t.pin_memory() if torch.cuda.is_available() else t


def batches(data, batch, seed, out_queue):
    pieces, stm, cp, res = data
    rng = np.random.default_rng(seed)
    while True:
        idx = np.sort(rng.integers(0, len(pieces), batch))
        out_queue.put(tuple(_pin(torch.from_numpy(a[idx])) for a in (pieces, stm, cp, res)))


def main():
    data_path = arg("--data")
    if not data_path:
        print(__doc__)
        sys.exit(1)
    # A comma-separated list keeps its order (the last file's tail is held
    # out: data/evals_new.bin,data/evals_d22.bin holds out the Lichess
    # yardstick, as train_v2.py does); a glob is sorted.
    paths = (data_path.split(",") if "," in data_path
             else sorted(glob.glob(data_path)))
    if not paths or not all(os.path.exists(p) for p in paths):
        sys.exit(f"--data: no such file(s) in {data_path}")
    if "--self-test" in sys.argv:
        self_test(paths[0])
    out = arg("--out", "checkpoints/nnue")
    hidden = arg("--hidden", 256, int)
    K = arg("--K", 400.0, float)
    wdl = arg("--wdl", 0.0, float)
    batch = arg("--batch", 16384, int)
    steps = arg("--steps", 300000, int)
    lr = arg("--lr", 1e-3, float)
    lr_min = arg("--lr-min", 1e-5, float)
    warmup = arg("--warmup", 1000, int)
    eval_every = arg("--eval-every", 5000, int)
    limit = arg("--limit", 0, int)
    scale_fix = "--no-scale-fix" not in sys.argv
    if wdl > 0 and not all(has_results(p) for p in paths):
        sys.exit("--wdl needs a .result file beside every --data file "
                 "(Lichess evals have none)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"train_nnue: (768 -> {hidden}) x 2 -> 1, SCReLU | K {K:g} | wdl {wdl:g} | batch {batch} | "
          f"steps {steps:,} | lr {lr:g} cosine to {lr_min:g}, warmup {warmup} | "
          f"scale fix {'on (fishtest files)' if scale_fix else 'off'} | {device} | {len(paths)} files", flush=True)

    data, held = load(paths, scale_fix, limit)
    held_white = held["stm"]
    lichess = np.array(np.memmap(arg("--val"), dtype=EVAL_RECORD, mode="r")) if arg("--val") else None

    model = NNUE(hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    step, best = 0, float("inf")
    if os.path.exists(out + "_latest.pt"):
        blob = torch.load(out + "_latest.pt", map_location=device)
        model.load_state_dict(blob["model"])
        opt.load_state_dict(blob["opt"])
        step, best = blob["step"], blob["best"]
        print(f"resumed from {out}_latest.pt at step {step:,}", flush=True)

    def rate(s):
        if s < warmup:
            return lr * (s + 1) / warmup
        frac = (s - warmup) / max(1, steps - warmup)
        return lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * min(1.0, frac)))

    def save(path):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                    "best": best, "hidden": hidden, "K": K, "wdl": wdl,
                    "scale_fix": scale_fix, "args": sys.argv}, path)

    def validate():
        y = predict(model, held["pieces"], held_white, device)
        s = (1 - wdl) * torch.sigmoid(torch.from_numpy(held["cp"].astype(np.float32)) / K)
        loss = float(((torch.sigmoid(torch.from_numpy(y)) - s) ** 2).mean()) if wdl == 0 else float("nan")
        line = (f"    held-out: value error {value_error(y[:YARDSTICK], held['cp'][:YARDSTICK], K):.4f} "
                f"(all {len(y):,}: {value_error(y, held['cp'], K):.4f})")
        if wdl == 0:
            line += f"  loss {loss:.5f}"
        if lichess is not None:
            yl = predict(model, lichess["pieces"], lichess["stm"], device)
            line += (f"\n    Lichess yardstick: value error {value_error(yl[:YARDSTICK], lichess['cp'][:YARDSTICK], K):.4f} "
                     f"(all {len(yl):,}: {value_error(yl, lichess['cp'], K):.4f})")
        return value_error(y, held["cp"], K), line

    q = queue.Queue(maxsize=8)
    for w in range(3):
        threading.Thread(target=batches, args=(data, batch, step * 7 + w, q), daemon=True).start()

    t_log, seen, running = time.time(), 0, 0.0
    model.train()
    while step < steps:
        pieces, stm, cp, res = (a.to(device, non_blocking=True) for a in q.get())
        for g in opt.param_groups:
            g["lr"] = rate(step)
        target = (1 - wdl) * torch.sigmoid(cp.float() / K) + wdl * (res.float() + 1) / 2
        loss = ((torch.sigmoid(model(pieces, stm)) - target) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            model.ft[768].zero_()
            model.out.weight.clamp_(-OUT_CLIP, OUT_CLIP)
        step += 1
        seen += batch
        running += loss.item() if step % 100 == 0 else 0.0
        if step % 1000 == 0:
            dt = time.time() - t_log
            print(f"step {step:,} | loss {running / 10:.5f} | {seen / dt:,.0f} pos/s | "
                  f"epoch {step * batch / len(data[0]):.2f} | lr {rate(step):.2e}", flush=True)
            t_log, seen, running = time.time(), 0, 0.0
        if step % eval_every == 0 or step == steps:
            model.eval()
            err, line = validate()
            model.train()
            mark = ""
            if err < best:
                best = err
                save(out + "_best.pt")
                mark = "   <- new best, saved"
            print(line + mark, flush=True)
            save(out + "_latest.pt")
    print(f"done: {steps:,} steps, best held-out value error {best:.4f}")


if __name__ == "__main__":
    main()
