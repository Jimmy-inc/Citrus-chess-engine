"""
attack_check.py - checks kzone.attack_score against python-chess (Dec 8).

kzone computes coverage with shifted planes on the canonical board; this file
recomputes it square by square on the real board with python-chess, so a wrong
shift, a flipped pawn direction or a bad mirror shows up as a mismatch.

  pawn shield 0   python-chess's own attackers() (every piece blocks): exact
  pawn shield 1   attackers() on a copy with the pawns removed (sliders see
                  through them; pawn and knight attacks taken from the real board)
  pawn shield 0.5 a plain ray walk over python-chess squares

plus hand cases with known answers. Prints PASS or the first mismatches.
    python attack_check.py data/citrus_vs_lc0_s1.pgn [N]
"""
import math
import random
import sys

import chess
import chess.pgn
import torch

import kzone
from encoding_v2 import encode_board

VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
DIRS = {chess.BISHOP: [9, 7, -7, -9], chess.ROOK: [8, -8, 1, -1]}
DIRS[chess.QUEEN] = DIRS[chess.BISHOP] + DIRS[chess.ROOK]


def cov_attackers(board, colour, sq, no_pawns=False):
    total = 0.0
    b2 = board.copy(stack=False)
    if no_pawns:
        for s in list(b2.pieces(chess.PAWN, chess.WHITE) | b2.pieces(chess.PAWN, chess.BLACK)):
            b2.remove_piece_at(s)
    for a in b2.attackers(colour, sq):
        p = b2.piece_at(a)
        if p.piece_type != chess.KING:
            total += VAL[p.piece_type]
    if no_pawns:        # pawns still attack, from the real board
        for a in board.attackers(colour, sq):
            if board.piece_at(a).piece_type == chess.PAWN:
                total += 1
    return total


def cov_walk(board, colour, sq, shield):
    total = 0.0
    for a, p in board.piece_map().items():
        if p.color != colour or p.piece_type == chess.KING:
            continue
        if p.piece_type in (chess.PAWN, chess.KNIGHT):
            if board.attacks_mask(a) & chess.BB_SQUARES[sq]:
                total += VAL[p.piece_type]
            continue
        for step in DIRS[p.piece_type]:
            cur, w = a, 1.0
            while True:
                nxt = cur + step
                if not 0 <= nxt < 64 or abs(chess.square_file(nxt) - chess.square_file(cur)) > 1:
                    break
                cur = nxt
                if cur == sq:
                    total += VAL[p.piece_type] * w
                q = board.piece_at(cur)
                if q is None:
                    continue
                if q.piece_type == chess.PAWN:
                    w *= shield
                else:
                    break
    return total


def side_attack(board, colour, n, cov):
    king = board.king(not colour)
    r = n // 2
    tot = 0.0
    for sq in chess.SQUARES:
        d = chess.square_distance(sq, king)
        if d <= r:
            tot += 0.5 ** d * cov(sq)
    return tot


def ref(board, n, shield):
    me = board.turn
    if shield == 0:
        f = lambda c: (lambda s: cov_attackers(board, c, s))
    elif shield == 1:
        f = lambda c: (lambda s: cov_attackers(board, c, s, no_pawns=True))
    else:
        f = lambda c: (lambda s: cov_walk(board, c, s, shield))
    return side_attack(board, me, n, f(me)), side_attack(board, not me, n, f(not me))


def main():
    bad = 0
    # hand cases
    b = chess.Board("7k/8/8/8/8/8/8/K5R1 w - - 0 1")
    s = kzone.attack_score(encode_board(b)).item()
    print(f"rook g1 v king h8, White to move: {s:.4f} (expect log 7.25 = {math.log(7.25):.4f})")
    bad += abs(s - math.log(7.25)) > 1e-5
    b.turn = chess.BLACK
    s = kzone.attack_score(encode_board(b)).item()
    print(f"same, Black to move: {s:.4f} (expect {-math.log(7.25):.4f})")
    bad += abs(s + math.log(7.25)) > 1e-5
    s = kzone.attack_score(encode_board(chess.Board())).item()
    print(f"start position: {s:.6f} (expect 0)")
    bad += abs(s) > 1e-6

    path = sys.argv[1]
    n_pos = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    boards = []
    with open(path) as f:
        while (g := chess.pgn.read_game(f)) is not None:
            boards += [nd.board() for nd in g.mainline()]
    random.seed(1)
    boards = random.sample(boards, min(n_pos, len(boards)))
    x = torch.cat([encode_board(bd).float() for bd in boards])
    worst = {}
    for n in (3, 5, 7):
        for shield in (0.0, 0.5, 1.0):
            mine, theirs = kzone.attack_parts(x, n, shield)
            for i, bd in enumerate(boards):
                rm, rt = ref(bd, n, shield)
                err = max(abs(rm - mine[i].item()), abs(rt - theirs[i].item()))
                worst[(n, shield)] = max(worst.get((n, shield), 0.0), err)
                if err > 1e-4:
                    bad += 1
                    if bad <= 5:
                        print(f"MISMATCH n={n} shield={shield} {bd.fen()}: "
                              f"ref {rm:.3f}/{rt:.3f} kzone {mine[i]:.3f}/{theirs[i]:.3f}")
    for k, v in worst.items():
        print(f"n={k[0]} pawn shield {k[1]}: {len(boards)} positions, worst |diff| {v:.2e}")
    s = kzone.attack_score(x, 5)
    print(f"score n=5: mean {s.mean():.3f}, sd {s.std():.3f}, "
          f"quantiles 1/3, 2/3 {torch.quantile(s, torch.tensor([1/3, 2/3])).tolist()}")
    print("PASS" if bad == 0 else f"FAIL ({bad})")


if __name__ == "__main__":
    main()
