"""
convert_incipit.py - Incipit's self-play data (huggingface.co/datasets/
adamtwiss/incipit-data, viriformat .vf, CC BY 4.0) to EVAL_RECORD files, for
a third value head on cf6m (Jimmy, Nov 26).

    python convert_incipit.py --self-test FILE.vf [--games N]
    python convert_incipit.py OUT FILE.vf [FILE.vf ...]     (OUT.bin + OUT.result)

The format, as the dataset card gives it. A file is a run of games; each game:
  32-byte marlinformat start position:
    u64 occupancy (bit i = square i, a1 = 0), then 16 bytes of 4-bit pieces in
    occupancy order (low nibble first): bits 0-2 type (0 P, 1 N, 2 B, 3 R,
    4 Q, 5 K, 6 rook that may still castle), bit 3 black; u8 stm|ep (bit 7
    black to move, low 7 bits the en-passant square, 64 none); u8 halfmove;
    u16 fullmove; i16 eval; u8 result (0 black won, 1 draw, 2 white won); u8
  then per move 4 bytes: u16 move (from | to << 6 | promo << 12 | type << 14;
    type 0 normal, 1 en passant, 2 castling written king-takes-rook, 3
    promotion, promo 0 N .. 3 Q) and i16 score, white-relative, of the
    position the move was played from (32767: none, e.g. a mate)
  then a 4-byte zero.

As the lessons in CLAUDE.md say, text from outside is a claim, not a move:
--self-test replays every game with python-chess and requires every move to
be legal (castling translated from king-takes-rook), and the conversion stops
at the first illegal one.

Kept positions, as the BT4 stream (nnue/src/stream.rs) kept them so the heads
see the same kind of position: a usable score, |score| < 10,000, side to move
not in check, the played move not a capture, promotion or en passant, at least
16 plies into the game (counted from the fullmove number). No random half
dropped. Scores: the cal2/ copies are 400 logit(E), E the expected score under
each set's WDL fit, so tanh(score / 800) = 2E - 1 would be the expected result;
the head's own S is fitted against cf6m anyway.
"""

import struct
import sys

import chess
import numpy as np

from extract import PIECE_ID
from train_v2 import EVAL_RECORD

TYPES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING, chess.ROOK]
PROMOS = [chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]
NO_SCORE = 32767


def games(data):
    """(board, result white-relative -1/0/+1, [(move, score)]) for each game in data."""
    pos, n = 0, len(data)
    while pos + 32 <= n:
        occ, = struct.unpack_from("<Q", data, pos)
        nib = data[pos + 8:pos + 24]
        stm_ep, half, full, _ev, wdl, _x = struct.unpack_from("<BBHhBB", data, pos + 24)
        b = chess.Board(None)
        castle_rooks = []
        k = 0
        for sq in range(64):
            if occ >> sq & 1:
                code = (nib[k // 2] >> (4 * (k % 2))) & 15
                k += 1
                t, black = code & 7, bool(code & 8)
                if t > 6:
                    raise ValueError(f"piece code {code} at byte {pos}")
                b.set_piece_at(sq, chess.Piece(TYPES[t], not black))
                if t == 6:
                    castle_rooks.append(sq)
        b.turn = not (stm_ep & 128)
        ep = stm_ep & 127
        b.ep_square = ep if ep < 64 else None
        b.castling_rights = chess.SquareSet(castle_rooks).mask
        b.halfmove_clock = half
        b.fullmove_number = max(1, full)
        if not b.is_valid():
            raise ValueError(f"invalid start position at byte {pos}: {b.fen()} ({b.status()!r})")
        pos += 32
        moves = []
        while True:
            if pos + 4 > n:
                return                                  # cut off at the end of a partial download
            mv, sc = struct.unpack_from("<Hh", data, pos)
            pos += 4
            if mv == 0 and sc == 0:
                break
            moves.append((mv, sc))
        yield b, wdl - 1, moves


def to_move(b, mv):
    frm, to, promo, kind = mv & 63, (mv >> 6) & 63, (mv >> 12) & 3, mv >> 14
    if kind == 2:                                       # king takes its own rook
        to = (chess.G1 if to > frm else chess.C1) if b.turn == chess.WHITE else \
             (chess.G8 if to > frm else chess.C8)
        return chess.Move(frm, to)
    if kind == 3:
        return chess.Move(frm, to, PROMOS[promo])
    return chess.Move(frm, to)


def record(b, move, score_white):
    r = np.zeros(1, dtype=EVAL_RECORD)[0]
    for sq, pc in b.piece_map().items():
        r["pieces"][sq] = PIECE_ID[(pc.piece_type, pc.color)]
    r["castling"] = (1 if b.has_kingside_castling_rights(chess.WHITE) else 0) | \
                    (2 if b.has_queenside_castling_rights(chess.WHITE) else 0) | \
                    (4 if b.has_kingside_castling_rights(chess.BLACK) else 0) | \
                    (8 if b.has_queenside_castling_rights(chess.BLACK) else 0)
    white = b.turn == chess.WHITE
    r["stm"] = 1 if white else 0
    r["ep"] = b.ep_square if b.ep_square is not None else -1
    r["from_sq"], r["to_sq"] = move.from_square, move.to_square
    r["promo"] = move.promotion or 0
    r["cp"] = score_white if white else -score_white
    return r


def walk(path, limit=None, keep=True, sink=None):
    """Replays every game; returns (record, result side-to-move) for kept positions, and counts.
    With sink, kept positions go to sink(records, results) every 500,000 instead (a whole
    file's list of numpy records is ~3 GB: two of seven parallel conversions were killed
    for memory on Nov 26)."""
    data = open(path, "rb").read()
    stats = dict(games=0, moves=0, illegal=0, castles=0, ep=0, promos=0, no_score=0, kept=0,
                 results={-1: 0, 0: 0, 1: 0})
    out = []
    for g, (b, result, moves) in enumerate(games(data)):
        if limit and g >= limit:
            break
        stats["games"] += 1
        stats["results"][result] += 1
        for mv, sc in moves:
            m = to_move(b, mv)
            if m not in b.legal_moves:
                stats["illegal"] += 1
                raise ValueError(f"game {g}: illegal {m.uci()} (raw {mv:#06x}) in {b.fen()}")
            stats["moves"] += 1
            stats["castles"] += b.is_castling(m)
            stats["ep"] += b.is_en_passant(m)
            stats["promos"] += m.promotion is not None
            stats["no_score"] += sc == NO_SCORE
            ply = 2 * (b.fullmove_number - 1) + (b.turn == chess.BLACK)
            if keep and sc != NO_SCORE and abs(sc) < 10_000 and ply >= 16 and not b.is_check() \
                    and not b.is_capture(m) and m.promotion is None:
                out.append((record(b, m, sc), result if b.turn == chess.WHITE else -result))
                stats["kept"] += 1
            b.push(m)
        if sink is not None and len(out) >= 500_000:
            sink(out)
            out = []
    if sink is not None and out:
        sink(out)
        out = []
    return out, stats


def main():
    if "--self-test" in sys.argv:
        i = sys.argv.index("--self-test")
        path = sys.argv[i + 1]
        limit = int(sys.argv[sys.argv.index("--games") + 1]) if "--games" in sys.argv else None
        out, s = walk(path, limit)
        sc = np.array([r["cp"] for r, _ in out], dtype=np.float64)
        print(f"{path}: {s['games']:,} games, {s['moves']:,} moves, every one legal "
              f"(castles {s['castles']:,}, en passant {s['ep']:,}, promotions {s['promos']:,}); "
              f"no score {s['no_score']:,}; results W/D/L (white) {s['results'][1]:,} / "
              f"{s['results'][0]:,} / {s['results'][-1]:,}; kept {s['kept']:,} "
              f"({s['kept'] / max(1, s['moves']):.1%}); kept |score| median {np.median(np.abs(sc)):.0f}, "
              f"90% {np.quantile(np.abs(sc), 0.9):.0f}")
        print("SELF-TEST PASS")
        return
    out_path, files = sys.argv[1], sys.argv[2:]
    with open(out_path + ".bin", "wb") as fb, open(out_path + ".result", "wb") as fr:
        total = 0
        for p in files:
            def sink(out):
                np.array([r for r, _ in out], dtype=EVAL_RECORD).tofile(fb)
                np.array([x for _, x in out], dtype=np.int8).tofile(fr)
            _, s = walk(p, sink=sink)
            total += s["kept"]
            print(f"{p}: {s['games']:,} games, {s['moves']:,} moves, all legal, kept {s['kept']:,}; "
                  f"total {total:,}", flush=True)


if __name__ == "__main__":
    main()
