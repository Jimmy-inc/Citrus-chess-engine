"""
convert_fishtest.py - Stockfish's fishtest games -> training records.

The Hugging Face dataset official-stockfish/fishtest_pgns holds about a
billion long-time-control games of Stockfish against itself (one test: that
day's master against a patched copy). Every move after the opening book
carries a comment such as {-1.14/31 13.930s}: Stockfish's eval of the
position before the move, from the moving side's point of view, at the depth
shown. That is exactly an evals_d22.bin record - a position, the move
Stockfish chose, and its eval - so each kept position becomes the same
72-byte EVAL_RECORD, and train_v2.py trains on the result unchanged.

  scale    as extract_evals.py: mates become +-3000 cp, everything is
           clamped to +-3000 cp
  sampling every --every-th evaluated position of a game (a random start
           per game), because neighbouring positions of one game are nearly
           the same position; book moves (no comment) are never kept
  results  beside OUT.bin, OUT.result holds one int8 per record: the game
           result from the side to move's point of view (+1 win, 0 draw,
           -1 loss), for a win/draw/loss value target later
  en passant  the board is replayed with python-chess, so the en passant
           square is set after every double push - as the engines see it in
           play (search_v2.py, v2cpp) - not only when a capture is legal

Usage:
    # one local file (or several)
    python convert_fishtest.py OUT data/fishtest/6ab2a1b018e312e5332fdec5.pgn.gz

    # download and convert a list of test files (YY-MM-DD/<id> per line),
    # one at a time, deleting each download afterwards; resumable
    python convert_fishtest.py OUT --list tests.txt [--tmp /tmp]

Options:
    --every N     keep every Nth evaluated position                 (default 4)
    --max-games N stop after N games per file (for testing)
    --seed S      sampling seed                                      (default 0)
    --side S      both (default), or base / new: only the moves of the engine
                  named Base-... or New-... in the headers (one engine, one
                  eval scale; e.g. Stockfish 19 as Base in data/sf19/)

OUT.done lists the files finished, so a rerun skips them. Records, results
and the done line are written together after each file.
"""

import gzip
import os
import random
import re
import subprocess
import sys
import time

import numpy as np
import chess

from extract import PIECE_ID
from train_v2 import EVAL_RECORD

MATE_SCORE = 3000
CLAMP = 3000
HF = "https://huggingface.co/datasets/official-stockfish/fishtest_pgns/resolve/main/"

COMMENT = re.compile(r"\{([^}]*)\}")
EVAL = re.compile(r"^\s*([+-]?)(M?)(\d+(?:\.\d+)?)/(\d+)")
MOVE_NUMBER = re.compile(r"^\d+\.+$")


def arg(name, default=None, cast=str):
    if name in sys.argv:
        return cast(sys.argv[sys.argv.index(name) + 1])
    return default


def eval_cp(comment):
    """Centipawns from a comment like '-1.14/31 13.930s' or '+M5/40 ...'."""
    m = EVAL.match(comment)
    if not m:
        return None
    sign = -1 if m.group(1) == "-" else 1
    if m.group(2):                                   # mate
        return sign * MATE_SCORE
    return max(-CLAMP, min(CLAMP, int(round(sign * float(m.group(3)) * 100))))


def games(handle):
    """(headers, movetext) for each game in a PGN stream."""
    headers, body = {}, []
    for line in handle:
        if line.startswith("[Event "):
            if headers:
                yield headers, " ".join(body)
            headers, body = {}, []
        if line.startswith("["):
            key, _, value = line[1:].partition(" ")
            headers[key] = value.strip().rstrip("]").strip('"')
        else:
            body.append(line.strip())
    if headers:
        yield headers, " ".join(body)


def tokens(movetext):
    """(san, comment or None) pairs, in order."""
    out = []
    pos = 0
    for m in COMMENT.finditer(movetext):
        for tok in movetext[pos:m.start()].split():
            if not MOVE_NUMBER.match(tok) and tok not in ("1-0", "0-1", "1/2-1/2", "*"):
                out.append([tok, None])
        if out:
            out[-1][1] = m.group(1)
        pos = m.end()
    for tok in movetext[pos:].split():
        if not MOVE_NUMBER.match(tok) and tok not in ("1-0", "0-1", "1/2-1/2", "*"):
            out.append([tok, None])
    return out


def record(board, move, cp):
    r = np.zeros((), dtype=EVAL_RECORD)
    for square, piece in board.piece_map().items():
        r["pieces"][square] = PIECE_ID[(piece.piece_type, piece.color)]
    r["stm"] = 1 if board.turn == chess.WHITE else 0
    r["castling"] = ((1 if board.has_kingside_castling_rights(chess.WHITE) else 0)
                     | (2 if board.has_queenside_castling_rights(chess.WHITE) else 0)
                     | (4 if board.has_kingside_castling_rights(chess.BLACK) else 0)
                     | (8 if board.has_queenside_castling_rights(chess.BLACK) else 0))
    r["ep"] = board.ep_square if board.ep_square is not None else -1
    r["from_sq"], r["to_sq"] = move.from_square, move.to_square
    r["promo"] = move.promotion or 0
    r["cp"] = cp
    return r


def mover_kept(headers, white_to_move, side):
    """Whether to keep a move by this colour: side 'both', or 'base' / 'new'
    to keep only the engine whose header name starts that way (fishtest names
    them Base-<sha> and New-<sha>)."""
    if side == "both":
        return True
    name = headers.get("White" if white_to_move else "Black", "")
    return name.lower().startswith(side)


def convert_file(path, every, rng, max_games=0, side="both"):
    """All kept (record, result) pairs of one PGN.gz file, plus counters."""
    recs, results = [], []
    n_games = n_skipped = 0
    with gzip.open(path, "rt", errors="replace") as handle:
        for headers, movetext in games(handle):
            if max_games and n_games >= max_games:
                break
            result = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}.get(headers.get("Result"))
            if result is None:
                n_skipped += 1
                continue
            try:
                board = chess.Board(headers["FEN"]) if "FEN" in headers else chess.Board()
                start = rng.randrange(every)
                k = 0
                for san, comment in tokens(movetext):
                    move = board.parse_san(san)
                    cp = eval_cp(comment) if comment else None
                    if cp is not None and not mover_kept(headers, board.turn == chess.WHITE, side):
                        cp = None
                    if cp is not None:
                        if k % every == start:
                            recs.append(record(board, move, cp))
                            white_to_move = board.turn == chess.WHITE
                            results.append(result if white_to_move else -result)
                        k += 1
                    board.push(move)
            except (ValueError, KeyError):
                n_skipped += 1            # an unparsable game costs only itself
                continue
            n_games += 1
    return (np.array(recs, dtype=EVAL_RECORD), np.array(results, dtype=np.int8),
            n_games, n_skipped)


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    out = sys.argv[1]
    every = arg("--every", 4, int)
    max_games = arg("--max-games", 0, int)
    side = arg("--side", "both").lower()
    if side not in ("both", "base", "new"):
        sys.exit(f"--side must be both, base or new, not {side}")
    rng = random.Random(arg("--seed", 0, int))
    tmp = arg("--tmp", os.environ.get("TMPDIR", "/tmp"))
    list_path = arg("--list")
    if list_path:
        items = [l.strip() for l in open(list_path) if l.strip() and not l.startswith("#")]
    else:
        items = [a for a in sys.argv[2:] if a.endswith(".pgn.gz")]

    done_path = out + ".done"
    done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
    # Keep the two output files the same length after any interrupted write.
    rec_path, res_path = out + ".bin", out + ".result"
    if os.path.exists(rec_path) and os.path.exists(res_path):
        n = min(os.path.getsize(rec_path) // EVAL_RECORD.itemsize, os.path.getsize(res_path))
        os.truncate(rec_path, n * EVAL_RECORD.itemsize)
        os.truncate(res_path, n)
    print(f"convert_fishtest: {len(items)} files, {len(done)} already done, every {every}th position, "
          f"side {side}")

    total = os.path.getsize(rec_path) // EVAL_RECORD.itemsize if os.path.exists(rec_path) else 0
    t0 = time.time()
    for item in items:
        key = item.rstrip("/").split("/")[-1].replace(".pgn.gz", "")
        if key in done:
            continue
        if list_path:
            tid = item.rstrip("/").split("/")[-1]
            local = os.path.join(tmp, tid + ".pgn.gz")
            url = HF + item.rstrip("/") + "/" + tid + ".pgn.gz"
            ok = subprocess.run(["curl", "-sfL", "--retry", "5", "--max-time", "3600",
                                 "-o", local, url]).returncode == 0
            if not ok:
                print(f"  download failed: {item}", flush=True)
                continue
        else:
            local = item
        t = time.time()
        recs, results, n_games, n_skipped = convert_file(local, every, rng, max_games, side)
        with open(rec_path, "ab") as f:
            recs.tofile(f)
        with open(res_path, "ab") as f:
            results.tofile(f)
        with open(done_path, "a") as f:
            f.write(key + "\n")
        if list_path:
            os.remove(local)
        total += len(recs)
        print(f"  {key}: {n_games:,} games ({n_skipped} skipped) -> {len(recs):,} positions "
              f"in {time.time() - t:.0f}s | total {total:,} ({total * 72 / 1e9:.2f} GB)", flush=True)
    print(f"done: {total:,} positions in {rec_path}, {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
