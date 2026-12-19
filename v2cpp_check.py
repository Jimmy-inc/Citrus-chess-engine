"""
v2cpp_check.py - is the C++ Citrus v2 (v2cpp/) the same engine as
search_v2.py?

Searches the same positions with both, the same number of simulations,
and compares every root child's visit count and total value exactly - not
approximately. Identical trees mean identical moves, so a pass says the
port changes nothing but speed.

Tablebases are switched off on the Python side, since the C++ engine does
not probe them yet.

Usage:
    python v2cpp_check.py --sims 800 --positions 40
    python v2cpp_check.py --sims 800 --positions 40 --keep-cache
        # one cache across all positions, as during a game
"""

import random
import subprocess
import sys
import time

import chess

import search_v2


def arg(name, default=None, cast=str):
    if name in sys.argv:
        return cast(sys.argv[sys.argv.index(name) + 1])
    return default


def positions(count, seed=3):
    """Lines of "FEN|moves": random games, some with repetitions in their
    history, so the draw rules inside the search are exercised too."""
    rng = random.Random(seed)
    lines = []
    while len(lines) < count:
        board = chess.Board()
        moves = []
        for _ in range(rng.randint(4, 70)):
            legal = list(board.legal_moves)
            if not legal:
                break
            if rng.random() < 0.3 and moves and len(board.move_stack) > 8:
                # step a piece out and back to plant repetitions
                quiet = [m for m in legal if not board.is_capture(m)
                         and board.piece_type_at(m.from_square) != chess.PAWN]
                if quiet:
                    m = rng.choice(quiet)
                    board.push(m); moves.append(m.uci())
                    legal = list(board.legal_moves)
                    if not legal:
                        break
            m = rng.choice(legal)
            board.push(m); moves.append(m.uci())
        if board.is_game_over(claim_draw=True):
            continue
        if chess.popcount(board.occupied) <= 5:
            continue
        lines.append(chess.STARTING_FEN + "|" + " ".join(moves))
    return lines


def main():
    sims = arg("--sims", 800, int)
    count = arg("--positions", 40, int)
    keep = "--keep-cache" in sys.argv
    ckpt = arg("--ckpt", "checkpoints/mix_best.pt")
    lines = positions(count)
    path = "v2cpp/check_positions.txt"
    open(path, "w").write("\n".join(lines) + "\n")

    t0 = time.time()
    cpp = subprocess.run(["v2cpp/v2cpp", "tree", path, str(sims), "--ckpt", ckpt]
                         + (["--keep-cache"] if keep else []),
                         capture_output=True, text=True)
    cpp_time = time.time() - t0
    if cpp.returncode:
        sys.exit(cpp.stderr)
    cpp_lines = cpp.stdout.strip().split("\n")

    model, _ = search_v2.load(ckpt)
    t0 = time.time()
    py_lines = []
    for line in lines:
        fen, moves = line.split("|")
        board = chess.Board(fen)
        for m in moves.split():
            board.push_uci(m)
        if not keep:
            search_v2.clear_cache()
        root = search_v2.run_search(model, board, sims, syzygy=None)
        move, _ = search_v2.choose(root)
        parts = [move.uci()] + [f"{m.uci()}:{n.visits!r}:{n.total_value!r}"
                                for m, n in root.children.items()]
        py_lines.append(parts)
    py_time = time.time() - t0

    same_tree = same_move = 0
    for i, (p, c) in enumerate(zip(py_lines, cpp_lines)):
        c = c.split()
        if p[0] == c[0]:
            same_move += 1
        pt = [(x.split(":")[0], float(x.split(":")[1]), float(x.split(":")[2])) for x in p[1:]]
        ct = [(x.split(":")[0], float(x.split(":")[1]), float(x.split(":")[2])) for x in c[1:]]
        if pt == ct:
            same_tree += 1
        elif same_tree + 1 == i + 1 or i < 3:
            for a, b in zip(pt, ct):
                if a != b:
                    print(f"  position {i}: first difference {a} vs {b}")
                    break
            if len(pt) != len(ct):
                print(f"  position {i}: {len(pt)} children vs {len(ct)}")
    n = len(lines)
    print(f"{n} positions, {sims} simulations each"
          + (", one cache throughout" if keep else ", fresh cache each"))
    print(f"  identical root statistics (every visit count and value): {same_tree}/{n}")
    print(f"  same move chosen: {same_move}/{n}")
    print(f"  time: Python {py_time:.1f}s, C++ {cpp_time:.1f}s "
          f"({py_time / max(cpp_time, 1e-9):.2f}x)")
    print("PASS" if same_tree == n else "FAIL")


if __name__ == "__main__":
    main()
