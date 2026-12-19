"""
ab_search.py - alpha-beta search driven by a v2 net, the alternative to
search_v2.py's MCTS.

The same networks, used the way an alpha-beta engine uses an evaluation:

  value head   the static evaluation, converted to centipawns with
               400 * atanh(v), from the side to move's point of view - which
               is what the canonical encoding already gives, so negamax
               needs no flipping
  policy head  move ordering: after the transposition-table move, moves are
               tried in order of prior, and low-prior quiet moves late in
               the list are searched shallower first (late move reductions)

Around it, a standard search: iterative deepening, negamax with alpha-beta,
a transposition table, check extensions, and a capture search at the
leaves (quiescence) with the net's value as the stand-pat score. Mates,
stalemates, repetitions and the fifty-move rule are the search's job, not
the net's.

Python makes every node expensive, so the net is asked in batches where
the search can predict what it needs: when a node's children are all
leaves (one ply from the horizon), and for every capture a quiescence
node might try. Values alone skip the policy head, a fifth or more of a
small net's cost.

This is a working prototype, not a fast engine: expect hundreds to a few
thousand nodes a second, 4-6 plies in a few seconds. Its job is to show
how the pruned nets behave under alpha-beta and to play MCTS at equal
time; a compiled version is what would make it fast.

Usage:
    python ab_search.py --ckpt checkpoints/pd_b2c64_rand_best.pt --time 5
    python ab_search.py --ckpt ... --black
    python ab_search.py --ckpt ... --fen "FEN" --time 10        # analyse
    python ab_search.py --ckpt ... --bench                      # speed
    python ab_search.py --ckpt ... --match 20 --time 2          # vs MCTS
    python ab_search.py --ckpt ... --match 20 --time 2 \\
        --mcts-ckpt checkpoints/mix_best.pt

Options:
    --ckpt        net to search with          (default search_v2's default)
    --time        seconds per move                             (default 5)
    --depth       stop at this depth if reached first        (default none)
    --device      cpu or mps/cuda; small nets are often faster on the CPU
                  one position at a time                  (default: fastest)
    --black       play Black against it
    --fen         analyse one position and exit
    --bench       search a few positions and report depth and speed
    --match N     N games against search_v2's MCTS at the same time per
                  move, from random openings, each played with both colours
    --mcts-ckpt   the net the MCTS side uses           (default: --ckpt)
    --seed        opening seed for --match                     (default 1)
"""

import math
import random
import sys
import time

import chess
import numpy as np
import torch

import search_v2
from encoding_v2 import encode_boards, policy_indices

MATE = 32000
INF = 10 ** 9
MAX_PLY = 64
QSEARCH_DEPTH = 8
CP_CLAMP = 3000

PIECE_CP = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
            chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}

EXACT, LOWER, UPPER = 0, 1, 2


class OutOfTime(Exception):
    pass


def to_cp(v):
    v = max(-0.9999, min(0.9999, v))
    return int(max(-CP_CLAMP, min(CP_CLAMP, 400.0 * math.atanh(v))))


class Engine:
    def __init__(self, model, device):
        self.model = model.to(device)
        self.device = device
        self.values = {}          # position key -> centipawns, mover's view
        self.priors = {}          # position key -> (moves, priors)
        self.tt = {}              # position key -> (depth, score, flag, move)
        self.nodes = 0
        self.net_calls = 0

    # ------------------------------------------------------------ the net

    @torch.no_grad()
    def _value_batch(self, boards):
        """Values only: the trunk and the value head, no policy head."""
        x = encode_boards(boards, np.uint8)
        x = x.to(self.device).float()
        m = self.model
        h = m.blocks(m.stem(x))
        v = m.value_fc(m.value_conv(h).flatten(1)).squeeze(1)
        self.net_calls += 1
        return v.float().cpu().tolist()

    def value(self, board):
        key = search_v2.position_key(board)
        cp = self.values.get(key)
        if cp is None:
            cp = to_cp(self._value_batch([board])[0])
            self.values[key] = cp
        return cp

    def prefetch_values(self, boards):
        need, keys = [], []
        for b in boards:
            key = search_v2.position_key(b)
            if key not in self.values and key not in keys:
                need.append(b)
                keys.append(key)
        if need:
            for key, v in zip(keys, self._value_batch(need)):
                self.values[key] = to_cp(v)

    def ordered_moves(self, board, key):
        """Legal moves with their priors, best first; also stores the value."""
        hit = self.priors.get(key)
        if hit is None:
            moves = list(board.generate_legal_moves())
            if not moves:
                return [], []
            kept, indices = policy_indices(board, moves)
            priors, values = search_v2.evaluate_leaves(
                self.model, [board], [indices], self.device)
            self.net_calls += 1
            order = sorted(range(len(kept)), key=lambda i: -priors[0][i])
            hit = ([kept[i] for i in order], [priors[0][i] for i in order])
            self.priors[key] = hit
            self.values.setdefault(key, to_cp(values[0]))
        return hit

    # ------------------------------------------------------------ search

    def check_time(self):
        self.nodes += 1
        if self.nodes & 63 == 0 and time.time() > self.deadline:
            raise OutOfTime

    def draw(self, board, ply):
        return ply > 0 and (board.halfmove_clock >= 100
                            or board.is_insufficient_material()
                            or board.is_repetition(2))

    def qsearch(self, board, alpha, beta, ply, qdepth):
        self.check_time()
        if self.draw(board, ply):
            return 0
        in_check = board.is_check()
        if in_check:
            moves = list(board.generate_legal_moves())
            if not moves:
                return -MATE + ply
            if qdepth <= -4 or ply >= MAX_PLY:
                return self.value(board)     # an endless run of checks
            best = -INF
        else:
            best = self.value(board)
            if best >= beta or qdepth <= 0 or ply >= MAX_PLY:
                return best
            alpha = max(alpha, best)
            moves = [m for m in board.generate_legal_captures()]
            moves += [m for m in board.generate_legal_moves()
                      if m.promotion and not board.is_capture(m)]
            if not moves:
                return best

            def victim(m):
                if board.is_en_passant(m):
                    return PIECE_CP[chess.PAWN]
                piece = board.piece_type_at(m.to_square)
                return PIECE_CP[piece] if piece else 0
            moves.sort(key=lambda m: (victim(m) + (m.promotion or 0) * 100,
                                      -PIECE_CP[board.piece_type_at(m.from_square)]),
                       reverse=True)
            if len(moves) > 1:
                children = []
                for m in moves:
                    board.push(m)
                    children.append(board.copy(stack=False))
                    board.pop()
                self.prefetch_values(children)

        for m in moves:
            board.push(m)
            score = -self.qsearch(board, -beta, -alpha, ply + 1, qdepth - 1)
            board.pop()
            if score > best:
                best = score
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        break
        return best

    def negamax(self, board, depth, alpha, beta, ply):
        self.check_time()
        if self.draw(board, ply):
            return 0
        in_check = board.is_check()
        if in_check:
            depth += 1
        if depth <= 0:
            return self.qsearch(board, alpha, beta, ply, QSEARCH_DEPTH)

        key = search_v2.position_key(board)
        alpha0 = alpha
        entry = self.tt.get(key)
        tt_move = None
        if entry is not None:
            e_depth, e_score, e_flag, tt_move = entry
            if e_depth >= depth and ply > 0:
                if e_flag == EXACT:
                    return e_score
                if e_flag == LOWER and e_score >= beta:
                    return e_score
                if e_flag == UPPER and e_score <= alpha:
                    return e_score

        moves, priors = self.ordered_moves(board, key)
        if not moves:
            return -MATE + ply if in_check else 0
        if tt_move in moves:
            i = moves.index(tt_move)
            moves = [tt_move] + moves[:i] + moves[i + 1:]
            priors = [priors[i]] + priors[:i] + priors[i + 1:]

        if depth == 1:
            # Every child is a leaf: ask the net about all of them at once.
            children = []
            for m in moves:
                board.push(m)
                children.append(board.copy(stack=False))
                board.pop()
            self.prefetch_values(children)

        best, best_move = -INF, moves[0]
        for i, m in enumerate(moves):
            quiet = not board.is_capture(m) and not m.promotion
            board.push(m)
            gives_check = board.is_check()
            # Late move reductions: a quiet move the policy rated low, late in
            # the list, gets a shallower look first.
            reduce = (depth >= 3 and i >= 3 and quiet and not in_check
                      and not gives_check and priors[i] < 0.05)
            if i == 0:
                score = -self.negamax(board, depth - 1, -beta, -alpha, ply + 1)
            else:
                d = depth - 2 if reduce else depth - 1
                score = -self.negamax(board, d, -alpha - 1, -alpha, ply + 1)
                if alpha < score < beta or (reduce and score > alpha):
                    score = -self.negamax(board, depth - 1, -beta, -alpha,
                                          ply + 1)
            board.pop()
            if score > best:
                best, best_move = score, m
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        break

        flag = UPPER if best <= alpha0 else LOWER if best >= beta else EXACT
        self.tt[key] = (depth, best, flag, best_move)
        return best

    def pv(self, board, length=8):
        line, b = [], board.copy()
        for _ in range(length):
            entry = self.tt.get(search_v2.position_key(b))
            if not entry or entry[3] not in b.legal_moves:
                break
            line.append(b.san(entry[3]))
            b.push(entry[3])
        return line

    def search(self, board, seconds, max_depth=None, report=None):
        """Iterative deepening; returns (move, score, depth reached)."""
        board = board.copy(stack=board.halfmove_clock)
        self.deadline = time.time() + seconds
        self.nodes = self.net_calls = 0
        start = time.time()
        moves, _ = self.ordered_moves(board, search_v2.position_key(board))
        if not moves:
            return None, 0, 0
        best_move, best_score, reached = moves[0], 0, 0
        depth = 1
        while max_depth is None or depth <= max_depth:
            try:
                score = self.negamax(board, depth, -INF, INF, 0)
            except OutOfTime:
                break
            entry = self.tt.get(search_v2.position_key(board))
            if entry:
                best_move = entry[3]
            best_score, reached = score, depth
            if report:
                elapsed = time.time() - start
                report(depth, score, self.nodes, elapsed, self.pv(board))
            if abs(score) > MATE - 100:
                break
            depth += 1
        return best_move, best_score, reached


# ---------------------------------------------------------------- runners


def arg(name, default=None, cast=str):
    if name in sys.argv:
        return cast(sys.argv[sys.argv.index(name) + 1])
    return default


def pick(name):
    if name:
        return torch.device(name)
    return search_v2.pick_device()


def make_engine(ckpt, device_name=None):
    model, info = search_v2.load(ckpt)
    device = pick(device_name)
    return Engine(model, device), info


def show_score(score):
    if abs(score) > MATE - 100:
        moves = (MATE - abs(score) + 1) // 2
        return f"mate {'' if score > 0 else '-'}{moves}"
    return f"{score / 100:+.2f}"


def printer(depth, score, nodes, elapsed, line):
    print(f"  depth {depth:2d}  {show_score(score):>9}  {nodes:>8,} nodes  "
          f"{nodes / max(elapsed, 1e-6):6,.0f} nps  {' '.join(line)}",
          flush=True)


def bench(engine, seconds):
    fens = [chess.STARTING_FEN,
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10",
            "8/5pk1/6p1/3R4/5P2/6P1/r5KP/8 w - - 0 40"]
    for fen in fens:
        board = chess.Board(fen)
        print(fen)
        move, score, depth = engine.search(board, seconds, report=printer)
        print(f"  -> {board.san(move)}  ({show_score(score)}, depth {depth}, "
              f"{engine.net_calls:,} net calls)\n")


def play(engine, seconds, max_depth):
    human_white = "--black" not in sys.argv
    board = chess.Board()
    print(f"you are {'White' if human_white else 'Black'}; "
          f"commands: board, fen, undo, quit\n")
    while not board.is_game_over(claim_draw=True):
        if (board.turn == chess.WHITE) == human_white:
            text = input("your move: ").strip()
            if text == "quit":
                return
            if text == "board":
                print(board, "\n")
                continue
            if text == "fen":
                print(board.fen())
                continue
            if text == "undo":
                for _ in range(2):
                    if board.move_stack:
                        board.pop()
                continue
            try:
                move = board.parse_san(text)
            except ValueError:
                try:
                    move = chess.Move.from_uci(text)
                    if move not in board.legal_moves:
                        raise ValueError
                except ValueError:
                    print("not a legal move")
                    continue
            board.push(move)
        else:
            move, score, depth = engine.search(board, seconds, max_depth,
                                               report=printer)
            print(f"\nbot plays {board.san(move)}  ({show_score(score)}, "
                  f"depth {depth})\n")
            board.push(move)
    print("game over:", board.result(claim_draw=True))


def match(engine, games, seconds, mcts_ckpt, seed):
    from match_v2 import random_opening, elo_difference
    mcts_model, _ = search_v2.load(mcts_ckpt)
    random.seed(seed)
    wins = draws = losses = 0
    scores = []
    opening = None
    for g in range(games):
        if g % 2 == 0:
            opening = random_opening(6)
        board = opening.copy()
        ab_white = g % 2 == 0
        search_v2.clear_cache()
        while not board.is_game_over(claim_draw=True) and board.ply() < 400:
            if (board.turn == chess.WHITE) == ab_white:
                move, _, _ = engine.search(board, seconds)
            else:
                root = search_v2.run_search(mcts_model, board, 10 ** 7,
                                            deadline=time.time() + seconds)
                move, _ = search_v2.choose(root)
            board.push(move)
        result = board.result(claim_draw=True)
        if result == "1/2-1/2" or result == "*":
            draws += 1
            text = "draw"
        elif (result == "1-0") == ab_white:
            wins += 1
            text = "alpha-beta wins"
        else:
            losses += 1
            text = "MCTS wins"
        scores.append(1.0 if text == "alpha-beta wins"
                      else 0.5 if text == "draw" else 0.0)
        played = wins + draws + losses
        print(f"game {g + 1:3d}/{games}  alpha-beta as "
              f"{'White' if ab_white else 'Black'}  {text:15s} | "
              f"+{wins} ={draws} -{losses}  "
              f"{(wins + draws / 2) / played:6.1%}", flush=True)
        engine.values.clear()
        engine.priors.clear()
        engine.tt.clear()
    diff, low, high = elo_difference(scores)
    if diff is None:
        print("\none side scored everything - no Elo estimate")
    else:
        print(f"\nalpha-beta minus MCTS: {diff:+.0f} Elo "
              f"(95% interval {low:+.0f} to {high:+.0f})")


def main():
    ckpt = arg("--ckpt", search_v2.DEFAULT_CKPT)
    seconds = arg("--time", 5.0, float)
    max_depth = arg("--depth", None, int)
    engine, info = make_engine(ckpt, arg("--device"))
    print(f"{ckpt}  ({info.get('blocks', 12)}x{info.get('channels', 256)})  "
          f"on {engine.device}  |  {seconds}s a move\n", flush=True)

    if "--bench" in sys.argv:
        bench(engine, seconds)
    elif arg("--fen"):
        board = chess.Board(arg("--fen"))
        move, score, depth = engine.search(board, seconds, max_depth,
                                           report=printer)
        print(f"best: {board.san(move)}  ({show_score(score)}, depth {depth})")
    elif arg("--match"):
        match(engine, arg("--match", 0, int), seconds,
              arg("--mcts-ckpt", ckpt), arg("--seed", 1, int))
    else:
        play(engine, seconds, max_depth)


if __name__ == "__main__":
    main()
