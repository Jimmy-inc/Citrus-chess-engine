"""
uci_match.py - any two UCI engines against each other.

Each random opening (match_v2.random_opening, --seed fixes them) is played
twice, once with each engine as White, and the pair is the unit of the
statistics: its average score (0, 0.25, 0.5, 0.75 or 1) cancels most of the
luck of the opening, so the confidence interval is honest and narrower than
counting games one by one.

A game ends by the rules (mate, stalemate, insufficient material, threefold
repetition, fifty moves), at --max-plies as a draw, or by adjudication. The
draws are counted only once they have happened, as cutechess (and so CCRL)
counts them: a position on the board for the third time, or 100 plies
without a capture or pawn move. Until Nov 7 the script ended a game as soon
as a draw *could be claimed* (python-chess's claim_draw=True), which
includes "the next move would repeat a third time", so the side to move
never got to choose not to; in the Nov 6 gauntlet all 48 repetition draws
ended that way, 8 with Citrus clearly winning. Adjudication: once
both engines have reported the same side ahead by --adjudicate centipawns
for 4 moves in a row, that side is scored the winner. Set --adjudicate 0
to play everything out.

Usage:
    python uci_match.py --a "abengine/citrus_ab --weights abengine/nnue256.nnue" \\
        --b "abengine/citrus_ab --weights abengine/nnue256w.nnue" \\
        --games 200 --nodes 50000 --pgn data/nn_vs_nnw.pgn

Options:
    --a, --b       engine commands (quote them)                   (required)
    --a-name, --b-name   names for the report and PGN
    --a-opt, --b-opt     UCI options, "Name=value,Name=value"
    --games        games, rounded up to an even number            (default 100)
    --time         seconds per move                               (default 0.1)
    --nodes        instead of time: nodes per move
    --a-nodes, --b-nodes  nodes per move for one side, overriding --nodes:
                   equal time for a slower net is fewer nodes, set from
                   the two engines' measured speeds
    --restart-every  start fresh engines after this many pairs, 0 = never
                   (default 0). v2cpp leaks ~190 MB a game, which a
                   long match turns into an out-of-memory kill
    --opening      random plies before the engines take over       (default 8)
    --seed         opening seed                                     (default 1)
    --adjudicate   centipawns, 0 = off                           (default 1000)
    --max-plies    draw after this many plies                     (default 400)
    --no-swap      play each opening once, colours alternating by opening:
                   for an engine against itself, where the swapped game of
                   a deterministic engine would be the same game again.
                   Each game is then its own unit in the statistics
    --pgn          write the games here, with [%eval] comments so
                   label_all.py can label them as fine-tune data. Each
                   position's comment is the evaluation by the engine about
                   to move there (its search of that position), so in a game
                   between two different engines each side's positions carry
                   its own opinion; the final position carries the last
                   mover's
    --net-evals S  which engines are Citrus v2 (v2cpp, uci_v2.py): a, b or
                   ab. Their cp is value * 400; their evals are stored as
                   400 * atanh(value), the scale selfplay.py writes
"""

import math
import random
import shlex
import sys
import time

import chess
import chess.engine
import chess.pgn

from match_v2 import elo_difference, random_opening


def arg(name, default=None, cast=str):
    if name in sys.argv:
        return cast(sys.argv[sys.argv.index(name) + 1])
    return default


def open_engine(cmd, options):
    eng = chess.engine.SimpleEngine.popen_uci(shlex.split(cmd))
    if options:
        eng.configure(dict(kv.split("=", 1) for kv in options.split(",")))
    return eng


def game_over(board):
    """(result, reason) once the game has ended by the rules, else None.
    Draws by repetition and the fifty-move rule count only once they have
    occurred on the board, not when one could be claimed."""
    outcome = board.outcome()       # mate, stalemate, material, 5-fold, 75 moves
    if outcome is not None:
        return outcome.result(), outcome.termination.name.lower().replace("_", " ")
    if board.is_repetition(3):
        return "1/2-1/2", "threefold repetition"
    if board.halfmove_clock >= 100:
        return "1/2-1/2", "fifty moves"
    return None


def play(engines, white, opening, limits, adjudicate, max_plies, game_id):
    """One game; engines[white] has White, limits[i] is engines[i]'s.
    Returns (result string, board, reason, (score, engine) for each move)."""
    board = opening.copy()
    scores = []
    ahead = 0          # consecutive plies with both agreeing; sign = side ahead (White +)
    while (over := game_over(board)) is None:
        if board.ply() >= max_plies:
            return "1/2-1/2", board, "move limit", scores
        side = white if board.turn == chess.WHITE else 1 - white
        # A new game id makes python-chess send ucinewgame, which clears the
        # engines' hash tables, so no game learns from the last one.
        res = engines[side].play(board, limits[side], info=chess.engine.INFO_SCORE, game=game_id)
        board.push(res.move)
        score = res.info.get("score")
        scores.append((score, side))
        if adjudicate and score is not None:
            cp = score.white().score(mate_score=100000)
            sign = 1 if cp >= adjudicate else -1 if cp <= -adjudicate else 0
            ahead = ahead + sign if sign and (ahead == 0 or (ahead > 0) == (sign > 0)) else sign
            if abs(ahead) >= 8:
                return ("1-0" if ahead > 0 else "0-1"), board, "adjudicated", scores
    return over[0], board, over[1], scores


def add_evals(game, scores, net_evals):
    """[%eval] comments, the form label_all.py reads: a move's comment
    evaluates the position it leads to, and label_all takes it as the
    evaluation by whoever moves next. So each comment is the score the next
    mover reported when it searched that position (its best move's value,
    which MCTS's root value tracks). Citrus v2 engines (indices in
    net_evals) report value * 400 as cp; that becomes selfplay.py's
    400 * atanh(value)."""
    nodes = list(game.mainline())
    nodes = nodes[len(nodes) - len(scores):]
    for i, node in enumerate(nodes):
        score, engine = scores[i + 1] if i + 1 < len(scores) else scores[i]
        if score is None:
            continue
        score = score.white()
        if engine in net_evals and score.score() is not None:
            value = max(-0.999, min(0.999, score.score() / 400))
            score = chess.engine.Cp(round(400 * math.atanh(value)))
        node.set_eval(chess.engine.PovScore(score, chess.WHITE))


def main():
    a, b = arg("--a"), arg("--b")
    if not a or not b:
        print(__doc__)
        sys.exit(1)
    names = [arg("--a-name", a.split()[-1].split("/")[-1]), arg("--b-name", b.split()[-1].split("/")[-1])]
    no_swap = "--no-swap" in sys.argv
    games = arg("--games", 100, int)
    games += 0 if no_swap else games % 2
    nodes = arg("--nodes", 0, int)
    seconds = arg("--time", 0.1, float)
    side_nodes = [arg("--a-nodes", nodes, int), arg("--b-nodes", nodes, int)]
    limits = [chess.engine.Limit(nodes=n) if n else chess.engine.Limit(time=seconds) for n in side_nodes]
    if side_nodes[0] != side_nodes[1]:
        budget = f"{side_nodes[0]:,} / {side_nodes[1]:,} nodes"
    else:
        budget = f"{side_nodes[0]:,} nodes" if side_nodes[0] else f"{seconds}s"
    plies = arg("--opening", 8, int)
    seed = arg("--seed", 1, int)
    adjudicate = arg("--adjudicate", 1000, int)
    max_plies = arg("--max-plies", 400, int)
    pgn_path = arg("--pgn")
    net_evals = {"ab".index(c) for c in arg("--net-evals", "")}
    random.seed(seed)
    print(f"uci_match: {names[0]} vs {names[1]} | {games} games | "
          f"{budget} a move | {plies} random plies, seed {seed} | "
          f"adjudicate {adjudicate or 'off'}", flush=True)

    restart_every = arg("--restart-every", 0, int)
    engines = [open_engine(a, arg("--a-opt")), open_engine(b, arg("--b-opt"))]
    pairs, record = [], [0, 0, 0]          # a's wins, draws, losses
    t0 = time.time()
    try:
        for p in range(games if no_swap else games // 2):
            if restart_every and p and p % restart_every == 0:
                for eng in engines:
                    eng.quit()
                engines = [open_engine(a, arg("--a-opt")), open_engine(b, arg("--b-opt"))]
            opening = random_opening(plies)
            pair = 0.0
            colours = (p % 2,) if no_swap else (0, 1)
            for white in colours:
                result, board, reason, scores = play(engines, white, opening, limits, adjudicate, max_plies, (seed, p, white))
                a_score = {"1-0": 1.0, "0-1": 0.0}.get(result, 0.5)
                if white == 1:
                    a_score = 1.0 - a_score
                pair += a_score / len(colours)
                record[0 if a_score == 1 else 1 if a_score == 0.5 else 2] += 1
                if pgn_path:
                    game = chess.pgn.Game.from_board(board)
                    add_evals(game, scores, net_evals)
                    game.headers.update({"White": names[white], "Black": names[1 - white],
                                         "Result": result, "Termination": reason,
                                         "Round": f"{p + 1}.{white + 1}", "Event": "uci_match"})
                    with open(pgn_path, "a") as f:
                        print(game, file=f, end="\n\n")
            pairs.append(pair)
            n = sum(record)
            mean = sum(pairs) / len(pairs)
            elo, lo, hi = elo_difference(pairs) if len(pairs) > 1 else (None, None, None)
            span = f"{elo:+.0f} ({lo:+.0f} to {hi:+.0f})" if elo is not None else "n/a"
            print(f"  {n:>5} games  {names[0]} +{record[0]} ={record[1]} -{record[2]}  "
                  f"{mean:.1%}  Elo {span}  ({time.time() - t0:.0f}s)", flush=True)
    finally:
        for eng in engines:
            eng.quit()


if __name__ == "__main__":
    main()
