"""
ab_match.py - the compiled alpha-beta engine (abengine/citrus_ab) against
search_v2.py's MCTS, at the same time per move.

Openings are random (match_v2.random_opening), each played with both
colours, and --seed fixes them so different nets meet the same openings.
The alpha-beta side gets its weights from export_net.py; the MCTS side
loads a checkpoint directly. Give both the same net to compare the two
searches, or different nets to compare nets under different searches.

Usage:
    python export_net.py --ckpt checkpoints/pd_b2c64_rand_best.pt \\
        --out abengine/b2c64.bin
    python ab_match.py --weights abengine/b2c64.bin \\
        --mcts-ckpt checkpoints/pd_b2c64_rand_best.pt --games 40 --time 1

Options:
    --weights     weight file for citrus_ab                      (required)
    --mcts-ckpt   checkpoint for the MCTS side                   (required)
    --games       games, an even number                         (default 20)
    --time        seconds per move for both sides              (default 1.0)
    --ab-nodes    instead of time: nodes per move for alpha-beta
    --mcts-sims   instead of time: simulations per move for MCTS
                  Fixed budgets make the result independent of the machine:
                  set them to what each engine manages in a second on the
                  Mac (13000 and 2700 for a 4x64 net against mix_best) to
                  play the Mac match on the cluster.
    --threads     citrus_ab threads                              (default 1)
    --seed        opening seed                                   (default 1)
    --engine      path to citrus_ab                (default abengine/citrus_ab)
    --pgn         write the games here
"""

import random
import sys
import time

import chess
import chess.engine
import chess.pgn

import search_v2
from match_v2 import elo_difference, random_opening


def arg(name, default=None, cast=str):
    if name in sys.argv:
        return cast(sys.argv[sys.argv.index(name) + 1])
    return default


def main():
    weights, ckpt = arg("--weights"), arg("--mcts-ckpt")
    if not weights or not ckpt:
        print(__doc__)
        sys.exit(1)
    games = arg("--games", 20, int)
    seconds = arg("--time", 1.0, float)
    ab_nodes = arg("--ab-nodes", 0, int)
    mcts_sims = arg("--mcts-sims", 0, int)
    threads = arg("--threads", 1, int)
    seed = arg("--seed", 1, int)
    pgn_path = arg("--pgn")

    engine = chess.engine.SimpleEngine.popen_uci(
        [arg("--engine", "abengine/citrus_ab"), "--weights", weights])
    if threads > 1:
        engine.configure({"Threads": threads})
    model, info = search_v2.load(ckpt)
    ab_limit = (chess.engine.Limit(nodes=ab_nodes) if ab_nodes
                else chess.engine.Limit(time=seconds))
    print(f"alpha-beta: {weights} ({threads} thread{'s' if threads > 1 else ''})"
          f"  vs  MCTS: {ckpt} ({info.get('blocks', 12)}x{info.get('channels', 256)})")
    budget = (f"alpha-beta {ab_nodes:,} nodes" if ab_nodes else f"alpha-beta {seconds}s")
    budget += (f", MCTS {mcts_sims:,} simulations" if mcts_sims else f", MCTS {seconds}s")
    print(f"{games} games, {budget} a move, 6-ply random openings, "
          f"seed {seed}\n", flush=True)
    ab_time = mcts_time = 0.0

    random.seed(seed)
    scores, depths, sims = [], [], []
    wins = draws = losses = 0
    opening = None
    for g in range(games):
        if g % 2 == 0:
            opening = random_opening(6)
        board = opening.copy()
        ab_white = g % 2 == 0
        search_v2.clear_cache()
        game_start = time.time()
        while not board.is_game_over(claim_draw=True) and board.ply() < 400:
            if (board.turn == chess.WHITE) == ab_white:
                t0 = time.time()
                result = engine.play(board, ab_limit, info=chess.engine.INFO_BASIC)
                ab_time += time.time() - t0
                move = result.move
                if result.info.get("depth"):
                    depths.append(result.info["depth"])
            else:
                t0 = time.time()
                if mcts_sims:
                    root = search_v2.run_search(model, board, mcts_sims)
                else:
                    root = search_v2.run_search(model, board, 10 ** 7,
                                                deadline=time.time() + seconds)
                mcts_time += time.time() - t0
                move, _ = search_v2.choose(root)
                sims.append(search_v2.visit_count(root))
            board.push(move)
        outcome = board.result(claim_draw=True)
        if outcome in ("1/2-1/2", "*"):
            draws += 1; score = 0.5; text = "draw"
        elif (outcome == "1-0") == ab_white:
            wins += 1; score = 1.0; text = "alpha-beta wins"
        else:
            losses += 1; score = 0.0; text = "MCTS wins"
        scores.append(score)
        reason = board.outcome(claim_draw=True)
        reason = reason.termination.name.lower() if reason else "move limit"
        print(f"game {g + 1:3d}/{games}  alpha-beta as "
              f"{'White' if ab_white else 'Black'}  {text:15s} ({reason}) | "
              f"+{wins} ={draws} -{losses}  {sum(scores) / len(scores):6.1%} | "
              f"{time.time() - game_start:.0f}s", flush=True)
        if pgn_path:
            game = chess.pgn.Game.from_board(board)
            game.headers["White"] = "alpha-beta" if ab_white else "MCTS"
            game.headers["Black"] = "MCTS" if ab_white else "alpha-beta"
            game.headers["Result"] = outcome
            with open(pgn_path, "a") as f:
                print(game, file=f, end="\n\n")
        engine.protocol.send_line("ucinewgame")

    engine.quit()
    print(f"\nalpha-beta: average depth {sum(depths) / max(len(depths), 1):.1f}, "
          f"{ab_time / max(len(depths), 1):.2f}s a move here"
          f"  |  MCTS: average {sum(sims) / max(len(sims), 1):,.0f} simulations, "
          f"{mcts_time / max(len(sims), 1):.2f}s a move here")
    diff, low, high = elo_difference(scores)
    if diff is None:
        print("one side scored everything - no Elo estimate")
    else:
        print(f"alpha-beta minus MCTS: {diff:+.0f} Elo "
              f"(95% interval {low:+.0f} to {high:+.0f})")


if __name__ == "__main__":
    main()
