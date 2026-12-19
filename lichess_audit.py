"""
lichess_audit.py (Dec 15): what the live bot's non-wins look like.

    python lichess_audit.py summary data/lichess_audit/games.pgn
    python lichess_audit.py analyse data/lichess_audit/games.pgn OUT.jsonl [--nodes N] [--workers W]
    python lichess_audit.py report OUT.jsonl

summary: results by colour, speed, opponent (bot or human, rating band), how games
ended, clock left at the end.
analyse: Stockfish 19 scores every position of every game the bot did not win
(nodes per position), from the bot's side, plus its clock. One JSON line a game.
report: for losses, the bot's worst move (largest drop in expected score), its
phase and clock; for draws, whether the bot had been winning (conversion).
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict

import chess
import chess.engine
import chess.pgn

BOT = "jimmy_inc3710"
SF = "./stockfish19"


def games(path):
    with open(path) as f:
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                return
            h = g.headers
            if BOT not in (h.get("White", "").lower(), h.get("Black", "").lower()):
                continue
            yield g


def side(g):
    return chess.WHITE if g.headers["White"].lower() == BOT else chess.BLACK


def score_for(g, colour):
    r = g.headers["Result"]
    if r == "1/2-1/2":
        return 0.5
    if r == "*":
        return None
    white_won = r == "1-0"
    return 1.0 if white_won == (colour == chess.WHITE) else 0.0


def speed(g):
    ev = g.headers.get("Event", "")
    for s in ("bullet", "blitz", "rapid", "classical"):
        if s in ev:
            return s
    return ev


def band(elo):
    try:
        e = int(elo)
    except ValueError:
        return "?"
    return f"{e // 100 * 100}s"


def summary(path):
    rows = []
    for g in games(path):
        c = side(g)
        s = score_for(g, c)
        if s is None:
            continue
        h = g.headers
        opp = "Black" if c == chess.WHITE else "White"
        rows.append(dict(id=h.get("GameId"), colour="white" if c else "black", score=s,
                         speed=speed(g), opp_title=h.get(opp + "Title", "human") or "human",
                         opp_elo=h.get(opp + "Elo", "?"), term=h.get("Termination", "?"),
                         rated="rated" in h.get("Event", "")))

    def line(name, rs):
        n = len(rs)
        if not n:
            return
        w = sum(r["score"] == 1 for r in rs)
        d = sum(r["score"] == 0.5 for r in rs)
        l = n - w - d
        print(f"  {name:28s} {n:5d}  +{w} ={d} -{l}  {100 * (w + d / 2) / n:5.1f}%")

    print(f"{len(rows)} finished games")
    line("all", rows)
    for key in ("speed", "colour", "opp_title", "term", "rated"):
        print(f"by {key}:")
        for k, n in Counter(r[key] for r in rows).most_common():
            line(str(k), [r for r in rows if r[key] == k])
    print("by opponent rating:")
    for k in sorted({band(r["opp_elo"]) for r in rows}):
        line(k, [r for r in rows if band(r["opp_elo"]) == k])
    print("non-wins:")
    for r in rows:
        if r["score"] < 1:
            print(f"  {r['id']} {r['speed']} {r['colour']} {r['score']} vs {r['opp_title']} "
                  f"{r['opp_elo']} {r['term']}")


CLK = re.compile(r"\[%clk (\d+):(\d+):(\d+(?:\.\d+)?)\]")


def clock(node):
    m = CLK.search(node.comment or "")
    if not m:
        return None
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def expected(cp):
    # Lichess's win-probability curve, as a 0..1 expected score
    return 1 / (1 + math.exp(-0.00368208 * cp))


def analyse_game(args):
    pgn_text, nodes = args
    import io
    g = chess.pgn.read_game(io.StringIO(pgn_text))
    c = side(g)
    eng = chess.engine.SimpleEngine.popen_uci(SF)
    eng.configure({"Threads": 1, "Hash": 64})
    out = dict(id=g.headers.get("GameId"), colour="white" if c else "black",
               score=score_for(g, c), speed=speed(g), term=g.headers.get("Termination"),
               opp=g.headers.get("Black" if c else "White"), plies=[])
    b = g.board()
    node = g
    while True:
        info = eng.analyse(b, chess.engine.Limit(nodes=nodes))
        sc = info["score"].pov(c)
        cp = sc.score(mate_score=10000)
        nxt = node.variations[0] if node.variations else None
        out["plies"].append(dict(ply=b.ply(), bot_to_move=b.turn == c, cp=cp,
                                 mate=sc.mate(), pieces=chess.popcount(b.occupied),
                                 move=nxt.move.uci() if nxt else None,
                                 clock=clock(nxt) if nxt else None))
        if nxt is None:
            break
        b.push(nxt.move)
        node = nxt
    eng.quit()
    return out


def analyse(path, out_path, nodes=400000, workers=8):
    from multiprocessing import Pool
    todo = []
    for g in games(path):
        s = score_for(g, side(g))
        if s is not None and s < 1:
            todo.append((str(g), nodes))
    print(f"{len(todo)} non-wins to analyse at {nodes} nodes a position", flush=True)
    with Pool(workers) as p, open(out_path, "w") as f:
        for i, r in enumerate(p.imap_unordered(analyse_game, todo)):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"  {i + 1}/{len(todo)} {r['id']}", flush=True)


def phase(pieces):
    return "opening/middle (>20)" if pieces > 20 else ("middle (11-20)" if pieces > 10 else "endgame (<=10)")


def report(path):
    recs = [json.loads(l) for l in open(path)]
    losses = [r for r in recs if r["score"] == 0]
    draws = [r for r in recs if r["score"] == 0.5]
    print(f"{len(losses)} losses, {len(draws)} draws")
    worst_phase = Counter()
    print("losses: the bot's worst move (expected score before -> after, by SF19)")
    for r in losses:
        p = r["plies"]
        best = None
        for i in range(len(p) - 1):
            if not p[i]["bot_to_move"]:
                continue
            drop = expected(p[i]["cp"]) - expected(p[i + 1]["cp"])
            if best is None or drop > best[0]:
                best = (drop, i)
        if best is None:
            continue
        drop, i = best
        peak = max(expected(q["cp"]) for q in p)
        worst_phase[phase(p[i]["pieces"])] += 1
        print(f"  {r['id']} {r['colour']:5s} vs {r['opp']:20s} {r['term']:12s} ply {p[i]['ply']:3d} "
              f"{p[i]['move']} {expected(p[i]['cp']):.2f} -> {expected(p[i + 1]['cp']):.2f} "
              f"pieces {p[i]['pieces']:2d} clock {p[i]['clock']} best-ever {peak:.2f}")
    print("worst move by phase:", dict(worst_phase))
    print("draws: highest expected score the bot reached (SF19), and where")
    won_draws = 0
    for r in draws:
        p = r["plies"]
        i = max(range(len(p)), key=lambda k: p[k]["cp"])
        if expected(p[i]["cp"]) >= 0.85:
            won_draws += 1
        print(f"  {r['id']} {r['colour']:5s} vs {r['opp']:20s} {r['term']:22s} peak {expected(p[i]['cp']):.2f} "
              f"({p[i]['cp']} cp) at ply {p[i]['ply']}, pieces {p[i]['pieces']}, final {p[-1]['cp']} cp")
    print(f"draws where the bot had reached >= 0.85 expected score: {won_draws} of {len(draws)}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "summary":
        summary(sys.argv[2])
    elif cmd == "analyse":
        a = sys.argv[2:]
        nodes = int(a[a.index("--nodes") + 1]) if "--nodes" in a else 400000
        workers = int(a[a.index("--workers") + 1]) if "--workers" in a else 8
        analyse(a[0], a[1], nodes, workers)
    elif cmd == "report":
        report(sys.argv[2])
