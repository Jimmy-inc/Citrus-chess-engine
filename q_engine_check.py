"""q_engine_check.py - the quiescence engine before a match (Dec 10).

1. Quiesce 0 against the bot's binary: fixed-node searches (one torch lane is
   deterministic) must give the same move, score and node count.
2. Speed and moves with Quiesce 1 at 2 s a move, against Quiesce 0.
Positions: one fixed game, as gpu2_speed.py.
"""
import statistics, sys
import chess, chess.engine
sys.path.insert(0, ".")
from gpu2_speed import LINE

NET = "checkpoints/cf6m_gate_eval_fused.ts"


def searches(launcher, opts, limit):
    eng = chess.engine.SimpleEngine.popen_uci(launcher)
    eng.configure(dict({"Checkpoint": NET, "Backend": "torch", "CPuct": 2.0}, **opts))
    board, res = chess.Board(), []
    for i, uci in enumerate(LINE):
        if i >= 4:
            eng.send_line = None
            r = eng.analyse(board, limit, game=object())     # a new game each time: no tree carried over
            res.append((r["pv"][0].uci(), r["score"].relative.score(mate_score=10000), r.get("nodes"), r.get("nps", 0)))
        board.push_uci(uci)
    eng.quit()
    return res


a = searches("./run_engine_bot_graph2.sh", {}, chess.engine.Limit(nodes=3000))
b = searches("./run_engine_q.sh", {"Quiesce": 0}, chess.engine.Limit(nodes=3000))
same = sum(x[:3] == y[:3] for x, y in zip(a, b))
print(f"Quiesce 0 vs the bot's binary, 3,000 nodes: {same}/{len(a)} identical (move, score, nodes)")
for x, y in zip(a, b):
    if x[:3] != y[:3]:
        print("  differ:", x[:3], y[:3])
for q in (0, 1):
    r = searches("./run_engine_q.sh", {"Quiesce": q}, chess.engine.Limit(time=2.0))
    print(f"Quiesce {q}, 2 s: median {statistics.median(x[3] for x in r):,.0f} nodes/s; "
          f"moves {' '.join(x[0] for x in r)}; scores {' '.join(str(x[1]) for x in r)}", flush=True)
