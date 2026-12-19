import chess, chess.engine
fens = [l.strip() for l in open("data/bench40.fen")][:8]
res = {}
for name, launcher, opts in [("aoti", "./run_engine_bot_aoti.sh", {}), ("pt1.0", "./run_engine_bot_pt.sh", {"PolicyTemp": "1.0"}),
                             ("pt1.5", "./run_engine_bot_pt.sh", {"PolicyTemp": "1.5"})]:
    e = chess.engine.SimpleEngine.popen_uci(launcher)
    e.configure({"Checkpoint": "checkpoints/cf6m_gate_eval_fused.ts", "Backend": "torch", "CPuct": "2.0", **opts})
    out = []
    for f in fens:
        r = e.analyse(chess.Board(f), chess.engine.Limit(nodes=8000))
        out.append((r["pv"][0].uci(), r["score"].relative.score(mate_score=10000), r.get("nodes")))
    e.quit(); res[name] = out
    print(name, out, flush=True)
print("pt1.0 == aoti:", res["pt1.0"] == res["aoti"], "| pt1.5 moves differ in", sum(a[0] != b[0] for a, b in zip(res["aoti"], res["pt1.5"])), "of 8")
