"""spr_smoke.py: SmartPrune on 24 bench positions with a clock (20 s + 0.3 s, budget
~0.9 s a move): time used, nodes, moves, against SmartPrune 0."""
import sys, time, chess, chess.engine
fens = [l.strip() for l in open("data/bench40.fen") if l.strip()][:24]
def run(sp):
    e = chess.engine.SimpleEngine.popen_uci("./run_engine_bot_spr.sh")
    e.configure({"Checkpoint": "checkpoints/cf6m_gate_eval_fused.ts", "Backend": "torch", "CPuct": "2.0",
                 "SmartPrune": str(sp)})
    e.play(chess.Board(), chess.engine.Limit(time=1.0))          # warm-up
    out = []
    for f in fens:
        b = chess.Board(f)
        e.protocol.send_line("ucinewgame") if False else None
        t = time.monotonic()
        r = e.play(b, chess.engine.Limit(white_clock=20, black_clock=20, white_inc=0.3, black_inc=0.3),
                   info=chess.engine.INFO_ALL)
        out.append((time.monotonic() - t, r.info.get("nodes", 0), r.move.uci(), "smartstop" in str(r.info.get("string", ""))))
    e.quit()
    return out
res = {sp: run(sp) for sp in (0, 1.33, 1.0)}
for sp, o in res.items():
    ts = [x[0] for x in o]
    same = sum(a[2] == b[2] for a, b in zip(o, res[0]))
    print(f"SmartPrune {sp}: mean time {sum(ts)/len(ts):.3f} s, min {min(ts):.3f}, "
          f"stopped early {sum(x[3] for x in o)}/{len(o)}, same move as 0: {same}/{len(o)}, "
          f"mean nodes {sum(x[1] for x in o)/len(o):.0f}", flush=True)
