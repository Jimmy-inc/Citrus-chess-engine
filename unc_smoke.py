"""
unc_smoke.py - checks for the UncPower engine (Dec 8). On 16 match positions at a
fixed node count: (1) v2cpp_unc with UncPower 0 must play as v2cpp_graph2 (same
move, score and node count); (2) the export with the error output, UncPower 0,
against the plain export; (3) UncPower 0.5 and 1: the mean factor the engine reports.
"""
import random
import sys

import chess
import chess.engine
import chess.pgn

NET = "checkpoints/cf6m_gate_eval_fused.ts"
NET_ERR = "checkpoints/cf6m_gate_eval_fused_err.ts"
NODES = int(sys.argv[1]) if len(sys.argv) > 1 else 4000

random.seed(3)
boards = []
with open("data/citrus_vs_lc0_s2.pgn") as f:
    while (g := chess.pgn.read_game(f)) is not None and len(boards) < 400:
        boards += [n.board() for n in g.mainline()][8:]
boards = [b for b in random.sample(boards, 16) if not b.is_game_over()]


def run(launcher, net, power):
    eng = chess.engine.SimpleEngine.popen_uci(launcher)
    opts = {"Checkpoint": net, "Backend": "torch", "CPuct": "2.0"}
    if power is not None:
        opts["UncPower"] = str(power)
    eng.configure(opts)
    out = []
    for b in boards:
        strings = []
        with eng.analysis(b, chess.engine.Limit(nodes=NODES)) as an:
            for info in an:
                if "string" in info:
                    strings.append(info["string"])
            res = an.info
        bm = an.wait().move if hasattr(an, "wait") else None
        out.append((str(res.get("pv", [None])[0]), res.get("score").relative.score(mate_score=10000) if res.get("score") else None,
                    res.get("nodes"), [s for s in strings if s.startswith("unc")]))
        eng.protocol.send_line("ucinewgame")
    eng.quit()
    return out


runs = {
    "graph2 plain": run("./run_engine_bot_graph2.sh", NET, None),
    "unc plain p0": run("./run_engine_unc.sh", NET, 0.0),
    "unc err p0": run("./run_engine_unc.sh", NET_ERR, 0.0),
    "unc err p0.5": run("./run_engine_unc.sh", NET_ERR, 0.5),
    "unc err p1": run("./run_engine_unc.sh", NET_ERR, 1.0),
}
base = runs["graph2 plain"]
for name, r in runs.items():
    same = sum(a[0] == b[0] for a, b in zip(base, r))
    ident = sum(a[:3] == b[:3] for a, b in zip(base, r))
    facs = [s for x in r for s in x[3]]
    print(f"{name:14s} same move as graph2 {same}/{len(base)}, identical (move, score, nodes) {ident}/{len(base)}"
          + (f"; e.g. {facs[:3]}" if facs else ""))
for i, b in enumerate(boards):
    print(b.fen(), " | ".join(f"{r[i][0]} {r[i][1]}" for r in runs.values()))
