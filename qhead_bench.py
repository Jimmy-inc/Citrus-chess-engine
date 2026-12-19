"""qhead_bench.py - what the capture-value head costs (Dec 11).

1. Forward pass: the bot's net (gate) against the same net with the head
   (third output), float16, CUDA graph at batch 48 as the engine runs it,
   timed alternately over several rounds; plus the engine's extra gather.
2. Engine nodes/s, one torch lane, CUDA graphs, 2 s a move over one fixed
   line (gpu2_speed.py's), for each "LAUNCHER|NET|OPTION=V,..." config,
   run twice in alternating order.
    python qhead_bench.py GATE.ts QHEAD.ts CONFIG [CONFIG ...]
"""
import statistics, sys, time
import numpy as np
import torch
import chess, chess.engine
from train_v2 import EVAL_RECORD, to_device
from gpu2_speed import LINE

dev = torch.device("cuda")
gate_p, qh_p, configs = sys.argv[1], sys.argv[2], sys.argv[3:]
recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:48])
X = to_device(recs, dev, 400.0)[0].half()


def graphed(net):
    sx = X.clone()
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(s):
        for _ in range(3):
            net(sx)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(g):
        out = net(sx)
    return g, out


def timed(fn, iters=500):
    for _ in range(30):
        fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1e3


nets = {k: torch.jit.load(p, map_location=dev).half().eval() for k, p in (("gate", gate_p), ("gate+head", qh_p))}
graphs = {k: graphed(n) for k, n in nets.items()}
q = graphs["gate+head"][1][2]
idx = torch.randint(0, q.shape[1], (48, 35), device=dev)
res = {k: [] for k in list(graphs) + ["gather"]}
for _ in range(7):
    for k, (g, _) in graphs.items():
        res[k].append(timed(g.replay))
    res["gather"].append(timed(lambda: q.gather(1, idx).float().cpu()))
med = {k: statistics.median(v) for k, v in res.items()}
print(f"forward pass, batch 48, CUDA graph, median of 7 rounds: gate {med['gate']:.3f} ms, "
      f"gate+head {med['gate+head']:.3f} ms (+{(med['gate+head'] / med['gate'] - 1):.1%}); "
      f"extra gather + copy to the CPU {med['gather']:.3f} ms (as a separate call; in the engine it "
      f"rides in the copy that already happens)", flush=True)


def nps(cfg, secs=2.0):
    launcher, net, opts = cfg.split("|")
    eng = chess.engine.SimpleEngine.popen_uci(launcher)
    o = {"Checkpoint": net, "Backend": "torch", "CPuct": 2.0}
    for kv in filter(None, opts.split(",")):
        k, v = kv.split("="); o[k] = v
    eng.configure(o); eng.ping()
    board, out = chess.Board(), []
    for i, uci in enumerate(LINE):
        if i >= 4:
            out.append(eng.analyse(board, chess.engine.Limit(time=secs)).get("nps", 0))
        board.push_uci(uci)
    eng.quit()
    return statistics.median(out)


got = {c: [] for c in configs}
for order in (configs, configs[::-1]):
    for c in order:
        got[c].append(nps(c))
        print(f"  {c}: {got[c][-1]:,.0f} nodes/s", flush=True)
base = statistics.mean(got[configs[0]])
for c in configs:
    m = statistics.mean(got[c])
    print(f"engine {c}: {m:,.0f} nodes/s, {m / base:.3f} of the first", flush=True)
