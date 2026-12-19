"""pa_bench.py A.pt B.pt ... - forward-pass time of cf6m-style nets as the bot
runs them (fused FastChessFormer, float16, batch 48, torch.compile + CUDA
graph, which is close to the engine's AOTI path), A4000 (Dec 16)."""
import sys, time, statistics
import numpy as np
import torch
import search_v2
from chessformer_fast import FastChessFormer
from train_v2 import EVAL_RECORD, to_device

dev = torch.device("cuda")
B = 48
recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:B])
X = to_device(recs, dev, 400.0)[0].half()


def graphed(fn):
    sx = X.clone()
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(s):
        for _ in range(3):
            fn(sx)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(g):
        fn(sx)
    return g


def timeit(g, reps=300):
    ts = []
    for _ in range(5):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(reps):
            g.replay()
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t) / reps * 1e3)
    return statistics.median(ts)


for path in sys.argv[1:]:
    m, _ = search_v2.load(path)
    net = FastChessFormer(m.cpu(), True).eval().to(dev).half()
    with torch.no_grad():
        eager = timeit(graphed(net))
        comp = timeit(graphed(torch.compile(net, mode="default")))
    print(f"{path}: eager + graph {eager:.3f} ms, compile + graph {comp:.3f} ms a pass at batch {B}", flush=True)
