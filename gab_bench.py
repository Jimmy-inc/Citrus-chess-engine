"""gab_bench.py - forward-pass time, float16, batch 48, eager/compile + CUDA graph,
A4000 (Dec 17): the bot's cf6m (fused FastChessFormer from cf6m_swa.pt) against
random-weight ChessFormerV2 with Shaw positions (plain module) and with the
Geometric Attention Bias (pos_enc="gab"), same 8 x 256 x 256 shape."""
import time, statistics
import numpy as np
import torch
import search_v2
from chessformer import ChessFormerV2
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


m, _ = search_v2.load("checkpoints/cf6m_swa.pt")
nets = {
    "cf6m_swa fused (bot)": FastChessFormer(m.cpu(), True),
    "random Shaw, plain": ChessFormerV2(),
    "random GAB, plain": ChessFormerV2(pos_enc="gab"),
}
for name, net in nets.items():
    net = net.eval().to(dev).half()
    n = sum(p.numel() for p in net.parameters())
    with torch.no_grad():
        eager = timeit(graphed(net))
        comp = timeit(graphed(torch.compile(net, mode="default")))
    print(f"{name}: {n/1e6:.2f}M params, eager + graph {eager:.3f} ms, "
          f"compile + graph {comp:.3f} ms a pass at batch {B}", flush=True)
