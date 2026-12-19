"""gate_speed.py - forward-pass time of cf6m_swa_fused.ts against the gated
exports (second value head + gate), float16 on the GPU, as the engine runs
them: plain TorchScript calls and CUDA-graph replays, batches 48 and 96.
Rounds alternate between nets so drift in clocks hits all of them alike.
    python gate_speed.py A.ts B.ts ...   (GPU node)
"""
import sys
import numpy as np
import torch
from train_v2 import EVAL_RECORD, to_device

dev = torch.device("cuda")
recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:96])
X = to_device(recs, dev, 400.0)[0].half()
nets = {p: torch.jit.load(p, map_location=dev).eval().half() for p in sys.argv[1:]}

def plain(m, x):
    return lambda: m(x)

def graphed(m, x):
    xs = x.clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.no_grad():
        for _ in range(5):
            m(xs)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g), torch.no_grad():
        m(xs)
    return g.replay

def ms(fn, iters=400):
    with torch.no_grad():
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(iters):
            fn()
        b.record()
        torch.cuda.synchronize()
    return a.elapsed_time(b) / iters

for bs in (48, 96):
    fns = {}
    for p, m in nets.items():
        with torch.no_grad():
            for _ in range(3):
                m(X[:bs])            # TorchScript's profiling runs
        fns[p] = {"plain": plain(m, X[:bs]), "graph": graphed(m, X[:bs])}
    res = {(p, k): [] for p in nets for k in ("plain", "graph")}
    for _ in range(7):
        for p in nets:
            for k in ("plain", "graph"):
                res[(p, k)].append(ms(fns[p][k]))
    print(f"batch {bs}: median ms per forward pass (7 rounds x 400)")
    base = {k: np.median(res[(sys.argv[1], k)]) for k in ("plain", "graph")}
    for p in nets:
        line = f"  {p.split('/')[-1]:36s}"
        for k in ("plain", "graph"):
            v = np.median(res[(p, k)])
            line += f"  {k} {v:6.3f} ({100 * (v / base[k] - 1):+5.1f}%)"
        print(line, flush=True)
