"""
cf_graphs.py - how fast can cf6m's forward pass get on this GPU, and is it still
the same net? Times one pass in float16 at the engine's batch sizes for:
TorchScript (as the engine runs it now), CUDA graphs (record the pass once,
replay it with one launch), torch.compile (fused kernels written by Inductor,
with and without CUDA graphs) and AOTInductor (the same, compiled ahead of
time into a library the C++ engine could load). Accuracy against a float32
reference on 4,096 real positions.
    python cf_graphs.py            (GPU node)
"""
import copy
import time
import traceback

import numpy as np
import torch

import search_v2
from chessformer_fast import FastChessFormer
from train_v2 import EVAL_RECORD, to_device

dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True
recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:4096])
X = to_device(recs, dev, 400.0)[0]                       # (4096, 17, 8, 8) float32
base, _ = search_v2.load("checkpoints/cf6m_swa.pt")
base = base.to(dev).eval()
with torch.no_grad():
    REF_P, REF_V = FastChessFormer(base, False).eval()(X)    # float32 reference, exact export


def fresh(fused=True):
    return FastChessFormer(copy.deepcopy(base), fused).eval().half()


def timed(fn, x, iters=300):
    with torch.no_grad():
        for _ in range(30):
            fn(x)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(iters):
            fn(x)
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1e3


def graphed(fn, B):
    """fn recorded as a CUDA graph at batch B: copy the input in, replay."""
    static_x = X[:B].half().clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(s):
        for _ in range(3):
            fn(static_x)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(g):
        out = fn(static_x)

    def run(x):
        static_x.copy_(x)
        g.replay()
        return out
    return run


def accuracy(fn, B):
    """Max |value diff| and top-move agreement against the float32 reference."""
    ps, vs = [], []
    with torch.no_grad():
        for i in range(0, len(X), B):
            x = X[i:i + B].half()
            n = len(x)
            if n < B:
                x = torch.cat([x, x[:1].expand(B - n, -1, -1, -1)])
            p, v = fn(x)
            ps.append(p[:n].float().clone()); vs.append(v[:n].float().reshape(-1).clone())
    p, v = torch.cat(ps), torch.cat(vs)
    return (v - REF_V).abs().max().item(), (p.argmax(1) == REF_P.argmax(1)).float().mean().item()


def report(name, make, sizes=(48, 96)):
    try:
        t0 = time.time()
        out = []
        for B in sizes:
            fn = make(B)
            ms = timed(fn, X[:B].half())
            out.append(f"batch {B}: {ms:.2f} ms ({B / ms * 1e3:,.0f} pos/s)")
            if B == sizes[0]:
                dv, top = accuracy(fn, B)
        print(f"{name:34s} " + " | ".join(out) + f" | max |value diff| {dv:.4f}, same top move {top:.2%}"
              f"  [{time.time() - t0:.0f} s incl. building]", flush=True)
    except Exception as e:
        print(f"{name:34s} FAILED: {type(e).__name__}: {str(e).strip().splitlines()[0][:300]}", flush=True)
        traceback.print_exc(limit=2)


print(f"torch {torch.__version__}, {torch.cuda.get_device_name()}", flush=True)
ts = torch.jit.load("checkpoints/cf6m_swa_fused.ts", map_location=dev).eval().half()
report("TorchScript fused (engine today)", lambda B: ts)
report("TorchScript fused + CUDA graph", lambda B: graphed(ts, B))
eager = fresh()
report("eager fused", lambda B: eager)
report("eager fused + CUDA graph", lambda B: graphed(eager, B), sizes=(48, 96, 192))
cnn = torch.jit.load("checkpoints/l12wk_cos_final.ts", map_location=dev).eval().half()
report("l12wk_cos TorchScript (reference)", lambda B: cnn)
report("l12wk_cos + CUDA graph (reference)", lambda B: graphed(cnn, B), sizes=(48, 96, 192))

compiled = torch.compile(fresh(), mode="max-autotune-no-cudagraphs", dynamic=False)
report("torch.compile (fused kernels)", lambda B: compiled)
report("torch.compile + CUDA graph", lambda B: graphed(compiled, B), sizes=(48, 96, 192))


def aoti(B):
    m = fresh()
    with torch.no_grad():
        ep = torch.export.export(m, (X[:B].half(),))
        path = torch._inductor.aoti_compile_and_package(ep, package_path=f"/tmp/cf6m_aoti_b{B}.pt2")
    runner = torch._inductor.aoti_load_package(path)
    return lambda x: runner(x)
report("AOTInductor", aoti)
report("AOTInductor + CUDA graph", lambda B: graphed(aoti(B), B))
print("done", flush=True)
