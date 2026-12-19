"""fast_bench.py - where the bot net's forward pass spends its GPU time, and
what faster ways of running the same net give (Dec 14). A4000, float16,
batch 48, CUDA graphs as the engine runs them.
    python fast_bench.py [--profile] [--compile]
"""
import sys, time, statistics
import numpy as np
import torch
import torch.nn.functional as F
import train_gate_cf as tg
from chessformer_fast import GatedFastChessFormer
from train_v2 import EVAL_RECORD, to_device

dev = torch.device("cuda")
GATE = "checkpoints/cf6m_gate_eval.pt"
TS = "checkpoints/cf6m_gate_eval_fused.ts"
B = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--batch=")), 48))
recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:4096])
X = to_device(recs, dev, 400.0)[0].half()
N = (4096 // B) * B                      # whole batches only (an exported net has a fixed batch)


def build():
    g = torch.load(GATE, map_location="cpu")
    m, _ = tg.load_two_head(g["heads_ckpt"], torch.device("cpu"))
    gate = tg.Gate(); gate.load_state_dict(g["gate"]); gate.eval()
    return GatedFastChessFormer(m, gate, True, float(g.get("bt4_rescale", 1.0))).eval().to(dev).half()


def graphed(fn):
    sx = X[:B].clone()
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(s):
        for _ in range(3):
            fn(sx)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(g):
        out = fn(sx)
    return g, sx, out


def timed(g, iters=400):
    for _ in range(30):
        g.replay()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1e3


def check(name, fn, ref):
    with torch.no_grad():
        p, v = [], []
        for a in range(0, N, B):
            o = fn(X[a:a + B]); p.append(o[0].float()); v.append(o[1].float())
    p, v = torch.cat(p), torch.cat(v)
    print(f"  {name}: value max |diff| {(v - ref[1]).abs().max().item():.2e}, "
          f"same top move {(p.argmax(1) == ref[0].argmax(1)).float().mean().item():.2%}", flush=True)


ts = torch.jit.load(TS, map_location=dev).half().eval()
with torch.no_grad():
    ref = [torch.cat(t) for t in zip(*[(o[0].float(), o[1].float()) for o in
                                         (ts(X[a:a + B]) for a in range(0, N, B))])]
res = {}
g_ts = graphed(ts)
res["torchscript + graph"] = g_ts[0]
eager = build()
res["eager + graph"] = graphed(eager)[0]
check("eager", eager, ref)

if "--profile" in sys.argv:
    from torch.profiler import profile, ProfilerActivity
    g = g_ts[0]
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(20):
            g.replay()
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))

if "--aoti" in sys.argv:
    # AOTInductor: the compiled kernels in a package the C++ engine can load
    import torch._inductor
    path = "checkpoints/cf6m_gate_eval_aoti.pt2"
    with torch.no_grad():
        ep = torch.export.export(build(), (X[:B].clone(),))
        torch._inductor.aoti_compile_and_package(ep, package_path=path,
            inductor_configs={"max_autotune": "--autotune" in sys.argv})
    runner = torch._inductor.aoti_load_package(path)
    check("aoti", runner, ref)
    try:
        res["aoti + graph"] = graphed(lambda x: runner(x))[0]
    except Exception as e:
        print(f"  aoti graph capture failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
        g = None
        def plain():
            runner(X[:B])
        for _ in range(30): plain()
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(300): plain()
        torch.cuda.synchronize()
        print(f"  aoti without a graph: {(time.perf_counter() - t) / 300 * 1e3:.3f} ms", flush=True)

modes = [m for m in ("default", "max-autotune-no-cudagraphs") if f"--compile={m}" in sys.argv]
if modes:
    for mode in modes:
        try:
            c = torch.compile(build(), mode=mode, dynamic=False)
            with torch.no_grad():
                c(X[:B])
            res[f"compile {mode} + graph"] = graphed(c)[0]
            check(f"compile {mode}", c, ref)
        except Exception as e:
            print(f"  compile {mode} failed: {type(e).__name__}: {str(e)[:300]}", flush=True)

times = {k: [] for k in res}
for _ in range(5):
    for k, g in res.items():
        times[k].append(timed(g))
for k, v in times.items():
    print(f"{k:<45} batch {B}: {statistics.median(v):.3f} ms", flush=True)
