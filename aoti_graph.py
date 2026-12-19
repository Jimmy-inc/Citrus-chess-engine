"""aoti_graph.py - can an AOTInductor package be recorded in a CUDA graph?
Tries the ways the engine could call it (Dec 14)."""
import time, statistics, traceback, sys
import torch
import torch._inductor
import numpy as np
from train_v2 import EVAL_RECORD, to_device
dev = torch.device("cuda")
B = 48
recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:B])
X = to_device(recs, dev, 400.0)[0].half()
ts = torch.jit.load("checkpoints/cf6m_gate_eval_fused.ts", map_location=dev).half().eval()
with torch.no_grad():
    ref = [t.float() for t in ts(X)]
torch.set_grad_enabled(False)

path = "checkpoints/cf6m_gate_eval_aoti.pt2"
loader = torch._inductor.aoti_load_package(path).loader
print("run signature:", loader.run.__doc__, flush=True)


def try_capture(name, call, mode):
    sx = X[:B].clone()
    s = torch.cuda.Stream()
    try:
        with torch.cuda.stream(s):
            for _ in range(3):
                call(sx)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, capture_error_mode=mode):
            out = call(sx)
        for _ in range(20): g.replay()
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(300): g.replay()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t) / 300 * 1e3
        ok = (out[1].float() - ref[1][:B]).abs().max().item()
        print(f"{name} [{mode}]: captured, {ms:.3f} ms, value max |diff| vs TorchScript {ok:.2e}", flush=True)
    except Exception as e:
        print(f"{name} [{mode}]: failed: {type(e).__name__}: {str(e).splitlines()[0][:200]}", flush=True)
        torch.cuda.synchronize()


for mode in ("thread_local", "relaxed"):
    try_capture("loader.run(inputs)", lambda x: loader.run([x]), mode)
    try_capture("loader.run(inputs, stream)",
                lambda x: loader.run([x], torch.cuda.current_stream().cuda_stream), mode)
