"""width_bench.py - forward-pass time of bigger ChessFormers (random weights),
fused TorchScript + CUDA graph, float16, A4000, batch 48 as the engine runs
it (Dec 14). Is a wider or deeper transformer nearly free at this batch?"""
import time, statistics
import torch
from chessformer import ChessFormerV2
from chessformer_fast import FastChessFormer

dev = torch.device("cuda")
B = 48
X = torch.randn(B, 17, 8, 8, device=dev).half()


def graph_time(net):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    sx = X.clone()
    with torch.no_grad(), torch.cuda.stream(s):
        for _ in range(3):
            net(sx)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(g):
        net(sx)
    out = []
    for _ in range(5):
        for _ in range(20): g.replay()
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(200): g.replay()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t) / 200 * 1e3)
    return statistics.median(out)


for layers, d, heads, ff in [(8, 256, 8, 256), (8, 384, 12, 384), (8, 512, 16, 512), (8, 256, 8, 1024),
                             (8, 384, 12, 1536), (12, 256, 8, 256), (10, 384, 12, 768), (12, 512, 16, 1024)]:
    m = ChessFormerV2(layers=layers, d_model=d, n_heads=heads, d_ff=ff)
    params = sum(p.numel() for p in m.parameters())
    with torch.no_grad():
        fast = FastChessFormer(m, True).eval()
        ts = torch.jit.trace(fast, torch.zeros(2, 17, 8, 8), check_trace=False)
    ts = ts.to(dev).half()
    print(f"layers {layers:>2} d {d} heads {heads:>2} ff {ff:>4}: {params / 1e6:5.2f}M params, "
          f"{graph_time(ts):.3f} ms a batch of {B}", flush=True)
