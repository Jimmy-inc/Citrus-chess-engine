"""attn_bench.py - a cheaper form of the Shaw relative-position attention
(Dec 15). The fast export expands the 225-entry position tables a_q, a_k, a_v
to 64 x 64 per head and contracts them with einsums that need permutes
(strided copies, a third of the pass's GPU time on Dec 14). The same numbers
come from the 225-entry tables directly:

    q_ak[b,h,i,j] = (q[b,i,h] . a_k[r(i,j),h])  =  T[b,h,i, r(i,j)],  T = q @ a_k^T
    aq_k[b,h,i,j] = (a_q[r(i,j),h] . k[b,j,h])  =  U[b,h,j, r(i,j)],  U = k @ a_q^T
    out_av[b,i,h] = sum_j attn[b,h,i,j] a_v[r(i,j),h]  =  A @ a_v,
                    A[b,h,i,r] = attn[b,h,i,j] where r(i,j) = r, else 0
                    (each r occurs at most once in a row i, so A is a scatter
                    with no collisions)

so every contraction is a plain batched matmul over (b, h) against a small
table, plus gathers. Times both forms under torch.compile + CUDA graph (what
AOTInductor runs) at batch 48, float16, checks they agree, and profiles the
compiled kernels.
    python attn_bench.py [--ckpt X.pt | --gate G.pt] [--batch=48] [--profile]
"""
import sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import search_v2
import train_gate_cf as tg
from chessformer_fast import FastChessFormer, GatedFastChessFormer
from train_v2 import EVAL_RECORD, to_device

dev = torch.device("cuda")
B = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--batch=")), 48))
recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:4096])
X = to_device(recs, dev, 400.0)[0].half()
N = (4096 // B) * B


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


class TableAttention(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.n_heads, self.d_head, self.scale = attn.n_heads, attn.d_head, attn.scale
        self.qkv, self.out = attn.qkv, attn.out
        H, Dh = self.n_heads, self.d_head
        rel = attn.rel_idx.long()                                  # (64, 64) -> 0..224
        i = torch.arange(64).view(64, 1).expand(64, 64)
        j = torch.arange(64).view(1, 64).expand(64, 64)
        with torch.no_grad():
            aq_ak = torch.einsum("ijhd,ijhd->hij", attn.a_q[rel], attn.a_k[rel]).unsqueeze(0)
            # tables as (H, Dh, 225) for q @ table, and (H, 225, Dh) for A @ a_v
            self.register_buffer("ak_t", attn.a_k.detach().permute(1, 2, 0).contiguous())
            self.register_buffer("aq_t", attn.a_q.detach().permute(1, 2, 0).contiguous())
            self.register_buffer("av_t", attn.a_v.detach().permute(1, 0, 2).contiguous())
            self.register_buffer("aq_ak", aq_ak.contiguous())
        self.register_buffer("idx_q", (i * 225 + rel).reshape(-1).clone())   # into T (i, r)
        self.register_buffer("idx_k", (j * 225 + rel).reshape(-1).clone())   # into U (j, r)

    def forward(self, x):
        H, Dh = self.n_heads, self.d_head
        qkv = self.qkv(x).view(-1, 64, 3, H, Dh).permute(2, 0, 3, 1, 4)   # (3, B, H, 64, Dh)
        q, k, v = qkv[0], qkv[1], qkv[2]
        Bn = q.shape[0]
        qk = q @ k.transpose(-1, -2)                                     # (B, H, 64, 64)
        T = (q @ self.ak_t).reshape(Bn, H, 64 * 225)
        U = (k @ self.aq_t).reshape(Bn, H, 64 * 225)
        rel_logits = (T[:, :, self.idx_q] + U[:, :, self.idx_k]).view(Bn, H, 64, 64)
        attn = F.softmax((qk + rel_logits + self.aq_ak) * self.scale, dim=-1)
        out_v = attn @ v                                                 # (B, H, 64, Dh)
        A = attn.new_zeros(Bn, H, 64 * 225)
        A = A.index_copy(2, self.idx_q, attn.reshape(Bn, H, 4096))
        out_av = A.view(Bn, H, 64, 225) @ self.av_t                      # (B, H, 64, Dh)
        return self.out((out_v + out_av).transpose(1, 2).reshape(-1, 64, H * Dh))


def build(table):
    if "--gate" in sys.argv:
        g = torch.load(arg("--gate"), map_location="cpu")
        m, _ = tg.load_two_head(g["heads_ckpt"], torch.device("cpu"))
        gate = tg.Gate(); gate.load_state_dict(g["gate"]); gate.eval()
        net = GatedFastChessFormer(m, gate, True, float(g.get("bt4_rescale", 1.0)))
    else:
        m, _ = search_v2.load(arg("--ckpt", "checkpoints/cf6m_swa.pt"))
        m = m.cpu().float().eval()
        net = FastChessFormer(m, True)
    if table:
        for fb, b in zip(net.blocks, m.blocks):
            fb.attn = TableAttention(b.attn)
    return net.eval().to(dev).half()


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


def timed(g, iters=500):
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1e3


def outputs(fn):
    with torch.no_grad():
        p, v = [], []
        for a in range(0, N, B):
            o = fn(X[a:a + B]); p.append(o[0].float()); v.append(o[1].float())
    return torch.cat(p), torch.cat(v)


# float32 reference: the expanded form
ref_net = build(False).float()
with torch.no_grad():
    ref = [torch.cat(t) for t in zip(*[(o[0].float(), o[1].float()) for o in
                                         (ref_net(X[a:a + B].float()) for a in range(0, N, B))])]
del ref_net
t32 = build(True).float()
with torch.no_grad():
    o32 = [torch.cat(t) for t in zip(*[(o[0].float(), o[1].float()) for o in
                                         (t32(X[a:a + B].float()) for a in range(0, N, B))])]
print(f"float32, table vs expanded: policy max |diff| {(o32[0] - ref[0]).abs().max().item():.2e}, "
      f"value max |diff| {(o32[1] - ref[1]).abs().max().item():.2e}", flush=True)
del t32

results = {}
for name, table in (("expanded", False), ("table", True)):
    for comp in (False, True):
        net = build(table)
        fn = torch.compile(net, dynamic=False) if comp else net
        p, v = outputs(fn)
        tag = f"{name}{' + compile' if comp else ''}"
        g = graphed(fn)
        ms = timed(g[0])
        results[tag] = ms
        print(f"{tag:22s} {ms:.3f} ms  (fp16 vs fp32 ref: value max {(v - ref[1]).abs().max().item():.2e}, "
              f"mean {(v - ref[1]).abs().mean().item():.1e}, top move "
              f"{(p.argmax(1) == ref[0].argmax(1)).float().mean().item():.2%})", flush=True)
        if "--profile" in sys.argv and comp:
            from torch.profiler import profile, ProfilerActivity
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(20):
                    g[0].replay()
                torch.cuda.synchronize()
            print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15), flush=True)
        del g, fn, net
        torch.cuda.empty_cache()
