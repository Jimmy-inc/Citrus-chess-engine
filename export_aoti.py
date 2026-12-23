"""export_aoti.py - the bot's net compiled ahead of time by Inductor, for the
C++ engine's V2CPP_AOTI=1 lanes (Dec 14).

torch.compile's fused Triton kernels take the transformer's forward pass from
3.2-3.3 ms to ~2.5 ms at batch 48 on an A4000 (fast_bench.py): a third of the
TorchScript pass was strided copies feeding the relative-position einsums.
AOTInductor packages the same kernels as a .pt2 the engine loads with
libtorch. The package has a fixed batch (the engine's lane batch, 48) and
float16 inputs; the engine records it in a CUDA graph per lane.

    python export_aoti.py --gate checkpoints/cf6m_gate_eval.pt --like checkpoints/cf6m_gate_eval_fused.ts
      (writes checkpoints/cf6m_gate_eval_fused.pt2, beside the .ts the engine is given)
    python export_aoti.py --ckpt checkpoints/cf6m_swa.pt --like checkpoints/cf6m_swa_fused.ts
"""
import sys
import numpy as np
import torch
import torch._inductor
from train_v2 import EVAL_RECORD, to_device


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


dev = torch.device("cuda")
B = int(arg("--batch", 48))
like = arg("--like")
out = arg("--out", like[:-3] + ".pt2" if like and like.endswith(".ts") else None)
if "--gate" in sys.argv:
    import train_gate_cf as tg
    from chessformer_fast import GatedFastChessFormer
    g = torch.load(arg("--gate"), map_location="cpu")
    m, _ = tg.load_two_head(g["heads_ckpt"], torch.device("cpu"))
    gate = tg.Gate(); gate.load_state_dict(g["gate"]); gate.eval()
    net = GatedFastChessFormer(m, gate, True, float(g.get("bt4_rescale", 1.0)))
else:
    import search_v2
    from chessformer_fast import FastChessFormer
    m, ck = search_v2.load(arg("--ckpt"))
    if ck.get("pos_enc") == "gab":      # Dec 18: GAB nets are traced as they are
        from export_gab import Wrap
        net = Wrap(m.cpu())
    else:
        net = FastChessFormer(m.cpu(), True)
net = net.eval().to(dev).half()
torch.set_grad_enabled(False)
recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:4080])
X = to_device(recs, dev, 400.0)[0].half()
ep = torch.export.export(net, (X[:B].clone(),))
torch._inductor.aoti_compile_and_package(ep, package_path=out)
runner = torch._inductor.aoti_load_package(out)
ts = torch.jit.load(like, map_location=dev).half().eval() if like else None
vd, same, n = 0.0, 0, 0
for a in range(0, len(X) - B + 1, B):
    p, v = runner(X[a:a + B])
    rp, rv = ts(X[a:a + B]) if ts is not None else net(X[a:a + B])
    vd = max(vd, (v.float() - rv.float()).abs().max().item())
    same += (p.argmax(1) == rp.argmax(1)).sum().item(); n += B
print(f"{out}: batch {B}; against {like or 'the eager net'} on {n} positions: value max |diff| {vd:.2e}, "
      f"same top move {same / n:.2%}")
