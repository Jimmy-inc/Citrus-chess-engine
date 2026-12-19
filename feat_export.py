"""feat_export.py - the bot's net (SF + BT4 eval gate) with a third output: a
32-number summary of the value head's hidden layer, for the engine's online
value correction (FeatLambda, Dec 14).

The SF head is value_fc = Linear(1024, 256) -> ReLU -> Linear(256, 1) -> tanh.
Its 256 hidden units are what its last (linear) layer reads, so a correction
that is linear in them is a re-fit of that last layer. They are reduced to 32
by PCA over 50,000 held-out yardstick positions (centred, each component scaled
to unit variance), so the engine's ridge regression is 33 x 33.

    python feat_export.py --gate checkpoints/cf6m_gate_eval.pt --dims 32
      -> checkpoints/cf6m_gate_eval_feat32_fused.ts (+ .pt2, AOTInductor, batch 48)

Also printed: the variance the 32 components keep, and how much of the gated
value's error against Stockfish (tanh(cp/400)) one global linear map of them
explains on held-out positions (a fixed miscalibration; the engine's fit is per
search instead).
"""
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
import train_gate_cf as tg
from chessformer_fast import GatedFastChessFormer
from train_v2 import EVAL_RECORD, to_device


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


class FeatGated(GatedFastChessFormer):
    def __init__(self, m, gate, fused, k, mean, proj):
        super().__init__(m, gate, fused, k, False)
        self.register_buffer("f_mean", mean)
        self.register_buffer("f_proj", proj)          # (256, D)

    def forward(self, x):
        tokens = x.flatten(2).transpose(1, 2)
        if self.fused:
            tokens = torch.addcmul(self.pos_add, self.in_proj(tokens), self.pos_mul)
        else:
            tokens = self.in_proj(tokens) * self.pos_mul + self.pos_add
        for blk in self.blocks:
            tokens = blk(tokens)
        h = F.mish(self.attn_pol_dense(tokens))
        q, k = self.attn_pol_q(h), self.attn_pol_k(h)
        pair_logits = torch.bmm(q, k.transpose(1, 2)) * self.pol_scale
        out = pair_logits.reshape(-1, 4096)[:, self.pair_idx]
        promo_logits = self.attn_pol_promo(h)
        promo_all = torch.cat([torch.zeros_like(promo_logits[:, :, :1]), promo_logits], dim=-1)
        out = out + promo_all.reshape(-1, 256)[:, self.promo_idx]
        out = out.masked_fill(self.invalid, -1e4)
        f_sf = self.value_proj(tokens).flatten(1)
        hid = self.value_fc[1](self.value_fc[0](f_sf))
        v_sf = self.value_fc[3](self.value_fc[2](hid)).squeeze(1)
        v_bt4 = self.value_fc_bt4(self.value_proj_bt4(tokens).flatten(1)).squeeze(1)
        if self.bt4_rescale != 1.0:
            v_bt4 = torch.tanh(self.bt4_rescale * torch.atanh(v_bt4.clamp(-0.999, 0.999)))
        w = self.gate(tokens.mean(1), v_sf, v_bt4)
        phi = (hid - self.f_mean.type_as(hid)) @ self.f_proj.type_as(hid)
        return out, v_sf + w * (v_bt4 - v_sf), phi


dev = torch.device("cuda")
gate_path = arg("--gate", "checkpoints/cf6m_gate_eval.pt")
D = int(arg("--dims", 32))
out_ts = arg("--out", gate_path[:-3] + f"_feat{D}_fused.ts")
g = torch.load(gate_path, map_location="cpu")
m, ck = tg.load_two_head(g["heads_ckpt"], torch.device("cpu"))
gate = tg.Gate(); gate.load_state_dict(g["gate"]); gate.eval()
k = float(g.get("bt4_rescale", 1.0))
torch.set_grad_enabled(False)

recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:100_000])
X, _, T, _ = to_device(recs, torch.device("cpu"), 400.0)
mg = m.to(dev)
H, V = [], []
for a in range(0, len(X), 2048):
    x = X[a:a + 2048].to(dev)
    t = tg.trunk(mg, x)
    hid = mg.value_fc[1](mg.value_fc[0](mg.value_proj(t).flatten(1)))
    vs = mg.value_fc[3](mg.value_fc[2](hid)).squeeze(1)
    vb = mg.value_fc_bt4(mg.value_proj_bt4(t).flatten(1)).squeeze(1)
    if k != 1.0:
        vb = torch.tanh(k * torch.atanh(vb.clamp(-0.999, 0.999)))
    w = gate.to(dev)(t.mean(1), vs, vb)
    H.append(hid.double().cpu()); V.append((vs + w * (vb - vs)).double().cpu())
H, V = torch.cat(H), torch.cat(V)
target = T.double().reshape(-1)
fit, test = slice(0, 50_000), slice(50_000, 100_000)
mean = H[fit].mean(0)
C = torch.cov((H[fit] - mean).T)
evals, evecs = torch.linalg.eigh(C)
order = evals.argsort(descending=True)
evals, evecs = evals[order], evecs[:, order]
kept = (evals[:D].sum() / evals.sum()).item()
proj = evecs[:, :D] / evals[:D].clamp_min(1e-12).sqrt()
print(f"value-head hidden: 256 units, {int((H[fit].std(0) > 0).sum())} ever active; "
      f"{D} components keep {kept:.1%} of the variance")
phi = (H - mean) @ proj
err = V - target                                    # what a correction would have to remove
A = torch.cat([phi, torch.ones(len(phi), 1, dtype=phi.dtype)], 1)
theta = torch.linalg.lstsq(A[fit], err[fit]).solution
res_test = err[test] - A[test] @ theta
r2 = 1 - (res_test ** 2).mean() / ((err[test] - err[test].mean()) ** 2).mean()
print(f"gated value vs SF d22 on 50k held out: MSE {(err[test] ** 2).mean():.5f}; one global linear map of the "
      f"{D} features -> MSE {(res_test ** 2).mean():.5f} (R^2 {r2:.3f}) - fixed miscalibration only")

m = m.cpu()
net = FeatGated(m, gate.cpu(), True, k, mean.float(), proj.float()).eval()
x = X[:2048]
traced = torch.jit.trace(net, torch.zeros(2, 17, 8, 8), check_trace=False)
ref = GatedFastChessFormer(m, gate.cpu(), True, k, False).eval()
p0, v0 = ref(x)
p1, v1, f1 = traced(x)
print(f"check vs the plain gated export, 2,048 positions: policy max |diff| {(p0 - p1).abs().max():.2e}, "
      f"value {(v0 - v1).abs().max():.2e}; feature std {f1.std(0).mean():.3f} (expect ~1)")
meta = {"checkpoint": gate_path, "heads": g["heads_ckpt"], "step": ck.get("step", 0), "blocks": ck.get("blocks", 8),
        "channels": ck.get("channels", 256), "variant": "fused+gate+feat", "bt4_rescale": k, "feat_dims": D}
traced.save(out_ts, _extra_files={"meta.json": json.dumps(meta)})
print("wrote", out_ts)

# AOTInductor package beside it (the bot engine's V2CPP_AOTI path), batch 48, float16
import torch._inductor
B = 48
netd = net.to(dev).half()
Xh = X[:4080].to(dev).half()
ep = torch.export.export(netd, (Xh[:B].clone(),))
pt2 = out_ts[:-3] + ".pt2"
torch._inductor.aoti_compile_and_package(ep, package_path=pt2)
runner = torch._inductor.aoti_load_package(pt2)
tsd = torch.jit.load(out_ts, map_location=dev).half().eval()
vd = fd = 0.0
same = n = 0
for a in range(0, len(Xh), B):
    p, v, f = runner(Xh[a:a + B])
    rp, rv, rf = tsd(Xh[a:a + B])
    vd = max(vd, (v.float() - rv.float()).abs().max().item())
    fd = max(fd, (f.float() - rf.float()).abs().max().item())
    same += (p.argmax(1) == rp.argmax(1)).sum().item(); n += B
print(f"{pt2}: against the .ts in float16 on {n}: value max |diff| {vd:.2e}, feature max |diff| {fd:.2e}, "
      f"same top move {same / n:.2%}")
