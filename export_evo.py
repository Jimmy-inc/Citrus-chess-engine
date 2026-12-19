"""
export_evo.py - an evolved gate design (evolve_gates_cf.py) as one TorchScript
net for the C++ engine: cf6m's policy, and as value the evolved mix of the SF,
BT4 and WDL heads with every context signal computed inside the net.

    python export_evo.py --evo checkpoints/cf6m_evo.pt --rank 2 [--fused] [--out X.ts]

Checks the export against evolve_gates_cf's own Python path (signals() + Net)
on 2,048 Lichess yardstick positions before saving. Everything runs in the
module's dtype (the engine converts floating tensors to float16), except the
WDL head's win - loss -> centipawn inversion, which runs in float32 by
bisection on Stockfish's form win = sigmoid((cp - a)/b), loss = sigmoid((-cp - a)/b)
(evolve's score_to_cp interpolates a 1-cp grid; the two agree to well under 1 cp).
"""

import json
import math
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import evolve_gates_cf as ev
from chessformer_fast import FastChessFormer
from train_v2 import EVAL_RECORD, to_device


class EvoFast(FastChessFormer):
    def __init__(self, m, genome, mlps, fit, fused=False):
        super().__init__(m, fused)
        self.value_proj_bt4, self.value_fc_bt4 = m.value_proj_bt4, m.value_fc_bt4
        self.value_proj_wdl, self.value_fc_wdl = m.value_proj_wdl, m.value_fc_wdl
        self.mlps = mlps
        self.genome = genome            # plain python: the trace unrolls it
        self.a, self.b = float(fit[0]), float(fit[1])
        self.log_n = math.log(4672.0)
        self.log2 = math.log(2.0)
        self.log_k = self.a / self.b
        self.inv_k2 = math.exp(-2 * self.a / self.b)

    @staticmethod
    def lae(x, y):
        """log(e^x + e^y), stable (torch.logaddexp is not in coremltools)."""
        m = torch.maximum(x, y)
        return m + torch.log(1 + torch.exp(-(x - y).abs()))

    def wdl_to_value(self, lg):
        """WDL logits -> tanh(cp / 400), cp the eval whose fitted WDL has the same win - loss.
        Worked in log space: near a decided result win - loss is within 1e-4 of +-1, which
        float16 (the Neural Engine) rounds to exactly +-1, sending cp to the end of its range;
        log(1 - |win - loss|) = log(draw + 2 * the smaller of win, loss) - logsumexp(logits)
        keeps those positions apart; then c >= 0 in closed form (below)."""
        lw, ld, ll = lg[:, 0], lg[:, 1], lg[:, 2]
        m = lg.max(1).values
        lse = m + torch.log(torch.exp(lg - m[:, None]).sum(1))
        win_side = lw >= ll
        u = torch.where(win_side, self.lae(ld, ll + self.log2), self.lae(ld, lw + self.log2)) - lse
        # Closed form instead of a search: with t = e^(c/b), k = e^(a/b), f(c) = s solves
        # k(1-s) t^2 - s(1+k^2) t - k(1+s) = 0. Divided through by k^2 (k^2 ~ 1e5 overflows
        # float16) and with 1-s = e^u, 1-s^2 = e^u (1+s):
        #   log t = log(s(1+1/k^2) + sqrt(s^2 (1+1/k^2)^2 + 4 e^u (1+s)/k^2)) + log k - log 2 - u
        sabs = 1 - torch.exp(u)
        q = 1 + self.inv_k2
        num = sabs * q + torch.sqrt((sabs * q) ** 2 + 4 * torch.exp(u) * (1 + sabs) * self.inv_k2)
        c = (self.b * (torch.log(num) + self.log_k - self.log2 - u)).clamp(0.0, 3000.0)
        return torch.tanh(torch.where(win_side, c, -c) / 400.0)

    def forward(self, x):
        tokens = x.flatten(2).transpose(1, 2)
        if self.fused:
            tokens = torch.addcmul(self.pos_add, self.in_proj(tokens), self.pos_mul)
        else:
            tokens = self.in_proj(tokens) * self.pos_mul + self.pos_add
        mid = tokens
        for j, blk in enumerate(self.blocks):
            tokens = blk(tokens)
            if j == 3:
                mid = tokens
        h = F.mish(self.attn_pol_dense(tokens))
        q, k = self.attn_pol_q(h), self.attn_pol_k(h)
        pair_logits = torch.bmm(q, k.transpose(1, 2)) * self.pol_scale
        out = pair_logits.reshape(-1, 4096)[:, self.pair_idx]
        promo_logits = self.attn_pol_promo(h)
        promo_all = torch.cat([torch.zeros_like(promo_logits[:, :, :1]), promo_logits], dim=-1)
        out = out + promo_all.reshape(-1, 256)[:, self.promo_idx]
        out = out.masked_fill(self.invalid, -1e4)

        # .type_as(tokens), not .to(dtype): a trace bakes a dtype constant in, so a
        # float32 trace would stay float32 inside the engine's float16 net
        vs = self.value_fc(self.value_proj(tokens).flatten(1)).squeeze(1)
        vb = self.value_fc_bt4(self.value_proj_bt4(tokens).flatten(1)).squeeze(1)
        lg = self.value_fc_wdl(self.value_proj_wdl(tokens).flatten(1)).float()
        p = torch.softmax(lg, 1)
        vw = self.wdl_to_value(lg).type_as(tokens)
        lp = F.log_softmax(out.float(), 1)
        sig = {
            "last": tokens.mean(1), "mid": mid.mean(1),
            "pieces": (x[:, :12].sum((1, 2, 3)) / 32.0).type_as(tokens)[:, None],
            "draw": p[:, 1].type_as(tokens)[:, None],
            "ent": (-(lp.exp() * lp).sum(1) / self.log_n).type_as(tokens)[:, None],
            "pmax": lp.exp().max(1).values.type_as(tokens)[:, None],
        }
        vals = [vs, vb, vw]
        for gene, mlp in zip(self.genome, self.mlps):
            pr, co = vals[gene["p"]], vals[gene["c"]]
            z = torch.cat([pr[:, None], co[:, None], (co - pr)[:, None]]
                          + [sig[n] for n, on in zip(ev.CTX, gene["ctx"]) if on], 1)
            hh = mlp(z).squeeze(1)
            w = torch.sigmoid(hh) if gene["range"] == "blend" else torch.tanh(hh)
            vals.append(pr + w * (co - pr))
        return out, vals[-1].clamp(-0.999, 0.999)


def main():
    def arg(n, d=None):
        return sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
    evo_path = arg("--evo", "checkpoints/cf6m_evo.pt")
    rank = int(arg("--rank", "1"))
    fused = "--fused" in sys.argv
    out_path = arg("--out", evo_path[:-3] + f"_r{rank}" + ("_fused" if fused else "_fast") + ".ts")
    e = torch.load(evo_path, map_location="cpu", weights_only=False)
    genome, state = e["genomes"][rank - 1], e["states"][rank - 1]
    net = ev.Net(genome, hidden=e.get("hidden", 32))
    net.load_state_dict(state)
    net.eval()
    dev = torch.device("cpu")
    m, ck = ev.load_wdl_three(e["heads_ckpt"], dev)
    fit = tuple(ck["wdl_fit"])
    fast = EvoFast(m, genome, net.mlps, fit, fused).eval()
    recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:2048])
    x = to_device(recs, dev, 400.0)[0]
    with torch.no_grad():
        ref_p, _ = m(x)
        sig = ev.signals(m, recs, fit, dev, precise=e.get("wdl_map") == "logspace")
        ref_v = net({k: v for k, v in sig.items()})
        traced = torch.jit.trace(fast, torch.zeros(2, 17, 8, 8), check_trace=False)
        p1, v1 = traced(x)
        print(f"  check pieces signal: max |diff| {(fast(x)[1] - v1).abs().max().item():.1e} (eager vs traced)")
    print(f"  2048 positions: max |policy diff| {(ref_p - p1).abs().max().item():.2e}, max |value diff| "
          f"{(ref_v - v1).abs().max().item():.2e}, mean {(ref_v - v1).abs().mean().item():.2e}, same top move "
          f"{(ref_p.argmax(1) == p1.argmax(1)).float().mean().item():.2%}; design: {ev.describe(genome)}")
    meta = {"checkpoint": evo_path, "rank": rank, "heads": e["heads_ckpt"], "genome": genome,
            "variant": ("fused" if fused else "fast") + "+evo"}
    traced.save(out_path, _extra_files={"meta.json": json.dumps(meta)})
    print(f"{evo_path} #{rank} -> {out_path}")

    if "--coreml" in sys.argv:
        # Core ML models for the Neural Engine lanes (Backend ane / ane+gpu), one per batch
        # size as export_coreml.py, in X.coreml beside X.ts where the engine looks. Built
        # from the exact (non-fused) variant: coremltools has no F.rms_norm.
        import os
        import coremltools as ct
        cm_dir = out_path[:-3] + ".coreml"
        os.makedirs(cm_dir, exist_ok=True)
        exact = EvoFast(m, genome, net.mlps, fit, False).eval()
        for b in (1, 8, 16, 32, 48):
            with torch.no_grad():
                tr = torch.jit.trace(exact, torch.zeros(b, 17, 8, 8), check_trace=False)
            ml = ct.convert(tr, inputs=[ct.TensorType(name="planes", shape=(b, 17, 8, 8), dtype=np.float32)],
                            outputs=[ct.TensorType(name="policy", dtype=np.float32),
                                     ct.TensorType(name="value", dtype=np.float32)],
                            compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE,
                            minimum_deployment_target=ct.target.macOS13)
            ml.short_description = f"Citrus cf6m + evolved gate #{rank} ({evo_path}), batch {b}"
            ml.save(os.path.join(cm_dir, f"b{b}.mlpackage"))
        ml = ct.models.MLModel(os.path.join(cm_dir, "b48.mlpackage"), compute_units=ct.ComputeUnit.CPU_AND_NE)
        cp, cv = [], []
        for i in range(0, 2048, 48):
            xb = x[i:i + 48]
            if len(xb) < 48:
                break
            r = ml.predict({"planes": xb.numpy()})
            cp.append(np.asarray(r["policy"]).reshape(48, -1)); cv.append(np.asarray(r["value"]).reshape(-1))
        cp, cv = np.concatenate(cp), np.concatenate(cv)
        n = len(cv)
        tv = ref_v[:n].numpy()
        print(f"  Core ML (Neural Engine, float16) vs the float32 reference on {n} positions: value max gap "
              f"{np.abs(cv - tv).max():.4f}, mean {np.abs(cv - tv).mean():.4f}; same top move "
              f"{(cp.argmax(1) == ref_p[:n].numpy().argmax(1)).mean():.2%}")
        print(f"-> {cm_dir}/ (b1 b8 b16 b32 b48)")


if __name__ == "__main__":
    main()
