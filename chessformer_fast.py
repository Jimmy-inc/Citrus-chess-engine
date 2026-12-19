"""
chessformer_fast.py - an inference-only copy of a trained ChessFormerV2 with
fewer GPU operations per forward pass, for export to the C++ engine.

On the A4000 at the engine's batch of 48 the transformer is limited by the
number of separate operations (321 a pass against the CNN's 71), not by its
arithmetic (0.52 GFLOP a position against the CNN's 2.05), so removing
operations is what speeds it up. Two levels:

  exact   computes once, at build time, everything that depends only on the
          weights: per layer the three relative-position tables gathered by
          rel_idx (a_q[rel_idx], a_k[rel_idx], a_v[rel_idx]) and the
          position-only logit term einsum(aq, ak); in the policy head the
          from*64+to and from*4+promo gather indices. The forward pass then
          does the same arithmetic on the same values in the same order, so
          its outputs are identical to the original's.
  fused   also uses PyTorch's own fused kernels where the original writes the
          formula out: F.rms_norm for RMSNorm (6 ops -> 1), torch.add(...,
          alpha=) for the DeepNet residual x * alpha + f(x) (2 -> 1), addcmul
          for the input's per-square scale and shift (2 -> 1). Same formulas,
          but the rounding of the last bit can differ, so check the outputs.

Usage:
    python chessformer_fast.py --ckpt checkpoints/cf6m_swa.pt [--fused] [--out X.ts]
    python chessformer_fast.py --gate checkpoints/cf6m_gate.pt [--fused] [--with-err] [--out X.ts]
      (--with-err, Dec 8: a third output, the value-error head, for v2cpp's UncPower)
      (the two-head net from train_bt4_head_cf.py with train_gate_cf.py's gate)
    python chessformer_fast.py --buckets checkpoints/cf6m_bucket_final.pt [--fused] [--out X.ts]
      (three value heads chosen by piece count, train_bucket_heads_cf.py)
    python chessformer_fast.py --bgate checkpoints/cf6m_bgate.pt [--fused] [--out X.ts]
      (the same three heads mixed by train_bucket_gate_cf.py's softmax gate)
    (writes X.ts, default checkpoints/NAME_fast.ts or NAME_fused.ts, and
    checks it against the original on random and real positions)
"""
import json
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import search_v2


class FastAttention(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.n_heads, self.d_head, self.scale = attn.n_heads, attn.d_head, attn.scale
        self.qkv, self.out = attn.qkv, attn.out
        with torch.no_grad():
            aq, ak, av = attn.a_q[attn.rel_idx], attn.a_k[attn.rel_idx], attn.a_v[attn.rel_idx]
            aq_ak = torch.einsum("ijhd,ijhd->hij", aq, ak).unsqueeze(0)
        # float buffers: they move to the device and to float16 with the module
        self.register_buffer("aq", aq.contiguous())
        self.register_buffer("ak", ak.contiguous())
        self.register_buffer("av", av.contiguous())
        self.register_buffer("aq_ak", aq_ak.contiguous())

    def forward(self, x):
        H, Dh = self.n_heads, self.d_head
        q, k, v = self.qkv(x).view(-1, 64, 3, H, Dh).unbind(dim=2)
        qk = torch.einsum("bihd,bjhd->bhij", q, k)
        q_ak = torch.einsum("bihd,ijhd->bhij", q, self.ak)
        aq_k = torch.einsum("ijhd,bjhd->bhij", self.aq, k)
        logits = (qk + q_ak + aq_k + self.aq_ak) * self.scale
        attn = F.softmax(logits, dim=-1)
        out_v = torch.einsum("bhij,bjhd->bihd", attn, v)
        out_av = torch.einsum("bhij,ijhd->bihd", attn, self.av)
        return self.out((out_v + out_av).reshape(-1, 64, H * Dh))


class FastBlock(nn.Module):
    def __init__(self, blk, fused):
        super().__init__()
        self.alpha, self.fused = blk.alpha, fused
        self.attn = FastAttention(blk.attn)
        self.norm1, self.norm2, self.ffn = blk.norm1, blk.norm2, blk.ffn

    def norm(self, n, x):
        if self.fused:
            return F.rms_norm(x, (x.shape[-1],), n.weight, n.eps)
        return n(x)

    def forward(self, x):
        if self.fused:
            x = self.norm(self.norm1, torch.add(self.attn(x), x, alpha=self.alpha))
            return self.norm(self.norm2, torch.add(self.ffn(x), x, alpha=self.alpha))
        x = self.norm(self.norm1, x * self.alpha + self.attn(x))
        return self.norm(self.norm2, x * self.alpha + self.ffn(x))


class FastChessFormer(nn.Module):
    def __init__(self, m, fused=False):
        super().__init__()
        m = m.eval()
        self.fused = fused
        self.in_proj, self.pos_add, self.pos_mul = m.in_proj, m.pos_add, m.pos_mul
        self.blocks = nn.ModuleList([FastBlock(b, fused) for b in m.blocks])
        self.attn_pol_dense, self.attn_pol_q, self.attn_pol_k = m.attn_pol_dense, m.attn_pol_q, m.attn_pol_k
        self.attn_pol_promo, self.pol_scale = m.attn_pol_promo, m.pol_scale
        self.value_proj, self.value_fc = m.value_proj, m.value_fc
        self.register_buffer("pair_idx", (m.pol_from_idx * 64 + m.pol_to_idx).clone())
        self.register_buffer("promo_idx", (m.pol_from_idx * 4 + m.pol_promo_idx).clone())
        self.register_buffer("invalid", (~m.pol_valid_mask).clone())
        # Dec 16: pawn attention layers (chessformer.PawnAttention), if the net has them
        self.pawn_after = list(getattr(m, "pawn_after", []))
        self.pawn_attn = getattr(m, "pawn_attn", nn.ModuleDict())

    def forward(self, x):
        tokens = x.flatten(2).transpose(1, 2)
        if self.fused:
            tokens = torch.addcmul(self.pos_add, self.in_proj(tokens), self.pos_mul)
        else:
            tokens = self.in_proj(tokens) * self.pos_mul + self.pos_add
        if self.pawn_after:
            mine, theirs = x[:, 0].flatten(1), x[:, 6].flatten(1)
        for i, blk in enumerate(self.blocks):
            tokens = blk(tokens)
            if i in self.pawn_after:
                tokens = tokens + self.pawn_attn[str(i)](tokens, mine, theirs)
        h = F.mish(self.attn_pol_dense(tokens))
        q, k = self.attn_pol_q(h), self.attn_pol_k(h)
        pair_logits = torch.bmm(q, k.transpose(1, 2)) * self.pol_scale
        out = pair_logits.reshape(-1, 4096)[:, self.pair_idx]
        promo_logits = self.attn_pol_promo(h)
        promo_all = torch.cat([torch.zeros_like(promo_logits[:, :, :1]), promo_logits], dim=-1)
        out = out + promo_all.reshape(-1, 256)[:, self.promo_idx]
        out = out.masked_fill(self.invalid, -1e4)
        v_feat = self.value_proj(tokens).flatten(1)
        return out, self.value_fc(v_feat).squeeze(1)


class BucketFastChessFormer(FastChessFormer):
    """FastChessFormer with three value heads chosen by piece count
    (train_bucket_heads_cf.py): <= e0 pieces head 0, <= e1 head 1, else head 2.
    All three run on the whole batch (each is ~0.27M parameters) and torch.where
    picks; the policy is the original's."""

    def __init__(self, m, edges, fused=False):
        super().__init__(m, fused)
        self.projs = nn.ModuleList([getattr(m, f"value_proj_b{i}") for i in range(3)])
        self.fcs = nn.ModuleList([getattr(m, f"value_fc_b{i}") for i in range(3)])
        self.e0, self.e1 = float(edges[0]), float(edges[1])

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
        return out, self.bucket_value(x, tokens)

    def bucket_value(self, x, tokens):
        v = [fc(pr(tokens).flatten(1)).squeeze(1) for pr, fc in zip(self.projs, self.fcs)]
        pieces = x[:, :12].sum((1, 2, 3))
        return torch.where(pieces <= self.e0, v[0], torch.where(pieces <= self.e1, v[1], v[2]))


class RoutedBucketFastChessFormer(BucketFastChessFormer):
    """BucketFastChessFormer routed by kzone.score (router kzone or attack, Dec 9)
    instead of piece count: score <= e0 head 0, <= e1 head 1, else head 2, as
    kzone.bucket. The score is computed from the planes inside the net, in float32
    (it only picks a head, so the net's own dtype is untouched)."""

    def __init__(self, m, edges, router, n, fused=False):
        super().__init__(m, edges, fused)
        self.router, self.n = router, int(n)

    def bucket_value(self, x, tokens):
        import kzone
        v = [fc(pr(tokens).flatten(1)).squeeze(1) for pr, fc in zip(self.projs, self.fcs)]
        s = kzone.score(x.float(), self.router, self.n)
        return torch.where(s <= self.e0, v[0], torch.where(s <= self.e1, v[1], v[2]))


class BucketGatedFastChessFormer(BucketFastChessFormer):
    """BucketFastChessFormer with a train_bucket_gate_cf.py softmax gate in place
    of the hard switch: value = sum_i w_i v_i over the three piece-count heads,
    w = mixer(mean trunk token, v_0, v_1, v_2)."""

    def __init__(self, m, edges, mixer, fused=False):
        super().__init__(m, edges, fused)
        self.mixer = mixer

    def bucket_value(self, x, tokens):
        v = [fc(pr(tokens).flatten(1)).squeeze(1) for pr, fc in zip(self.projs, self.fcs)]
        return self.mixer(tokens.mean(1), v[0], v[1], v[2])


class GatedFastChessFormer(FastChessFormer):
    """FastChessFormer plus the BT4-trained second value head and the gate
    (train_gate_cf.py): value = v_sf + w * (v_bt4 - v_sf), w = gate(mean trunk
    token, v_sf, v_bt4). The policy is the original's."""

    def __init__(self, m, gate, fused=False, bt4_rescale=1.0, with_err=False):
        super().__init__(m, fused)
        self.value_proj_bt4, self.value_fc_bt4 = m.value_proj_bt4, m.value_fc_bt4
        # Dec 8 (--with-err): a third output, the auxiliary value-error head's
        # prediction of (v_sf - tanh(cp/400))^2, for the engine's UncPower option
        self.val_err_fc = m.val_err_fc if with_err else None
        self.gate = gate
        self.bt4_rescale = float(bt4_rescale)     # v_bt4 -> tanh(k atanh(v_bt4)) (train_gate_cf.py --rescale-bt4)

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
        v_sf = self.value_fc(f_sf).squeeze(1)
        v_bt4 = self.value_fc_bt4(self.value_proj_bt4(tokens).flatten(1)).squeeze(1)
        if self.bt4_rescale != 1.0:
            v_bt4 = torch.tanh(self.bt4_rescale * torch.atanh(v_bt4.clamp(-0.999, 0.999)))
        w = self.gate(tokens.mean(1), v_sf, v_bt4)
        if self.val_err_fc is not None:
            return out, v_sf + w * (v_bt4 - v_sf), self.val_err_fc(f_sf).squeeze(1)
        return out, v_sf + w * (v_bt4 - v_sf)


class QGatedFastChessFormer(GatedFastChessFormer):
    """The gated net plus qhead_cf.QHead (Dec 11): a third output, the capture
    values Q (B, 4672) in policy layout (each move's Q(from, to)), for the
    engine's Quiesce 2. Policy and value are the gated net's, unchanged."""

    def __init__(self, m, gate, head, fused=False):
        super().__init__(m, gate, fused)
        self.qhead = head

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
        v_sf = self.value_fc(self.value_proj(tokens).flatten(1)).squeeze(1)
        v_bt4 = self.value_fc_bt4(self.value_proj_bt4(tokens).flatten(1)).squeeze(1)
        w = self.gate(tokens.mean(1), v_sf, v_bt4)
        v = v_sf + w * (v_bt4 - v_sf)
        return out, v, self.qhead(tokens, v)[:, self.pair_idx]


def main_qhead(head_path, fused, out_path):
    """--qhead HEAD.pt: the gated net with qhead_cf's capture-value head as a
    third output; checked against qhead_cf's own Python path."""
    import qhead_cf as qc
    import train_gate_cf as tg
    hk = torch.load(head_path, map_location="cpu")
    g = torch.load(hk["gate"], map_location="cpu")
    m, ck = tg.load_two_head(g["heads_ckpt"], torch.device("cpu"))
    gate = tg.Gate()
    gate.load_state_dict(g["gate"])
    gate.eval()
    head = qc.QHead(256, hk["h"], hk["R"], hk["dk"])
    head.load_state_dict(hk["head"])
    head.eval()
    fast = QGatedFastChessFormer(m, gate, head, fused).eval()
    from train_v2 import EVAL_RECORD, to_device
    recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:2048])
    x = to_device(recs, torch.device("cpu"), 400.0)[0]
    with torch.no_grad():
        traced = torch.jit.trace(fast, torch.zeros(2, 17, 8, 8), check_trace=False)
        t = tg.trunk(m, x)
        v = qc.gated(m, gate, t)
        ref_q = head(t, v)[:, fast.pair_idx]
        ref_p, _ = m(x)
        p1, v1, q1 = traced(x)
    valid = ~fast.invalid
    print(f"  2048 positions: max |policy diff| {(ref_p - p1).abs().max().item():.2e}, max |value diff| "
          f"{(v - v1).abs().max().item():.2e}, max |Q diff| {(ref_q - q1)[valid.expand_as(q1)].abs().max().item():.2e}, "
          f"same top move {(ref_p.argmax(1) == p1.argmax(1)).float().mean().item():.2%}")
    meta = {"checkpoint": head_path, "gate": hk["gate"], "heads": g["heads_ckpt"], "variant": ("fused" if fused else "fast") + "+gate+qhead",
            "q_output": True}
    traced.save(out_path, _extra_files={"meta.json": json.dumps(meta)})
    print(f"{head_path} -> {out_path} ({meta['variant']})")


class TriGatedFastChessFormer(FastChessFormer):
    """FastChessFormer plus the BT4 and Incipit heads and a train_gate3_cf.py mixer
    (hier, res3 or sf3): value = mixer(mean trunk token, v_sf, v_bt4, v_inc)."""

    def __init__(self, m, mixer, fused=False):
        super().__init__(m, fused)
        self.value_proj_bt4, self.value_fc_bt4 = m.value_proj_bt4, m.value_fc_bt4
        self.value_proj_inc, self.value_fc_inc = m.value_proj_inc, m.value_fc_inc
        self.mixer = mixer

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
        v_sf = self.value_fc(self.value_proj(tokens).flatten(1)).squeeze(1)
        v_bt4 = self.value_fc_bt4(self.value_proj_bt4(tokens).flatten(1)).squeeze(1)
        v_inc = self.value_fc_inc(self.value_proj_inc(tokens).flatten(1)).squeeze(1)
        return out, self.mixer(tokens.mean(1), v_sf, v_bt4, v_inc)


def main_gate3(gate_path, fused, out_path):
    """--gate3 GATE.pt: export a three-head mixer (train_gate3_cf.py) and check it
    against the Python reference."""
    import train_gate3_cf as t3
    g = torch.load(gate_path, map_location="cpu")
    m, ck = t3.load_three_head(g["heads_ckpt"], torch.device("cpu"))
    mixer = t3.make_mixer(g["design"])
    mixer.load_state_dict(g["state"])
    mixer.eval()
    fast = TriGatedFastChessFormer(m, mixer, fused).eval()
    from train_v2 import EVAL_RECORD, to_device
    recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:2048])
    x = to_device(recs, torch.device("cpu"), 400.0)[0]
    with torch.no_grad():
        traced = torch.jit.trace(fast, torch.zeros(2, 17, 8, 8), check_trace=False)
        t = t3.trunk(m, x)
        vs, vb, vi = t3.head_values(m, t)
        ref_v = mixer(t.mean(1), vs, vb, vi)
        ref_p, _ = m(x)
        p1, v1 = traced(x)
    print(f"  2048 positions: max |policy diff| {(ref_p - p1).abs().max().item():.2e}, max |value diff| "
          f"{(ref_v - v1).abs().max().item():.2e}, same top move {(ref_p.argmax(1) == p1.argmax(1)).float().mean().item():.2%}; "
          f"mixed value vs original head: mean |diff| {(ref_v - vs).abs().mean().item():.4f}")
    meta = {"checkpoint": gate_path, "heads": g["heads_ckpt"], "design": g["design"], "step": ck.get("step", 0),
            "blocks": ck.get("blocks", 8), "channels": ck.get("channels", 256),
            "variant": ("fused" if fused else "fast") + "+gate3"}
    traced.save(out_path, _extra_files={"meta.json": json.dumps(meta)})
    print(f"{gate_path} -> {out_path} ({meta['variant']}, {g['design']})")


def main_gate(gate_path, fused, out_path, with_err=False):
    """--gate GATE.pt: export the gated net (both heads + gate) and check it
    against the Python reference (train_gate_cf's own trunk/heads/gate)."""
    import train_gate_cf as tg
    g = torch.load(gate_path, map_location="cpu")
    m, ck = tg.load_two_head(g["heads_ckpt"], torch.device("cpu"))
    gate = tg.Gate()
    gate.load_state_dict(g["gate"])
    gate.eval()
    k = float(g.get("bt4_rescale", 1.0))
    fast = GatedFastChessFormer(m, gate, fused, k, with_err).eval()
    from train_v2 import EVAL_RECORD, to_device
    recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:2048])
    x = to_device(recs, torch.device("cpu"), 400.0)[0]
    with torch.no_grad():
        traced = torch.jit.trace(fast, torch.zeros(2, 17, 8, 8), check_trace=False)
        t = tg.trunk(m, x)
        vs = m.value_fc(m.value_proj(t).flatten(1)).squeeze(1)
        vb = m.value_fc_bt4(m.value_proj_bt4(t).flatten(1)).squeeze(1)
        if k != 1.0:
            vb = torch.tanh(k * torch.atanh(vb.clamp(-0.999, 0.999)))
        w = gate(t.mean(1), vs, vb)
        ref_v = vs + w * (vb - vs)
        ref_p, _ = m(x)
        res = traced(x)
        p1, v1 = res[0], res[1]
        if with_err:
            ref_e = m.val_err_fc(m.value_proj(t).flatten(1)).squeeze(1)
            print(f"  error output: max |diff| {(ref_e - res[2]).abs().max().item():.2e}, "
                  f"median {res[2].median().item():.5f} (cf6m_swa's on 50k yardstick positions: 0.00938)")
    print(f"  2048 positions: max |policy diff| {(ref_p - p1).abs().max().item():.2e}, max |value diff| "
          f"{(ref_v - v1).abs().max().item():.2e}, same top move {(ref_p.argmax(1) == p1.argmax(1)).float().mean().item():.2%}; "
          f"gate w mean {w.mean().item():.3f}; mixed value vs original head: mean |diff| {(ref_v - vs).abs().mean().item():.4f}")
    meta = {"checkpoint": gate_path, "heads": g["heads_ckpt"], "step": ck.get("step", 0), "blocks": ck.get("blocks", 8),
            "channels": ck.get("channels", 256), "variant": ("fused" if fused else "fast") + "+gate",
            "bt4_rescale": k, "err_output": bool(with_err)}
    traced.save(out_path, _extra_files={"meta.json": json.dumps(meta)})
    print(f"{gate_path} -> {out_path} ({meta['variant']})")


def main_buckets(path, fused, out_path):
    """--buckets X.pt: export cf6m with the three piece-count value heads
    (train_bucket_heads_cf.py) and check it against the Python reference."""
    import copy
    from chessformer import ChessFormerV2
    from train_gate_cf import trunk
    from train_v2 import EVAL_RECORD, to_device
    ck = torch.load(path, map_location="cpu")
    m = ChessFormerV2(layers=ck.get("blocks", 8), d_model=ck.get("channels", 256),
                      value_channels=ck.get("value_channels", 16), value_hidden=ck.get("value_hidden", 256))
    for i in range(3):
        setattr(m, f"value_proj_b{i}", copy.deepcopy(m.value_proj))
        setattr(m, f"value_fc_b{i}", copy.deepcopy(m.value_fc))
    m.load_state_dict(ck["model"])
    m.eval()
    edges = ck["buckets"]
    router, kn = ck.get("router", "pieces"), ck.get("kzone_n", 5)
    if router == "pieces":
        fast = BucketFastChessFormer(m, edges, fused).eval()
    else:
        fast = RoutedBucketFastChessFormer(m, edges, router, kn, fused).eval()
    with torch.no_grad():
        traced = torch.jit.trace(fast, torch.zeros(2, 17, 8, 8), check_trace=False)
        recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:4096])
        x = to_device(recs, torch.device("cpu"), 400.0)[0]
        p0, v_orig = m(x)
        t = trunk(m, x)
        pieces = torch.from_numpy((recs["pieces"] != 0).sum(1).astype(np.int64))
        if router == "pieces":
            b = (pieces > edges[0]).long() + (pieces > edges[1]).long()
        else:
            import kzone
            b = kzone.bucket(kzone.score(x, router, kn), edges)
        vb = torch.stack([getattr(m, f"value_fc_b{i}")(getattr(m, f"value_proj_b{i}")(t).flatten(1)).squeeze(1)
                          for i in range(3)], 1)
        ref_v = vb.gather(1, b[:, None]).squeeze(1)
        p1, v1 = traced(x)
        planes = x[:, :12].sum((1, 2, 3)).long()
        print(f"  piece count from planes = from records: {(planes == pieces).float().mean().item():.2%}; "
              f"buckets {[(b == k).sum().item() for k in range(3)]}")
        print(f"  batch {len(x)}: max |policy diff| {(p0 - p1).abs().max().item():.2e}, "
              f"max |value diff| {(ref_v - v1).abs().max().item():.2e}, "
              f"same top move {(p0.argmax(1) == p1.argmax(1)).float().mean().item():.2%}; "
              f"bucket value vs original head: mean |diff| {(ref_v - v_orig).abs().mean().item():.4f}")
    meta = {"checkpoint": path, "step": ck.get("step", 0), "head_step": ck.get("head_step"), "buckets": edges,
            "blocks": ck.get("blocks", 8), "channels": ck.get("channels", 256),
            "router": router, "kzone_n": kn,
            "variant": ("fused" if fused else "fast") + "+buckets"}
    traced.save(out_path, _extra_files={"meta.json": json.dumps(meta)})
    print(f"{path} -> {out_path} ({meta['variant']}, edges {edges})")


def main_bgate(path, fused, out_path):
    """--bgate X.pt: export cf6m_bucket with the train_bucket_gate_cf.py gate
    over its three heads, checked against the Python reference."""
    import train_bucket_gate_cf as bg
    from train_gate3_cf import Soft3
    from train_v2 import EVAL_RECORD, to_device
    g = torch.load(path, map_location="cpu")
    m, ck = bg.load_bucket(g["heads_ckpt"], torch.device("cpu"))
    mixer = Soft3()
    mixer.load_state_dict(g["state"])
    mixer.eval()
    fast = BucketGatedFastChessFormer(m, ck["buckets"], mixer, fused).eval()
    recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:2048])
    x = to_device(recs, torch.device("cpu"), 400.0)[0]
    with torch.no_grad():
        traced = torch.jit.trace(fast, torch.zeros(2, 17, 8, 8), check_trace=False)
        t = bg.trunk(m, x)
        v0, vb = bg.bucket_values(m, t)
        ref_v = mixer(t.mean(1), vb[0], vb[1], vb[2])
        ref_p, _ = m(x)
        p1, v1 = traced(x)
    print(f"  2048 positions: max |policy diff| {(ref_p - p1).abs().max().item():.2e}, max |value diff| "
          f"{(ref_v - v1).abs().max().item():.2e}, same top move {(ref_p.argmax(1) == p1.argmax(1)).float().mean().item():.2%}; "
          f"gated value vs original head: mean |diff| {(ref_v - v0).abs().mean().item():.4f}")
    meta = {"checkpoint": path, "heads": g["heads_ckpt"], "design": g["design"], "step": ck.get("step", 0),
            "buckets": ck["buckets"], "variant": ("fused" if fused else "fast") + "+bucketgate"}
    traced.save(out_path, _extra_files={"meta.json": json.dumps(meta)})
    print(f"{path} -> {out_path} ({meta['variant']})")


def main():
    if "--bgate" in sys.argv:
        bp = sys.argv[sys.argv.index("--bgate") + 1]
        fused = "--fused" in sys.argv
        out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else bp[:-3] + ("_fused" if fused else "_fast") + ".ts"
        return main_bgate(bp, fused, out)
    if "--buckets" in sys.argv:
        bp = sys.argv[sys.argv.index("--buckets") + 1]
        fused = "--fused" in sys.argv
        out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else bp[:-3] + ("_fused" if fused else "_fast") + ".ts"
        return main_buckets(bp, fused, out)
    if "--qhead" in sys.argv:
        hp = sys.argv[sys.argv.index("--qhead") + 1]
        fused = "--fused" in sys.argv
        out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else hp[:-3] + ("_fused" if fused else "_fast") + ".ts"
        return main_qhead(hp, fused, out)
    if "--gate3" in sys.argv:
        gp = sys.argv[sys.argv.index("--gate3") + 1]
        fused = "--fused" in sys.argv
        out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else gp[:-3] + ("_fused" if fused else "_fast") + ".ts"
        return main_gate3(gp, fused, out)
    if "--gate" in sys.argv:
        gp = sys.argv[sys.argv.index("--gate") + 1]
        fused = "--fused" in sys.argv
        we = "--with-err" in sys.argv
        out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else \
            gp[:-3] + ("_fused" if fused else "_fast") + ("_err" if we else "") + ".ts"
        return main_gate(gp, fused, out, we)
    def arg(name, default=None):
        return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
    ckpt_path = arg("--ckpt")
    fused = "--fused" in sys.argv
    out_path = arg("--out", ckpt_path[:-3] + ("_fused" if fused else "_fast") + ".ts")
    model, ckpt = search_v2.load(ckpt_path)
    assert ckpt.get("arch") == "cf6m", "only for ChessFormer checkpoints"
    model.cpu().eval()
    fast = FastChessFormer(model, fused).eval()
    with torch.no_grad():
        traced = torch.jit.trace(fast, torch.zeros(2, 17, 8, 8), check_trace=False)
        # check: random planes and real positions, original against the traced copy
        from train_v2 import EVAL_RECORD, to_device
        recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:2048])
        xs = [torch.rand(37, 17, 8, 8).round(), to_device(recs, torch.device("cpu"), 400.0)[0]]
        for x in xs:
            p0, v0 = model(x)
            p1, v1 = traced(x)
            print(f"  batch {len(x)}: max |policy diff| {(p0 - p1).abs().max().item():.2e}, "
                  f"max |value diff| {(v0 - v1).abs().max().item():.2e}, "
                  f"same top move {(p0.argmax(1) == p1.argmax(1)).float().mean().item():.2%}")
    n_ops = sum(1 for n in traced.inlined_graph.nodes() if n.kind().startswith("aten::"))
    meta = {"checkpoint": ckpt_path, "step": ckpt.get("step", 0), "blocks": ckpt.get("blocks", 8),
            "channels": ckpt.get("channels", 256), "variant": "fused" if fused else "fast"}
    traced.save(out_path, _extra_files={"meta.json": json.dumps(meta)})
    print(f"{ckpt_path} -> {out_path} ({meta['variant']}, {n_ops} aten ops in the graph)")


if __name__ == "__main__":
    main()
