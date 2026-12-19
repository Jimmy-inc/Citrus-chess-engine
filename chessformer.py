"""
chessformer.py - 6M-parameter ChessFormer-style Transformer compatible with
train_v2.py's (B, 17, 8, 8) canonical input and 4672-way MOVE_LOOKUP policy.

Architecture (Monroe 2024, "Mastering Chess with a Transformer Model"):
  * 64 square tokens reshaped from (B, 17, 8, 8) -> (B, 64, 17)
  * Linear projection + learned per-square additive/multiplicative offsets
  * 8 Post-LN encoder blocks with DeepNet residual scaling, RMSNorm (no
    centering/biases), bias-free QKV projections, Mish FFN (d_ff=256), and
    Shaw et al. (2018) 2D relative position vectors (a^Q, a^K, a^V)
  * Policy head: 64x64 scaled dot-product attention + underpromotion logits,
    scattered into the 4672-entry MOVE_LOOKUP layout
  * Value head: matches l12wk_cos_final.pt (16 ch -> 256 hidden -> 1 tanh)
    using RMSNorm instead of BatchNorm2d (zero BatchNorm drift), plus
    categorical cp bucket and detached value-error auxiliary heads
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from encoding_v2 import PLANES, POLICY_SIZE, MOVE_LOOKUP


def _build_rel_index():
    """2D relative displacement index in [0, 224] for every (i, j) in 64x64."""
    idx = torch.zeros(64, 64, dtype=torch.long)
    for i in range(64):
        r1, c1 = divmod(i, 8)
        for j in range(64):
            r2, c2 = divmod(j, 8)
            idx[i, j] = (r1 - r2 + 7) * 15 + (c1 - c2 + 7)
    return idx


def _build_from_to_map():
    """For each valid 4672-index move, its (from_sq, to_sq, promo_idx).
    promo_idx: 0 = normal/queen, 1 = knight, 2 = bishop, 3 = rook.
    """
    from_sq = np.zeros(POLICY_SIZE, dtype=np.int64)
    to_sq = np.zeros(POLICY_SIZE, dtype=np.int64)
    promo = np.zeros(POLICY_SIZE, dtype=np.int64)
    valid = np.zeros(POLICY_SIZE, dtype=bool)
    p_map = {0: 0, 5: 0, 2: 1, 3: 2, 4: 3}
    for f in range(64):
        for t in range(64):
            for p_raw, p_idx in p_map.items():
                m = int(MOVE_LOOKUP[f, t, p_raw])
                if m >= 0 and not valid[m]:
                    valid[m] = True
                    from_sq[m] = f
                    to_sq[m] = t
                    promo[m] = p_idx
    return (
        torch.from_numpy(from_sq),
        torch.from_numpy(to_sq),
        torch.from_numpy(promo),
        torch.from_numpy(valid),
    )


class RMSNorm(nn.Module):
    """Bias-free, centering-free normalization (Appendix A.2)."""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class ShawAttention(nn.Module):
    def __init__(self, d_model=256, n_heads=8):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        # Bias-free QKV projections, bias retained on output projection (App. A.2)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=True)

        # 225 = 15x15 relative (dr, dc) pairs on an 8x8 board
        self.a_q = nn.Parameter(torch.randn(225, n_heads, self.d_head) * 0.02)
        self.a_k = nn.Parameter(torch.randn(225, n_heads, self.d_head) * 0.02)
        self.a_v = nn.Parameter(torch.randn(225, n_heads, self.d_head) * 0.02)
        self.register_buffer("rel_idx", _build_rel_index(), persistent=False)

    def forward(self, x):
        H, Dh = self.n_heads, self.d_head
        qkv = self.qkv(x).view(-1, 64, 3, H, Dh)
        q, k, v = qkv.unbind(dim=2)

        aq = self.a_q[self.rel_idx]
        ak = self.a_k[self.rel_idx]
        av = self.a_v[self.rel_idx]

        qk = torch.einsum("bihd,bjhd->bhij", q, k)
        q_ak = torch.einsum("bihd,ijhd->bhij", q, ak)
        aq_k = torch.einsum("ijhd,bjhd->bhij", aq, k)
        aq_ak = torch.einsum("ijhd,ijhd->hij", aq, ak).unsqueeze(0)
        logits = (qk + q_ak + aq_k + aq_ak) * self.scale

        attn = F.softmax(logits, dim=-1)
        out_v = torch.einsum("bhij,bjhd->bihd", attn, v)
        out_av = torch.einsum("bhij,ijhd->bihd", attn, av)
        out = (out_v + out_av).reshape(-1, 64, H * Dh)
        return self.out(out)


class GABAttention(nn.Module):
    """Attention with a Geometric Attention Bias (Monroe et al. 2026, "Chessformer:
    A Unified Architecture for Chess Modeling", arXiv 2605.19091; code CSSLab/maia3).
    Per layer, the board's tokens are compressed (d -> p per square, flattened,
    -> hidden, GELU, LayerNorm, -> heads x gen, GELU, LayerNorm) into gen mixing
    weights per head; a template matrix (4096 x gen) shared by all layers turns
    them into a (heads, 64, 64) bias added to the logits. No relative-position
    terms, so attention runs as one fused scaled_dot_product_attention call."""

    def __init__(self, d_model=256, n_heads=8, gen=64, per_sq=16, hidden=128):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.gen = gen
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=True)
        self.sm1 = nn.Linear(d_model, per_sq)
        self.sm2 = nn.Linear(64 * per_sq, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.sm3 = nn.Linear(hidden, n_heads * gen)
        self.ln2 = nn.LayerNorm(n_heads * gen)
        # A static relative-position bias per head (15 x 15 offsets), as Shaw's
        # position-only a^Q.a^K term; gab_transplant.py starts it from that term.
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, 225))
        self.register_buffer("rel_idx", _build_rel_index(), persistent=False)

    def bias(self, x, templates):
        B = x.shape[0]
        y = self.sm1(x).reshape(B, -1)
        y = self.ln1(F.gelu(self.sm2(y)))
        y = self.ln2(F.gelu(self.sm3(y))).view(B, self.n_heads, self.gen)
        b = torch.matmul(y, templates.t()).view(B, self.n_heads, 64, 64)
        return b + self.rel_bias[:, self.rel_idx]

    def forward(self, x, templates):
        H, Dh = self.n_heads, self.d_head
        q, k, v = self.qkv(x).view(-1, 64, 3, H, Dh).permute(2, 0, 3, 1, 4).unbind(0)
        b = self.bias(x, templates).type_as(q)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=b)
        return self.out(o.transpose(1, 2).reshape(-1, 64, H * Dh))


class EncoderBlock(nn.Module):
    def __init__(self, d_model=256, n_heads=8, d_ff=256, alpha=1.0, pos_enc="shaw"):
        super().__init__()
        self.alpha = alpha
        self.gab = pos_enc == "gab"
        self.attn = GABAttention(d_model, n_heads) if self.gab else ShawAttention(d_model, n_heads)
        self.norm1 = RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=True),
            nn.Mish(),
            nn.Linear(d_ff, d_model, bias=True),
        )
        self.norm2 = RMSNorm(d_model)

    def forward(self, x, templates=None):
        a = self.attn(x, templates) if self.gab else self.attn(x)
        x = self.norm1(x * self.alpha + a)
        x = self.norm2(x * self.alpha + self.ffn(x))
        return x


class PawnAttention(nn.Module):
    """Pawn attention (Jimmy's idea, Dec 16): every square attends only to the
    squares that hold a pawn (either colour), or to a learned null slot when it
    wants none (and when the board has no pawns). Keys and values see the token
    plus a learned "my pawn" / "their pawn" embedding; logits add a learned
    per-head bias by relative position (15 x 15 offsets). Used as a residual,
    x + PawnAttention(x), between encoder blocks, with no norm after it. The
    output projection starts at exactly zero, so inserting it into a trained net
    changes nothing until training moves it (add_pawn_attn.py)."""

    def __init__(self, d_model=256, n_heads=4):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.type_emb = nn.Parameter(torch.randn(2, d_model) * 0.02)
        self.null_k = nn.Parameter(torch.randn(n_heads, self.d_head) * 0.02)
        self.null_v = nn.Parameter(torch.zeros(n_heads, self.d_head))
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, 225))
        self.out = nn.Linear(d_model, d_model, bias=True)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("rel_idx", _build_rel_index(), persistent=False)

    def forward(self, x, mine, theirs):
        """x (B, 64, d); mine, theirs (B, 64): 1 where my / their pawn stands."""
        B = x.shape[0]
        H, Dh = self.n_heads, self.d_head
        kin = x + mine.unsqueeze(-1) * self.type_emb[0] + theirs.unsqueeze(-1) * self.type_emb[1]
        q = self.q(x).view(B, 64, H, Dh).transpose(1, 2)                  # B H 64 Dh
        k, v = self.kv(kin).view(B, 64, 2, H, Dh).unbind(2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        logits = torch.matmul(q, k.transpose(2, 3)) * self.scale + self.rel_bias[:, self.rel_idx]
        pawn = (mine + theirs) > 0                                         # B 64
        logits = logits.masked_fill(~pawn[:, None, None, :], -1e4)
        null = (q * self.null_k[None, :, None, :]).sum(-1, keepdim=True) * self.scale
        attn = torch.softmax(torch.cat([logits, null], -1).float(), -1).type_as(q)
        out = torch.matmul(attn[..., :64], v) + attn[..., 64:] * self.null_v[None, :, None, :]
        return self.out(out.transpose(1, 2).reshape(B, 64, H * Dh))


class ChessFormerV2(nn.Module):
    def __init__(
        self,
        layers=8,
        d_model=256,
        n_heads=8,
        d_ff=256,
        value_channels=16,
        value_hidden=256,
        value_bins=64,
        pawn_attn=(),
        pos_enc="shaw",
    ):
        super().__init__()
        # Dec 17: "gab" = Geometric Attention Bias in place of Shaw relative positions
        self.pos_enc = pos_enc
        if pos_enc == "gab":
            self.gab_templates = nn.Parameter(torch.empty(64 * 64, 64))
            nn.init.xavier_normal_(self.gab_templates)
        else:
            self.gab_templates = None
        # Dec 16: PawnAttention after these block indices (add_pawn_attn.py)
        self.pawn_after = [int(i) for i in pawn_attn]
        self.pawn_attn = nn.ModuleDict({str(i): PawnAttention(d_model) for i in self.pawn_after})
        self.layers_count = layers
        self.d_model = d_model
        self.value_bins = value_bins
        self.wdl = False
        self.dual = False

        alpha = (2.0 * layers) ** 0.25
        beta = (8.0 * layers) ** -0.25

        self.in_proj = nn.Linear(PLANES, d_model)
        self.pos_add = nn.Parameter(torch.zeros(64, d_model))
        self.pos_mul = nn.Parameter(torch.ones(64, d_model))

        self.blocks = nn.ModuleList(
            [EncoderBlock(d_model, n_heads, d_ff, alpha=alpha, pos_enc=pos_enc) for _ in range(layers)]
        )
        with torch.no_grad():
            for blk in self.blocks:
                blk.attn.out.weight.mul_(beta)
                blk.ffn[0].weight.mul_(beta)
                blk.ffn[2].weight.mul_(beta)

        # Policy Head: 64x64 attention policy + underpromotion offset
        self.attn_pol_dense = nn.Linear(d_model, d_model)
        self.attn_pol_q = nn.Linear(d_model, d_model, bias=False)
        self.attn_pol_k = nn.Linear(d_model, d_model, bias=False)
        self.attn_pol_promo = nn.Linear(d_model, 3)  # N, B, R underpromotions
        self.pol_scale = 1.0 / math.sqrt(d_model)

        f_idx, t_idx, p_idx, v_mask = _build_from_to_map()
        self.register_buffer("pol_from_idx", f_idx, persistent=False)
        self.register_buffer("pol_to_idx", t_idx, persistent=False)
        self.register_buffer("pol_promo_idx", p_idx, persistent=False)
        self.register_buffer("pol_valid_mask", v_mask, persistent=False)

        # Value Head: matches l12wk_cos_final.pt (16 ch -> 256 hidden -> 1 tanh)
        # using RMSNorm instead of BatchNorm2d to avoid BatchNorm drift.
        self.value_proj = nn.Sequential(
            nn.Linear(d_model, value_channels, bias=False),
            RMSNorm(value_channels),
            nn.ReLU(),
        )
        flat_dim = 64 * value_channels
        self.value_fc = nn.Sequential(
            nn.Linear(flat_dim, value_hidden),
            nn.ReLU(),
            nn.Linear(value_hidden, 1),
            nn.Tanh(),
        )
        # Auxiliary value heads (training only)
        self.val_cat_fc = nn.Sequential(
            nn.Linear(flat_dim, value_hidden),
            nn.ReLU(),
            nn.Linear(value_hidden, value_bins),
        )
        self.val_err_fc = nn.Sequential(
            nn.Linear(flat_dim, value_hidden // 2),
            nn.ReLU(),
            nn.Linear(value_hidden // 2, 1),
        )

    def _attn_policy(self, tokens):
        h = F.mish(self.attn_pol_dense(tokens))
        q = self.attn_pol_q(h)
        k = self.attn_pol_k(h)
        pair_logits = torch.bmm(q, k.transpose(1, 2)) * self.pol_scale  # (B, 64, 64)

        flat_pair = pair_logits.reshape(-1, 4096)
        out = flat_pair[:, self.pol_from_idx * 64 + self.pol_to_idx]

        promo_logits = self.attn_pol_promo(h)  # (B, 64, 3)
        zero_pad = torch.zeros_like(promo_logits[:, :, :1])
        promo_all = torch.cat([zero_pad, promo_logits], dim=-1)  # (B, 64, 4)
        out = out + promo_all.reshape(-1, 256)[:, self.pol_from_idx * 4 + self.pol_promo_idx]
        return out.masked_fill(~self.pol_valid_mask, -1e4)

    def forward(self, x):
        tokens = x.flatten(2).transpose(1, 2)
        tokens = self.in_proj(tokens) * self.pos_mul + self.pos_add
        if self.pawn_after:
            mine, theirs = x[:, 0].flatten(1), x[:, 6].flatten(1)
        for i, blk in enumerate(self.blocks):
            tokens = blk(tokens, self.gab_templates)
            if i in self.pawn_after:
                tokens = tokens + self.pawn_attn[str(i)](tokens, mine, theirs)

        pol_attn = self._attn_policy(tokens)
        v_feat = self.value_proj(tokens).flatten(1)
        val = self.value_fc(v_feat).squeeze(1)

        if not self.training:
            return pol_attn, val

        val_cat = self.val_cat_fc(v_feat)
        val_err = self.val_err_fc(v_feat).squeeze(1)
        return pol_attn, val, val_cat, val_err
