"""
kzone.py - routers for cf6m's bucketed value heads, computed from the network's
own input planes (B, 17, 8, 8), so training, the yardstick and an export all see
the same thing. Planes are canonical: 0-5 the side to move's P N B R Q K, 6-11
the opponent's.

  pieces  number of pieces on the board, kings and pawns included (the Dec 3
          piece-count buckets).
  kzone   Jimmy's king-zone balance (Dec 8). Material P1 N3 B3 R5 Q9 (kings 0) in
          the n x n block centred on each king (clipped at the board edge):
              own   = (mine near my king + 1)     / (theirs near my king + 1)
              enemy = (theirs near their king + 1) / (mine near their king + 1)
              score = log(own) - log(enemy)
          > 0: my king is better guarded, relative to the attackers around it,
          than theirs. The +1 keeps empty blocks finite.
  attack  Jimmy's attack balance (Dec 8, second version), from what the pieces
          actually cover rather than what stands near the king. Each side's
          coverage map: every square a pawn, knight, bishop, rook or queen
          attacks, weighted by the attacker's value (P1 N3 B3 R5 Q9; kings do
          not count). Sliders x-ray through pawns: each pawn the ray passes
          (either colour) multiplies what lies beyond it by ATTACK_PAWN (0.5);
          any other piece stops the ray (the square it stands on is covered).
          Knights jump, so pawns do not shield against them. Each covered
          square in the n x n zone around the enemy king counts
          2^-d x value x 0.5^pawns, d = Chebyshev distance to the king (0 = the
          king's own square, i.e. check):
              mine   = sum of my coverage over their king's zone
              theirs = sum of their coverage over my king's zone
              score  = log(1 + mine) - log(1 + theirs)
          > 0: more of my attack is pointed at their king than theirs at mine.
  random  a fixed pseudo-random function of the position, uniform in [0, 1):
          the control. Three heads, each trained on a third of the data, with a
          split that means nothing about chess.
"""
import torch
import torch.nn.functional as F

VALUES = (1.0, 3.0, 3.0, 5.0, 9.0)


def pieces_score(x):
    return x[:, :12].float().sum((1, 2, 3))


def kzone_score(x, n=5):
    x = x.float()
    v = torch.tensor(VALUES, device=x.device)[None, :, None, None]
    mine = (x[:, 0:5] * v).sum(1, keepdim=True)
    theirs = (x[:, 6:11] * v).sum(1, keepdim=True)
    k = torch.ones(1, 1, n, n, device=x.device)
    bm, bt = F.conv2d(mine, k, padding=n // 2), F.conv2d(theirs, k, padding=n // 2)
    km, kt = x[:, 5:6], x[:, 11:12]
    f_own, e_own = (bm * km).sum((1, 2, 3)), (bt * km).sum((1, 2, 3))
    f_en, e_en = (bt * kt).sum((1, 2, 3)), (bm * kt).sum((1, 2, 3))
    return torch.log((f_own + 1) / (e_own + 1)) - torch.log((f_en + 1) / (e_en + 1))


ATTACK_PAWN = 0.5
_KNIGHT = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))
_DIAG = ((1, 1), (1, -1), (-1, 1), (-1, -1))
_ORTH = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _shift(t, dr, dc):
    """out[..., r, c] = t[..., r - dr, c - dc], zero off the board."""
    out = torch.zeros_like(t)
    out[..., max(0, dr):8 + min(0, dr), max(0, dc):8 + min(0, dc)] = \
        t[..., max(0, -dr):8 + min(0, -dr), max(0, -dc):8 + min(0, -dc)]
    return out


def coverage(x, side, pawn=ATTACK_PAWN):
    """(B, 8, 8) attack map of one side: side 0 = the mover (pawns attack up the
    rows), 1 = the opponent (down). Each square: sum over attackers of value x
    pawn^(pawns the ray crossed)."""
    x = x.float()
    o, up = (0, 1) if side == 0 else (6, -1)
    pawns = x[:, 0] + x[:, 6]
    others = x[:, :12].sum(1) - pawns
    keep = (1 - others) * (1 - (1 - pawn) * pawns)    # what a ray carries past a square
    cov = _shift(x[:, o], up, 1) + _shift(x[:, o], up, -1)
    for d in _KNIGHT:
        cov = cov + 3.0 * _shift(x[:, o + 1], *d)
    for src, dirs in ((3.0 * x[:, o + 2] + 9.0 * x[:, o + 4], _DIAG),
                      (5.0 * x[:, o + 3] + 9.0 * x[:, o + 4], _ORTH)):
        for d in dirs:
            ray = src
            for _ in range(7):
                ray = _shift(ray, *d)
                cov = cov + ray
                ray = ray * keep
    return cov


def zone_weights(king, n=5):
    """(B, 8, 8): 2^-d within Chebyshev distance n // 2 of the king, else 0."""
    w, prev = king.float().clone(), king.float()
    for d in range(1, n // 2 + 1):
        reach = F.max_pool2d(king.float()[:, None], 2 * d + 1, 1, d)[:, 0]
        w = w + 0.5 ** d * (reach - prev)
        prev = reach
    return w


def attack_parts(x, n=5, pawn=ATTACK_PAWN):
    x = x.float()
    mine = (coverage(x, 0, pawn) * zone_weights(x[:, 11], n)).sum((1, 2))
    theirs = (coverage(x, 1, pawn) * zone_weights(x[:, 5], n)).sum((1, 2))
    return mine, theirs


def attack_score(x, n=5, pawn=ATTACK_PAWN):
    mine, theirs = attack_parts(x, n, pawn)
    return torch.log1p(mine) - torch.log1p(theirs)


_RW = {}


def random_score(x):
    x = x.float()
    key = (x.device, x.shape[1:])
    if key not in _RW:
        g = torch.Generator().manual_seed(12345)
        _RW[key] = torch.rand(x.shape[1:], generator=g).to(x.device) * 997.0
    s = (x * _RW[key]).sum((1, 2, 3))
    return s - torch.floor(s)


def score(x, router, n=5):
    if router == "pieces":
        return pieces_score(x)
    if router == "kzone":
        return kzone_score(x, n)
    if router == "attack":
        return attack_score(x, n)
    if router == "random":
        return random_score(x)
    raise ValueError(router)


def bucket(s, edges):
    return (s > edges[0]).long() + (s > edges[1]).long()
