"""
train_gumbel.py - the learner of the continuous Gumbel AlphaZero loop.

Actors (loop/actor.sh: `v2cpp glabel` fed by the BT4 binpack stream) search
fresh positions with the current net and write GumbelLabel chunks to
--labels. This trains the net on them and, every --publish-every steps,
publishes new weights as TorchScript at --publish (atomic rename), which
the actors pick up within a minute. There is no fixed teacher: the teacher
is always the latest net plus a 32-simulation Gumbel search.

Targets, per position (see v2cpp/main.cpp, cmd_glabel):
    policy  the improved policy pi' = softmax(logits + sigma(completedQ)),
            top 24 moves, as a soft target (cross-entropy; KL = loss minus
            the targets' own entropy is printed beside it)
    value   the search's root value (MSE on the tanh head)

Replay window: the newest --window labels are kept in memory and sampled
uniformly; older chunk files are deleted once they leave it (they are this
loop's own scratch data). Reuse guard: training pauses whenever it has drawn
more than --max-reuse samples per label written since it started, so the
learner never runs far ahead of the actors and memorises a small buffer.
Chunks whose number is a multiple of 25 are held out for validation.

Every publish it also reports, on fixed sets, so drift is visible:
    held-out labels      policy KL to pi' and value error against the search
    Lichess yardstick    top move = Stockfish d22's, value error vs tanh(cp/400)
                         (first 20,480 of evals_d22_valtail.bin; compare with
                         l12wk_cos at step 0)

Resumable: --out_latest.pt holds weights, optimiser and counters.

    python -u train_gumbel.py --init checkpoints/l12wk_cos_final.pt \\
        --labels loop/labels --out loop/nets/gl --publish loop/current.ts
"""

import glob
import json
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from train_v2 import EVAL_RECORD, ChessNetV2, amp_dtype, arg, expand, head_sizes

LBL = np.dtype([("rec", EVAL_RECORD), ("value", "<i2"), ("net_value", "<i2"), ("n", "u1"),
                ("flags", "u1"), ("chosen", "<u2"), ("move", "<u2", (24,)), ("prob", "<u2", (24,))])
assert LBL.itemsize == 176
HOLDOUT_EVERY = 25


def chunk_number(path):
    m = re.search(r"-(\d+)\.glab$", path)
    return int(m.group(1)) if m else 0


class Buffer:
    """The newest `window` labels from the chunk files, in memory."""

    def __init__(self, directory, window):
        self.dir, self.window = directory, window
        self.chunks = {}            # path -> array (training chunks)
        self.order = []             # paths, oldest first by modification time
        self.val = None             # newest held-out chunk's labels
        self.val_files = []
        self.written = 0            # training labels seen since start
        self.seen = set()
        self.cum = np.zeros(1, np.int64)

    def scan(self):
        files = [f for f in glob.glob(os.path.join(self.dir, "*.glab")) if f not in self.seen]
        files.sort(key=lambda f: os.path.getmtime(f))
        for f in files:
            self.seen.add(f)
            try:
                a = np.fromfile(f, dtype=LBL)
            except (OSError, ValueError):
                continue
            a = a[a["n"] > 0]
            if chunk_number(f) % HOLDOUT_EVERY == 0:
                self.val = a[-20000:]
                self.val_files.append(f)
                while len(self.val_files) > 2:      # keep the two newest held-out chunks
                    self._remove(self.val_files.pop(0))
                continue
            self.chunks[f] = a
            self.order.append(f)
            self.written += len(a)
        total = sum(len(a) for a in self.chunks.values())
        while self.order and total - len(self.chunks[self.order[0]]) >= self.window:
            old = self.order.pop(0)
            total -= len(self.chunks.pop(old))
            self._remove(old)                       # left the window
        self.cum = np.cumsum([0] + [len(self.chunks[f]) for f in self.order])
        return total

    @staticmethod
    def _remove(path):
        try:
            os.remove(path)     # this loop's own scratch data, never anything else
        except OSError:
            pass

    def sample(self, rng, n):
        g = rng.integers(0, self.cum[-1], n)
        c = np.searchsorted(self.cum, g, side="right") - 1
        out = np.empty(n, dtype=LBL)
        for k in np.unique(c):
            sel = c == k
            out[sel] = self.chunks[self.order[k]][g[sel] - self.cum[k]]
        return out


class SinglePass:
    """--single-pass: every label is trained on exactly once (Jimmy, Nov 20).
    New chunk files are read, deleted at once (so not even a restart can reuse
    them), and shuffled into a pool together with whatever of the pool is left;
    batches are taken from it without replacement. When fewer than one batch
    remains the learner waits for the actors. Held-out chunks are kept for
    validation as in Buffer."""

    def __init__(self, directory, seed):
        self.dir = directory
        self.rng = np.random.default_rng(seed)
        self.pool = np.empty(0, dtype=LBL)
        self.pos = 0
        self.val = None
        self.val_files = []
        self.written = 0            # training labels taken in by this process
        self.seen = set()

    def refill(self):
        files = [f for f in glob.glob(os.path.join(self.dir, "*.glab")) if f not in self.seen]
        files.sort(key=lambda f: os.path.getmtime(f))
        new = []
        for f in files:
            self.seen.add(f)
            try:
                a = np.fromfile(f, dtype=LBL)
            except (OSError, ValueError):
                continue
            a = a[a["n"] > 0]
            if chunk_number(f) % HOLDOUT_EVERY == 0:
                self.val = a[-20000:]
                self.val_files.append(f)
                while len(self.val_files) > 2:
                    Buffer._remove(self.val_files.pop(0))
                continue
            new.append(a)
            self.written += len(a)
            Buffer._remove(f)       # read once, never again
        if new:
            self.pool = np.concatenate([self.pool[self.pos:]] + new)
            self.rng.shuffle(self.pool)
            self.pos = 0
        return self.available()

    def available(self):
        return len(self.pool) - self.pos

    def take(self, n):
        out = self.pool[self.pos:self.pos + n]
        self.pos += n
        return out


def batch_tensors(labs, device):
    recs = labs["rec"].copy()
    x, _, _, _ = expand(recs, 400.0)
    idx = labs["move"].astype(np.int64)
    p = labs["prob"].astype(np.float32)
    p[np.arange(24)[None, :] >= labs["n"][:, None]] = 0.0
    p /= np.maximum(p.sum(1, keepdims=True), 1e-9)
    v = labs["value"].astype(np.float32) / 32767.0
    t = lambda a: torch.from_numpy(a).to(device, non_blocking=True)
    return t(x), t(idx), t(p), t(v)


def losses(model, x, idx, p, v, dtype):
    with torch.autocast("cuda", dtype=dtype, enabled=x.is_cuda):
        logits, value = model(x)[:2]
    logp = torch.log_softmax(logits.float(), 1).gather(1, idx)
    policy = -(p * logp).sum(1).mean()
    ent = -(p * torch.log(p.clamp_min(1e-12))).sum(1).mean()
    vloss = F.mse_loss(value.float().view(-1), v)
    return policy, ent, vloss


@torch.no_grad()
def report(model, buf, yard, device, dtype, step):
    model.eval()
    out = {"step": step}
    if buf.val is not None and len(buf.val):
        pl = el = ve = 0.0
        for i in range(0, len(buf.val), 2048):
            x, idx, p, v = batch_tensors(buf.val[i:i + 2048], device)
            a, e, _ = losses(model, x, idx, p, v, dtype)
            with torch.autocast("cuda", dtype=dtype, enabled=x.is_cuda):
                val = model(x)[1].float().view(-1)
            k = len(x)
            pl += a.item() * k; el += e.item() * k; ve += (val - v).abs().sum().item()
        n = len(buf.val)
        out.update(val_kl=round((pl - el) / n, 4), val_value_err=round(ve / n, 4))
    agree = err = 0.0
    for i in range(0, len(yard), 2048):
        recs = yard[i:i + 2048].copy()
        x, target, value, valid = expand(recs, 400.0)
        x = torch.from_numpy(x).to(device)
        with torch.autocast("cuda", dtype=dtype, enabled=x.is_cuda):
            logits, val = model(x)[:2]
        tg = torch.from_numpy(target).to(device)
        ok = torch.from_numpy(valid).to(device)
        agree += ((logits.argmax(1) == tg) & ok).sum().item()
        err += (val.float().view(-1) - torch.from_numpy(value).to(device)).abs().sum().item()
    out.update(yard_top=round(100 * agree / len(yard), 2), yard_value_err=round(err / len(yard), 4))
    model.train()
    return out


def publish(model, ck_meta, path, step):
    """Weights -> TorchScript at `path`, by atomic rename (actors poll its mtime).
    A ChessFormer is published as chessformer_fast's fused export (the bot's)."""
    import search_v2
    tmp_pt = path + ".tmp.pt"
    torch.save({"model": model.state_dict(), **ck_meta, "step": step}, tmp_pt)
    m, ck = search_v2.load(tmp_pt)
    m.cpu().eval()
    if ck_meta.get("arch") == "cf6m":
        from chessformer_fast import FastChessFormer
        m = FastChessFormer(m, True).eval()
    with torch.no_grad():
        traced = torch.jit.trace(m, torch.zeros(2, 17, 8, 8), check_trace=False)
    meta = {"checkpoint": "gumbel-loop", "step": step, "blocks": ck_meta["blocks"],
            "channels": ck_meta["channels"]}
    traced.save(path + ".tmp", _extra_files={"meta.json": json.dumps(meta)})
    os.replace(path + ".tmp", path)
    os.remove(tmp_pt)


def main():
    init = arg("--init", "checkpoints/l12wk_cos_final.pt")
    labels = arg("--labels", "loop/labels")
    out = arg("--out", "loop/nets/gl")
    pub = arg("--publish", "loop/current.ts")
    batch = arg("--batch", 512, int)
    lr = arg("--lr", 1e-4, float)
    window = arg("--window", 12_000_000, int)
    max_reuse = arg("--max-reuse", 8.0, float)
    min_labels = arg("--min-labels", 400_000, int)
    pub_every = arg("--publish-every", 5000, int)
    keep_every = arg("--keep-every", 50_000, int)
    value_weight = arg("--value-weight", 1.0, float)
    warmup = arg("--warmup", 2000, int)          # linear lr warmup (steps of this process)
    bn_frozen = "--bn-train" not in sys.argv     # keep BatchNorm statistics as trained
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = amp_dtype()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    latest = out + "_latest.pt"
    src = latest if os.path.exists(latest) else init
    ck = torch.load(src, map_location="cpu")
    cf = ck.get("arch") == "cf6m"
    meta = {"blocks": ck["blocks"], "channels": ck["channels"], "encoding": "v2", "scale": 400.0,
            "init": init, "note": "self-play loop (train_gumbel.py)"}
    if cf:
        from chessformer import ChessFormerV2
        meta.update(arch="cf6m", value_channels=ck.get("value_channels") or 16,
                    value_hidden=ck.get("value_hidden") or 256)
        model = ChessFormerV2(layers=ck["blocks"], d_model=ck["channels"],
                              value_channels=meta["value_channels"], value_hidden=meta["value_hidden"])
        model.load_state_dict(ck["model"])
        model.to(device).train()
    else:
        model = ChessNetV2(ck["blocks"], ck["channels"], **head_sizes(ck["model"]))
        model.load_state_dict(ck["model"])
        model.to(device).to(memory_format=torch.channels_last).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    step = 0
    if src == latest:
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        for g in opt.param_groups:
            g["lr"] = lr
    print(f"train_gumbel: {src} ({ck['blocks']}x{ck['channels']}, {sum(p.numel() for p in model.parameters()):,} params), "
          f"step {step}; batch {batch}, lr {lr}, window {window:,}, max reuse {max_reuse}, publish every {pub_every} -> {pub}",
          flush=True)

    yard = np.array(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r"))[:20480]
    single = "--single-pass" in sys.argv
    buf = SinglePass(labels, step + 1) if single else Buffer(labels, window)
    print(f"data: {'single pass (every label once, wait for actors)' if single else f'replay window {window:,}, max reuse {max_reuse}'}",
          flush=True)
    if not os.path.exists(pub):
        publish(model, meta, pub, step)
        print(f"published the starting net to {pub}", flush=True)
    print(json.dumps({"event": "baseline", **report(model, buf, yard, device, dtype, step)}), flush=True)

    rng = np.random.default_rng(step + 1)
    base = None                 # labels available when this process began training
    drawn = 0                   # samples drawn by this process
    t0, last_scan, run = time.time(), 0.0, [0.0, 0.0, 0.0, 0]
    waited = 0.0                # seconds spent waiting for actors since the last report
    while True:
        if single:
            if buf.available() < batch or time.time() - last_scan > 30:
                buf.refill()
                last_scan = time.time()
            if buf.available() < batch:
                time.sleep(5)
                waited += 5
                continue
            labs = buf.take(batch)
        if not single and (time.time() - last_scan > 30 or base is None):
            have = buf.scan()
            last_scan = time.time()
            if have < min_labels:
                print(f"waiting: {have:,} labels in the window (need {min_labels:,})", flush=True)
                time.sleep(30)
                continue
            if base is None:
                base, written0 = have, buf.written
        if not single:
            # reuse guard: samples drawn per label available to this process
            fresh = base + buf.written - written0
            if drawn > max_reuse * fresh:
                time.sleep(5)
                last_scan = 0.0
                continue
            labs = buf.sample(rng, batch)
        x, idx, p, v = batch_tensors(labs, device)
        if not cf:
            x = x.contiguous(memory_format=torch.channels_last)
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (drawn // batch + 1) / max(1, warmup))
        if bn_frozen:
            for mod in model.modules():
                if isinstance(mod, torch.nn.BatchNorm2d) or isinstance(mod, torch.nn.BatchNorm1d):
                    mod.eval()
        pl, ent, vl = losses(model, x, idx, p, v, dtype)
        loss = pl + value_weight * vl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        drawn += batch
        run[0] += pl.item(); run[1] += ent.item(); run[2] += vl.item(); run[3] += 1
        if step % 500 == 0:
            dt = time.time() - t0
            tail = (f"pool {buf.available():,} unused | waited {100 * waited / max(dt, 1e-9):.0f}% of the time"
                    if single else f"reuse {drawn / max(1, fresh):.2f}")
            print(f"step {step:,} | policy {run[0] / run[3]:.4f} (KL {(run[0] - run[1]) / run[3]:.4f}) | value mse {run[2] / run[3]:.4f} | "
                  f"{run[3] * batch / dt:,.0f} samples/s | labels {buf.written:,} | {tail}", flush=True)
            t0, run, waited = time.time(), [0.0, 0.0, 0.0, 0], 0.0
        if step % pub_every == 0:
            publish(model, meta, pub, step)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), **meta,
                        "step": step, "drawn": drawn}, latest + ".tmp")
            os.replace(latest + ".tmp", latest)
            if step % keep_every == 0:
                torch.save({"model": model.state_dict(), **meta, "step": step}, f"{out}_step{step}.pt")
            print(json.dumps({"event": "publish", **report(model, buf, yard, device, dtype, step)}), flush=True)
            t0, run = time.time(), [0.0, 0.0, 0.0, 0]     # rates exclude the publish itself


if __name__ == "__main__":
    main()
