"""
ddp_bench.py - how fast does a Citrus net train on 1 GPU, 2 GPUs on one node,
and N GPUs spread over several nodes? Launch with torchrun (or plain python for
one GPU). Rank 0 prints one JSON line per measurement.

Two measurements:
  allreduce  NCCL all_reduce of 1, 4, 16 and 64 MB float32 tensors (64 MB is
             about the 12x256 net's whole gradient), 20 timed calls each
  train      the train_v2 step on real records (evals_d22_valtail.bin):
             ChessNetV2 12x256 with lich12's heads (768 / 16 / 256), channels
             last, bf16 autocast, AdamW, clip 1.0, policy cross-entropy + value
             MSE, wrapped in DistributedDataParallel when WORLD_SIZE > 1
             (gradients averaged in buckets while backward runs, as train_v2)

    BENCH_TAG=1gpu python multinode/ddp_bench.py
    BENCH_TAG=2gpu python -m torch.distributed.run --standalone --nproc_per_node 2 multinode/ddp_bench.py
    BENCH_TAG=2node python -m torch.distributed.run --nnodes 2 --nproc_per_node 2 \
        --node_rank R --master_addr HOST --master_port PORT multinode/ddp_bench.py
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

sys.path.insert(0, os.path.expanduser("~/chessbot"))
from train_v2 import EVAL_RECORD, ChessNetV2, amp_dtype, to_device  # noqa: E402

BATCH = int(os.environ.get("BENCH_BATCH", "512"))   # per GPU, as train_v2 --batch
WARMUP, STEPS = 20, 150


def main():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    tag = os.environ.get("BENCH_TAG", f"world{world}")
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group("nccl")

    def report(**kw):
        if rank == 0:
            print(json.dumps({"tag": tag, "world": world, **kw}), flush=True)

    if world > 1:
        for mb in (1, 4, 16, 64):
            t = torch.ones(mb * 2**20 // 4, device=dev)
            for _ in range(5):
                dist.all_reduce(t)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(20):
                dist.all_reduce(t)
            torch.cuda.synchronize()
            dt = (time.time() - t0) / 20
            algbw = mb / 1024 / dt
            report(test="allreduce", mb=mb, ms=round(dt * 1e3, 2), algbw_GBs=round(algbw, 2),
                   busbw_GBs=round(algbw * 2 * (world - 1) / world, 2))

    recs = np.array(np.memmap(os.path.expanduser("~/chessbot/data/evals_d22_valtail.bin"),
                              dtype=EVAL_RECORD, mode="r"))
    rng = np.random.default_rng(1000 + rank)
    torch.manual_seed(1)
    model = ChessNetV2(12, 256, policy_channels=768, value_channels=16, value_hidden=256)
    model = model.to(dev).to(memory_format=torch.channels_last)
    params = sum(p.numel() for p in model.parameters())
    net = DistributedDataParallel(model, device_ids=[local], gradient_as_bucket_view=True) if world > 1 else model
    hook = os.environ.get("BENCH_HOOK", "")
    if world > 1 and hook == "bf16":
        # gradients cross the network as bf16 (half the bytes), averaged, cast back
        from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
        net.register_comm_hook(None, default_hooks.bf16_compress_hook)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    dtype = amp_dtype()

    def step():
        idx = rng.integers(0, len(recs), BATCH)
        x, target, value, valid = to_device(recs[idx], dev, 400.0)
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=dtype):
            policy, predicted = net(x)[:2]
            loss = F.cross_entropy(policy[valid], target[valid]) + \
                F.mse_loss(predicted.float().view(-1), value.float().view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return loss

    for _ in range(WARMUP):
        step()
    torch.cuda.synchronize()
    if world > 1:
        dist.barrier()
    t0 = time.time()
    for _ in range(STEPS):
        loss = step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / STEPS
    report(test="train", hook=hook or "none", params=params, batch_per_gpu=BATCH, step_ms=round(dt * 1e3, 1),
           steps_per_s=round(1 / dt, 2), positions_per_s=round(world * BATCH / dt),
           loss=round(float(loss), 3), gpu=torch.cuda.get_device_name(dev))
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
