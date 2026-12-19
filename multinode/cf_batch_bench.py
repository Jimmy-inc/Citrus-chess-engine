"""
cf_batch_bench.py - benchmark ChessFormerV2 across per-GPU batch sizes on
1, 2, or 4 GPUs (2 nodes x 2 GPUs) with bf16 autocast and bf16 DDP hook.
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
from chessformer import ChessFormerV2  # noqa: E402
from train_v2 import EVAL_RECORD, amp_dtype, to_device  # noqa: E402

BATCHES = [int(b) for b in os.environ.get("BENCH_BATCHES", "256,512,1024,2048").split(",")]
WARMUP, STEPS = 15, 80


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

    recs = np.array(
        np.memmap(
            os.path.expanduser("~/chessbot/data/evals_d22_valtail.bin"),
            dtype=EVAL_RECORD,
            mode="r",
        )
    )
    rng = np.random.default_rng(1000 + rank)
    dtype = amp_dtype()

    for batch in BATCHES:
        torch.manual_seed(1)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        model = ChessFormerV2().to(dev)
        params = sum(p.numel() for p in model.parameters())
        net = (
            DistributedDataParallel(model, device_ids=[local], gradient_as_bucket_view=True)
            if world > 1
            else model
        )
        hook = os.environ.get("BENCH_HOOK", "bf16")
        if world > 1 and hook == "bf16":
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
            net.register_comm_hook(None, default_hooks.bf16_compress_hook)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)

        def step():
            idx = rng.integers(0, len(recs), batch)
            x, target, value, valid = to_device(recs[idx], dev, 400.0)
            bins = torch.clamp(((value + 1.0) * 0.5 * 64).long(), 0, 63)
            with torch.autocast("cuda", dtype=dtype):
                pol, val, val_cat, val_err = net(x)
                loss_p = F.cross_entropy(pol[valid], target[valid])
                loss_v = F.mse_loss(val.float(), value.float())
                loss_cat = 0.1 * F.cross_entropy(val_cat.float(), bins)
                err_target = (value.float() - val.float().detach()).pow(2)
                loss_err = 0.5 * F.mse_loss(val_err.float(), err_target)
                loss = loss_p + loss_v + loss_cat + loss_err
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            return loss

        oom = False
        try:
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
            peak_mb = round(torch.cuda.max_memory_allocated(dev) / (1024**2))
            report(
                params=params,
                batch_per_gpu=batch,
                global_batch=world * batch,
                step_ms=round(dt * 1e3, 1),
                steps_per_s=round(1 / dt, 2),
                positions_per_s=round(world * batch / dt),
                peak_mem_MB=peak_mb,
                gpu=torch.cuda.get_device_name(dev),
            )
        except torch.cuda.OutOfMemoryError:
            oom = True
            report(params=params, batch_per_gpu=batch, global_batch=world * batch, oom=True)
        del net, model, opt
        torch.cuda.empty_cache()
        if world > 1:
            dist.barrier()
        if oom:
            break

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
