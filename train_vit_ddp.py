"""
train_vit_ddp.py  --  ViT-B/16 on Tiny ImageNet, standard NCCL DDP + straggler injection

Same pattern as train_bert_ddp.py:
  Communication straggler : StragglerInjector (tc) in per-bucket DDP comm hook
                            (world_size-1)*2 inject() calls per bucket
  Computation  straggler  : CompSleepInjector in forward-pass timer
                            ComputationDetector sees inflated x_t → activates AMP
  GSCM                    : keeps AMP/FP32 gradient magnitudes consistent

Tinker setup: vit_b_16, tiny_imagenet, epochs=2, batch=64, lr=2e-5, AdamW+linear warmup

Launch (run on each node):
    torchrun --nproc_per_node=1 --nnodes=4 --node_rank=N \
             --master_addr=192.168.0.11 --master_port=20015 \
             --rdzv_backend=static --rdzv_endpoint=192.168.0.11:20015 \
             train_vit_ddp.py

Output: results/adapcc_vit_metrics.json (epoch)
        results/adapcc_vit_iter_metrics.json (every eval_interval steps)
"""
import os
import sys
import time
import json
import numpy as np

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.amp import autocast
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config               import AdapCCConfig
from models               import get_model
from data                 import get_vit_dataloaders
from utils                import get_logger
from straggler_injector   import StragglerInjector
from comp_sleep_injector  import CompSleepInjector
from computation_detector import ComputationDetector
from gscm                 import GSCM, GSCM_SCALE


# ─────────────────────────────────────────────────────────────────────────────
# Per-bucket comm hook — same as train_bert_ddp.py
# ─────────────────────────────────────────────────────────────────────────────

def _make_allreduce_hook(injector, world_size):
    n_hops = (world_size - 1) * 2
    def hook(state, bucket):
        if injector is not None:
            for _ in range(n_hops):
                injector.inject()
        buf = bucket.buffer()
        fut = dist.all_reduce(buf, op=dist.ReduceOp.SUM, async_op=True).get_future()
        def div(fut):
            return fut.value()[0].div_(world_size)
        return fut.then(div)
    return hook


# ─────────────────────────────────────────────────────────────────────────────
# Single training step
# ─────────────────────────────────────────────────────────────────────────────

def train_step(model, inputs, targets, optimizer, criterion, gscm,
               amp_active, device, grad_clip=1.0,
               comp_injector=None, batch_idx=0, last_x_t=0.0):
    optimizer.zero_grad()
    global_scale = gscm.sync_scale(amp_active)

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    if comp_injector is not None:
        comp_injector.maybe_sleep(batch_idx, last_x_t)

    if amp_active:
        with autocast('cuda'):
            outputs = model(inputs)
            loss    = criterion(outputs, targets)
    else:
        outputs = model(inputs)
        loss    = criterion(outputs, targets)

    torch.cuda.synchronize()
    x_t = (time.perf_counter() - t0) * 1000.0

    GSCM.scale_loss(loss, global_scale).backward()   # comm hook fires here
    GSCM.unscale_gradients(model, global_scale)
    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()

    return loss.item(), outputs, x_t


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, val_loaders, criterion, device):
    model.eval()
    results = {}
    for name, loader in val_loaders.items():
        total_loss = correct = total = 0
        for inputs, targets in loader:
            inputs  = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            outputs = model(inputs)
            total_loss += criterion(outputs, targets).item()
            _, pred = outputs.max(1)
            total   += targets.size(0)
            correct += pred.eq(targets).sum().item()
        results[name] = (total_loss / len(loader), 100.0 * correct / total)
    model.train()
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Train one epoch
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, scheduler, criterion, device,
                epoch, config, logger, comp_detector, gscm,
                val_loaders, iter_metrics, cumulative_s_start, global_iter_start,
                injector=None, comp_injector=None, rank=0,
                iter_metrics_path=None, world_size=1):

    model.train()
    total_loss = correct = total = 0
    n_batches  = len(loader)
    step_times       = []
    window_step_times = []
    epoch_train_s      = 0.0
    last_x_t           = 0.0
    window_injected_steps   = 0
    window_comp_sleep_steps = 0
    window_samples     = 0
    window_time        = 0.0

    for i, (inputs, targets) in enumerate(loader):
        inputs  = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        amp_active  = comp_detector.amp_flag
        global_iter = global_iter_start + i + 1
        is_cold_start = (epoch == 0 and i == 0)

        t_step = time.perf_counter()
        loss_val, outputs, x_t = train_step(
            model, inputs, targets, optimizer, criterion, gscm,
            amp_active, device,
            grad_clip=config.grad_clip,
            comp_injector=None if is_cold_start else comp_injector,
            batch_idx=i, last_x_t=last_x_t,
        )
        last_x_t     = x_t
        step_elapsed = time.perf_counter() - t_step
        step_times.append(step_elapsed * 1000.0)
        window_step_times.append(step_elapsed * 1000.0)
        epoch_train_s += step_elapsed
        window_samples += config.batch_size * world_size
        window_time    += step_elapsed

        scheduler.step()

        if injector is not None and injector.is_slow:
            window_injected_steps += 1
        if comp_injector is not None and comp_injector.is_sleeping:
            window_comp_sleep_steps += 1

        _, pred  = outputs.max(1)
        correct += pred.eq(targets).sum().item()
        total   += targets.size(0)
        total_loss += loss_val

        is_boundary = (i == 0) or (i == n_batches - 1)
        if not is_boundary and not is_cold_start:
            comp_detector.update(x_t)

        # Mid-epoch evaluation every eval_interval steps
        is_last = (i == n_batches - 1)
        if global_iter % config.eval_interval == 0 or is_last:
            curr_s   = cumulative_s_start + epoch_train_s
            val_res  = evaluate(model, val_loaders, criterion, device)
            test_acc = next(iter(val_res.values()))[1]
            tput     = round(window_samples / window_time, 2) if window_time > 0 else 0.0
            w_p50, w_p95, w_p99 = np.percentile(window_step_times, [50, 95, 99]) \
                if window_step_times else (0.0, 0.0, 0.0)
            rec = {
                'iter':               global_iter,
                'epoch':              epoch,
                'cumulative_train_s': round(curr_s, 3),
                'throughput_sps':     tput,
                'test_acc':           round(test_acc, 4),
                'p50_ms':             round(w_p50, 2),
                'p95_ms':             round(w_p95, 2),
                'p99_ms':             round(w_p99, 2),
            }
            iter_metrics.append(rec)
            if rank == 0 and iter_metrics_path:
                with open(iter_metrics_path, 'w') as f:
                    json.dump(iter_metrics, f, indent=2)
            window_samples    = 0
            window_time       = 0.0
            window_step_times = []
            logger.info(f"  [eval] iter={global_iter}  "
                        f"test_acc={test_acc:.2f}%  "
                        f"tput={tput:.1f}sps  P50={w_p50:.1f}ms P99={w_p99:.1f}ms")

        if i % config.log_interval == 0:
            amp_suf  = f" | AMP {'ON ' if amp_active else 'OFF'}"
            tc_suf   = ""
            if injector is not None and injector.inject_tc:
                rate  = injector._slow_rate if injector.is_slow else injector._fast_rate
                state = "SLOW" if injector.is_slow else "fast"
                tc_suf = f" | tc={rate}({state})"
            comp_suf = ""
            if window_comp_sleep_steps > 0:
                comp_suf = f" | comp-sleep: {window_comp_sleep_steps}/{config.log_interval} steps"
            logger.info(f"Epoch {epoch:>3d} | Batch {i:>4d}/{n_batches} | "
                        f"Loss {loss_val:.4f} | X_t {x_t:>7.1f}ms"
                        f"{amp_suf}{tc_suf}{comp_suf}")
            window_injected_steps   = 0
            window_comp_sleep_steps = 0

    p50, p95, p99 = np.percentile(step_times, [50, 95, 99])
    return total_loss / n_batches, 100.0 * correct / total, p50, p95, p99, epoch_train_s


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    config = AdapCCConfig()

    rank       = int(os.environ.get('RANK',       0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))

    if world_size > 1:
        dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)

    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')

    logger = get_logger(rank, log_dir=config.results_dir,
                        filename='adapcc_vit_train.log')
    logger.info(
        f"[ViT-DDP] rank={rank}/{world_size} | "
        f"model={config.model_name} dataset={config.dataset} "
        f"epochs={config.epochs} batch={config.batch_size} lr={config.lr}"
    )

    # ── Communication straggler ───────────────────────────────────────────────
    injector = None
    is_comm_target = (config.sleep_target_rank == -1
                      or rank == config.sleep_target_rank)
    if (config.inject_tc or config.inject_sleep) and is_comm_target:
        import shutil
        tc_available = shutil.which('tc') is not None
        use_tc = config.inject_tc and tc_available
        if config.inject_tc and not tc_available:
            print("[straggler] WARNING: tc not found, falling back to sleep mode", flush=True)
        effective_seed = (
            config.sleep_seed + rank
            if config.sleep_target_rank == -1
            else config.sleep_seed
        )
        injector = StragglerInjector(
            prob_on=config.sleep_prob_on,
            prob_off=config.sleep_prob_off,
            check_interval=config.sleep_check_interval,
            start_after=config.sleep_start_after,
            duration_ratio=config.sleep_duration_ratio,
            seed=effective_seed,
            inject_tc=use_tc,
            iface=config.tc_interface,
            throttle_dst_ip=config.throttle_dst_ip,
            bandwidth_max=config.tc_bandwidth_max,
            bandwidth_ratios=config.tc_bandwidth_ratios,
        )
        mode = "tc bandwidth control" if use_tc else "sleep injection"
        logger.info(f"[straggler] COMM {mode} ENABLED on rank {rank}")

    # ── Computation straggler ─────────────────────────────────────────────────
    comp_injector = None
    comp_is_target = (config.comp_sleep_target_rank == -1
                      or rank == config.comp_sleep_target_rank)
    if config.comp_inject_sleep and comp_is_target:
        comp_injector = CompSleepInjector(
            prob_on=config.comp_sleep_prob_on,
            prob_off=config.comp_sleep_prob_off,
            check_interval=config.comp_sleep_check_interval,
            duration_ratio=config.comp_sleep_duration_ratio,
            seed=config.comp_sleep_seed + rank,
        )
        logger.info(f"[straggler] COMP sleep ENABLED on rank {rank}")

    # ── ComputationDetector + GSCM ────────────────────────────────────────────
    comp_detector = ComputationDetector(
        window_size=config.comp_window_size, n_min=config.comp_n_min,
        k=config.comp_k, ewma_lambda=config.comp_ewma_lambda,
    )
    gscm = GSCM(device)

    # ── Model + DDP ───────────────────────────────────────────────────────────
    model = get_model(config.model_name, config.dataset).to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])
        model.register_comm_hook(
            state=None,
            hook=_make_allreduce_hook(injector, world_size),
        )
        logger.info("Registered straggler allreduce comm hook")

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loaders = get_vit_dataloaders(config, rank, world_size)
    logger.info(f"Train batches: {len(train_loader)}  Val: {list(val_loaders.keys())}")

    # ── AdamW + linear warmup (same as Tinker ViT setup) ─────────────────────
    from transformers import get_linear_schedule_with_warmup
    criterion    = nn.CrossEntropyLoss()
    optimizer    = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    total_steps  = config.epochs * len(train_loader)
    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler    = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    logger.info(f"AdamW+linear: {total_steps} steps, {warmup_steps} warmup")

    # ── Metrics ───────────────────────────────────────────────────────────────
    os.makedirs(config.results_dir, exist_ok=True)
    epoch_metrics = []
    iter_metrics  = []
    cumulative_s  = 0.0
    global_iter   = 0

    epoch_path = os.path.join(config.results_dir, 'adapcc_vit_metrics.json')
    iter_path  = os.path.join(config.results_dir, 'adapcc_vit_iter_metrics.json')

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(config.epochs):
        if world_size > 1:
            train_loader.sampler.set_epoch(epoch)

        train_loss, train_acc, p50, p95, p99, epoch_s = train_epoch(
            model, train_loader, optimizer, scheduler, criterion, device,
            epoch, config, logger, comp_detector, gscm,
            val_loaders=val_loaders,
            iter_metrics=iter_metrics,
            cumulative_s_start=cumulative_s,
            global_iter_start=global_iter,
            injector=injector,
            comp_injector=comp_injector,
            rank=rank,
            iter_metrics_path=iter_path,
            world_size=world_size,
        )
        cumulative_s += epoch_s
        global_iter  += len(train_loader)

        val_res  = evaluate(model, val_loaders, criterion, device)
        test_acc = next(iter(val_res.values()))[1]

        epoch_metrics.append({
            'epoch':              epoch,
            'cumulative_train_s': round(cumulative_s, 3),
            'train_loss':         round(train_loss, 6),
            'train_acc':          round(train_acc,  4),
            'test_acc':           round(test_acc,   4),
            'p50_ms':             round(p50, 2),
            'p95_ms':             round(p95, 2),
            'p99_ms':             round(p99, 2),
        })

        logger.info(
            f"── Epoch {epoch:>3d}  loss={train_loss:.4f}  "
            f"train_acc={train_acc:.2f}%  test_acc={test_acc:.2f}%  "
            f"total_train={cumulative_s:.1f}s  "
            f"P50={p50:.1f}ms P95={p95:.1f}ms P99={p99:.1f}ms"
        )

        if rank == 0:
            with open(epoch_path, 'w') as f:
                json.dump(epoch_metrics, f, indent=2)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
