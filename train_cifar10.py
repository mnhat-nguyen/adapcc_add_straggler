"""
train_cifar10.py  --  ResNet101 on CIFAR-10 with AdapCC + straggler injection

Communication:   AdapCC custom CUDA hook (cuda_allreduce_hook) with
                 StragglerInjector (tc mode) called per bucket.
Computation:     CompSleepInjector injected inside forward-pass timer.
Metrics:         Tinker JSON schema written to config.results_dir/metrics.json.

Launch (mpirun, bare-metal 4-node):
    python launcher.py --num-process 4 --exec-file train_cifar10.py ...

Launch (torchrun):
    torchrun --nproc_per_node=1 --nnodes=4 --node_rank=N \
             --master_addr=IP --master_port=20015 train_cifar10.py
"""
import os
import sys
import time
import json
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config              import AdapCCConfig
from models              import get_model
from data                import get_dataloaders
from utils               import get_logger
from straggler_injector  import StragglerInjector
from comp_sleep_injector import CompSleepInjector
from adapcc              import AdapCC


# ── rank resolution — works with both torchrun and mpirun ────────────────────
LOCAL_RANK = int(os.environ.get('LOCAL_RANK',
               os.environ.get('OMPI_COMM_WORLD_LOCAL_RANK', 0)))
WORLD_SIZE = int(os.environ.get('WORLD_SIZE',
               os.environ.get('OMPI_COMM_WORLD_SIZE', 1)))
WORLD_RANK = int(os.environ.get('RANK',
               os.environ.get('OMPI_COMM_WORLD_RANK', 0)))


# ─────────────────────────────────────────────────────────────────────────────
# Single training step
# ─────────────────────────────────────────────────────────────────────────────

def train_step(
    model,
    inputs,
    targets,
    optimizer,
    criterion,
    device,
    comp_injector=None,
    batch_idx: int = 0,
    last_x_t: float = 0.0,
):
    """
    One full batch. x_t = forward-pass time (ms).

    comp_injector sleeps INSIDE the forward timer so external observers see
    the stall. The AdapCC hook's injector fires during loss.backward().
    """
    optimizer.zero_grad()

    torch.cuda.synchronize()
    t_start = time.perf_counter()

    if comp_injector is not None:
        comp_injector.maybe_sleep(batch_idx, last_x_t)

    outputs = model(inputs)
    loss = criterion(outputs, targets)

    torch.cuda.synchronize()
    x_t = (time.perf_counter() - t_start) * 1000.0  # ms

    loss.backward()   # AdapCC hook fires here (tc injection per bucket)
    optimizer.step()

    return loss.item(), outputs, x_t


# ─────────────────────────────────────────────────────────────────────────────
# Train one epoch
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(
    model, loader, optimizer, criterion,
    device, epoch, config, logger,
    injector=None, comp_injector=None,
):
    model.train()
    total_loss = correct = total = 0
    n_batches  = len(loader)
    last_x_t   = 0.0
    step_times = []

    window_comp_sleep_steps = 0

    for i, (inputs, targets) in enumerate(loader):
        inputs  = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        is_cold_start = (epoch == 0 and i == 0)

        t_step = time.perf_counter()
        loss_val, outputs, x_t = train_step(
            model, inputs, targets, optimizer, criterion, device,
            comp_injector=None if is_cold_start else comp_injector,
            batch_idx=i,
            last_x_t=last_x_t,
        )
        step_times.append((time.perf_counter() - t_step) * 1000.0)
        last_x_t = x_t

        if comp_injector is not None and comp_injector.is_sleeping:
            window_comp_sleep_steps += 1

        total_loss += loss_val
        _, predicted = outputs.max(1)
        total   += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        if i % config.log_interval == 0:
            comp_suffix = ""
            if window_comp_sleep_steps > 0:
                comp_suffix = (
                    f" | comp-sleep: {window_comp_sleep_steps}/{config.log_interval} steps"
                )

            tc_suffix = ""
            if injector is not None and injector.inject_tc:
                rate  = injector._slow_rate if injector.is_slow else injector._fast_rate
                state = "SLOW" if injector.is_slow else "fast"
                tc_suffix = f" | tc={rate}({state})"

            logger.info(
                f"Epoch {epoch:>3d} | Batch {i:>4d}/{n_batches} | "
                f"Loss {loss_val:.4f} | X_t {x_t:>7.1f} ms"
                f"{comp_suffix}{tc_suffix}"
            )
            window_comp_sleep_steps = 0

    p50, p95, p99 = np.percentile(step_times, [50, 95, 99])
    return total_loss / n_batches, 100.0 * correct / total, p50, p95, p99


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = correct = total = 0

    for inputs, targets in loader:
        inputs  = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs = model(inputs)
        loss    = criterion(outputs, targets)

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total   += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    return total_loss / len(loader), 100.0 * correct / total


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(config: AdapCCConfig = None) -> None:
    if config is None:
        config = AdapCCConfig()

    rank       = WORLD_RANK
    world_size = WORLD_SIZE

    if world_size > 1:
        dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)

    torch.cuda.set_device(LOCAL_RANK)
    device = torch.device(f'cuda:{LOCAL_RANK}')

    logger = get_logger(rank, log_dir='./logs_cifar10')
    logger.info(
        f"[AdapCC-CIFAR10] rank={rank}/{world_size} | "
        f"model={config.model_name} dataset={config.dataset} "
        f"epochs={config.epochs} batch={config.batch_size} lr={config.lr}"
    )

    # ── Communication straggler (StragglerInjector, tc mode) ─────────────────
    injector = None
    is_comm_target = (config.sleep_target_rank == -1
                      or rank == config.sleep_target_rank)
    if (config.inject_tc or config.inject_sleep) and is_comm_target:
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
            inject_tc=config.inject_tc,
            iface=config.tc_interface,
            throttle_dst_ip=config.throttle_dst_ip,
            bandwidth_max=config.tc_bandwidth_max,
            bandwidth_ratios=config.tc_bandwidth_ratios,
        )
        mode = "tc bandwidth control" if config.inject_tc else "sleep injection"
        logger.info(
            f"[straggler] {mode} ENABLED on rank {rank} -- "
            f"prob_on={config.sleep_prob_on} prob_off={config.sleep_prob_off}"
        )

    # ── Computation straggler (CompSleepInjector) ─────────────────────────────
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
        logger.info(
            f"[comp-straggler] sleep injection ENABLED on rank {rank} -- "
            f"prob_on={config.comp_sleep_prob_on} prob_off={config.comp_sleep_prob_off}"
        )

    # ── AdapCC init ───────────────────────────────────────────────────────────
    class _Args:
        port            = config.socket_port
        entry_point     = config.entry_point
        strategy_file   = config.strategy_file
        logical_graph   = config.logical_graph
        parallel_degree = config.parallel_degree
        profile_freq    = config.profile_freq

    AdapCC.init(_Args(), LOCAL_RANK, rank, world_size)
    AdapCC.setup(0)  # 0 = ALLREDUCE

    # Wire the communication injector into the hook
    AdapCC.set_injector(injector)

    # ── Model + DDP ───────────────────────────────────────────────────────────
    model = get_model(config.model_name, config.dataset).to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[LOCAL_RANK])
        model.register_comm_hook(
            state=None,
            hook=AdapCC.communicator.cuda_allreduce_hook,
        )
        logger.info("Registered AdapCC cuda_allreduce_hook")

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, test_loader = get_dataloaders(config, rank, world_size)
    logger.info(
        f"Train batches: {len(train_loader)}  Test batches: {len(test_loader)}"
    )

    # ── Optimizer / scheduler ─────────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.lr,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )

    if config.scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.epochs
        )
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=30, gamma=config.gamma
        )

    # ── Metrics tracking ──────────────────────────────────────────────────────
    os.makedirs(config.results_dir, exist_ok=True)
    metrics            = []
    cumulative_train_s = 0.0

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(config.epochs):
        if world_size > 1:
            train_loader.sampler.set_epoch(epoch)

        AdapCC.communicator.update_relay(step=epoch)
        if epoch != 0 and epoch % config.profile_freq == 0:
            AdapCC.reconstruct_topology(_Args(), 0)  # 0 = ALLREDUCE

        epoch_t0 = time.perf_counter()
        train_loss, train_acc, p50, p95, p99 = train_epoch(
            model, train_loader, optimizer, criterion,
            device, epoch, config, logger,
            injector=injector,
            comp_injector=comp_injector,
        )
        cumulative_train_s += time.perf_counter() - epoch_t0

        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        metrics.append({
            'epoch':              epoch,
            'cumulative_train_s': round(cumulative_train_s, 3),
            'train_loss':         round(train_loss, 6),
            'train_acc':          round(train_acc,  4),
            'test_loss':          round(test_loss,  6),
            'test_acc':           round(test_acc,   4),
            'p50_ms':             round(p50, 2),
            'p95_ms':             round(p95, 2),
            'p99_ms':             round(p99, 2),
        })

        logger.info(
            f"── Epoch {epoch:>3d} summary  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.2f}%  "
            f"test_loss={test_loss:.4f}  test_acc={test_acc:.2f}%  "
            f"lr={scheduler.get_last_lr()[0]:.5f}  "
            f"total_train_time={cumulative_train_s:.1f}s  "
            f"step_latency P50={p50:.1f}ms P95={p95:.1f}ms P99={p99:.1f}ms"
        )

        if rank == 0:
            results_path = os.path.join(config.results_dir, 'metrics.json')
            with open(results_path, 'w') as f:
                json.dump(metrics, f, indent=2)

    AdapCC.clear(0)  # 0 = ALLREDUCE

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
