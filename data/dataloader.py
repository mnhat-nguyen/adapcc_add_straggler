import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torchvision
import torchvision.transforms as T
from typing import Tuple


_STATS = {
    'cifar10':  dict(mean=(0.4914, 0.4822, 0.4465),
                     std =(0.2023, 0.1994, 0.2010),
                     cls =torchvision.datasets.CIFAR10),
    'cifar100': dict(mean=(0.5071, 0.4867, 0.4408),
                     std =(0.2675, 0.2565, 0.2761),
                     cls =torchvision.datasets.CIFAR100),
}


def get_dataloaders(
    config,
    rank:       int,
    world_size: int,
) -> Tuple[DataLoader, DataLoader]:

    if config.dataset not in _STATS:
        raise ValueError(f"Unknown dataset '{config.dataset}'. "
                         f"Choose from {list(_STATS.keys())}")

    info        = _STATS[config.dataset]
    mean, std   = info['mean'], info['std']
    DatasetCls  = info['cls']

    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    test_tf = T.Compose([
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    # If data_root is a shared filesystem (e.g. an NFS home directory
    # mounted on every node), every rank calling download=True at once
    # would race to extract the same archive into the same target dir
    # simultaneously -- slow at best, and a rank can end up reading a
    # file another rank is still mid-write on at worst. So: only rank 0
    # downloads/extracts, everyone else waits at a barrier, then all
    # ranks construct the Dataset against files that are already
    # fully written and immutable.
    #
    # rank 0 constructs train_ds/test_ds ONCE, right away -- there's no
    # need to build throwaway objects just to trigger the download and
    # then build them again after the barrier. Every other rank builds
    # them for the first time only after the barrier, once rank 0 is done.
    if world_size > 1:
        if rank == 0:
            train_ds = DatasetCls(config.data_root, train=True,
                                  download=True, transform=train_tf)
            test_ds  = DatasetCls(config.data_root, train=False,
                                  download=True, transform=test_tf)
        dist.barrier()
        if rank != 0:
            train_ds = DatasetCls(config.data_root, train=True,
                                  download=True, transform=train_tf)
            test_ds  = DatasetCls(config.data_root, train=False,
                                  download=True, transform=test_tf)
    else:
        train_ds = DatasetCls(config.data_root, train=True,
                              download=True, transform=train_tf)
        test_ds  = DatasetCls(config.data_root, train=False,
                              download=True, transform=test_tf)

    if world_size > 1:
        train_sampler = DistributedSampler(train_ds,
                                            num_replicas=world_size,
                                            rank=rank,
                                            shuffle=True)
        test_sampler  = DistributedSampler(test_ds,
                                            num_replicas=world_size,
                                            rank=rank,
                                            shuffle=False)
    else:
        train_sampler = None    # DataLoader uses default random sampler
        test_sampler  = None

    loader_kwargs = dict(
        num_workers=config.num_workers,
        pin_memory=True,
        persistent_workers=(config.num_workers > 0),
    )

    train_loader = DataLoader(train_ds,
                               batch_size=config.batch_size,
                               sampler=train_sampler,
                               shuffle=(train_sampler is None),
                               **loader_kwargs)
    test_loader  = DataLoader(test_ds,
                               batch_size=config.batch_size,
                               sampler=test_sampler,
                               shuffle=False,
                               **loader_kwargs)

    return train_loader, test_loader
