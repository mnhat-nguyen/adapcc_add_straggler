"""
data/vit_dataloader.py  --  Tiny ImageNet loader for ViT training.

Tiny ImageNet: 200 classes, 64×64 images. Loaded via HuggingFace datasets
(Maysee/tiny-imagenet). Resized to 224×224 for ViT-B/16 and ViT-B/32.
"""
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
import torchvision.transforms as T


_TINY_IMAGENET_MEAN = (0.4802, 0.4481, 0.3975)
_TINY_IMAGENET_STD  = (0.2302, 0.2265, 0.2262)


class _TinyImageNetDataset(Dataset):
    def __init__(self, hf_split, transform):
        self._data      = hf_split
        self._transform = transform

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        item  = self._data[idx]
        image = item['image'].convert('RGB')
        label = item['label']
        return self._transform(image), torch.tensor(label, dtype=torch.long)


def get_vit_dataloaders(config, rank: int, world_size: int):
    """Return (train_loader, {'test': val_loader}) for Tiny ImageNet."""
    from datasets import load_dataset

    train_tf = T.Compose([
        T.Resize(256),
        T.RandomCrop(224),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(_TINY_IMAGENET_MEAN, _TINY_IMAGENET_STD),
    ])
    val_tf = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(_TINY_IMAGENET_MEAN, _TINY_IMAGENET_STD),
    ])

    # Rank 0 downloads first; others wait at barrier
    if world_size > 1:
        if rank == 0:
            load_dataset('Maysee/tiny-imagenet', cache_dir=config.data_root)
        dist.barrier()

    raw      = load_dataset('Maysee/tiny-imagenet', cache_dir=config.data_root)
    train_ds = _TinyImageNetDataset(raw['train'],      train_tf)
    val_ds   = _TinyImageNetDataset(raw['valid'],      val_tf)

    loader_kw = dict(
        num_workers=config.num_workers,
        pin_memory=True,
        persistent_workers=(config.num_workers > 0),
    )

    if world_size > 1:
        train_sampler = DistributedSampler(train_ds, num_replicas=world_size,
                                           rank=rank, shuffle=True)
        val_sampler   = DistributedSampler(val_ds,   num_replicas=world_size,
                                           rank=rank, shuffle=False)
    else:
        train_sampler = val_sampler = None

    train_loader = DataLoader(train_ds, batch_size=config.batch_size,
                              sampler=train_sampler,
                              shuffle=(train_sampler is None),
                              **loader_kw)
    val_loader   = DataLoader(val_ds,   batch_size=config.batch_size,
                              sampler=val_sampler,
                              shuffle=False, **loader_kw)

    return train_loader, {'test': val_loader}
