import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import RandomSampler


from dataset import BinDataset
from config import TRAIN_BIN, VAL_BIN, BATCH_SIZE, CONTEXT_WINDOW


def _worker_init_fn(worker_id):
    worker_info = torch.utils.data.get_worker_info()
    worker_info.dataset._reopen()


def build_dataloaders(distributed=False, num_workers=2):
    train_set = BinDataset(TRAIN_BIN, CONTEXT_WINDOW)
    val_set = BinDataset(VAL_BIN, CONTEXT_WINDOW)

    if distributed:
        train_sampler = DistributedSampler(train_set, shuffle=True)
        val_sampler = DistributedSampler(val_set, shuffle=False)        
    else:
        train_sampler = None
        val_sampler = None

    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        sampler=train_sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=None,
        persistent_workers=False,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=BATCH_SIZE,
        sampler=val_sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=None,
        persistent_workers=False,
    )

    return train_loader, val_loader, train_sampler