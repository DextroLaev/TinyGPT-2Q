import numpy as np
import torch
from torch.utils.data import Dataset

from config import CONTEXT_WINDOW, MAX_STEPS, BATCH_SIZE, GRAD_ACCUM_STEPS


class BinDataset(Dataset):

    def __init__(self, bin_path, context_window=CONTEXT_WINDOW):
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.context_window = context_window

    def __len__(self):
        return MAX_STEPS * BATCH_SIZE * GRAD_ACCUM_STEPS

    def __getitem__(self, _):

        start = np.random.randint(
            0,
            len(self.data) - self.context_window - 1
        )

        chunk = self.data[
            start:start+self.context_window+1
        ].astype(np.int64)

        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])

        return x, y