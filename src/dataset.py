# dataset.py
import os
import glob
import random
import torch
import logging
import pandas as pd
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

class HyperDataset(Dataset):
    """
    Dataset that streams preprocessed feature files (parquet) and yields
    (context, target) windows for training.

    - Reads from preprocessed/YYYYMMDD.parquet
    - Each parquet file should already have aggregated features (no heavy parsing here)
    - Randomly samples a contiguous window of length (context_len + step_len)
    """

    def __init__(self, root="preprocessed", context_len=512, step_len=64, files=None):
        self.context_len = context_len
        self.step_len = step_len

        if files is None:
            self.files = sorted(glob.glob(os.path.join(root, "*.parquet")))
        else:
            self.files = files

        if not self.files:
            raise ValueError(f"No .parquet files found under {root}")

    def __len__(self):
        # We can think of this dataset as effectively infinite for training
        return 10**9

    def __getitem__(self, idx):
        # Pick a random file each time
        path = random.choice(self.files)
        df = pd.read_parquet(path)
        df = df.select_dtypes(include="number")  # keep only numeric features


        n = len(df)
        if n < self.context_len + self.step_len:
            # if this file too small, resample
            return self.__getitem__(idx)

        # Pick random start index
        start = random.randint(0, n - (self.context_len + self.step_len))
        window = df.iloc[start:start + self.context_len + self.step_len].values.astype("float32")

        ctx = torch.tensor(window[:self.context_len])
        tgt = torch.tensor(window[self.context_len:])
        return ctx, tgt
    
    
    

if __name__ == "__main__":
    import click
    @click.command()
    @click.option("--root", default="processed", show_default=True, help="Root directory for preprocessed parquet files.")
    @click.option("--context-len", default=512, show_default=True, help="Context length.")
    @click.option("--step-len", default=64, show_default=True, help="Step length.")
    @click.option("--bs", default=32, show_default=True, help="Batch size.")
    @click.option("--nw", default=4, show_default=True, help="Number of workers.")
    @click.option("--debug", is_flag=True, help="Enable debug logging.")
    def cli(root, context_len, step_len, bs, nw, debug):
        logging.basicConfig(
            level=logging.DEBUG if debug else logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
        )
        dataset = HyperDataset(root=root, context_len=context_len, step_len=step_len, files=None)
        loader = DataLoader(dataset, batch_size=bs, num_workers=nw)
        for ctx, tgt in loader:
            print(ctx.shape, tgt.shape)  # (B, 512, F), (B, 64, F)
            break

    cli()
    
