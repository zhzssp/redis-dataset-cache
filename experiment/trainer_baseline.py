# trainer_baseline.py
import time
import torch
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
from sync_dataset import SyntheticTranslationDataset
from trainer_redis import dummy_model_step, collate_fn

def run_baseline(batch_size=64, steps=1000, num_workers=4):
    t_start = time.time()
    dataset = SyntheticTranslationDataset(n_samples=50000, src_len=50, tgt_len=50)
    dl = DataLoader(dataset,
                    batch_size=batch_size,
                    shuffle=True,
                    collate_fn=collate_fn,
                    num_workers=num_workers,
                    pin_memory=True)

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cpu")

    print(f"Running baseline: num_workers={num_workers}, device={device}")
    losses = []

    # we consume exactly N steps to match redis version
    loader_iter = iter(dl)
    pbar = tqdm(total=steps)

    for i in range(steps):
        try:
            # 支持循环读取？
            src, tgt = next(loader_iter)
        except StopIteration:
            loader_iter = iter(dl)
            src, tgt = next(loader_iter)
        # move to device --> 一致
        src = src.to(device)
        tgt = tgt.to(device)

        loss = dummy_model_step(src, tgt, device)
        losses.append(loss)

        pbar.update(1)

    duration = time.time() - t_start
    pbar.close()

    print(f"=== Finished {steps} steps in {duration:.2f}s, avg_loss={sum(losses)/len(losses):.4f}")

if __name__ == "__main__":
    run_baseline(batch_size=64, steps=780, num_workers=4)
