# trainer_consumer.py
import redis
import time
import torch
from serializer import deserialize_batch
import argparse
from tqdm import tqdm
import numpy as np
from torch.utils.data import DataLoader
from serializer import serialize_batch
from sync_dataset import SyntheticTranslationDataset

def collate_fn(batch):
    # batch: list of (src (seq,), tgt (seq,))
    # Produces tensors shaped [seq_len, batch_size]
    srcs = [item[0] for item in batch]
    tgts = [item[1] for item in batch]
    src_stack = torch.stack(srcs, dim=1)  # [seq_len, batch_size]
    tgt_stack = torch.stack(tgts, dim=1)
    return src_stack, tgt_stack

# 简单model forward一次，并计算loss
def dummy_model_step(src, tgt, device):
    batch_size = src.shape[1]
    seq_len = src.shape[0]
    # dummy embedding table on GPU
    emb = torch.nn.Embedding(8000, 512).to(device)
    # src.t() ???
    x = emb(src.t().to(device))  # [batch, seq, emb]
    x = x.mean(dim=1)  # [batch, emb]
    mlp = torch.nn.Linear(512, 8000).to(device)
    logits = mlp(x)
    loss = torch.nn.functional.cross_entropy(logits, torch.randint(0, 8000, (batch_size,), device=device))
    loss.backward()
    return loss.item()

def run_trainer(args):
    r_start = time.time()
# ---------------------- redis cache ---------------------- 
    r = redis.Redis(host=args.redis_host, port=args.redis_port, db=0)
    dataset = SyntheticTranslationDataset(n_samples=args.num_samples, src_len=args.src_len, tgt_len=args.tgt_len)
    dl = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=4, pin_memory=True)

    key = f"prebatch:{args.dataset_name}"
    print(f"Producer pushing to Redis list key={key}")
    for epoch in range(args.epochs):
        print(f"Epoch {epoch+1}/{args.epochs} redis caching...")
        for i, (src_batch, tgt_batch) in enumerate(tqdm(dl, desc="producing")):
            # flow-control
            if r.llen(key) > args.high_water_mark:
                time.sleep(0.05)
            packed = serialize_batch(src_batch, tgt_batch)
            # optimize: r.pipeline()
            r.rpush(key, packed)
        print("Epoch produce done.")
        
    r_end1 = time.time()
    print(f"=== Redis caching finished in {r_end1 - r_start:.2f}s")

# ---------------------- train ----------------------
    key = f"prebatch:{args.dataset_name}"
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cpu")

    total_steps = args.steps
    step = 0
    epoch_losses = []
    t_start = time.time()
    print(f"Trainer consuming from {key}, device={device}")

    pbar = tqdm(total=total_steps, desc="training")
    while step < total_steps:
        # BRPOP blocks until an element is available, returns (key, value)
        res = r.brpop(key, timeout=5)
        if res is None:
            # queue empty (timeout); wait and continue
            time.sleep(0.1)
            continue
        _, packed = res
        src, tgt = deserialize_batch(packed, device=device)
        # src: [seq_len, batch_size] on device
        
        # # prepare to match user's model input: transpose to [batch, seq]
        # src_batch = src.transpose(0,1)
        # tgt_batch = tgt.transpose(0,1)

        # ------------------------
        # Replace with actual model training step.
        # For demo we use a dummy step to consume GPU/time.
        # ------------------------
        loss_val = dummy_model_step(src, tgt, device)

        epoch_losses.append(loss_val)
        step += 1
        pbar.update(1)
    pbar.close()
    
    r_end2 = time.time()
    duration = r_end2 - r_end1
    print(f"=== Finish {total_steps} steps in {duration:.2f}s")
    # 总性能
    print(f"=== Samples/sec (approx) = {args.batch_size * total_steps / (r_end2 - r_start):.2f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--redis_host", default="127.0.0.1")
    parser.add_argument("--redis_port", type=int, default=6379)
    parser.add_argument("--dataset_name", default="train")
    parser.add_argument("--steps", type=int, default=780)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_samples", type=int, default=50000)
    parser.add_argument("--src_len", type=int, default=50)
    parser.add_argument("--tgt_len", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--high_water_mark", type=int, default=200)  # max queue length before backoff
    
    args = parser.parse_args()
    run_trainer(args)
