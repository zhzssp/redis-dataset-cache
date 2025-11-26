import redis
import torch
from serializer import deserialize_batch
import time

class RedisBatchReader:
    """Iterator-like object which yields (src, tgt) from Redis list."""

    def __init__(self, key, device="cuda", timeout=5):
        self.r = redis.Redis(host="localhost", port=6379, db=0)
        self.key = key
        self.device = torch.device(device)
        self.timeout = timeout

    def __iter__(self):
        return self

    def __next__(self):
        res = self.r.brpop(self.key, timeout=self.timeout)

        if res is None:
            time.sleep(0.1)
            return

        _, packed = res
        src, tgt = deserialize_batch(packed, device=self.device)

        # follow your format: model expects batch_size x seq_len
        src = src.transpose(0, 1)
        tgt = tgt.transpose(0, 1)
        return src, tgt