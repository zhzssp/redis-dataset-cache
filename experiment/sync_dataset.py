import torch
from torch.utils.data import Dataset
import numpy as np

class SyntheticTranslationDataset(Dataset):
    def __init__(self, n_samples=50000, src_len=50, tgt_len=50, vocab_size=8000):
        self.n = n_samples
        self.src_len = src_len
        self.tgt_len = tgt_len
        self.vocab_size = vocab_size

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        # Random ints simulate token ids. Shape conventions in your code: [seq_len, batch_size].
        src = torch.from_numpy(np.random.randint(1, self.vocab_size, size=(self.src_len,))).long()
        tgt = torch.from_numpy(np.random.randint(1, self.vocab_size, size=(self.tgt_len,))).long()
        return src, tgt