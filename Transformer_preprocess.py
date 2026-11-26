import os
import pandas as pd
import torch
from Transformer_utils import generate_mask
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from tokenizers import ByteLevelBPETokenizer

data_path = r""



def tokenizer(data, vocab_size = 32000):

    temp_path = r"D:\datasets\tokenizer_data\temp.txt"
    with open(temp_path, "w", encoding="utf-8") as f:

        for _, row in data.iterrows():
            f.write(str(row["en"]) + "\n")
            f.write(str(row["de"]) + "\n")

    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(
        files = [temp_path],
        vocab_size = vocab_size,
        min_frequency = 2,
        special_tokens=["<PAD>", "<STS>", "<EOS>", "<UNK>"]
    )
    os.makedirs("token_data", exist_ok=True)
    tokenizer.save_model("token_data")
    return tokenizer





class TranslationData(Dataset):
    def __init__(self, data, tokenizer, max_seq_len, EOS_ID, BOS_ID, PAD_ID, vocab_size=32000):
        self.df = data
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.EOS_ID = EOS_ID
        self.BOS_ID = BOS_ID
        self.PAD_ID = PAD_ID
    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        src = str(self.df.iloc[idx]["en"])
        tgt = str(self.df.iloc[idx]["de"])

        # 1. Encode and truncate source
        src_encoded = self.tokenizer.encode(src).ids
        src_encoded = src_encoded[: self.max_seq_len - 1] + [self.EOS_ID]

        # Manual Padding for Source to match max_seq_len
        src_len = len(src_encoded)
        if src_len < self.max_seq_len:
            src_encoded = src_encoded + [self.PAD_ID] * (self.max_seq_len - src_len)

        # 2. Encode and truncate target
        tgt_encoded = (
                [self.BOS_ID]
                + self.tokenizer.encode(tgt).ids[: self.max_seq_len - 2]
                + [self.EOS_ID]
        )

        # Manual Padding for Target to match max_seq_len
        tgt_len = len(tgt_encoded)
        if tgt_len < self.max_seq_len:
            tgt_encoded = tgt_encoded + [self.PAD_ID] * (self.max_seq_len - tgt_len)

        # Return pure pre-padded token tensors (PyTorch default_collate will stack them automatically)
        return torch.tensor(src_encoded, dtype=torch.long), torch.tensor(
            tgt_encoded, dtype=torch.long
        )


def collate_fn(batch, PAD_ID):
    src_batch, tgt_batch = zip(*batch)

    src_padded = pad_sequence(src_batch, batch_first=True, padding_value=PAD_ID)
    tgt_padded = pad_sequence(tgt_batch, batch_first=True, padding_value=PAD_ID)

    return src_padded, tgt_padded



