import torch
import math
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_seq_len):
        super(PositionalEncoding, self).__init__()

        pe = torch.zeros(max_seq_len, d_model)
        positions = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)  # [max_len, 1]

        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(positions * div)  # [max_len , dimension/2]
        pe[:, 1::2] = torch.cos(positions * div)  # [max_len , dimension/2]

        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x, start_pos = 0):
        return x + self.pe[:, start_pos:start_pos + x.size(1), :]


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        assert self.head_dim * num_heads == d_model

        self.queries = nn.Linear(d_model, d_model)
        self.values = nn.Linear(d_model, d_model)
        self.keys = nn.Linear(d_model, d_model)
        self.fc_out = nn.Linear(d_model, d_model)

    def forward(self, Q, K, V, mask=None):
        B = Q.shape[0]

        q_seq_len = Q.shape[1]
        k_seq_len = K.shape[1]
        v_seq_len = V.shape[1]

        Q = (
            self.queries(Q)
            .view(B, q_seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        K = (
            self.keys(K)
            .view(B, k_seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        V = (
            self.values(V)
            .view(B, v_seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        scores = torch.matmul(Q, K.transpose(-1, -2)) / (self.head_dim ** 0.5)

        if mask is not None:
            # Convert boolean mask to float: True->0, False->1
            # Then multiply by -inf so masked positions become -inf
            mask_value = torch.full_like(scores, float('-inf'))
            scores = torch.where(mask.bool(), scores, mask_value)
        scores = torch.softmax(scores, dim=-1)
        scores = torch.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

        out = torch.matmul(scores, V)
        out = (
            out.transpose(1, 2)
            .contiguous()
            .view(B, q_seq_len, self.num_heads * self.head_dim)
        )

        return self.fc_out(out)

    def forward_cached(self, Q, K, V, mask=None, cache=None, static_kv=False):
        """
        Same computation as forward(), but for incremental decoding.

        Q:         (B, q_seq_len, d_model) queries for the NEW positions only
        K, V:      inputs for keys/values (new tokens for self-attention,
                   encoder output for cross-attention)
        mask:      broadcastable to (B, H, q_seq_len, k_total) or None
        cache:     (K, V) already in head layout (B, H, k_past, head_dim), or None
        static_kv: True for cross-attention. The cached K/V are reused as-is,
                   so the projections run only on the first call.

        Returns: (output, new_cache)
        """
        B = Q.shape[0]

        q_seq_len = Q.shape[1]

        Q = (
            self.queries(Q)
            .view(B, q_seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        if static_kv and cache is not None:
            K, V = cache
        else:
            k_seq_len = K.shape[1]
            v_seq_len = V.shape[1]
            K_new = (
                self.keys(K)
                .view(B, k_seq_len, self.num_heads, self.head_dim)
                .transpose(1, 2)
            )
            V_new = (
                self.values(V)
                .view(B, v_seq_len, self.num_heads, self.head_dim)
                .transpose(1, 2)
            )
            if cache is not None and not static_kv:
                # Self-attention: append this step's keys/values to the past ones
                K = torch.cat([cache[0], K_new], dim=2)
                V = torch.cat([cache[1], V_new], dim=2)
            else:
                K, V = K_new, V_new

        new_cache = (K, V)

        scores = torch.matmul(Q, K.transpose(-1, -2)) / (self.head_dim ** 0.5)

        if mask is not None:
            mask_value = torch.full_like(scores, float('-inf'))
            scores = torch.where(mask.bool(), scores, mask_value)

        scores = torch.softmax(scores, dim=-1)
        scores = torch.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

        out = torch.matmul(scores, V)
        out = (
            out.transpose(1, 2)
            .contiguous()
            .view(B, q_seq_len, self.num_heads * self.head_dim)
        )

        return self.fc_out(out), new_cache


class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super(PositionWiseFeedForward, self).__init__()

        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        out1 = self.fc1(x)
        out1 = self.relu(out1)

        out2 = self.fc2(out1)

        return out2


import torch


def generate_mask(src, tgt, pad_token_id):
    """Generates source padding masks and combined target padding/causal masks

    for Transformer models.

    Args:
        src (torch.Tensor): Source tensor of shape (batch_size, src_len)
        tgt (torch.Tensor): Target tensor of shape (batch_size, tgt_len)
        pad_token_id (int): The token ID used for padding.

    Returns:
        tuple: (src_mask, tgt_mask) ready for multi-head attention.
    """
    device = src.device


    src_mask = (src != pad_token_id).unsqueeze(1).unsqueeze(2)

    tgt_padding_mask = (tgt != pad_token_id).unsqueeze(1).unsqueeze(2)


    tgt_len = tgt.size(1)
    causal_mask = torch.ones(
        (tgt_len, tgt_len), dtype=torch.bool, device=device
    ).tril()


    tgt_mask = tgt_padding_mask & causal_mask

    return src_mask, tgt_mask