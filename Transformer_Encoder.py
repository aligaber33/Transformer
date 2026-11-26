from torch import nn
from Transformer_utils import MultiHeadAttention, PositionWiseFeedForward



class Encoder(nn.Module):
    def __init__(self, d_model, d_ff, num_head, dropout):
        super(Encoder, self).__init__()

        self.self_attention = MultiHeadAttention(d_model, num_head)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff)

    def forward(self, x, mask = None):
        attention_out = self.self_attention(x, x, x,mask)
        attention_out = self.dropout(attention_out)

        x = x + attention_out
        x = self.norm1(x)

        ff_out = self.feed_forward(x)
        ff_out = self.dropout(ff_out)

        ff_out = ff_out + x

        return self.norm2(ff_out)
