from torch import nn
from Transformer_utils import MultiHeadAttention, PositionWiseFeedForward



class Decoder(nn.Module):
    def __init__(self, d_model, d_ff, num_head, dropout):
        super(Decoder, self).__init__()

        self.self_attention = MultiHeadAttention(d_model, num_head)
        self.cross_attention = MultiHeadAttention(d_model, num_head)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff)


    def forward(self, x,encoder_out ,tgt_mask = None,src_mask = None):
        self_att = self.self_attention(x, x, x, tgt_mask)
        self_att = self.dropout(self_att)

        x = x + self_att
        x = self.norm1(x)

        cross_out = self.cross_attention(x, encoder_out, encoder_out, src_mask)
        cross_out = self.dropout(cross_out)

        out = cross_out + x
        out = self.norm2(out)

        ff_out = self.feed_forward(out)
        ff_out = self.dropout(ff_out)

        out = ff_out + out
        out = self.norm3(out)

        return out

    def forward_cached(self, x, encoder_out, self_cache=None, cross_cache=None,
                       self_mask=None, src_mask=None):
        """
        Incremental decoding step.

        x:           (B, T_new, d_model) embeddings of the NEW target tokens only
        encoder_out: (B, S, d_model) encoder output; only read when cross_cache is None
        self_cache:  (k, v) of all previously decoded positions, or None
        cross_cache: (k, v) projections of encoder_out, or None (computed once, then reused)

        Returns: (out, new_self_cache, new_cross_cache)
        """
        self_att, self_cache = self.self_attention.forward_cached(
            x, x, x, mask=self_mask, cache=self_cache
        )
        self_att = self.dropout(self_att)

        x = self.norm(x + self_att)

        cross_out, cross_cache = self.cross_attention.forward_cached(
            x, encoder_out, encoder_out, mask=src_mask,
            cache=cross_cache, static_kv=True
        )
        cross_out = self.dropout(cross_out)

        out = self.norm(cross_out + x)

        ff_out = self.feed_forward(out)
        ff_out = self.dropout(ff_out)

        out = self.norm(ff_out + out)

        return out, self_cache, cross_cache


