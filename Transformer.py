import math

from torch import nn
from Transformer_utils import PositionalEncoding, generate_mask
from Transformer_Encoder import Encoder
from Transformer_Decoder import Decoder


class Transformer(nn.Module):
    def __init__(self, src_vocabs, tgt_vocabs, d_model, num_head,
                 num_layers, max_seq_len, d_ff, dropout, pad_token_id):
        super(Transformer, self).__init__()
        self.pad_token_id = pad_token_id
        self.d_model = d_model
        self.encoder_layers = nn.ModuleList([Encoder(d_model, d_ff, num_head, dropout)
                                             for _ in range(num_layers)])

        self.decoder_layers = nn.ModuleList([Decoder(d_model, d_ff, num_head, dropout)
                                             for _ in range(num_layers)])

        self.encoder_embedding = nn.Embedding(src_vocabs, d_model)
        self.decoder_embedding = nn.Embedding(tgt_vocabs, d_model)
        self.positional_enc = PositionalEncoding(d_model, max_seq_len)

        self.fc = nn.Linear(d_model, tgt_vocabs)
        self.dropout = nn.Dropout(dropout)



    def forward(self, src, tgt):
        src_mask, tgt_mask = generate_mask(src, tgt, self.pad_token_id)

        src_embedding = self.encoder_embedding(src) * math.sqrt(self.d_model)
        src_embedding = self.positional_enc(src_embedding)
        src_embedding = self.dropout(src_embedding)

        tgt_embedding = self.decoder_embedding(tgt)* math.sqrt(self.d_model)
        tgt_embedding = self.positional_enc(tgt_embedding)
        tgt_embedding = self.dropout(tgt_embedding)

        enc_output = src_embedding
        for enc_layer in self.encoder_layers:
            enc_output = enc_layer(enc_output, src_mask)

        dec_output = tgt_embedding
        for dec_layer in self.decoder_layers:
            dec_output = dec_layer(dec_output, enc_output, tgt_mask, src_mask)

        out = self.fc(dec_output)
        return out