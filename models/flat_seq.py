import torch
import torch.nn as nn
import torch.nn.functional as F

from models.hierarchical_seq import (
    AdditiveAttention, SeqNoEnc, SeqBiLSTM, SeqConv
)

# two convolutions: 10 x 5 = 50 samples per unit
PATCH = (10, 5)

# turns every 100 ms (50 samples) into one vector, with no overlap
class PatchCNNEncoder(nn.Module):
    def __init__(self, in_channels=12, out_channels=256, dropout=0.1, patch=PATCH):
        super().__init__()
        a, b = patch
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=a, stride=a),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(64, out_channels, kernel_size=b, stride=b),
            nn.BatchNorm1d(out_channels), nn.ReLU(inplace=True), nn.Dropout(dropout),
        )
        self.token_len = a * b
        self.out_dim = out_channels

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        return x.permute(0, 2, 1)

# flat model: 100 ms units -> reach encoder -> attention -> classifier
class FlatSeqAttention(nn.Module):
    VARIANTS = ("noenc", "conv", "bilstm")

    def __init__(self, num_classes, variant="noenc",
                 conv_channels=256, dropout=0.1,
                 seq_dim=512, seq_hidden=256):
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(f"variant must be one of {self.VARIANTS}, got {variant!r}")
        self.variant = variant

        self.encoder = PatchCNNEncoder(in_channels=12,
                                       out_channels=conv_channels,
                                       dropout=dropout)
        enc_dim = self.encoder.out_dim

        # reach encoder: noenc = pt, conv = lc, bilstm = gl
        if variant == "noenc":
            self.seq_encoder = SeqNoEnc(enc_dim, seq_dim, dropout)
        elif variant == "conv":
            self.seq_encoder = SeqConv(enc_dim, seq_dim, dropout)
        else:
            self.seq_encoder = SeqBiLSTM(enc_dim, seq_hidden, dropout)
        seq_out = self.seq_encoder.out_dim

        self.attention  = AdditiveAttention(seq_out)
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(seq_out, num_classes)

    def forward(self, x):
        logits, _ = self.forward_with_attention(x)
        return logits

    def forward_with_attention(self, x):
        feats          = self.encoder(x)
        feats          = self.seq_encoder(feats)
        context, alpha = self.attention(feats)
        logits = self.classifier(self.dropout(context))
        return logits, alpha.squeeze(-1)
