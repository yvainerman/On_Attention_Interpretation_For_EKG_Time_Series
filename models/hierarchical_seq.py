import torch
import torch.nn as nn
import torch.nn.functional as F

# cnn that reads one beat
class CNNBeatEncoder(nn.Module):
    def __init__(self, in_channels=12, out_channels=256, dropout=0.1):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=15, padding=7),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.MaxPool1d(2, 2), nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(64, out_channels, kernel_size=11, padding=5),
            nn.BatchNorm1d(out_channels), nn.ReLU(inplace=True),
            nn.MaxPool1d(2, 2), nn.Dropout(dropout),
        )
        self.out_dim = out_channels

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        return x.permute(0, 2, 1)


# lstm that reads one beat
class BiLSTMBeatEncoder(nn.Module):
    def __init__(self, in_channels=12, hidden=128, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(in_channels, hidden, num_layers=1,
                        batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out_dim = 2 * hidden

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.drop(out)


# additive attention: score each unit, then take the weighted average
class AdditiveAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1)

    def forward(self, features):
        scores  = self.v(torch.tanh(self.W(features)))
        weights = F.softmax(scores, dim=1)
        context = torch.sum(weights * features, dim=1)
        return context, weights


# pointwise (pt): every unit sees only itself
class SeqNoEnc(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.1):
        super().__init__()
        self.fc   = nn.Linear(in_dim, out_dim)
        self.act  = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.out_dim = out_dim

    def forward(self, x):
        return self.drop(self.act(self.fc(x)))


# local (lc): every unit sees up to 2 neighbors on each side
class SeqConv(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.1):
        super().__init__()
        assert out_dim % 2 == 0, "out_dim must be even (split across two convs)"
        half = out_dim // 2
        self.conv_wide   = nn.Conv1d(in_dim, half, kernel_size=5, padding=2)
        self.conv_narrow = nn.Conv1d(in_dim, half, kernel_size=3, padding=1)
        self.act  = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.out_dim = out_dim

    def forward(self, x):
        x = x.transpose(1, 2)
        x = torch.cat([self.conv_wide(x), self.conv_narrow(x)], dim=1)
        x = x.transpose(1, 2)
        return self.drop(self.act(x))

# global (gl): every unit sees all units
class SeqBiLSTM(nn.Module):
    def __init__(self, in_dim, hidden, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=1,
                            batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out_dim = 2 * hidden

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.drop(out)


# hierarchical model: attention within each beat, then attention across beats
class HierarchicalSeqAttention(nn.Module):
    VARIANTS = ("noenc", "conv", "bilstm_cnn", "bilstm_full")

    def __init__(self, num_classes, variant="noenc",
                 conv_channels=256, dropout=0.1,
                 seq_dim=512, beat_hidden=128, seq_hidden=256):
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(f"variant must be one of {self.VARIANTS}, got {variant!r}")
        self.variant = variant

        # beat encoder
        if variant == "bilstm_full":
            self.beat_encoder = BiLSTMBeatEncoder(in_channels=12, hidden=beat_hidden,
                                      dropout=dropout)
            self._beat_is_cnn = False
        else:
            self.beat_encoder = CNNBeatEncoder(in_channels=12,
                                               out_channels=conv_channels,
                                               dropout=dropout)
            self._beat_is_cnn = True
        beat_dim = self.beat_encoder.out_dim
        self.beat_attention = AdditiveAttention(beat_dim)

        # reach encoder: noenc = pt, conv = lc, bilstm = gl
        if variant == "noenc":
            self.seq_encoder = SeqNoEnc(beat_dim, seq_dim, dropout)
        elif variant == "conv":
            self.seq_encoder = SeqConv(beat_dim, seq_dim, dropout)
        else:
            self.seq_encoder = SeqBiLSTM(beat_dim, seq_hidden, dropout)
        seq_out = self.seq_encoder.out_dim
        self.seq_attention = AdditiveAttention(seq_out)

        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(seq_out, num_classes)

    def forward(self, beats):
        logits, _, _ = self.forward_with_attention(beats)
        return logits

    def forward_with_attention(self, beats):
        B, S, T, C = beats.shape

        if self._beat_is_cnn:
            flat = beats.reshape(B * S, T, C).permute(0, 2, 1)
        else:
            flat = beats.reshape(B * S, T, C)
        # read each beat on its own
        beat_feats             = self.beat_encoder(flat)
        beat_vecs, beat_alphas = self.beat_attention(beat_feats)

        beat_dim = beat_vecs.shape[-1]
        T_red    = beat_alphas.shape[1]
        beat_vecs   = beat_vecs.view(B, S, beat_dim)
        beat_alphas = beat_alphas.squeeze(-1).view(B, S, T_red)

        # then look across beats
        seq_feats             = self.seq_encoder(beat_vecs)
        final_vec, seq_alphas = self.seq_attention(seq_feats)
        seq_alphas = seq_alphas.squeeze(-1)

        logits = self.classifier(self.dropout(final_vec))
        return logits, seq_alphas, beat_alphas
