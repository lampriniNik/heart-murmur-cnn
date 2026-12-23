"""Small CNN that maps a log-mel spectrogram to one murmur score (a logit)."""

import torch
from torch import nn


def conv_block(channels_in: int, channels_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.Conv2d(channels_out, channels_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class MurmurCNN(nn.Module):
    """[batch, 1, 64 mel, 200 frames] -> [batch]"""

    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 16),    # -> 16 x 32 x 100
            conv_block(16, 32),   # -> 32 x 16 x 50
            conv_block(32, 64),   # -> 64 x 8 x 25
            conv_block(64, 128),  # -> 128 x 4 x 12
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.mean(dim=(2, 3))  # global average pooling
        return self.classifier(self.dropout(x)).squeeze(1)


if __name__ == "__main__":
    model = MurmurCNN()
    print("Output shape:", tuple(model(torch.randn(8, 1, 64, 200)).shape))
    print("Parameters:", sum(p.numel() for p in model.parameters()))
