"""Small CPU-friendly vision models. Output is a normalized steering command, not degrees."""

import torch
from torch import nn


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2),
            nn.ELU(),
            nn.Conv2d(16, 24, 3, stride=2),
            nn.ELU(),
            nn.Conv2d(24, 32, 3, stride=2),
            nn.ELU(),
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
            nn.Linear(256, 64),
            nn.ELU(),
        )

    def forward(self, image):
        return self.layers(image)


class SteeringCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.head = nn.Sequential(nn.Linear(68, 32), nn.ELU(), nn.Linear(32, 1))

    def forward(self, images, aux):
        return self.head(torch.cat([self.encoder(images[:, -1]), aux], dim=1)).squeeze(1)


class SteeringCNNLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.memory = nn.LSTM(64, 48, batch_first=True)
        self.head = nn.Sequential(nn.Linear(52, 32), nn.ELU(), nn.Linear(32, 1))

    def forward(self, images, aux):
        batch, steps, channels, height, width = images.shape
        encoded = self.encoder(images.reshape(batch * steps, channels, height, width))
        output, _ = self.memory(encoded.reshape(batch, steps, 64))
        return self.head(torch.cat([output[:, -1], aux], dim=1)).squeeze(1)


def make_model(kind):
    if kind in {"cnn_baseline", "cnn_augmented"}:
        return SteeringCNN()
    if kind == "cnn_lstm":
        return SteeringCNNLSTM()
    raise ValueError(f"Unknown model: {kind}")
