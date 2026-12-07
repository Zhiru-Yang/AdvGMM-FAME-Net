"""FAME-Net. Parameter names match the supplied experimental checkpoints."""
import torch
from torch import nn
from .sem import EfficientViMBlock, EfficientViMBlock_no_res


class SpectralGateFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Conv1d(2, 4, 1), nn.LeakyReLU(),
                                  nn.Conv1d(4, 1, 1), nn.Sigmoid())

    def forward(self, raw, frequency):
        gate = self.gate(torch.cat([raw, frequency], dim=1))
        return torch.cat([raw, gate * frequency], dim=1)


class DepthwiseSeparableConv1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride):
        super().__init__()
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size,
                                   stride=stride, groups=in_channels)
        self.pointwise = nn.Conv1d(in_channels, out_channels, 1)
        self.act = nn.LeakyReLU()

    def forward(self, x):
        return self.act(self.pointwise(self.depthwise(x)))


class FAMENet(nn.Module):
    def __init__(self, bands, kernel_size=5, channels=16, hidden_dim=64,
                 embed_dim=32, state_dim=32, transform="fft_real",
                 residual_weights=True):
        super().__init__()
        if not 3 <= kernel_size <= bands:
            raise ValueError("kernel_size must be between 3 and the number of bands")
        if transform not in ("fft_real", "raw"):
            raise ValueError("Supported transforms: fft_real, raw")
        self.bands = bands
        self.transform = transform
        self.fusion = SpectralGateFusion() if transform != "raw" else None
        stride = max(1, kernel_size // 4)
        length = (bands - kernel_size) // stride + 1
        self.group_division = DepthwiseSeparableConv1D(
            2 if self.fusion is not None else 1, channels, kernel_size, stride)
        block = EfficientViMBlock if residual_weights else EfficientViMBlock_no_res
        self.sequence_model = block(dim=channels, state_dim=state_dim)
        self.projector = nn.Sequential(nn.Linear(length * channels, hidden_dim),
                                       nn.LeakyReLU(), nn.Linear(hidden_dim, embed_dim))

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (1, self.bands):
            raise ValueError(f"Expected (batch, 1, {self.bands}), got {tuple(x.shape)}")
        if self.fusion is not None:
            x = self.fusion(x, torch.fft.fft(x, dim=-1).real)
        return self.projector(self.sequence_model(self.group_division(x)).flatten(1))
