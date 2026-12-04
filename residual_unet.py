"""Residual Block-Based U-Net for RGB image denoising.

The network predicts the noise residual and subtracts it from the noisy input,
as described in the project report.
"""
import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.activation(x + self.body(x))


class ResidualUNet(nn.Module):
    """Four-level U-Net with residual blocks in encoder, bottleneck and decoder."""

    def __init__(self, in_channels: int = 3, base_channels: int = 48):
        super().__init__()
        c1, c2, c3, c4, cb = (
            base_channels, base_channels * 2, base_channels * 4,
            base_channels * 8, base_channels * 16
        )
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, 3, padding=1),
            nn.ReLU(inplace=True),
            ResidualBlock(c1),
        )
        self.enc2 = nn.Sequential(nn.Conv2d(c1, c2, 3, stride=2, padding=1), ResidualBlock(c2))
        self.enc3 = nn.Sequential(nn.Conv2d(c2, c3, 3, stride=2, padding=1), ResidualBlock(c3))
        self.enc4 = nn.Sequential(nn.Conv2d(c3, c4, 3, stride=2, padding=1), ResidualBlock(c4))
        self.bottleneck = nn.Sequential(
            nn.Conv2d(c4, cb, 3, stride=2, padding=1),
            ResidualBlock(cb), ResidualBlock(cb),
        )

        self.up4 = nn.ConvTranspose2d(cb, c4, 2, stride=2)
        self.dec4 = nn.Sequential(nn.Conv2d(c4 * 2, c4, 1), ResidualBlock(c4))
        self.up3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.dec3 = nn.Sequential(nn.Conv2d(c3 * 2, c3, 1), ResidualBlock(c3))
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = nn.Sequential(nn.Conv2d(c2 * 2, c2, 1), ResidualBlock(c2))
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = nn.Sequential(nn.Conv2d(c1 * 2, c1, 1), ResidualBlock(c1))
        self.noise_head = nn.Conv2d(c1, in_channels, 3, padding=1)

    @staticmethod
    def _match(x, reference):
        if x.shape[-2:] != reference.shape[-2:]:
            x = nn.functional.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=False)
        return x

    def forward(self, noisy):
        x1 = self.stem(noisy)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)
        x4 = self.enc4(x3)
        xb = self.bottleneck(x4)

        y = self._match(self.up4(xb), x4)
        y = self.dec4(torch.cat([y, x4], dim=1))
        y = self._match(self.up3(y), x3)
        y = self.dec3(torch.cat([y, x3], dim=1))
        y = self._match(self.up2(y), x2)
        y = self.dec2(torch.cat([y, x2], dim=1))
        y = self._match(self.up1(y), x1)
        y = self.dec1(torch.cat([y, x1], dim=1))

        predicted_noise = self.noise_head(y)
        return torch.clamp(noisy - predicted_noise, 0.0, 1.0)
