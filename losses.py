"""Combined Charbonnier + SSIM objective used by the project."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def charbonnier_loss(prediction, target, epsilon=1e-3):
    return torch.sqrt((prediction - target).pow(2) + epsilon ** 2).mean()


def ssim_index(x, y, window_size=11):
    # Differentiable local SSIM approximation for RGB tensors in [0, 1].
    padding = window_size // 2
    mu_x = F.avg_pool2d(x, window_size, stride=1, padding=padding)
    mu_y = F.avg_pool2d(y, window_size, stride=1, padding=padding)
    sigma_x = F.avg_pool2d(x * x, window_size, stride=1, padding=padding) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, window_size, stride=1, padding=padding) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, window_size, stride=1, padding=padding) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.pow(2) + mu_y.pow(2) + c1) * (sigma_x + sigma_y + c2) + 1e-8
    )
    return score.mean()


class CombinedCharbonnierSSIMLoss(nn.Module):
    def __init__(self, alpha=0.8, epsilon=1e-3):
        super().__init__()
        self.alpha = alpha
        self.epsilon = epsilon

    def forward(self, prediction, target):
        charb = charbonnier_loss(prediction, target, self.epsilon)
        structural = 1.0 - ssim_index(prediction, target)
        return self.alpha * charb + (1.0 - self.alpha) * structural
