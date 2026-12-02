import torch
from torch import nn
from torch.nn import functional as F


def gaussian_lowpass(image, sigma_level):
    sigma = 2 ** (sigma_level - 1)
    radius = 3 * sigma
    with torch.autocast(image.device.type, enabled=False):
        coords = torch.arange(-radius, radius + 1, device=image.device, dtype=torch.float32)
        kernel = torch.exp(-coords.square() / (2 * sigma * sigma))
        kernel = kernel / kernel.sum()
        result = image.float()
        channels = image.shape[1]
        for axis in (-1, -2):
            length = image.shape[axis]
            positions = torch.arange(-radius, length + radius, device=image.device)
            period = max(2 * (length - 1), 1)
            reflected = positions.remainder(period)
            reflected = (
                torch.minimum(reflected, period - reflected) if length > 1 else reflected * 0
            )
            padded = result.index_select(axis, reflected)
            weight = kernel.view(1, 1, 1, -1) if axis == -1 else kernel.view(1, 1, -1, 1)
            result = F.conv2d(
                padded, weight.expand(channels, 1, *weight.shape[-2:]), groups=channels
            )
    return result


def rms_norm(hidden):
    hidden = hidden.float()
    return hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + 1e-06)


def frequency_bands(image):
    g1, g2, g4 = (gaussian_lowpass(image, level) for level in (1, 2, 3))
    return image - g1, g1 - g2, g2 - g4, g4


class VES(nn.Module):
    def __init__(self, hidden_size=4096, hidden=256, bias_init=-2.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden_size, hidden), nn.GELU(), nn.Linear(hidden, 4)
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.constant_(self.mlp[-1].bias, bias_init)

    def coefficients(self, early, hidden):
        with torch.autocast(hidden.device.type, enabled=False):
            features = torch.cat((rms_norm(early), rms_norm(hidden)), -1)
            return self.mlp(features).sigmoid().permute(0, 3, 1, 2)

    def forward(self, early, hidden, detail, observation, content_hw=None):
        coefficients = self.coefficients(early, hidden)
        pixel_coefficients = F.interpolate(
            coefficients, size=detail.shape[-2:], mode="bilinear", align_corners=False
        )
        height, width = detail.shape[-2:] if content_hw is None else content_hw
        difference = observation.float()[..., :height, :width] - detail[..., :height, :width]
        correction = sum(
            pixel_coefficients[:, band : band + 1, :height, :width] * value
            for band, value in enumerate(frequency_bands(difference))
        )
        return detail + F.pad(
            correction, (0, detail.shape[-1] - width, 0, detail.shape[-2] - height)
        )
