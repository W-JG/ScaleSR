import torch
from torch import nn
from torch.nn import functional as F
from scalesr.losses.features import DINOFeatures

ORIGINS = ((0, 0), (0, 1), (1, 0), (1, 1))


def haar_bands(feature, origin=(0, 0)):
    dy, dx = origin
    if dy or dx:
        feature = F.pad(feature[..., dy:, dx:], (0, dx, 0, dy), mode="replicate")
    height, width = feature.shape[-2:]
    if height % 2 or width % 2:
        feature = F.pad(feature, (0, width % 2, 0, height % 2), mode="replicate")
    a, b, c, d = (
        feature[..., ::2, ::2],
        feature[..., ::2, 1::2],
        feature[..., 1::2, ::2],
        feature[..., 1::2, 1::2],
    )
    coefficients = torch.cat(
        (
            (a + b + c + d) * 0.5,
            (a - b + c - d) * 0.5,
            (a + b - c - d) * 0.5,
            (a - b - c + d) * 0.5,
        ),
        dim=1,
    )
    coefficients = F.interpolate(coefficients, size=(height, width), mode="nearest")
    coefficients = coefficients.float()
    rms = coefficients.square().mean((1, 2, 3), keepdim=True).add(1e-06).sqrt()
    return coefficients / rms


class PhaseBlurPool(nn.Module):
    def __init__(self, channels):
        super().__init__()
        v = torch.tensor([1.0, 3.0, 3.0, 1.0])
        kernel = v[:, None] * v[None, :] / 64.0
        self.register_buffer("kernel", kernel[None, None].repeat(channels, 1, 1, 1))

    def forward(self, x):
        return F.conv2d(F.pad(x, (1, 2, 1, 2)), self.kernel.to(x.dtype), groups=x.shape[1])


class D3Decoder(nn.Sequential):
    def __init__(self, channels, stride=2):
        super().__init__(
            PhaseBlurPool(channels),
            nn.utils.spectral_norm(nn.Conv2d(channels, channels, 3, stride=stride, padding=1)),
            nn.LeakyReLU(0.2, inplace=False),
            nn.utils.spectral_norm(nn.Conv2d(channels, 1, 1)),
        )


class HaarDiscriminator(nn.Module):
    def __init__(self, path, origin_probability=0.25, keep_heads=(0, 1, 2, 3, 7, 8)):
        super().__init__()
        self.origin_probability = origin_probability
        self.keep_heads = tuple(keep_heads)
        self.features = DINOFeatures(path)
        channels = self.features.chns[:3]
        self.ll_heads = nn.ModuleList(D3Decoder(c) for c in channels)
        self.hf_heads = nn.ModuleList(D3Decoder(3 * c) for c in channels)
        self.raw_heads = nn.ModuleList(D3Decoder(c) for c in channels)
        ordered_heads = list(self.raw_heads)
        ordered_heads.extend(head for pair in zip(self.ll_heads, self.hf_heads) for head in pair)
        for index, head in enumerate(ordered_heads):
            if index not in self.keep_heads:
                head.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.features.eval()
        return self

    def sample_origin(self, seed):
        if not self.training:
            return ORIGINS[0]
        rng = torch.Generator().manual_seed(seed)
        if torch.rand((), generator=rng).item() >= self.origin_probability:
            return ORIGINS[0]
        return ORIGINS[int(torch.randint(1, 4, (), generator=rng).item())]

    def _realism_logits(self, features, origin):
        logits = []
        logits.extend(head(feature).squeeze(1) for head, feature in zip(self.raw_heads, features))
        for feature, ll, hf in zip(features, self.ll_heads, self.hf_heads):
            coeff = haar_bands(feature, origin)
            channels = feature.shape[1]
            logits.extend((ll(coeff[:, :channels]).squeeze(1), hf(coeff[:, channels:]).squeeze(1)))
        return logits

    def forward(self, image, origin=(0, 0)):
        logits = self._realism_logits(self.features(image), origin)
        return [logits[index] for index in self.keep_heads]
