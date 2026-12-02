import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scalesr.losses.discriminator import ORIGINS, haar_bands
from scalesr.losses.features import ConvNeXtV2Features


class L2Pooling(nn.Module):
    def __init__(self, channels, filter_size=5, stride=2):
        super().__init__()
        self.padding = (filter_size - 2) // 2
        self.stride = stride
        self.channels = channels
        a = np.hanning(filter_size)[1:-1]
        g = torch.Tensor(a[:, None] * a[None, :])
        g = g / torch.sum(g)
        self.register_buffer("filter", g[None, None, :, :].repeat((self.channels, 1, 1, 1)))

    def forward(self, features):
        features = features**2
        out = F.conv2d(
            features,
            self.filter,
            stride=self.stride,
            padding=self.padding,
            groups=features.shape[1],
        )
        return (out + 1e-12).sqrt()


class HaarDISTS(nn.Module):
    def __init__(self, path=None, haar_weight=1.0, window_size=16, window_stride=8):
        super().__init__()
        self.features = ConvNeXtV2Features(path)
        channels = [3] + self.features.chns[:3]
        self.init_value = 1 / (2 * sum(channels))
        self.l2pool_layers = nn.ModuleList(L2Pooling(ch, 5, 1) for ch in channels[1:])
        self.haar_weight = haar_weight
        self.haar_origins = ORIGINS
        self.stat_window = {"size": window_size, "stride": window_stride}
        self.window_components = {"haar_hf_l0", "haar_hf_l1", "haar_hf_l2"}
        haar_channels = [4 * c for c in self.features.chns[:3]]
        self.haar_init_value = 1 / (2 * sum(haar_channels))
        self.haar_l2pool_layers = nn.ModuleList(L2Pooling(ch, 5, 1) for ch in haar_channels)
        self.requires_grad_(False).eval()

    def forward(self, x, y):
        readings = self._component_readings(
            (x * 0.5 + 0.5, y * 0.5 + 0.5, self.features(x), self.features(y))
        )
        return sum(
            1.0 * values["texture"]
            + (0.0 if name in self.window_components else 1.0) * values["structure"]
            for name, values in readings.items()
        ).mean()

    def _statistics(self, x, y, scale=(1.0, 1.0), windowed=True):
        window = self.stat_window if windowed else None
        if window is not None:
            size = tuple(max(1, round(window["size"] * factor)) for factor in scale)
            stride = tuple(max(1, round(window["stride"] * factor)) for factor in scale)
        if window is None or any(side < kernel for side, kernel in zip(x.shape[-2:], size)):
            x_mean = x.mean((2, 3), keepdim=True)
            y_mean = y.mean((2, 3), keepdim=True)
            x_var = ((x - x_mean) ** 2).mean((2, 3), keepdim=True)
            y_var = ((y - y_mean) ** 2).mean((2, 3), keepdim=True)
            cov = (x * y).mean((2, 3), keepdim=True) - x_mean * y_mean
        else:
            x_offset = x.mean((2, 3), keepdim=True)
            y_offset = y.mean((2, 3), keepdim=True)
            xc, yc = (x - x_offset, y - y_offset)
            xm, ym = (F.avg_pool2d(xc, size, stride), F.avg_pool2d(yc, size, stride))
            x_mean, y_mean = (xm + x_offset, ym + y_offset)
            x_var = (F.avg_pool2d(xc.square(), size, stride) - xm.square()).clamp_min(0)
            y_var = (F.avg_pool2d(yc.square(), size, stride) - ym.square()).clamp_min(0)
            cov = F.avg_pool2d(xc * yc, size, stride) - xm * ym
        s1 = (2 * x_mean * y_mean + 1e-06) / (x_mean.square() + y_mean.square() + 1e-06)
        s2 = (2 * cov + 1e-06) / (x_var + y_var + 1e-06)
        return s1, s2, x_var, y_var

    def _component_readings(self, core_output):
        rgb0, rgb1, raw0, raw1 = core_output
        readings = {}

        def add(name, x, y, factor, scale=(1.0, 1.0)):
            windowed = name in self.window_components
            s1, s2, xv, yv = self._statistics(x, y, scale, windowed=windowed)
            values = {
                "texture": factor * (1 - s1).sum(1).mean((1, 2)),
                "structure": factor * (1 - s2).sum(1).mean((1, 2)),
            }
            if name in readings:
                readings[name] = {key: readings[name][key] + value for key, value in values.items()}
            else:
                readings[name] = values

        raw_factor = self.init_value / (1 + self.haar_weight)
        rgb_scale = tuple(a / b for a, b in zip(rgb0.shape[-2:], raw0[0].shape[-2:]))
        add("raw_rgb", rgb0, rgb1, raw_factor, rgb_scale)
        for level, (pool, x, y) in enumerate(zip(self.l2pool_layers, raw0, raw1)):
            add(f"raw_l{level}", pool(x), pool(y), raw_factor)
        haar_factor = (
            self.haar_init_value
            * self.haar_weight
            / (1 + self.haar_weight)
            / len(self.haar_origins)
        )
        for origin in self.haar_origins:
            for level, (pool, x, y) in enumerate(zip(self.haar_l2pool_layers, raw0, raw1)):
                channels = x.shape[1]
                xh, yh = (pool(haar_bands(x, origin)), pool(haar_bands(y, origin)))
                add(f"haar_ll_l{level}", xh[:, :channels], yh[:, :channels], haar_factor)
                add(f"haar_hf_l{level}", xh[:, channels:], yh[:, channels:], haar_factor)
        return readings
