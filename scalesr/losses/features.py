import timm
import torch
from torch import nn

from scalesr.third_party.dinov3.convnext import ConvNeXt


class FeatureNetwork(nn.Module):
    def __init__(self, model, channels):
        super().__init__()
        self.model = model.requires_grad_(False).eval()
        self.chns = channels
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, -1, 1, 1))

    def train(self, mode=True):
        super().train(False)
        return self

    def forward(self, image):
        hidden = (image * 0.5 + 0.5 - self.mean) / self.std
        return self.extract(hidden)


class ConvNeXtV2Features(FeatureNetwork):
    def __init__(self, path=None):
        model = timm.create_model(
            "convnextv2_huge.fcmae_ft_in22k_in1k_512",
            pretrained=True,
            pretrained_cfg_overlay={"file": str(path)} if path else None,
            features_only=True,
            out_indices=(0, 1, 2),
        )
        super().__init__(model, list(model.feature_info.channels()))

    def extract(self, hidden):
        return list(self.model(hidden))[:3]


class DINOFeatures(FeatureNetwork):
    def __init__(self, path):
        model = ConvNeXt(depths=[3, 3, 27, 3], dims=[192, 384, 768, 1536])
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        super().__init__(model, list(model.embed_dims))

    def extract(self, hidden):
        output = []
        for index in range(3):
            hidden = self.model.downsample_layers[index](hidden)
            hidden = self.model.stages[index](hidden)
            output.append(hidden)
        return output
