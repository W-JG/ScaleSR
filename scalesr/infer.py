from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision.transforms.functional import to_tensor


SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
BYTE_VALUES = torch.arange(256, dtype=torch.float32).div(255)


def image_tensor(image, device="cpu"):
    return to_tensor(image).unsqueeze(0).to(device=device, dtype=torch.float32) * 2 - 1


MIN_UPSCALE, MAX_UPSCALE = 1, 4


def check_upscale(upscale):
    if isinstance(upscale, bool) or not isinstance(upscale, (int, float)):
        raise TypeError("upscale must be a number")
    if not MIN_UPSCALE <= upscale <= MAX_UPSCALE:
        raise ValueError(f"upscale must be between {MIN_UPSCALE} and {MAX_UPSCALE}")
    return upscale


def output_size(width, height, upscale=4):
    check_upscale(upscale)
    return max(1, round(width * upscale)), max(1, round(height * upscale))


def resize_input(image, upscale=4):
    width, height = image.size
    return cv2.resize(
        np.asarray(image.convert("RGB")),
        output_size(width, height, upscale),
        interpolation=cv2.INTER_LANCZOS4,
    )


def prepare_pixels(pixels, device):
    values = torch.from_numpy(pixels).to(device)
    values = BYTE_VALUES.to(device).index_select(0, values.flatten().int()).view_as(values)
    tensor = values.permute(2, 0, 1).unsqueeze(0).contiguous() * 2 - 1
    height, width = tensor.shape[-2:]
    tensor = F.pad(tensor, (0, -width % 32, 0, -height % 32), mode="replicate")
    return tensor, (height, width)


def prepare_input(image, device="cpu", upscale=4):
    return prepare_pixels(resize_input(image, upscale), device)


def mean_std(features):
    batch, channels = features.shape[:2]
    variance = features.reshape(batch, channels, -1).var(dim=2) + 1e-5
    std = variance.sqrt().reshape(batch, channels, 1, 1)
    mean = features.reshape(batch, channels, -1).mean(dim=2).reshape(batch, channels, 1, 1)
    return mean, std


def finish_output(output, source, content_hw, color_fix="adain", input_name="PIL image"):
    if not torch.isfinite(output).all():
        raise FloatingPointError(f"Non-finite model output for {input_name}")
    height, width = content_hw
    output = output[..., :height, :width].detach().float().add(1).mul(0.5).clamp(0, 1)
    if color_fix == "adain":
        style_mean, style_std = mean_std(image_tensor(source).add(1).mul(0.5))
        content_mean, content_std = mean_std(output.cpu())
        size = output.size()
        content_mean, content_std, style_mean, style_std = (
            value.to(output.device).expand(size)
            for value in (content_mean, content_std, style_mean, style_std)
        )
        output = (output - content_mean) / content_std * style_std + style_mean
    array = output.clamp(0, 1).mul(255).round().byte()[0].permute(1, 2, 0).contiguous()
    return Image.fromarray(array.cpu().numpy())


def input_images(path):
    path = Path(path)
    if path.is_dir():
        images = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES)
    elif path.is_file() and path.suffix.lower() in SUFFIXES:
        images = [path]
    else:
        raise ValueError(f"Not an image or image directory: {path}")
    if not images:
        raise ValueError(f"No images found: {path}")
    if len({p.stem for p in images}) != len(images):
        raise ValueError("Input images have colliding output stems")
    return images
