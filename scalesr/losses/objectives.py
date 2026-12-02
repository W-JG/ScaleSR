import torch
from torch.nn import functional as F
from scalesr.models.ves import gaussian_lowpass


def gaussian_kernel(kernel_size, sigma, channels, device, dtype):
    coords = torch.arange(kernel_size, device=device, dtype=torch.float32) - (kernel_size - 1) * 0.5
    kernel_1d = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
    kernel_2d = kernel_2d.to(dtype=dtype)
    return kernel_2d.view(1, 1, kernel_size, kernel_size).repeat(channels, 1, 1, 1)


def lowpass(image, spec):
    size, sigma = (int(spec["kernel_size"]), float(spec["sigma"]))
    padding = size // 2
    with torch.autocast(device_type=image.device.type, enabled=False):
        kernel = gaussian_kernel(size, sigma, image.shape[1], image.device, torch.float32)
        return F.conv2d(
            F.pad(image.float(), (padding,) * 4, mode="reflect"), kernel, groups=image.shape[1]
        ).to(image.dtype)


def highpass_gradient(image, spec):
    low = lowpass(image, spec)
    return low.detach() + (image - low)


def overlap_l1(predictions, origins):
    height, width = predictions.shape[-2:]
    losses = []
    for index, ((y1, x1), (y2, x2)) in enumerate(origins.detach().cpu().tolist()):
        top, left = (max(y1, y2), max(x1, x2))
        bottom, right = (min(y1, y2) + height, min(x1, x2) + width)
        first = predictions[2 * index, :, top - y1 : bottom - y1, left - x1 : right - x1]
        second = predictions[2 * index + 1, :, top - y2 : bottom - y2, left - x2 : right - x2]
        losses.append(F.l1_loss(first.float(), second.float()))
    return torch.stack(losses).mean()


def adversarial_loss(logits, target):
    weight = 1.0 / len(logits)
    losses = [
        weight
        * F.binary_cross_entropy_with_logits(each, torch.full_like(each, target), reduction="mean")
        for each in logits
    ]
    return torch.stack(losses).sum()


def generator_losses(
    prediction, target, origins, auxiliary, perceptual, discriminator, origin, config
):
    items = {}
    items["perceptual"] = perceptual(prediction, target) * config.perceptual
    filtered = highpass_gradient(prediction, config.lowpass)
    items["adversarial"] = (
        adversarial_loss(discriminator(filtered, origin=origin), 0.8) * config.adversarial
    )
    items["low_l1"] = (
        F.l1_loss(
            lowpass(prediction.float(), config.lowpass),
            lowpass(target.float(), config.lowpass),
            reduction="mean",
        )
        * config.low_l1
    )
    consistency = overlap_l1(gaussian_lowpass(prediction, config.ivpm.lowpass), origins)
    items["ivpm"] = consistency * config.ivpm.weight
    items["ves"] = auxiliary * config.ves
    return sum(items.values()), items


def discriminator_losses(prediction, target, discriminator, origin, weight):
    fake_logits = discriminator(prediction.detach(), origin=origin)
    real_logits = discriminator(target, origin=origin)
    fake = adversarial_loss(fake_logits, 0.0) * weight
    real = adversarial_loss(real_logits, 0.8) * weight
    return fake + real, {"discriminator_fake": fake, "discriminator_real": real}
