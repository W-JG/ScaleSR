import torch
from torch.nn import functional as F
from scalesr.models.ves import frequency_bands


def ves_auxiliary_loss(coefficients, detail, observation, target):
    height, width = detail.shape[-2:]
    with torch.no_grad():
        error = frequency_bands(target.detach().float() - detail.detach().float())
        delta = frequency_bands(observation.detach().float() - detail.detach().float())
        mask = detail.new_zeros((1, 1, height, width), dtype=torch.float32)
        mask[..., 16:-16, 16:-16] = 1
        energies, targets = ([], [])
        for residual, difference in zip(error, delta):
            energy = F.avg_pool2d(difference.square().sum(1, keepdim=True) * mask, 32)
            cross = F.avg_pool2d((residual * difference).sum(1, keepdim=True) * mask, 32)
            energies.append(energy)
            targets.append((cross / energy.clamp_min(torch.finfo(torch.float32).tiny)).clamp(0, 1))
        energy, oracle = (torch.cat(energies, 1), torch.cat(targets, 1))
    return (energy * (coefficients - oracle).square()).sum() / energy.sum().clamp_min(
        torch.finfo(torch.float32).tiny
    )
