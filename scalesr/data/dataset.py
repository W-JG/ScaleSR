import glob
import math
import random
from contextlib import contextmanager

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from scalesr.data.degradation import Degradation


@contextmanager
def isolated_cpu_rng(seed):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.random.default_generator.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def resize_hq(image, min_scale):
    lower = max(min_scale, 512 / min(image.size))
    scale = lower + (1 - lower) * float(torch.rand(())) if lower < 1 else 1.0
    size = (
        [max(512, round(length * scale)) for length in image.size]
        if scale < 1
        else list(image.size)
    )
    if size != list(image.size):
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image


def region_shape(height, width, minimum):
    lower = minimum**2 * max(width / height, height / width)
    upper = height * width
    if upper < lower:
        raise ValueError("Source short edge is below the region minimum")
    area = (
        math.exp(math.log(lower) + float(torch.rand(())) * math.log(upper / lower))
        if upper > lower
        else lower
    )
    return tuple(
        min(length, max(512, math.floor(math.sqrt(area * ratio) / 4) * 4))
        for length, ratio in ((height, height / width), (width, width / height))
    )


def view_origins(height, width, offset):
    first = [int(torch.randint(length - 512 + 1, ()).item()) for length in (height, width)]
    second = [
        int(
            torch.randint(
                max(0, origin - offset), min(length - 512, origin + offset) + 1, ()
            ).item()
        )
        for origin, length in zip(first, (height, width))
    ]
    return torch.tensor([first, second], dtype=torch.long)


class TrainingDataset(Dataset):
    def __init__(
        self, directory, degradation, min_scale=0.5, min_region_size=512, max_view_offset=128
    ):
        self.paths = []
        for extension in ("png", "jpg", "jpeg"):
            self.paths.extend(glob.glob(f"{directory}/*.{extension}"))
        self.paths.sort()
        if not self.paths:
            raise ValueError(f"No training images in {directory}")
        self.degradation = Degradation(degradation)
        self.min_scale = min_scale
        self.min_region_size = min_region_size
        self.max_view_offset = max_view_offset

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as source:
            image = source.convert("RGB")
        seed = int(torch.randint(0, 2**31 - 1, ()).item())
        with isolated_cpu_rng(seed):
            image = resize_hq(image, self.min_scale)
            height, width = region_shape(image.height, image.width, self.min_region_size)
            top = int(torch.randint(image.height - height + 1, ()).item())
            left = int(torch.randint(image.width - width + 1, ()).item())
            pixels = np.array(image.crop((left, top, left + width, top + height)), dtype=np.float32)
            region = torch.from_numpy(pixels).permute(2, 0, 1) / 127.5 - 1
            degradation_seed = int(torch.randint(0, 2**31 - 1, ()).item())
            origins = view_origins(height, width, self.max_view_offset)
            array = region.add(1).mul(0.5).clamp(0, 1).permute(1, 2, 0).contiguous().numpy()
            with isolated_cpu_rng(degradation_seed):
                lq = self.degradation.degrade_process(array)[0].mul(2).sub(1)
        hq_views, lq_views = [], []
        for y, x in origins.tolist():
            hq_views.append(region[:, y : y + 512, x : x + 512])
            lq_views.append(lq[:, y : y + 512, x : x + 512])
        return {"hq": torch.stack(hq_views), "lq": torch.stack(lq_views), "origins": origins}


def loader_seeds(seed, rank):
    generator = torch.Generator().manual_seed(seed + 4096)

    def seed_worker(worker_id):
        worker_seed = (torch.initial_seed() + 4096 + rank * 1000003) % 2**32
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return generator, seed_worker
