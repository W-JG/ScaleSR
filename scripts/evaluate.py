import argparse
import csv
import gc
import math
from pathlib import Path
import random
from types import MethodType

import cv2
import numpy as np
import torch


METRICS = {
    "PSNR": ("psnr", True, {"test_y_channel": True, "color_space": "ycbcr"}),
    "SSIM": ("ssim", True, {"test_y_channel": True, "color_space": "ycbcr"}),
    "LPIPS": ("lpips", True, {}),
    "DISTS": ("dists", True, {}),
    "A-FINE": ("afine_all_scale", True, {}),
    "MUSIQ": ("musiq", False, {}),
    "MANIQA": ("maniqa-pipal", False, {}),
    "CLIPIQA+": ("clipiqa+", False, {}),
    "TOPIQ-NR": ("topiq_nr", False, {}),
    "LIQE": ("liqe", False, {}),
    "Q-Align": ("qalign", False, {}),
    "HyperIQA": ("hyperiqa", False, {}),
}
SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)).float().unsqueeze(0) / 255


def chunked_attention(self, x, mask=None):
    batch, length, channels = x.shape
    q, k, v = [
        layer(x).reshape(batch, length, self.num_heads, channels // self.num_heads).permute(0, 2, 1, 3)
        for layer in (self.query, self.key, self.value)
    ]
    parts = []
    for start in range(0, length, 128):
        scores = (q[:, :, start:start + 128] @ k.transpose(-2, -1)) * self.scale
        if mask is not None:
            valid = mask[:, None, start:start + 128, None] * mask[:, None, None, :]
            scores = scores.masked_fill(valid == 0, -1e3)
        parts.append(self.attn_drop(scores.softmax(-1)) @ v)
    return self.out_drop(self.out(torch.cat(parts, dim=2).transpose(1, 2).reshape(batch, length, channels)))


def without_weights(forward):
    return lambda *args, **kwargs: forward(*args, **{**kwargs, "need_weights": False})


def low_memory_modules(model, name):
    for module in model.modules():
        if name == "MUSIQ" and type(module).__name__ == "MultiHeadAttention":
            yield module, MethodType(chunked_attention, module)
        elif name == "TOPIQ-NR" and isinstance(module, torch.nn.MultiheadAttention):
            yield module, without_weights(module.forward)


def run(model, images, device):
    return float(model(*[image.to(device).clone() for image in images]))


def free_memory():
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def run_low_memory(model, name, images, device):
    patched = list(low_memory_modules(model, name))
    for module, forward in patched:
        module.forward = forward
    try:
        return run(model, images, device)
    finally:
        for module, _ in patched:
            del module.forward


def score(models, name, images, device):
    try:
        return run(models[device], images, device)
    except torch.OutOfMemoryError:
        pass
    free_memory()
    if any(True for _ in low_memory_modules(models[device], name)):
        try:
            return run_low_memory(models[device], name, images, device)
        except torch.OutOfMemoryError:
            pass
        free_memory()
    return run_low_memory(models["cpu"], name, images, "cpu")


class Models(dict):
    def __init__(self, factory, device):
        super().__init__({device: factory(device)})
        self.factory = factory

    def __missing__(self, device):
        self[device] = self.factory(device)
        return self[device]


def main():
    parser = argparse.ArgumentParser(description="Compute the metrics of the paper on a folder of restored images.")
    parser.add_argument("--sr", required=True, help="Folder of restored images")
    parser.add_argument("--gt", help="Folder of ground-truth images with the same file names; without it, only the no-reference metrics are computed")
    parser.add_argument("--output", required=True, help="CSV file: one row per image and a last row with the means")
    parser.add_argument("--metrics", nargs="+", choices=list(METRICS), default=list(METRICS))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    import pyiqa

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    paths = sorted(path for path in Path(args.sr).iterdir() if path.suffix.lower() in SUFFIXES)
    if not paths:
        parser.error(f"No images in {args.sr}")
    if args.gt:
        missing = [path.name for path in paths if not (Path(args.gt) / path.name).is_file()]
        if missing:
            parser.error(f"No ground truth for {', '.join(missing)}")
    names = [name for name in args.metrics if args.gt or not METRICS[name][1]]
    scores = {path.name: {} for path in paths}
    with torch.inference_mode():
        for name in names:
            network, full_reference, options = METRICS[name]
            models = Models(lambda device: pyiqa.create_metric(network, device=device, **options).eval(), args.device)
            for path in paths:
                images = [read_image(path)]
                if full_reference:
                    images.append(read_image(Path(args.gt) / path.name))
                    if images[0].shape != images[1].shape:
                        raise ValueError(f"{path.name}: the output and the ground truth differ in size")
                if name == "A-FINE":
                    height, width = images[0].shape[-2:]
                    images = [image[..., :height - height % 32, :width - width % 32] for image in images]
                random.seed(123)
                np.random.seed(123)
                torch.manual_seed(123)
                value = score(models, name, images, args.device)
                if not math.isfinite(value) and not (name == "PSNR" and value == math.inf):
                    raise ValueError(f"{name} of {path.name} is not finite")
                scores[path.name][name] = value
                print(f"{name} {path.name} {value:.4f}", flush=True)
            del models
            free_memory()
    means = {name: sum(row[name] for row in scores.values()) / len(scores) for name in names}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", *names])
        for image, row in scores.items():
            writer.writerow([image, *(row[name] for name in names)])
        writer.writerow(["mean", *(means[name] for name in names)])
    for name in names:
        print(f"{name}: {means[name]:.4f}")


if __name__ == "__main__":
    main()
