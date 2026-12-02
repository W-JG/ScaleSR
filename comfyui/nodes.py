from pathlib import Path

import folder_paths
from comfy import model_management
from huggingface_hub import snapshot_download
import numpy as np
from PIL import Image
from scalesr import ScaleSR
import torch

from .constants import BASE_REPOSITORY, BASE_REVISION, MODEL_FOLDERS, MODEL_REPOSITORY, MODEL_REVISION


MODEL_DIRECTORY = Path(folder_paths.models_dir) / "scalesr"
folder_paths.add_model_folder_path("scalesr", str(MODEL_DIRECTORY))


def download_model(repository, revision, folder=None):
    directory = snapshot_download(
        repo_id=repository, revision=revision,
        allow_patterns=None if folder is None else f"{folder}/*",
        local_dir=str(MODEL_DIRECTORY / repository.split("/")[-1]),
    )
    return directory if folder is None else str(Path(directory) / folder)


class ScaleSRModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "variant": (list(MODEL_FOLDERS),),
                "device": (["cuda"],),
                "offload": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("SCALESR_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = "image/upscaling"

    def load(self, variant, device, offload):
        source = download_model(MODEL_REPOSITORY, MODEL_REVISION, MODEL_FOLDERS[variant])
        base = None
        if variant == "LoRA + base":
            base = download_model(BASE_REPOSITORY, BASE_REVISION)
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        model = ScaleSR.from_pretrained(source, device=device, offload=offload, base_model=base)
        return (model,)


class ScaleSRUpscale:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("SCALESR_MODEL",),
                "image": ("IMAGE",),
                "color_fix": (["adain", "none"],),
                "upscale": ("FLOAT", {"default": 4.0, "min": 1.0, "max": 4.0, "step": 0.5,
                                      "tooltip": "Upscaling factor; 4 is the setting of the paper"}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"
    CATEGORY = "image/upscaling"

    def upscale(self, model, image, color_fix, upscale=4.0):
        upscale = int(upscale) if float(upscale).is_integer() else float(upscale)
        if image.ndim != 4 or image.shape[-1] != 3 or min(image.shape) == 0:
            raise ValueError("IMAGE must be a nonempty [B, H, W, 3] RGB tensor")
        if not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError("IMAGE values must be finite and in [0, 1]")
        outputs = []
        for item in image:
            pixels = item.detach().cpu().mul(255).round().to(torch.uint8).numpy()
            result = model(Image.fromarray(pixels), color_fix=color_fix, upscale=upscale)
            outputs.append(torch.from_numpy(np.array(result.convert("RGB"))).float() / 255)
        return (torch.stack(outputs),)
