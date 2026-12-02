from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

from PIL import Image
import torch

from scalesr.infer import check_upscale, finish_output, input_images, prepare_input, prepare_pixels, resize_input
from scalesr.models.backbone import load_model
from scalesr.models.full import load_full
from scalesr.models.offload import LayerOffload
from scalesr.models.slr import FastSLR
from scalesr.sources import resolve_source


def validate_image(image, color_fix):
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL image")
    if color_fix not in ("adain", "none"):
        raise ValueError("color_fix must be adain or none")
    if color_fix == "adain" and image.width * image.height < 2:
        raise ValueError("AdaIN needs at least two source pixels")


class ScaleSR:
    def __init__(self, model, input_ids, device):
        self.model = model
        self.input_ids = input_ids
        self.device = torch.device(device)

    @classmethod
    def from_pretrained(
        cls, source, device="cuda", offload=False, base_model=None, compile=True, fast=False
    ):
        device = torch.device(device)
        if fast and (device.type != "cuda" or offload or not compile):
            raise ValueError(
                "fast requires resident CUDA inference with offload=False and compile=True"
            )
        source = resolve_source(source)
        torch._dynamo.config.recompile_limit = 4096
        torch._dynamo.config.accumulated_recompile_limit = 1 << 20
        if source.is_dir() and (source / "model.safetensors.index.json").is_file():
            if base_model is not None:
                raise ValueError("base_model must not be given with ScaleSR-Full")
            model, ids = load_full(source, device, offload)
        else:
            if base_model is None:
                raise ValueError("The LoRA variant requires base_model")
            weights = source / "scalesr_v1.safetensors" if source.is_dir() else source
            model, ids = load_model(resolve_source(base_model), weights, device)
        if fast:
            model.slr = FastSLR(model).eval()
        model.slr.compile = compile
        if offload:
            model.slr.offload = LayerOffload(model.language_model.model.layers, device)
        return cls(model, ids, device)

    def predict(self, pixels, content_hw):
        with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.bfloat16):
            return self.model(
                pixel_values=pixels.to(torch.bfloat16),
                input_ids=self.input_ids,
                observation=pixels,
                content_hw=content_hw,
            ).float()

    def __call__(self, image, color_fix="adain", upscale=4):
        validate_image(image, color_fix)
        check_upscale(upscale)
        name = getattr(image, "filename", "PIL image")
        image = image.convert("RGB")
        pixels, content_hw = prepare_input(image, self.device, upscale)
        output = self.predict(pixels, content_hw)
        del pixels
        return finish_output(output, image, content_hw, color_fix, name)

    def upscale_dir(self, input_path, output, color_fix="adain", upscale=4):
        check_upscale(upscale)
        paths = input_images(input_path)
        output = Path(output)
        if any((output / (path.stem + ".png")).resolve() == path.resolve() for path in paths):
            raise ValueError("The output directory would overwrite an input image")
        output.mkdir(parents=True, exist_ok=True)

        def read(path):
            with Image.open(path) as image:
                image = image.convert("RGB")
            validate_image(image, color_fix)
            return image, resize_input(image, upscale)

        def write(result, image, size, path, elapsed):
            result = finish_output(result, image, size, color_fix, str(path))
            result.save(output / (path.stem + ".png"))
            print(f"{path.name}: {result.width}x{result.height}, {elapsed:.3f} s")

        with ThreadPoolExecutor(max_workers=2) as workers:
            prepared = workers.submit(read, paths[0])
            written = None
            for index, path in enumerate(paths):
                image, array = prepared.result()
                if index + 1 < len(paths):
                    prepared = workers.submit(read, paths[index + 1])
                pixels, size = prepare_pixels(array, self.device)
                del array
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                start = time.perf_counter()
                result = self.predict(pixels, size)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                elapsed = time.perf_counter() - start
                result = result.cpu()
                del pixels
                if written is not None:
                    written.result()
                written = workers.submit(write, result, image, size, path, elapsed)
            written.result()
