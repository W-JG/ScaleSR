import gc
import os
from threading import Lock

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import torch
from PIL import Image
from scalesr import ScaleSR


MAX_OUTPUT_SIDE = int(os.environ.get("SCALESR_MAX_OUTPUT_SIDE", "4096"))
if not 1 <= MAX_OUTPUT_SIDE <= 10240:
    raise ValueError("SCALESR_MAX_OUTPUT_SIDE must be between 1 and 10240")
MODEL_SOURCE = os.environ.get("SCALESR_MODEL", "weights/ScaleSR-Full")
BASE_MODEL = os.environ.get("SCALESR_BASE_MODEL")
DEVICE = os.environ.get("SCALESR_DEVICE", "cuda")
model = None
model_offload = None
model_lock = Lock()


def upscale(image, color_fix, offload, factor=4):
    global model, model_offload
    if image is None:
        raise gr.Error("Upload an image first")
    factor = int(factor) if float(factor).is_integer() else float(factor)
    if not 1 <= factor <= 4:
        raise gr.Error("The upscaling factor must be between 1 and 4")
    width, height = (max(1, round(side * factor)) for side in image.size)
    if max(width, height) > MAX_OUTPUT_SIDE:
        raise gr.Error(
            f"The output would be {width}×{height} pixels, but at most {MAX_OUTPUT_SIDE} pixels per side are "
            "allowed. Use a smaller image or a lower upscaling factor."
        )
    if color_fix == "adain" and image.width * image.height < 2:
        raise gr.Error("AdaIN needs at least two input pixels")
    if offload and not DEVICE.startswith("cuda"):
        raise gr.Error("Layer offload requires a CUDA device")
    with model_lock:
        if model is None or model_offload != offload:
            replacing = model is not None
            model = None
            gc.collect()
            if replacing and DEVICE.startswith("cuda"):
                with torch.cuda.device(DEVICE):
                    torch.cuda.empty_cache()
            model = ScaleSR.from_pretrained(
                MODEL_SOURCE, device=DEVICE, offload=offload, base_model=BASE_MODEL
            )
            model_offload = offload
        source = image.convert("RGB")
        result = model(source, color_fix=color_fix, upscale=factor)
    pair = (source.resize(result.size, Image.Resampling.LANCZOS), result)
    return pair, result


def build_demo():
    with gr.Blocks(title="ScaleSR", delete_cache=(3600, 3600)) as demo:
        gr.Markdown("# ScaleSR\nWhole-image super-resolution in a single forward pass, without tiling.")
        source = gr.Image(
            type="pil",
            image_mode="RGB",
            label=f"Input (the output may be up to {MAX_OUTPUT_SIDE} pixels per side)",
        )
        factor = gr.Slider(1, 4, value=4, step=0.5, label="Upscaling factor (4 is the setting of the paper)")
        color_fix = gr.Dropdown(["adain", "none"], value="adain", label="Color fix")
        offload = gr.Checkbox(value=False, label="Layer offload (less GPU memory, same result)")
        run = gr.Button("Upscale", variant="primary")
        comparison = gr.ImageSlider(type="pil", format="png", label="Before / after")
        result = gr.Image(
            type="pil",
            format="png",
            label="Full result (download PNG)",
            interactive=False,
            buttons=["download", "fullscreen"],
        )
        gr.Markdown("Scroll to zoom the comparison; drag to pan.")
        run.click(
            upscale,
            [source, color_fix, offload, factor],
            [comparison, result],
            concurrency_limit=1,
        )
    return demo.queue(default_concurrency_limit=1, max_size=8)


if __name__ == "__main__":
    build_demo().launch()
