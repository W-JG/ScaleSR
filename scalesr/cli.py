import argparse

from scalesr.pipeline import ScaleSR
from scalesr.sources import DEFAULT_MODEL


def run(
    input_path,
    output_dir,
    base_model=None,
    weights=None,
    device="cuda:0",
    color_fix="adain",
    model=None,
    offload=False,
    use_compile=True,
    fast=False,
    upscale=4,
):
    pipe = ScaleSR.from_pretrained(
        source=model or weights or DEFAULT_MODEL,
        device=device,
        offload=offload,
        base_model=base_model,
        compile=use_compile,
        fast=fast,
    )
    pipe.upscale_dir(input_path, output_dir, color_fix, upscale)


def main():
    parser = argparse.ArgumentParser(description="Whole-image super-resolution")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-model")
    parser.add_argument("--weights")
    parser.add_argument("--model")
    parser.add_argument("--offload", action="store_true")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Compile resident CUDA decoder layers for faster inference; outputs may differ",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Use dense window attention without runtime compilation",
    )
    parser.add_argument(
        "--upscale",
        type=float,
        default=4,
        help="Upscaling factor from 1 to 4 (default 4, the setting of the paper)",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--color-fix", choices=["adain", "none"], default="adain")
    args = parser.parse_args()
    if args.model and args.weights:
        parser.error("Use either --model or --weights")
    if args.fast and (args.offload or args.no_compile or not args.device.startswith("cuda")):
        parser.error("--fast requires resident CUDA without --offload or --no-compile")
    if args.weights and not args.base_model:
        parser.error("LoRA weights require --base-model")
    factor = float(args.upscale)
    if not 1 <= factor <= 4:
        parser.error("--upscale must be between 1 and 4")
    upscale = int(factor) if factor.is_integer() else factor
    try:
        run(
            input_path=args.input,
            output_dir=args.output,
            base_model=args.base_model,
            weights=args.weights,
            device=args.device,
            color_fix=args.color_fix,
            model=args.model,
            offload=args.offload,
            use_compile=not args.no_compile,
            fast=args.fast,
            upscale=upscale,
        )
    except ValueError as error:
        parser.error(str(error))
