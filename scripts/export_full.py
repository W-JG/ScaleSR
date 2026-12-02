import argparse

from scalesr.models.backbone import load_model
from scalesr.models.full import export_full
from scalesr.models.weights import read_config
from scalesr.sources import resolve_source


def main():
    parser = argparse.ArgumentParser(
        description="Export merged generation weights and prompt cache"
    )
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    weights = resolve_source(args.weights)
    if weights.is_dir():
        weights = weights / "scalesr_v1.safetensors"
    model, ids = load_model(resolve_source(args.base_model), weights, args.device)
    export_full(model, ids, read_config(weights), args.output)


if __name__ == "__main__":
    main()
