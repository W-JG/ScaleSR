import json

from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def read_config(path):
    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
    config = {key: json.loads(value) for key, value in metadata.items()}
    if config.get("format") != "scalesr" or config.get("version") != 1:
        raise ValueError("Unsupported weight format or version")
    return config


def add_lora(model, config):
    return PeftModel(
        model,
        LoraConfig(
            r=config["rank"],
            lora_alpha=config["alpha"],
            lora_dropout=config["dropout"],
            target_modules=config["target_modules"],
            init_lora_weights="gaussian",
            bias="none",
        ),
    )


def weight_state(model, ves):
    state = {}
    for key, value in get_peft_model_state_dict(model).items():
        state["lora." + key.removeprefix("base_model.model.")] = value
    for key, value in ves.state_dict().items():
        state["ves." + key] = value
    return state


def load_weights(path, model, ves):
    state = load_file(path, device="cpu")
    expected = weight_state(model, ves)
    if state.keys() != expected.keys():
        missing = sorted(expected.keys() - state.keys())
        unexpected = sorted(state.keys() - expected.keys())
        raise ValueError(f"Weight keys differ: missing={missing}, unexpected={unexpected}")
    adapter = {}
    fusion = {}
    for key, value in state.items():
        if key.startswith("lora."):
            adapter["base_model.model." + key.removeprefix("lora.")] = value
        else:
            fusion[key.removeprefix("ves.")] = value
    set_peft_model_state_dict(model, adapter)
    ves.load_state_dict(fusion, strict=True)


def save_weights(path, model, ves, config):
    state = {
        key: value.detach().cpu().contiguous() for key, value in weight_state(model, ves).items()
    }
    save_file(state, path, metadata={key: json.dumps(value) for key, value in config.items()})
