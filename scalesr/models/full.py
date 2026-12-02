import copy
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from scalesr.models.backbone import GenerationForward
from scalesr.models.slr import SLR
from scalesr.models.ves import VES
from scalesr.third_party.sensenova_u1.configuration_neo_chat import NEOChatConfig
from scalesr.third_party.sensenova_u1.modeling_fm_modules import ConvDecoder, TimestepEmbedder
from scalesr.third_party.sensenova_u1.modeling_neo_vit import NEOVisionModel
from scalesr.third_party.sensenova_u1.modeling_qwen3 import (
    Qwen3MLP,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    set_attn_backend,
)


def generation_layer(config, index):
    layer = nn.Module()
    attention = nn.Module()
    attention.layer_idx = index
    attention.head_dim = config.head_dim
    attention.scaling = config.head_dim**-0.5
    for name, heads in (
        ("q", config.num_attention_heads),
        ("k", config.num_key_value_heads),
        ("v", config.num_key_value_heads),
    ):
        setattr(
            attention,
            name + "_proj_mot_gen",
            nn.Linear(config.hidden_size, heads * config.head_dim, bias=config.attention_bias),
        )
    attention.o_proj_mot_gen = nn.Linear(
        config.num_attention_heads * config.head_dim, config.hidden_size, bias=config.attention_bias
    )
    for name in ("q_norm", "q_norm_hw", "k_norm", "k_norm_hw"):
        setattr(
            attention,
            name + "_mot_gen",
            Qwen3RMSNorm(config.head_dim // 2, eps=config.rms_norm_eps),
        )
    temporal = copy.deepcopy(config)
    temporal.head_dim = config.head_dim // 2
    spatial = copy.deepcopy(config)
    spatial.head_dim = config.head_dim // 4
    spatial.rope_theta = config.rope_theta_hw
    spatial.max_position_embeddings = config.max_position_embeddings_hw
    attention.rotary_emb = Qwen3RotaryEmbedding(config=temporal)
    attention.rotary_emb_hw = Qwen3RotaryEmbedding(config=spatial)
    for rotation in (attention.rotary_emb, attention.rotary_emb_hw):
        rotation._non_persistent_buffers_set.clear()
    layer.self_attn = attention
    layer.mlp_mot_gen = Qwen3MLP(config)
    layer.input_layernorm_mot_gen = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    layer.post_attention_layernorm_mot_gen = Qwen3RMSNorm(
        config.hidden_size, eps=config.rms_norm_eps
    )
    return layer


class GenerationModel(GenerationForward, nn.Module):
    def __init__(self, config, ves):
        super().__init__()
        self.config = config
        self.patch_size = config.vision_config.patch_size
        self.noise_scale = config.noise_scale
        self.noise_scale_base_image_seq_len = config.noise_scale_base_image_seq_len
        self.noise_scale_max_value = config.noise_scale_max_value
        stack = nn.Module()
        stack.layers = nn.ModuleList(
            generation_layer(config.llm_config, i)
            for i in range(config.llm_config.num_hidden_layers)
        )
        stack.norm_mot_gen = Qwen3RMSNorm(
            config.llm_config.hidden_size, eps=config.llm_config.rms_norm_eps
        )
        self.language_model = nn.Module()
        self.language_model.model = stack
        hidden = config.llm_config.hidden_size
        self.fm_modules = nn.ModuleDict(
            {
                "vision_model_mot_gen": NEOVisionModel(config.vision_config),
                "timestep_embedder": TimestepEmbedder(hidden),
                "noise_scale_embedder": TimestepEmbedder(hidden),
                "fm_head": ConvDecoder(hidden),
            }
        )
        self.ves = VES(ves["hidden_size"], ves["hidden"], ves["bias_init"])
        self.slr = SLR()
        self.prompt_cache = None


def full_metadata(config, metadata):
    language = {
        name: getattr(config.llm_config, name)
        for name in (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "rms_norm_eps",
            "attention_bias",
            "hidden_act",
            "rope_theta",
            "rope_theta_hw",
            "max_position_embeddings",
            "max_position_embeddings_hw",
        )
    }
    language["architectures"] = ["Qwen3ForCausalLM"]
    vision = {
        name: getattr(config.vision_config, name)
        for name in (
            "hidden_size",
            "num_channels",
            "patch_size",
            "rope_theta_vision",
            "max_position_embeddings_vision",
        )
    }
    vision["llm_hidden_size"] = config.vision_config.llm_hidden_size[0]
    vision["downsample_ratio"] = config.vision_config.downsample_ratio[0]
    architecture = {
        name: getattr(config, name)
        for name in ("noise_scale", "noise_scale_base_image_seq_len", "noise_scale_max_value")
    }
    architecture.update(llm_config=language, vision_config=vision)
    return {
        "format": "scalesr-full",
        "version": 1,
        "prompt": metadata["prompt"],
        "ves": metadata["ves"],
        "model": architecture,
    }


def export_full(model, input_ids, metadata, directory):
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(f"Export directory is not empty: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    config = full_metadata(model.config, metadata)
    with torch.device("meta"):
        skeleton = GenerationModel(model.config, metadata["ves"])
    expected = skeleton.state_dict()
    source = dict(model.named_parameters())
    source.update(dict(model.named_buffers()))
    groups = {}
    for key in expected:
        group = key.split(".")[3] if key.startswith("language_model.model.layers.") else "shared"
        groups.setdefault(group, []).append(key)
    index = {}
    total = 0
    for number, keys in enumerate(groups.values()):
        state = {key: source[key].detach().cpu().contiguous() for key in keys}
        filename = f"model-{number:05d}.safetensors"
        save_file(state, directory / filename)
        for key, value in state.items():
            index[key] = filename
            total += value.numel() * value.element_size()
        del state
    cache = {"input_ids": input_ids.cpu().contiguous()}
    for i, (key, value) in enumerate(model.prompt_cache):
        cache[f"prefix.{i}.key"] = key.cpu().contiguous()
        cache[f"prefix.{i}.value"] = value.cpu().contiguous()
    save_file(cache, directory / "prefix.safetensors")
    for key, value in cache.items():
        index[key] = "prefix.safetensors"
        total += value.numel() * value.element_size()
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": index}, indent=2) + "\n"
    )
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def load_full(directory, device, offload=False):
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    if config.get("format") != "scalesr-full" or config.get("version") != 1:
        raise ValueError("Unsupported Full format or version")
    set_attn_backend("sdpa")
    with torch.device("meta"):
        model = GenerationModel(NEOChatConfig(**config["model"]), config["ves"])
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    count = len(model.language_model.model.layers)
    cache_keys = {f"prefix.{i}.{kind}" for i in range(count) for kind in ("key", "value")}
    expected = set(model.state_dict()) | cache_keys | {"input_ids"}
    if index.keys() != expected:
        raise ValueError(
            f"Full weight keys differ: missing={sorted(expected - index.keys())}, unexpected={sorted(index.keys() - expected)}"
        )
    state, cache = {}, {}
    for filename in sorted(set(index.values())):
        if Path(filename).name != filename:
            raise ValueError(f"Invalid shard filename: {filename}")
        with safe_open(directory / filename, framework="pt", device="cpu") as handle:
            keys = {key for key, shard in index.items() if shard == filename}
            if set(handle.keys()) != keys:
                raise ValueError(f"Shard keys differ: {filename}")
            for key in keys:
                target = (
                    "cpu" if offload and key.startswith("language_model.model.layers.") else device
                )
                tensor = handle.get_tensor(key).to(target)
                if key in cache_keys or key == "input_ids":
                    cache[key] = tensor
                else:
                    state[key] = tensor
    model.load_state_dict(state, strict=True, assign=True)
    for layer in model.language_model.model.layers:
        for rotation in (layer.self_attn.rotary_emb, layer.self_attn.rotary_emb_hw):
            rotation.original_inv_freq = rotation.inv_freq
    model.prompt_cache = [
        (cache[f"prefix.{i}.key"], cache[f"prefix.{i}.value"]) for i in range(count)
    ]
    model.requires_grad_(False).eval()
    return model, cache["input_ids"]
