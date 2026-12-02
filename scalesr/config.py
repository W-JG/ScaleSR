import math
from pathlib import Path

from omegaconf import OmegaConf


def load_config(path, overrides=()):
    config = OmegaConf.load(path)
    OmegaConf.set_struct(config, True)
    config = OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides)))
    for name in ("max_steps", "save_every", "gradient_accumulation_steps"):
        if not math.isfinite(config.train[name]) or config.train[name] < 1:
            raise ValueError(f"train.{name} must be positive and finite")
    if not 0 < config.data.min_scale <= 1:
        raise ValueError("data.min_scale must be in (0, 1]")
    if not 0 <= config.data.ivpm.max_view_offset < 512:
        raise ValueError("data.ivpm.max_view_offset must be in [0, 511]")
    if config.data.ivpm.min_region_size < 512:
        raise ValueError("data.ivpm.min_region_size must be at least 512")
    if config.data.num_workers < 0 or config.data.batch_size < 1:
        raise ValueError("Invalid data worker count or batch size")
    if config.train.warmup_steps < 0 or not math.isfinite(config.train.warmup_steps):
        raise ValueError("train.warmup_steps must be non-negative and finite")
    if not 0 <= config.train.ema_decay < 1:
        raise ValueError("train.ema_decay must be in [0, 1)")
    for name in ("learning_rate", "discriminator_lr", "ves_lr_scale", "max_grad_norm", "epsilon"):
        value = config.train[name]
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"train.{name} must be positive and finite")
    if not math.isfinite(config.train.weight_decay) or config.train.weight_decay < 0:
        raise ValueError("train.weight_decay must be non-negative and finite")
    if len(config.train.betas) != 2 or any(not 0 <= value < 1 for value in config.train.betas):
        raise ValueError("train.betas must contain two values in [0, 1)")
    for name in ("base_model", "train_data"):
        if not config.paths[name] or not Path(config.paths[name]).is_dir():
            raise ValueError(f"paths.{name} must be an existing directory: {config.paths[name]}")
    for name in ("dinov3_weights", "convnextv2_weights"):
        value = config.paths[name]
        if name == "convnextv2_weights" and value is None:
            continue
        if not value or not Path(value).is_file():
            raise ValueError(f"paths.{name} must be an existing file: {value}")
    output = Path(config.paths.output_dir)
    if output.exists() and not output.is_dir():
        raise ValueError(f"paths.output_dir must be a directory: {output}")
    if not Path(config.data.degradation).is_file():
        raise FileNotFoundError(config.data.degradation)
    return config
