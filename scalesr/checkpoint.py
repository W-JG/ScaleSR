import random
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from scalesr.models.training import weight_config
from scalesr.models.weights import load_weights, save_weights


def random_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def restore_random_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"])


def latest_state(output_dir):
    paths = list((Path(output_dir) / "state").glob("step-*"))
    paths = [path for path in paths if (path / "complete").is_file()]
    if not paths:
        raise FileNotFoundError(f"No saved training state in {output_dir}")
    return max(paths, key=lambda path: int(path.name.removeprefix("step-")))


def save_checkpoint(
    accelerator, model, discriminator, optimizers, schedulers, ema, config, progress
):
    step = progress["step"]
    directory = Path(config.paths.output_dir) / "state" / f"step-{step:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    rng = random_state()
    torch.save(
        {"rng": rng},
        directory / f"rank-{accelerator.process_index}.pt",
    )
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        base = accelerator.unwrap_model(model)
        disc = accelerator.unwrap_model(discriminator)
        parameters = [p for p in base.parameters() if p.requires_grad]
        save_weights(
            directory / "model.safetensors", base, base.get_base_model().ves, weight_config(config)
        )
        state = {
            key: value.detach().cpu().contiguous()
            for key, value in disc.state_dict().items()
            if not key.startswith("features.")
        }
        save_file(state, directory / "discriminator.safetensors")
        torch.save(
            {
                "optimizers": [opt.state_dict() for opt in optimizers],
                "schedulers": [schedule.state_dict() for schedule in schedulers],
                "ema": [p.cpu() for p in ema.shadow],
                "step": step,
            },
            directory / "training.pt",
        )
        backup = [p.detach().clone() for p in parameters]
        try:
            for parameter, shadow in zip(parameters, ema.shadow):
                parameter.data.copy_(shadow)
            weights = Path(config.paths.output_dir) / "weights"
            weights.mkdir(exist_ok=True)
            save_weights(
                weights / f"ema-step-{step:04d}.safetensors",
                base,
                base.get_base_model().ves,
                weight_config(config),
            )
        finally:
            for parameter, value in zip(parameters, backup):
                parameter.data.copy_(value)
        (directory / "complete").touch()
    accelerator.wait_for_everyone()


def load_checkpoint(directory, accelerator, model, discriminator, optimizers, schedulers, ema):
    ranks = {path.name for path in directory.glob("rank-*.pt")}
    expected_ranks = {f"rank-{rank}.pt" for rank in range(accelerator.num_processes)}
    if ranks != expected_ranks:
        raise ValueError(
            f"Checkpoint has {len(ranks)} processes; resume requires the same number "
            f"(current: {accelerator.num_processes})"
        )
    base = accelerator.unwrap_model(model)
    disc = accelerator.unwrap_model(discriminator)
    load_weights(directory / "model.safetensors", base, base.get_base_model().ves)
    state = disc.state_dict()
    saved = load_file(directory / "discriminator.safetensors")
    expected = {key for key in state if not key.startswith("features.")}
    if saved.keys() != expected:
        raise ValueError("Discriminator checkpoint keys differ")
    state.update(saved)
    disc.load_state_dict(state, strict=True)
    training = torch.load(directory / "training.pt", map_location="cpu", weights_only=True)
    for opt, values in zip(optimizers, training["optimizers"]):
        opt.load_state_dict(values)
    for schedule, values in zip(schedulers, training["schedulers"]):
        schedule.load_state_dict(values)
    ema.shadow = training["ema"]
    rank = torch.load(
        directory / f"rank-{accelerator.process_index}.pt", map_location="cpu", weights_only=False
    )
    return training, rank
