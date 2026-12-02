import logging
import os
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs, broadcast_object_list, set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from scalesr.checkpoint import latest_state, load_checkpoint, restore_random_state, save_checkpoint
from scalesr.data.dataset import TrainingDataset, loader_seeds
from scalesr.losses.discriminator import HaarDiscriminator
from scalesr.losses.objectives import discriminator_losses, generator_losses
from scalesr.losses.perceptual import HaarDISTS
from scalesr.models.training import predict, training_model
from scalesr.optimization import EMA, optimizers, scheduler


@contextmanager
def frozen(module):
    states = [(parameter, parameter.requires_grad) for parameter in module.parameters()]
    try:
        for parameter, _ in states:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, requires_grad in states:
            parameter.requires_grad_(requires_grad)


def require_finite(accelerator, loss, name):
    invalid = (~torch.isfinite(loss.detach())).to(torch.int32)
    if accelerator.reduce(invalid, reduction="sum").item():
        raise FloatingPointError(f"Non-finite {name} loss on one or more ranks")


def train(config, resume=False):
    output = Path(config.paths.output_dir)
    accelerator = Accelerator(
        gradient_accumulation_steps=config.train.gradient_accumulation_steps,
        mixed_precision="bf16",
        kwargs_handlers=[
            InitProcessGroupKwargs(
                timeout=timedelta(seconds=config.train.distributed_timeout_seconds)
            )
        ],
    )
    exists = [
        not resume and (output / "train.log").exists() if accelerator.is_main_process else None
    ]
    broadcast_object_list(exists)
    if exists[0]:
        raise ValueError(
            f"Training output already exists: {output}; use --resume or a new directory"
        )
    output.mkdir(parents=True, exist_ok=True)
    accelerator.dataloader_config.dispatch_batches = False
    logger = logging.getLogger("scalesr")
    logger.setLevel(logging.INFO)
    if accelerator.is_main_process:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)
        logger.addHandler(logging.FileHandler(output / "train.log"))
        logger.addHandler(logging.StreamHandler())
        OmegaConf.save(config, output / "config.yaml")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    set_seed(config.train.seed)
    model, input_ids = training_model(config)
    perceptual = HaarDISTS(
        config.paths.convnextv2_weights,
        config.loss.haar_weight,
        config.loss.stat_window.size,
        config.loss.stat_window.stride,
    )
    discriminator = HaarDiscriminator(
        config.paths.dinov3_weights, config.loss.origin_probability, config.loss.keep_heads
    )
    model.to(accelerator.device)
    perceptual.to(accelerator.device).eval()
    discriminator.to(accelerator.device).train()
    if config.train.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(config.train.seed)
    parameters, disc_parameters, optimizer, disc_optimizer = optimizers(
        model, discriminator, config.train
    )
    dataset = TrainingDataset(
        config.paths.train_data,
        config.data.degradation,
        config.data.min_scale,
        config.data.ivpm.min_region_size,
        config.data.ivpm.max_view_offset,
    )
    generator, seed_worker = loader_seeds(config.train.seed, accelerator.process_index)
    loader = DataLoader(
        dataset,
        batch_size=config.data.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        persistent_workers=config.data.persistent_workers and config.data.num_workers > 0,
        pin_memory=config.data.pin_memory,
        generator=generator,
        worker_init_fn=seed_worker,
        prefetch_factor=2 if config.data.num_workers > 0 else None,
    )
    schedule = scheduler(optimizer, config.train.warmup_steps, accelerator.num_processes)
    disc_schedule = scheduler(disc_optimizer, config.train.warmup_steps, accelerator.num_processes)
    model, discriminator, optimizer, loader, schedule, disc_optimizer, disc_schedule = (
        accelerator.prepare(
            model,
            discriminator,
            optimizer,
            loader,
            schedule,
            disc_optimizer,
            disc_schedule,
            device_placement=[True, True, True, False, True, True, True],
        )
    )
    ema = EMA(parameters, config.train.ema_decay)
    step = 0
    if resume:
        state, resumed_rank = load_checkpoint(
            latest_state(output),
            accelerator,
            model,
            discriminator,
            (optimizer, disc_optimizer),
            (schedule, disc_schedule),
            ema,
        )
        step = state["step"]
        generator.manual_seed(config.train.seed + step * 1000003 + 4096)
        restore_random_state(resumed_rank["rng"])
    while step < config.train.max_steps:
        for batch_index, batch in enumerate(loader):
            with accelerator.accumulate(model, discriminator):
                lq = batch["lq"].float().flatten(0, 1).to(accelerator.device)
                hq = batch["hq"].float().flatten(0, 1).to(accelerator.device)
                origin_seed = (
                    config.train.seed
                    + step * 1000003
                    + batch_index * 1009
                    + accelerator.process_index
                )
                origin = accelerator.unwrap_model(discriminator).sample_origin(origin_seed)
                prediction, auxiliary = predict(model, input_ids, lq, hq)
                with frozen(discriminator):
                    total, items = generator_losses(
                        prediction,
                        hq,
                        batch["origins"],
                        auxiliary,
                        perceptual,
                        discriminator,
                        origin,
                        config.loss,
                    )
                    require_finite(accelerator, total, "generator")
                    accelerator.backward(total)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(parameters, config.train.max_grad_norm)
                disc_total, disc_items = discriminator_losses(
                    prediction, hq, discriminator, origin, config.loss.discriminator
                )
                require_finite(accelerator, disc_total, "discriminator")
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
                accelerator.backward(disc_total)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(disc_parameters, config.train.max_grad_norm)
                disc_optimizer.step()
                disc_schedule.step()
                disc_optimizer.zero_grad(set_to_none=True)
            if accelerator.sync_gradients:
                step += 1
                ema.update(parameters)
                if step % config.train.save_every == 0 or step == config.train.max_steps:
                    save_checkpoint(
                        accelerator,
                        model,
                        discriminator,
                        (optimizer, disc_optimizer),
                        (schedule, disc_schedule),
                        ema,
                        config,
                        {"step": step},
                    )
            if accelerator.is_main_process and accelerator.sync_gradients:
                values = {
                    **items,
                    **disc_items,
                    "generator_total": total,
                    "discriminator_total": disc_total,
                }
                fields = " ".join(
                    f"{name}={value.detach().item():.6g}" for name, value in values.items()
                )
                logger.info(
                    "step=%d lr=%.6g %s",
                    step,
                    schedule.get_last_lr()[0],
                    fields,
                )
            if step >= config.train.max_steps:
                break
    accelerator.wait_for_everyone()
    accelerator.end_training()
