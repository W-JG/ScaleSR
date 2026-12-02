import torch


def optimizer(parameters, config, learning_rate):
    return torch.optim.AdamW(
        parameters,
        lr=learning_rate,
        betas=tuple(config.betas),
        weight_decay=config.weight_decay,
        eps=config.epsilon,
    )


def optimizers(model, discriminator, config):
    parameters = [p for p in model.parameters() if p.requires_grad]
    ves = list(model.get_base_model().ves.parameters())
    scaled = {id(p) for p in ves}
    groups = [
        {"params": [p for p in parameters if id(p) not in scaled]},
        {"params": ves, "lr": config.learning_rate * config.ves_lr_scale},
    ]
    disc_parameters = [p for p in discriminator.parameters() if p.requires_grad]
    return (
        parameters,
        disc_parameters,
        optimizer(groups, config, config.learning_rate),
        optimizer(disc_parameters, config, config.discriminator_lr),
    )


def scheduler(optimizer, warmup_steps, processes):
    def multiplier(step):
        if step < warmup_steps * processes:
            return float(step) / float(max(1, warmup_steps * processes))
        return 1.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


class EMA:
    def __init__(self, parameters, decay):
        self.decay = decay
        self.shadow = [p.detach().clone() for p in parameters]

    def update(self, parameters):
        for index, (shadow, param) in enumerate(zip(self.shadow, parameters)):
            shadow = shadow.to(device=param.device, dtype=param.dtype)
            shadow.data.mul_(self.decay).add_(param.detach(), alpha=1 - self.decay)
            self.shadow[index] = shadow
