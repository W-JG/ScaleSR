import torch
from transformers import Qwen2TokenizerFast

from scalesr.models.backbone import load_base
from scalesr.models.ves import VES
from scalesr.models.weights import add_lora
from scalesr.third_party.sensenova_u1.modeling_neo_chat import SYSTEM_MESSAGE_FOR_GEN


def training_model(config):
    model = load_base(config.paths.base_model)
    tokenizer = Qwen2TokenizerFast.from_pretrained(config.paths.base_model, local_files_only=True)
    query = model._build_t2i_query(
        config.model.prompt, SYSTEM_MESSAGE_FOR_GEN, "<think>\n\n</think>\n\n<img>"
    )
    ids = tokenizer(query, return_tensors="pt")["input_ids"]
    model = add_lora(model, config.model.lora)
    base = model.get_base_model()
    base.ves = VES(
        config.model.ves.hidden_size, config.model.ves.hidden, config.model.ves.bias_init
    )
    base.slr.gradient_checkpointing = config.train.gradient_checkpointing
    model.train()
    return model, ids


def predict(model, input_ids, lq, hq):
    with torch.autocast(lq.device.type, dtype=torch.bfloat16):
        prediction, auxiliary = model(
            pixel_values=lq.to(torch.bfloat16),
            input_ids=input_ids.to(lq.device).expand(lq.shape[0], -1),
            observation=lq.float(),
            target=hq,
        )
    return prediction.float(), auxiliary.float()


def weight_config(config):
    return {
        "format": "scalesr",
        "version": 1,
        "prompt": config.model.prompt,
        "lora": dict(config.model.lora),
        "ves": dict(config.model.ves),
        "base_model": "sensenova/SenseNova-U1.5-8B-MoT",
    }
