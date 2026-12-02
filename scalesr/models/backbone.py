import torch
from transformers import Qwen2TokenizerFast

from scalesr.losses.ves import ves_auxiliary_loss

from scalesr.models.slr import POSITION_LIMIT, SLR
from scalesr.models.ves import VES
from scalesr.models.weights import add_lora, load_weights, read_config
from scalesr.third_party.sensenova_u1 import modeling_neo_chat as native
from scalesr.third_party.sensenova_u1 import modeling_neo_vit as vision
from scalesr.third_party.sensenova_u1.modeling_qwen3 import set_attn_backend


def embed_patches(embeddings, pixel_values, grid):
    size = embeddings.patch_size
    hidden = embeddings.gelu(embeddings.patch_embedding(pixel_values.view(-1, 3, size, size)))
    hidden = hidden.view(-1, embeddings.embed_dim)
    embeddings._ensure_rope_cache(hidden.device)
    columns, rows = vision.build_abs_positions_from_grid_hw(grid, device=hidden.device)
    limit = 2 * POSITION_LIMIT - 1
    hidden = vision.apply_2d_rotary_pos_emb(
        hidden.to(torch.float32),
        embeddings.cos_cached_x,
        embeddings.sin_cached_x,
        embeddings.cos_cached_y,
        embeddings.sin_cached_y,
        columns.clamp(max=limit),
        rows.clamp(max=limit),
    ).to(embeddings.patch_embedding.weight.dtype)
    images = []
    for height, width in grid.tolist():
        image = hidden[: height * width].view(height, width, -1).unsqueeze(0)
        hidden = hidden[height * width :]
        image = embeddings.dense_embedding(image.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        images.append(image.reshape(-1, image.shape[-1]))
    return torch.cat(images)


def prompt_modules(model):
    language = model.language_model
    modules = [language.model.embed_tokens, language.model.norm]
    for layer in language.model.layers:
        attention = layer.self_attn
        modules.extend(
            [
                attention.q_proj,
                attention.k_proj,
                attention.v_proj,
                attention.o_proj,
                attention.q_norm,
                attention.q_norm_hw,
                attention.k_norm,
                attention.k_norm_hw,
                layer.mlp,
                layer.input_layernorm,
                layer.post_attention_layernorm,
            ]
        )
    return modules


def release_prompt_weights(model):
    for module in [model.language_model.lm_head, *prompt_modules(model)]:
        for parameter in module.parameters():
            parameter.data = parameter.data.new_empty(0)


def prompt_prefix_cache(model, input_ids):
    if model.prompt_cache is None:
        with torch.inference_mode(False), torch.no_grad():
            prompt_ids = input_ids[:1].clone()
            text_index = torch.arange(prompt_ids.shape[1], device=prompt_ids.device)
            indexes = torch.stack(
                [text_index, torch.zeros_like(text_index), torch.zeros_like(text_index)]
            )
            cache, _ = model._t2i_prefix_forward(
                prompt_ids,
                indexes,
                {"full_attention": native.create_block_causal_mask(text_index)},
            )
        model.prompt_cache = [(layer.keys, layer.values) for layer in cache.layers]
        release_prompt_weights(model)
    batch = input_ids.shape[0]
    layers = []
    for key, value in model.prompt_cache:
        layers.append(
            (
                key.to(input_ids.device).expand(batch, -1, -1, -1),
                value.to(input_ids.device).expand(batch, -1, -1, -1),
            )
        )
    return layers


class GenerationForward:
    def forward(self, pixel_values, input_ids, observation, content_hw=None, target=None):
        batch, _, height, width = pixel_values.shape
        grid_h, grid_w = height // self.patch_size, width // self.patch_size
        token_h, token_w = grid_h // 2, grid_w // 2
        count = token_h * token_w
        cache = prompt_prefix_cache(self, input_ids)
        grid = torch.tensor([[grid_h, grid_w]] * batch, device=pixel_values.device)
        patches = pixel_values.reshape(batch, 3, grid_h, self.patch_size, grid_w, self.patch_size)
        patches = torch.einsum("nchpwq->nhwcpq", patches)
        patches = patches.reshape(batch, grid_h * grid_w, self.patch_size**2 * 3)
        embeds = embed_patches(
            self.fm_modules["vision_model_mot_gen"].embeddings,
            patches.reshape(batch * grid_h * grid_w, -1),
            grid,
        ).reshape(batch, count, -1)
        times = torch.full((batch * count,), 0.5, device=pixel_values.device)
        time_embeds = self.fm_modules["timestep_embedder"](times).reshape(batch, count, -1)
        condition = self.slr.condition(self, times, (token_h, token_w), batch)
        early = embeds + (time_embeds + condition)
        text_index = torch.full(
            (count,), input_ids.shape[1], dtype=torch.long, device=pixel_values.device
        )
        positions = torch.arange(count, device=pixel_values.device, dtype=torch.long)
        indexes = torch.stack([text_index, positions // token_w, positions % token_w], dim=0)
        hidden = self.slr(self, early, indexes, cache, (token_h, token_w))
        hidden = hidden[:, -count:].reshape(batch, token_h, token_w, -1)
        detail = self.fm_modules["fm_head"](hidden.permute(0, 3, 1, 2).contiguous()).float()
        output = self.ves(early.reshape_as(hidden), hidden, detail, observation, content_hw)
        if target is None:
            return output
        coefficients = self.ves.coefficients(early.reshape_as(hidden).detach(), hidden.detach())
        return output, ves_auxiliary_loss(coefficients, detail, observation, target)


class ScaleSR(GenerationForward, native.NEOChatModel):
    pass


def load_base(base_model):
    set_attn_backend("sdpa")
    model, info = ScaleSR.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        output_loading_info=True,
        use_flash_attn=False,
    )
    if any(
        info.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"Base model did not load strictly: {info}")
    model.requires_grad_(False)
    model.prompt_cache = None
    model.slr = SLR()
    return model


def load_model(base_model, weights, device):
    config = read_config(weights)
    device = torch.device(device)
    model = load_base(base_model).eval()
    tokenizer = Qwen2TokenizerFast.from_pretrained(base_model, local_files_only=True)
    query = model._build_t2i_query(
        config["prompt"], native.SYSTEM_MESSAGE_FOR_GEN, "<think>\n\n</think>\n\n<img>"
    )
    input_ids = tokenizer(query, return_tensors="pt")["input_ids"].to(device)
    for module in prompt_modules(model):
        module.to(device=device, dtype=torch.bfloat16)
    for layer in model.language_model.model.layers:
        layer.self_attn.rotary_emb.to(device=device, dtype=torch.bfloat16)
        layer.self_attn.rotary_emb_hw.to(device=device, dtype=torch.bfloat16)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        prompt_prefix_cache(model, input_ids)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    model.fm_modules.to(device=device, dtype=torch.bfloat16)
    model.language_model.model.norm_mot_gen.to(device=device, dtype=torch.bfloat16)
    for layer in model.language_model.model.layers:
        for parent in (layer, layer.self_attn):
            for name, module in parent.named_children():
                if name.endswith("_mot_gen"):
                    module.to(device=device, dtype=torch.bfloat16)
    model = add_lora(model, config["lora"])
    settings = config["ves"]
    model.get_base_model().ves = VES(
        settings["hidden_size"], settings["hidden"], settings["bias_init"]
    ).to(device)
    load_weights(weights, model, model.get_base_model().ves)
    model = model.merge_and_unload()
    model.requires_grad_(False).eval()
    return model, input_ids
