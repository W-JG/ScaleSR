import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from scalesr.models.attention import flex_mask, local_partition, merge_partitions, text_partition
from scalesr.third_party.sensenova_u1 import modeling_qwen3 as native

POSITION_LIMIT = 64


def rotate(tensor, cos, sin):
    return (tensor * cos.unsqueeze(1)) + (native.rotate_half(tensor) * sin.unsqueeze(1))


def noise_scale(model):
    scale = model.noise_scale
    scale *= math.sqrt(256 / model.noise_scale_base_image_seq_len)
    return min(scale, model.noise_scale_max_value) / model.noise_scale_max_value


def window_attention(attention, hidden, indexes, prefix, grid, use_compile=True, block_mask=None):
    shape = (*hidden.shape[:2], -1, attention.head_dim)

    def project(projection, norm_t, norm_hw):
        temporal, spatial = projection(hidden).view(shape).chunk(2, -1)
        temporal = norm_t(temporal).transpose(1, 2)
        row, column = norm_hw(spatial).transpose(1, 2).chunk(2, -1)
        return temporal, row, column

    queries = project(
        attention.q_proj_mot_gen, attention.q_norm_mot_gen, attention.q_norm_hw_mot_gen
    )
    keys = project(attention.k_proj_mot_gen, attention.k_norm_mot_gen, attention.k_norm_hw_mot_gen)
    value = attention.v_proj_mot_gen(hidden).view(shape).transpose(1, 2)
    rotations = (attention.rotary_emb, attention.rotary_emb_hw, attention.rotary_emb_hw)
    rotated = []
    for i, (query, key, rotation) in enumerate(zip(queries, keys, rotations)):
        rotated.append(
            native.apply_rotary_pos_emb(query, key, *rotation(hidden, indexes[i : i + 1]))
        )
    query = torch.cat([pair[0] for pair in rotated], -1)
    key = torch.cat([pair[1] for pair in rotated], -1)
    if max(grid) <= 16:
        output = native._flash_or_sdpa(
            query.transpose(1, 2).contiguous(),
            torch.cat((prefix[0], key), 2).transpose(1, 2).contiguous(),
            torch.cat((prefix[1], value), 2).transpose(1, 2).contiguous(),
            dropout_p=0.0,
            softmax_scale=attention.scaling,
            causal=False,
        ).transpose(1, 2)
    else:
        local = local_partition(
            query,
            key,
            value,
            grid,
            16,
            scale=attention.scaling,
            use_flex=use_compile and query.is_cuda and not torch.is_grad_enabled(),
            block_mask=block_mask,
        )
        if max(grid) > POSITION_LIMIT:
            limited = indexes[1:].clamp(max=POSITION_LIMIT - 1)
            parts = [rotated[0][0]]
            for part, rotation, index in zip(queries[1:], rotations[1:], limited):
                parts.append(rotate(part, *rotation(hidden, index[None])))
            query = torch.cat(parts, -1)
        text = text_partition(query, prefix[0], prefix[1], scale=attention.scaling)
        output = merge_partitions([local, text]).to(hidden.dtype)
    output = output.transpose(1, 2).reshape(*hidden.shape[:2], -1).contiguous()
    return attention.o_proj_mot_gen(output)


class SLR(nn.Module):
    gradient_checkpointing = False
    compile = True

    def condition(self, model, times, grid, batch):
        return model.fm_modules["noise_scale_embedder"](
            torch.full_like(times, noise_scale(model))
        ).reshape(batch, grid[0] * grid[1], -1)

    def forward(self, model, hidden, indexes, cache, grid):
        stack = model.language_model.model
        layers = self.offload.iter_layers() if hasattr(self, "offload") else stack.layers
        for layer in layers:

            def forward_layer(value, current=layer):
                normalized = current.input_layernorm_mot_gen(value)
                attended = window_attention(
                    current.self_attn,
                    normalized,
                    indexes,
                    cache[current.self_attn.layer_idx],
                    grid,
                    self.compile,
                )
                value = value + attended
                return value + current.mlp_mot_gen(current.post_attention_layernorm_mot_gen(value))

            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                hidden = checkpoint(forward_layer, hidden, use_reentrant=False)
            else:
                hidden = forward_layer(hidden)
        return stack.norm_mot_gen(hidden)


class GenerationLayer(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, hidden, indexes, prefix, grid, mask=None):
        layer = self.layer
        normalized = layer.input_layernorm_mot_gen(hidden)
        attended = window_attention(
            layer.self_attn, normalized, indexes, prefix, grid, block_mask=mask
        )
        hidden = hidden + attended
        return hidden + layer.mlp_mot_gen(layer.post_attention_layernorm_mot_gen(hidden))


class FastSLR(SLR):
    def __init__(self, model):
        super().__init__()
        self.regions = nn.ModuleList(
            torch.compile(GenerationLayer(layer), fullgraph=True, dynamic=False)
            for layer in model.language_model.model.layers
        )

    def forward(self, model, hidden, indexes, cache, grid):
        with torch.cuda.device(hidden.device):
            mask = flex_mask(*grid, 16, str(hidden.device)) if max(grid) > 16 else None
            for index, region in enumerate(self.regions):
                hidden = region(hidden, indexes, cache[index], grid, mask)
        return model.language_model.model.norm_mot_gen(hidden)
