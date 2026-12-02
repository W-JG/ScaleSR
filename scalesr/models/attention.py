from functools import lru_cache

import torch


def expand_kv(value, heads):
    return value.repeat_interleave(heads // value.shape[1], dim=1)


def dense_partition(query, key, value, *, scale=None, mask=None):
    with torch.autocast(query.device.type, enabled=False):
        logits = query.float() @ expand_kv(key, query.shape[1]).float().transpose(-1, -2)
        logits = logits * (query.shape[-1] ** -0.5 if scale is None else scale)
        if mask is not None:
            logits = logits.masked_fill(~mask, -torch.inf)
        visible = torch.isfinite(logits).any(-1)
        safe = torch.where(visible[..., None], logits, torch.zeros_like(logits))
        normalizer = safe.logsumexp(-1)
        probabilities = (safe - normalizer[..., None]).exp() * visible[..., None]
        output = probabilities @ expand_kv(value, query.shape[1]).float()
        return output, normalizer.masked_fill(~visible, -torch.inf)


def merge_partitions(parts):
    logs = torch.stack([lse for _, lse in parts], -1)
    weights = logs.softmax(-1)
    return sum(output * weights[..., i, None] for (i, (output, _)) in enumerate(parts))


def text_partition(query, key, value, *, scale=None, chunk_size=4096):
    if torch.is_grad_enabled() or query.shape[-2] <= chunk_size:
        return dense_partition(query, key, value, scale=scale)
    parts = []
    for chunk in query.split(chunk_size, dim=-2):
        count = chunk.shape[-2]
        padded = (
            torch.nn.functional.pad(chunk, (0, 0, 0, chunk_size - count))
            if count < chunk_size
            else chunk
        )
        output, lse = dense_partition(padded, key, value, scale=scale)
        parts.append((output[..., :count, :], lse[..., :count]))
    return torch.cat([part[0] for part in parts], -2), torch.cat([part[1] for part in parts], -1)


def window_mask(height, width, side, device=None):
    indexes = torch.arange(height * width, device=device)
    top = (indexes // width - side // 2).clamp(0, max(0, height - side))
    left = (indexes % width - side // 2).clamp(0, max(0, width - side))
    return (
        (indexes[None] // width >= top[:, None])
        & (indexes[None] // width < top[:, None] + min(side, height))
        & (indexes[None] % width >= left[:, None])
        & (indexes[None] % width < left[:, None] + min(side, width))
    )


@lru_cache(maxsize=16)
def flex_mask(height, width, side, device):
    from torch.nn.attention.flex_attention import create_block_mask

    def visible(batch, head, query, key):
        top = (query // width - side // 2).clamp(0, max(0, height - side))
        left = (query % width - side // 2).clamp(0, max(0, width - side))
        return (
            (key // width >= top)
            & (key // width < top + min(side, height))
            & (key % width >= left)
            & (key % width < left + min(side, width))
        )

    return create_block_mask(
        visible, 1, 1, height * width, height * width, device=device, _compile=True
    )


@lru_cache(maxsize=1)
def _compiled_flex():
    from torch.nn.attention.flex_attention import flex_attention

    return torch.compile(flex_attention, dynamic=False, fullgraph=True)


DENSE_BUDGET = 1 << 27


def windowed_partition(query, key, value, grid, side, *, scale):
    height, width = grid
    span = min(side, height)
    per_row = query.shape[0] * query.shape[1] * width * width
    rows = 1
    while rows < height and (rows + 1) * (rows + 1 + span) * per_row <= DENSE_BUDGET:
        rows += 1
    device = query.device
    columns = torch.arange(width, device=device)
    left = (columns - side // 2).clamp(0, max(0, width - side))
    column_mask = (columns[None] >= left[:, None]) & (columns[None] < left[:, None] + min(side, width))
    outputs, normalizers = [], []
    for first in range(0, height, rows):
        last = min(first + rows, height)
        top = (torch.arange(first, last, device=device) - side // 2).clamp(0, max(0, height - side))
        start = min(max(first - side // 2, 0), max(0, height - side))
        stop = min(max(last - 1 - side // 2, 0), max(0, height - side)) + span
        key_rows = torch.arange(start, stop, device=device)
        row_mask = (key_rows[None] >= top[:, None]) & (key_rows[None] < top[:, None] + span)
        mask = (row_mask[:, None, :, None] & column_mask[None, :, None, :]).reshape(
            (last - first) * width, (stop - start) * width
        )
        output, normalizer = dense_partition(
            query[..., first * width : last * width, :],
            key[..., start * width : stop * width, :],
            value[..., start * width : stop * width, :],
            scale=scale,
            mask=mask,
        )
        outputs.append(output)
        normalizers.append(normalizer)
    return torch.cat(outputs, -2), torch.cat(normalizers, -1)


def local_partition(query, key, value, grid, side, *, scale, use_flex=False, block_mask=None):
    if use_flex:
        from torch.nn.attention.flex_attention import flex_attention

        operation = _compiled_flex() if block_mask is None else flex_attention
        return operation(
            query,
            expand_kv(key, query.shape[1]),
            expand_kv(value, query.shape[1]),
            block_mask=flex_mask(*grid, side, str(query.device))
            if block_mask is None
            else block_mask,
            scale=scale,
            return_lse=True,
        )
    return windowed_partition(query, key, value, grid, side, scale=scale)
