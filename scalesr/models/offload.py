from contextlib import nullcontext

import torch
from torch import nn


def tensors(module):
    return dict(list(module.named_parameters()) + list(module.named_buffers()))


def assign(module, values):
    for name, value in values.items():
        path, _, key = name.rpartition(".")
        parent = module.get_submodule(path)
        if key in parent._parameters:
            parent._parameters[key] = nn.Parameter(value, requires_grad=False)
        else:
            parent._buffers[key] = value


class LayerOffload:
    def __init__(self, layers, device):
        self.layers = layers
        self.device = torch.device(device)
        self.stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self.host = []
        self.slots = [None, None]
        self.reusable = [None, None]
        for layer in layers:
            values = {}
            for name, value in tensors(layer).items():
                value = value.detach().cpu()
                values[name] = value.pin_memory() if self.stream is not None else value
            self.host.append(values)
            assign(layer, values)
        if self.stream is not None:
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()

    def prefetch(self, index):
        slot = index % 2
        context = torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()
        with context:
            if self.reusable[slot] is not None:
                self.stream.wait_event(self.reusable[slot])
            if self.slots[slot] is None:
                self.slots[slot] = {
                    name: torch.empty_like(value, device=self.device)
                    for name, value in self.host[index].items()
                }
            values = self.slots[slot]
            for name, value in self.host[index].items():
                values[name].copy_(value, non_blocking=self.stream is not None)
            assign(self.layers[index], values)
            return self.stream.record_event() if self.stream is not None else None

    def release(self, index):
        if self.stream is not None:
            self.reusable[index % 2] = torch.cuda.current_stream(self.device).record_event()
        assign(self.layers[index], self.host[index])

    def iter_layers(self):
        active = set()
        try:
            ready = self.prefetch(0)
            active.add(0)
            for index, layer in enumerate(self.layers):
                if ready is not None:
                    torch.cuda.current_stream(self.device).wait_event(ready)
                if index + 1 < len(self.layers):
                    ready = self.prefetch(index + 1)
                    active.add(index + 1)
                yield layer
                self.release(index)
                active.remove(index)
        finally:
            if self.stream is not None:
                self.stream.synchronize()
            for index in active:
                self.release(index)
