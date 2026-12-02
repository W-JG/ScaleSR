# ScaleSR nodes for ComfyUI

Two nodes that restore a whole image with ScaleSR inside a ComfyUI workflow, ×4 by default, in a single forward pass and
without tiling. They run locally in your ComfyUI.

## Installation

Run these commands with the Python environment of your ComfyUI, which needs a CUDA build of PyTorch 2.11 or newer.
The nodes run inside that environment, so ScaleSR has to be installed there as a package with `pip install ./ScaleSR`:
this is the only use of ScaleSR that needs it. It adds ScaleSR and its libraries without replacing the installed
PyTorch.

```bash
git clone https://github.com/W-JG/ScaleSR.git
pip install ./ScaleSR
ln -s "$(pwd)/ScaleSR/comfyui" /path/to/ComfyUI/custom_nodes/ScaleSR
```

Restart ComfyUI. Instead of the link, you can also copy the `comfyui` folder to `ComfyUI/custom_nodes/ScaleSR`.

## Usage

Load `example_workflows/scalesr_x4.json` in ComfyUI, choose an input image and queue the workflow.

| Node | Inputs | Output |
| :--- | :----- | :----- |
| ScaleSR Model Loader | variant (Full, or LoRA + base); device (cuda); offload | ScaleSR model |
| ScaleSR Upscale | model; IMAGE; colour correction (adain by default, or none); upscale (1 to 4, default 4) | IMAGE upscaled by `upscale` |

- On first use, the loader downloads the weights of this release into `ComfyUI/models/scalesr/` and reuses them
  afterwards. The Full variant needs no base model; LoRA + base also downloads SenseNova-U1.5.
- Other models held by ComfyUI are unloaded before ScaleSR is loaded. Use one loader per workflow.
- `offload` keeps the layers in CPU memory: the same outputs with far less GPU memory, for example 4K on an 8 GB GPU
  with the Full variant. GPU memory and speed are listed under [Speed and memory](../README.md#speed-and-memory) in the main README.
- The first image of each output size is slow: the attention is compiled for that size, which can take several minutes,
  and the result is cached on disk. Later images of the same size take seconds.
- Each image of a batch is restored separately. Images are converted to 8-bit RGB, as in the command line, so the
  outputs equal those of `python inference.py`.
