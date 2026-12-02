<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <img src="assets/logo.svg" alt="ScaleSR" height="64">
</picture>

<h1>Tiling-Free 4K Super-Resolution via<br>Scale-Aligned One-Step Pixel Diffusion</h1>

Jiangang Wang<sup>1</sup> &nbsp; [Wenqi Ren](https://scholar.google.com/citations?user=VwfgfR8AAAAJ)<sup>1</sup> &nbsp; [Yuning Cui](https://scholar.google.com/citations?user=nunTXdYAAAAJ)<sup>2</sup> &nbsp; [Shangquan Sun](https://scholar.google.com/citations?user=Sf1Jp-8AAAAJ)<sup>3</sup> &nbsp; [Xiaochun Cao](https://scholar.google.com/citations?user=PDgp6OkAAAAJ)<sup>1</sup>

<sup>1</sup>Sun Yat-sen University &nbsp; <sup>2</sup>Technical University of Munich &nbsp; <sup>3</sup>Nanyang Technological University

[![arXiv](https://img.shields.io/badge/arXiv-2612.01466-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.01466)
[![Project Page](https://img.shields.io/badge/Project-Page-4450d4?logo=googlechrome&logoColor=white)](https://w-jg.github.io/ScaleSR/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-ffd21e?logo=huggingface&logoColor=black)](https://huggingface.co/wangjg333/ScaleSR)
[![Test sets](https://img.shields.io/badge/Hugging%20Face-Test%20sets-ffd21e?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/wangjg333/ScaleSR-TestSets)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-Nodes-151a2d)](comfyui)
[![License](https://img.shields.io/badge/Code-Apache--2.0-2ea44f)](LICENSE)

**ScaleSR** is a one-step pixel diffusion transformer for real-world ×4 image super-resolution.

<p align="center">
<img src="assets/teaser.jpg" width="70%" alt="ScaleSR restores whole 4K images without tiling, faster than all baselines and with leading perceptual quality">
<br>
<sub>ScaleSR restores whole 4K images without tiling, faster than all baselines and with leading perceptual quality.</sub>
</p>

| SOTA quality | 3.8× faster | 5.3× faster | 8 GB for 4K |
| :---: | :---: | :---: | :---: |
| among 12 methods,<br>512 to 4K | than one-step<br>VOSR (FP16) at 4K | than overlap-blended<br>tiled inference | 24 GB for 10K,<br>layer offload |

🔍 [Zoom into whole 4K and 10K results on the project page](https://w-jg.github.io/ScaleSR/)

</div>

## ✨ Highlights

- **Tiling-free.** Restores a whole 4K image in a single forward pass, although fine-tuned only on 512×512 patches.
- **Fast.** At 4096×4096, **3.8× faster** than one-step VOSR (FP16) and **5.3× faster** than overlap-blended tiled inference
  of the same model.
- **SOTA quality.** Leading perceptual quality from 512×512 to 4K among 12 one-step and multi-step methods.
- **Beyond 4K.** A single 48 GB GPU suffices to restore a whole 10240×10240 image in a single forward pass: from 1024×1024
  to 10240×10240, the pixel count grows **100×**, while the peak memory grows only **2.2×**.
- **4K on an 8 GB GPU.** With `--offload`, a whole 4K image is restored on an **8 GB GPU**, with identical outputs and
  less than 1% extra runtime.
- **Easy to use.** A single command, plus a Python API, a local web UI and ComfyUI nodes.

<p align="center">
<img src="assets/efficiency.png" width="35%" alt="Runtime and peak GPU memory of whole-image inference against the output size">
<br>
<sub>Runtime (a) and peak GPU memory (b) of whole-image inference against the output size, on a single A100.</sub>
</p>

## 🧭 Overview

<p align="center">
<img src="assets/overview.jpg" width="70%" alt="Overview of ScaleSR">
<br>
<sub>Overview of ScaleSR: the pipeline (a), sliding-window attention (b), window-matched noise-scale conditioning (c) and Inter View Prediction Matching (d).</sub>
</p>

ScaleSR keeps every region of the image at the training scale inside a single forward pass. Scale Localized Restoration
(SLR) gives every token a sliding attention window of the training size (b) and computes the noise-scale condition of
the backbone from that window instead of the whole image (c). Inter View Prediction Matching (IVPM) trains on two
overlapping views with a consistency loss on their overlap (d), and Variable Euler Step (VES) adapts the output step
across frequency bands and positions. The quantitative results and visual comparisons are in the
[paper](https://arxiv.org/abs/2612.01466) and on the [project page](https://w-jg.github.io/ScaleSR/).

## 🚀 Getting Started

**Quick start.** Install ScaleSR, download ScaleSR-Full and restore the example image in `examples/` ×4 into
`results/` (the Petronas Towers, 333×512 to 1332×2048; this needs a GPU with 24 GB):

```bash
git clone https://github.com/W-JG/ScaleSR.git && cd ScaleSR
conda create -n scalesr python=3.10 -y && conda activate scalesr
pip install -r requirements.txt
bash scripts/download_weights.sh
bash scripts/run.sh
```

To restore your own images, change `--input` in `scripts/run.sh`. The steps below explain each command and its
alternatives; [4. Reproduce the paper](#4-reproduce-the-paper) scores ScaleSR on the test sets of the paper.

### 1. Install

You need Linux, an NVIDIA GPU with CUDA, Git, Conda, and a C/C++ compiler such as `gcc`, which PyTorch uses to compile
the attention kernels at first use. `requirements.txt` pins the versions used for the paper (PyTorch 2.11.0, CUDA 12.8).

```bash
git clone https://github.com/W-JG/ScaleSR.git
cd ScaleSR
conda create -n scalesr python=3.10 -y
conda activate scalesr
pip install -r requirements.txt
```

Everything in this README runs from the repository folder, so ScaleSR itself does not need to be installed. Only the
ComfyUI nodes need `pip install .`, because they run in the Python environment of ComfyUI (see
[comfyui/README.md](comfyui/README.md)). `pip install .` also adds a `scalesr` command, equivalent to
`python inference.py`, that works from any folder.

### 2. Download the weights

Both variants are folders of the Hugging Face repository [`wangjg333/ScaleSR`](https://huggingface.co/wangjg333/ScaleSR).
Choose one of them. They give the same outputs.

**A. ScaleSR-Full (recommended, about 16 GB).** Ready to use, no base model needed. `bash scripts/download_weights.sh`
runs this command.

```bash
hf download wangjg333/ScaleSR --include "ScaleSR-Full/*" --local-dir weights
```

**B. Base model + LoRA.** The ScaleSR LoRA (823 MB) on top of SenseNova-U1.5 (35 GB).

```bash
hf download wangjg333/ScaleSR --include "ScaleSR-LoRA/*" --local-dir weights
hf download sensenova/SenseNova-U1.5-8B-MoT --revision a2462cc1b549bace2c0896143bbbcbb3fa217c76 \
    --local-dir weights/SenseNova-U1.5-8B-MoT
```

### 3. Run

`bash scripts/run.sh` runs variant A with the settings of the paper; change `--input` and `--output` in it.
`bash scripts/run_advanced.sh` writes out every option at its default, each described at its top, so that any of
them can be changed in place.
On the command line:

```bash
# A. ScaleSR-Full
python inference.py --model weights/ScaleSR-Full --input path/to/images --output results

# B. Base model + LoRA
python inference.py --model weights/ScaleSR-LoRA --base-model weights/SenseNova-U1.5-8B-MoT \
    --input path/to/images --output results
```

`--input` is an image or a folder of images. Each result is saved as a PNG, upscaled ×4 by default; `--upscale` sets
another factor from 1 to 4. For a GPU with less than 24 GB, add `--offload` to variant A: the outputs do not change
(see [Speed and memory](#speed-and-memory)). The defaults are the settings of the paper: on an NVIDIA A100, the outputs
of both variants are bitwise identical to the results of the paper. All options are listed under [Options](#options).

In Python, from the repository folder:

```python
from PIL import Image
from scalesr import ScaleSR

pipe = ScaleSR.from_pretrained("weights/ScaleSR-Full")
# B: ScaleSR.from_pretrained("weights/ScaleSR-LoRA", base_model="weights/SenseNova-U1.5-8B-MoT")
pipe(Image.open("input.png").convert("RGB")).save("output.png")  # upscale=2 for ×2
```

### 4. Reproduce the paper

`bash scripts/reproduce_paper.sh` downloads the 2 test sets, restores them with ScaleSR-Full and computes the 12
metrics of the paper; it needs PyIQA, installed as below. The same steps one at a time:

**Test sets.** Syn4K-50 and SynMix-2K8K, the 2 paired benchmarks at 4K and beyond built for the paper, are on
[Hugging Face](https://huggingface.co/datasets/wangjg333/ScaleSR-TestSets), one zip per set:

```bash
hf download wangjg333/ScaleSR-TestSets Syn4K-50.zip --repo-type dataset --local-dir datasets
unzip datasets/Syn4K-50.zip -d datasets
python inference.py --model weights/ScaleSR-Full --input datasets/Syn4K-50/LQ --output results/Syn4K-50
```

**Metrics.** `scripts/evaluate.py` computes the 12 metrics of the paper with PyIQA 0.1.15.post2 on the whole 8-bit
output: PSNR and SSIM on the Y channel, A-FINE on the output and the ground truth cropped at the right and bottom to
multiples of 32 pixels, and the other metrics in their default settings. The last row of the CSV holds the mean over
the set. `-c requirements.txt` keeps the versions installed above; the metric models are downloaded on first use.

```bash
pip install pyiqa==0.1.15.post2 -c requirements.txt
python scripts/evaluate.py --sr results/Syn4K-50 --gt datasets/Syn4K-50/HQ --output results/Syn4K-50.csv
```

## ⚙️ Advanced Usage

### Options

`scripts/run_advanced.sh` lists every option below, each at its default. `python inference.py` takes these arguments,
and so does the `scalesr` command after `pip install .`. `ScaleSR.from_pretrained` takes `device`,
`offload`, `fast`, `compile` and `base_model`, and a pipeline call `pipe(image)` takes `color_fix` and `upscale`, the
equivalents of the options below.

| Argument | Default | Description |
| :------- | :------ | :---------- |
| `--input` | required | An image, or a folder of images (png, jpg, jpeg, webp, bmp; subfolders are not searched), processed in name order. |
| `--output` | required | Output folder. Each result is a PNG named after its input. |
| `--model` | `wangjg333/ScaleSR/ScaleSR-Full` | A ScaleSR-Full folder, a ScaleSR-LoRA folder or weight file, or `wangjg333/ScaleSR/ScaleSR-Full` or `wangjg333/ScaleSR/ScaleSR-LoRA`: that folder of the Hub repository is downloaded to the Hugging Face cache. |
| `--weights` | | A ScaleSR LoRA weight file or folder, for example one written by training. Requires `--base-model`; cannot be combined with `--model`. |
| `--base-model` | | SenseNova-U1.5-8B-MoT, as a folder or a Hub id. Required for variant B. |
| `--offload` | off | Keeps the transformer layers in CPU memory and moves them to the GPU one at a time. Same outputs, lower GPU memory; needs enough system RAM for the model. |
| `--fast` | off | Compiles the decoder layers for higher speed. Close to the default, not bitwise identical. |
| `--no-compile` | off | Runs without runtime compilation, so no compiler is needed. Close to the default, not bitwise identical. |
| `--upscale` | `4` | Upscaling factor from 1 to 4. The input is resized by this factor (Lanczos) and then restored, so `1` restores at the input size. |
| `--color-fix` | `adain` | `adain` matches the colour statistics of the output to the input; `none` disables it. |
| `--device` | `cuda:0` | Inference device. |

### Speed and memory

Measured with variant A on an idle NVIDIA A100 80GB PCIe in bf16, with the protocol of the paper: the time of one Python
call `pipe(image)` from the decoded input to the restored image in memory, median of 5 runs after warm-up;
the peak GPU memory from `nvidia-smi`, with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. The seconds that
`inference.py` prints per image cover the forward pass only; reading, colour correction and saving run in parallel threads.

| Mode | 1024×1024 | 4096×4096 | 10240×10240 | Memory at 4K / 10K | Output |
| :--- | :-------- | :-------- | :---------- | :----------------- | :----- |
| Default | 0.22 s | 3.11 s | 21.2 s | 19.1 / 35.9 GiB | Results of the paper |
| `--offload` | 0.85 s | 3.14 s | 21.5 s | 4.8 / 21.6 GiB | Same as the default |
| `--fast` | 0.15 s | 2.18 s | 15.7 s | 19.1 / 35.9 GiB | Nearly the same as the default |

- From these peaks, the default needs a 24 GB GPU for 4K and a 48 GB GPU for 10K; with `--offload`, an 8 GB GPU is
  enough for 4K and a 24 GB GPU for 10K. `--offload` needs enough system RAM to hold the model.
- `--offload` copies all layer weights (about 16 GB) to the GPU for every image, which takes about 0.8 s on PCIe 4.0.
  From about 3072×3072 upward, the copy is hidden behind the computation.
- With variant B, `--offload` still peaks at about 17 GiB while the model is loaded. Use variant A on small GPUs.
- `--fast` is about 1.4× faster from 4096×4096 upward. Its outputs are close to the default but not bitwise identical.
  The first call for each new output size is slower because it compiles. It needs the model resident on a CUDA GPU and
  cannot be combined with `--offload` or `--no-compile`.
- `--no-compile` is meant for systems that cannot compile. It is slower than the default at large output sizes.

### Compilation

By default, the windowed attention is compiled at run time, once for each output size, so the first
image of a size is slower than the following ones. The compiled kernels are cached on disk and reused by later runs;
`TORCHINDUCTOR_CACHE_DIR` sets the location.

### Input and output sizes

The input needs no particular size. Each output is upscaled by the upscaling factor, ×4 by default: its width and height
are those of the input times the factor, rounded to whole pixels.

### Converting variant B to variant A

`scripts/export_full.py` merges a ScaleSR weight file, the released one or one
written by training, into the base model. The output folder must be empty or not exist.

```bash
python scripts/export_full.py --base-model weights/SenseNova-U1.5-8B-MoT \
    --weights weights/ScaleSR-LoRA --output weights/ScaleSR-Full-export
```

## 🖥️ Web UI and ComfyUI

**Web UI.** A local page to upload an image, choose the upscaling factor (4 by default) and compare the result with the
input:

```bash
pip install gradio==6.0.2
python app.py
```

Open the address that it prints. The environment variables `SCALESR_MODEL` (default `weights/ScaleSR-Full`),
`SCALESR_BASE_MODEL` (for variant B), `SCALESR_DEVICE` and `SCALESR_MAX_OUTPUT_SIDE` (the longest output side, 4096
by default, at most 10240) configure it.

**ComfyUI.** The [`comfyui`](comfyui) folder holds a model loader and an upscaling node with an example workflow; see
[comfyui/README.md](comfyui/README.md) for the installation.

## 🏋️ Training

The training code and the configuration of the paper are included. Training runs on two GPUs, with about 47 GB per GPU
on two A100 80GB; the model of the paper is the EMA of the weights at step 5000. See [docs/TRAINING.md](docs/TRAINING.md).

```bash
bash scripts/prepare_training.sh   # base model and training images; DINOv3 weights are requested from Meta
bash scripts/train.sh
```

## 📖 Citation

```bibtex
@article{wang2026scalesr,
  title   = {ScaleSR: Tiling-Free 4K Super-Resolution via Scale-Aligned One-Step Pixel Diffusion},
  author  = {Wang, Jiangang and Ren, Wenqi and Cui, Yuning and Sun, Shangquan and Cao, Xiaochun},
  journal = {arXiv preprint arXiv:2612.01466},
  year    = {2026}
}
```

## 📜 License

- **Code**: [Apache License 2.0](LICENSE).
- **Weights**: CC BY-NC 4.0, for research and non-commercial use. The parts of ScaleSR-Full that come from the base model
  remain under its Apache-2.0 license; `ScaleSR-Full/NOTICE` lists the modifications.
- **Third-party code** keeps its own license: the SenseNova-U1.5 modeling code in `scalesr/third_party/sensenova_u1`
  (Apache-2.0, an unmodified copy of upstream revision `48bf8275478f2216d2e846f48bf7627bf56b1301`), the DINOv3 code in
  `scalesr/third_party/dinov3` (DINOv3 License), and the degradation code derived from BasicSR (Apache-2.0),
  Real-ESRGAN (BSD-3-Clause) and DiffJPEG (MIT). The loss networks used in training keep their weight licenses:
  DINOv3 License for DINOv3 ConvNeXt-Large and CC BY-NC 4.0 for ConvNeXtV2-H.
- **Example image** in `examples/`: the LQ image 2048_div8k_1444 of SynMix-2K8K (the Petronas Towers), under the
  terms of the [test sets](https://huggingface.co/datasets/wangjg333/ScaleSR-TestSets).

## 🙏 Acknowledgements and Contact

This project builds on [SenseNova-U1.5](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT),
[BasicSR](https://github.com/XPixelGroup/BasicSR), [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN),
[DiffJPEG](https://github.com/mlomnitz/DiffJPEG), [DINOv3](https://github.com/facebookresearch/dinov3),
[pytorch-image-models](https://github.com/huggingface/pytorch-image-models) and
[PEFT](https://github.com/huggingface/peft). We thank the authors for making their work available.

For questions, please open an issue or contact Jiangang Wang (wangjg33@mail2.sysu.edu.cn).
