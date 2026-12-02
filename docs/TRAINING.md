# Training ScaleSR

`configs/scalesr_train.yaml` is the configuration of the paper model. Training uses the first two visible GPUs (select
them with `CUDA_VISIBLE_DEVICES`) and needs about 47 GB per GPU on two NVIDIA A100 80GB. The environment of the [installation](../README.md#1-install) includes the
training dependencies. All commands below run from the root of the repository.

`bash scripts/prepare_training.sh` runs the downloads of sections 1 and 2 and reports whether the DINOv3 weights are in
place; `bash scripts/train.sh` then trains (section 4). The sections below explain each step.

## 1. Base model and data

Download the base model, as for variant B in the [README](../README.md#2-download-the-weights):

```bash
hf download sensenova/SenseNova-U1.5-8B-MoT --revision a2462cc1b549bace2c0896143bbbcbb3fa217c76 \
    --local-dir weights/SenseNova-U1.5-8B-MoT
```

ScaleSR is trained on HFAID from [RAP-SR](https://arxiv.org/abs/2412.07149) (Apache-2.0). Download and unpack it
(about 8 GB):

```bash
hf download wangjg333/Rap-SR HFAID.zip --repo-type dataset --local-dir data
python -m zipfile -e data/HFAID.zip data
```

The high-quality images are then in `data/HFAID/image`, the default `paths.train_data`. The low-quality inputs are
synthesized during training with the Real-ESRGAN second-order degradation pipeline, whose parameters are in
`configs/degradation.yaml`.

## 2. Loss networks

- **ConvNeXtV2-H**: timm downloads
  [`convnextv2_huge.fcmae_ft_in22k_in1k_512`](https://huggingface.co/timm/convnextv2_huge.fcmae_ft_in22k_in1k_512)
  automatically when `paths.convnextv2_weights` is `null`. To use a local copy, set the key to its path. The weights
  are licensed under CC BY-NC 4.0.
- **DINOv3 ConvNeXt-Large**: the weights are distributed by Meta under the DINOv3 License. Request access on the
  [DINOv3 download page](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) and download
  `dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth` from the link you receive to `weights/`, the default
  `paths.dinov3_weights`. The page is not available in every region.

## 3. Paths

The `paths` section of `configs/scalesr_train.yaml` has these defaults. Edit them, or override them on the command
line.

```yaml
paths:
  base_model: weights/SenseNova-U1.5-8B-MoT
  train_data: data/HFAID/image
  convnextv2_weights: null
  dinov3_weights: weights/dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth
  output_dir: results/scalesr
```

## 4. Train

```bash
bash scripts/train.sh
```

The script starts `train.py` on two GPUs with `accelerate launch` in bf16, with the settings of the paper: batch size 1
per GPU, gradient accumulation 4, 5000 steps. The model of the paper is the EMA of the weights at step 5000. Override
configuration values with `key=value` arguments:

```bash
bash scripts/train.sh paths.train_data=/path/to/HFAID/image paths.output_dir=results/my_run
```

The two processes communicate on port 29500; set another with `MASTER_PORT`, for example
`MASTER_PORT=29600 bash scripts/train.sh`. Without `--resume`, training stops if the output folder already holds a run.

To continue an interrupted run from the latest saved state in `paths.output_dir`:

```bash
bash scripts/train.sh --resume
```

Resuming restores the model, the optimizers, the schedulers, the EMA and the step counter, and restarts the data
stream. Resume with the same number of processes as the
original run.

## 5. Outputs

```
<output_dir>/
  train.log
  state/step-XXXX/                     resumable training state, saved every train.save_every steps (500)
  weights/ema-step-XXXX.safetensors    EMA weights, loadable for inference
```

The model of the paper is the EMA at step 5000. Run it with the base model:

```bash
python inference.py --weights results/scalesr/weights/ema-step-5000.safetensors \
    --base-model weights/SenseNova-U1.5-8B-MoT \
    --input path/to/images --output results/images
```

It can also be converted to variant A with `scripts/export_full.py` (see
[Converting variant B to variant A](../README.md#converting-variant-b-to-variant-a) in the README).

## Reproducibility

Training on GPUs is not bitwise reproducible from run to run, because some CUDA backward kernels are
non-deterministic.
