# π⁴ Geometry Training

[Training guide](docs/training.md) · [Pi4 weights](https://huggingface.co/yyfz233/Pi4) · [Inference and demos on `main`](https://github.com/yyfz/Pi4/tree/main)

Train Pi4's geometry model on calibrated RGB-D images with [`train.py`](train.py).
Start with **one TartanAir trajectory** to fine-tune the released model on a single GPU.

| Recipe | Starting weights | What you train |
| --- | --- | --- |
| [Supervised fine-tuning (SFT)](configs/posttrain.yaml) | Pi4 | Geometry and camera poses, with optional depth refinement and metric scale |
| [Pretraining](configs/pretrain.yaml) | DINOv3 ViT-L/16 | Coarse geometry, camera poses, and patch matching |
| [LoopMap-style post-training](configs/loopmap.yaml) | Frozen Pi4 | A fusion layer and attention LoRA for repeated decoder passes |

The 1,000-step recipes are designed for experimentation. They cover geometry
and leave out training for motion, tracking, masks, and confidence.

## Quickstart

### 1. Install

Use a fresh Python 3.11 environment on Linux with a BF16-capable NVIDIA GPU
and a CUDA 12.6-compatible driver. [GPU memory use](docs/training.md#resource-examples)
depends on the sampled resolution and view count.

```bash
git clone --branch training https://github.com/yyfz/Pi4.git
cd Pi4
python -m pip install 'torch==2.12.1+cu126' --find-links https://download.pytorch.org/whl/cu126/torch/
python -m pip install -e '.[train,refiner]'
```

Only the depth refiner needs FlexGEMM. For pretraining, LoopMap, or SFT with
`--no-refiner`, use `python -m pip install -e '.[train]'` for the last step.

### 2. Prepare one TartanAir trajectory

Download `image_left.zip` and `depth_left.zip` from
[TartanAir V1, abandonedfactory/Easy](https://huggingface.co/datasets/theairlabcmu/tartanair/tree/main/abandonedfactory/Easy).
Extract `P000` from both archives and keep `pose_left.txt`. The
[scene graph](training/graphs/abandonedfactory/Easy/P000.npz) is already included.

```text
data/tartanair/abandonedfactory/Easy/P000/
  image_left/000000_left.png
  depth_left/000000_left_depth.npy
  pose_left.txt
```

### 3. Fine-tune Pi4 for five steps

```bash
python train.py --config configs/posttrain.yaml --dataset tartanair --data-root data --steps 5 --output outputs/first
```

The trainer loads the public Pi4 weights and saves the checkpoint to
`outputs/first/step-000005/`. The `--dataset tartanair` flag selects one data
source without editing the YAML. To run the full 1,000-step recipe on this
trajectory, omit `--steps 5` and choose a new output directory.

## LoopMap-style pose fine-tuning

This [example](docs/training.md#loopmap-style-post-training) uses the same
TartanAir trajectory. Each clip contains 96 ordered frames. Pi4 encodes the
clip once and runs the geometry decoder several times before predicting camera poses.

Pi4's base weights stay frozen. The [adapter](pi4/models/loopmap.py) trains
a full `Linear(2048, 1024)` fusion layer and independent rank-64 LoRA updates
for Q, K, V, and O in the two shared attention blocks.

```bash
python train.py --config configs/loopmap.yaml --data-root data --steps 4 --output outputs/loopmap-test
```

The four updates use 2, 3, 4, and 4 outer passes. The trainer saves the adapter
to `outputs/loopmap-test/step-000004/loopmap.safetensors`. Load it with the same
base Pi4 weights.

## Training guide

- [Pretrain from DINOv3 with multiple GPUs](docs/training.md#run-the-recipes)
- [Add BlendedMVS](docs/training.md#add-blendedmvs) or [bring your own dataset](docs/training.md#add-a-dataset)
- [Adjust the image budget, resolution, and view count](docs/training.md#batch-size-resolution-and-views)
- [Resume a run or switch training stages](docs/training.md#save-resume-and-switch-stages)

[Code license](LICENSE) · [Model license](LICENSE_MODEL) · [Third-party notices](NOTICE)
