# Geometry training

Start with [post-training](../configs/posttrain.yaml) to fine-tune the
[public Pi4 weights](https://huggingface.co/yyfz233/Pi4). Use
[pretraining](../configs/pretrain.yaml) to initialize from DINOv3 and train the
coarse point and camera heads. Both recipes use the same differentiable
[Pi4Geometry](../pi4/models/geometry.py) model and [training loop](../train.py).

For a worked SFT example, try [LoopMap-style post-training](#loopmap-style-post-training)
on a single TartanAir trajectory.

These small recipes demonstrate supervised geometry training on calibrated
RGB-D data. The example data mix and 1,000-step schedules are intended for
experimentation. They do not reproduce the full training corpus or paper scores.
Motion, tracking, masks and confidence are outside the scope of this trainer.

## Install

Run from the repository root in a Python 3.11 environment with a BF16-capable
CUDA GPU. For the tested CUDA 12.6 setup, install PyTorch and the training extras.

```bash
python -m pip install 'torch==2.12.1+cu126' --find-links https://download.pytorch.org/whl/cu126/torch/
python -m pip install -e '.[train,refiner]'
```

For pretraining or SFT with `--no-refiner`, use `python -m pip install -e '.[train]'`
in the second step. Only the depth refiner requires FlexGEMM. If you already
installed [the inference environment](inference.md#install), just add the
`train` extra. Check the loss functions and the sampler on CPU with
`python -m unittest discover -s tests -v`.

## Prepare a first run

The shortest path uses **one TartanAir trajectory**. Download
`image_left.zip` and `depth_left.zip` from the
[official TartanAir V1 abandonedfactory/Easy folder](https://huggingface.co/datasets/theairlabcmu/tartanair/tree/main/abandonedfactory/Easy).
Extract the same `P000` trajectory from both archives under the same root.
Keep the original filenames and `pose_left.txt`.

```text
data/tartanair/abandonedfactory/Easy/P000/
  image_left/000000_left.png
  depth_left/000000_left_depth.npy
  pose_left.txt
```

Run five supervised fine-tuning (SFT) updates with the released Pi4 weights.
The `--dataset` flag selects one source from the YAML. This command only
needs TartanAir and writes its final checkpoint to `outputs/first/step-000005`.

```bash
python train.py --config configs/posttrain.yaml --dataset tartanair --data-root data --steps 5 --output outputs/first
```

Use `--no-refiner` if you installed only the `train` extra. To run the full
schedule on this trajectory, omit `--steps 5` and choose a new output directory.

A [scene graph](../training/graphs/abandonedfactory/Easy/P000.npz) is included
for all 2,176 frames of this trajectory. The sampler starts with a random frame
and adds distinct views connected to the selected set. Each edge has a score
estimated from bidirectional depth consistency. The standard geometry recipes
use graphs only to select views. After resizing and cropping, the loss uses
fresh projections and visibility masks.

For other trajectories, build graphs separately and set `graphs` and
`trajectory` in the YAML to match. The script reads the original depth maps
and poses without writing to the dataset. Omit `--trajectory` to process all
trajectories under the root. Rebuild the graph if the frame IDs change.

```bash
python -m training.data.scene_graph data/tartanair --trajectory 'abandonedfactory/Easy/P*' --output outputs/graphs
```

### Add BlendedMVS

The standard pretraining and post-training recipes sample both datasets
with equal probability when you omit `--dataset`. For the
[low-resolution BlendedMVS release](https://github.com/YoYo000/BlendedMVS/releases/tag/v1.0.0),
place `BlendedMVS.z01` through `.z15` and `BlendedMVS.zip` together and
extract from the ZIP using a split-archive reader. Point `root` at the
directory containing the scene IDs. For example, the default paths look like this.

```text
data/blendedmvs/5c1f33f1d33e1f2e4aa6dda4/
  blended_images/00000000.jpg
  rendered_depth_maps/00000000.pfm
  cams/00000000_cam.txt
  cams/pair.txt
```

The [reader](../training/data/blendedmvs.py) discovers scenes through
`cams/pair.txt` and excludes seven validation scenes. It reads the original
unmasked JPGs, PFM depth maps and camera files. A [graph for the 324 views
above](../training/graphs/5c1f33f1d33e1f2e4aa6dda4.npz) is included.
If your root contains more scenes, build a graph for each and set
`datasets.blendedmvs.graphs` to the output directory.

```bash
python -m training.data.scene_graph data/blendedmvs --dataset blendedmvs --output outputs/graphs
```

Both graph builders compare all pairs of depth maps downsampled to a long
side of 64 pixels. Projected coordinates use pixel centers at (x + 0.5, y + 0.5).
The builders use CUDA when available. Pass `--device cpu` for CPU
processing. Rebuild graphs after changing frames, depth maps or cameras.

Paths in dataset `root` fields are absolute or relative to `--data-root`.
Graph paths are relative to the working directory unless absolute. Follow
the respective dataset terms when obtaining and using data.

## Run the recipes

With both sources in place, use the supplied YAMLs directly. To load a local
checkpoint, pass a safetensors file or a directory containing `model.safetensors`
with `--init`. By default the trainer resolves the model ID in the YAML.

```bash
# Fine-tune the geometry backbone, cameras, points, refiner and metric head
python train.py --config configs/posttrain.yaml --data-root data

# Fine-tune just the coarse geometry model
python train.py --config configs/posttrain.yaml --data-root data --no-refiner --no-metric --output outputs/coarse

# Pretrain from a local Hugging Face DINOv3 ViT-L/16 checkpoint
torchrun --standalone --nproc_per_node=2 train.py --config configs/pretrain.yaml --data-root data --init ./dinov3.safetensors
```

For pretraining, obtain access to
[DINOv3 ViT-L/16](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
and use its Hugging Face `model.safetensors` file. All 24 blocks contribute
to decoder initialization. The encoder keeps 18 blocks and projects features
from blocks 11 and 17, counting from zero. During training, ranks share a
random loop count between 8 and 16. Evaluation uses 16 loops.

Both stages train a patch matching head on multi-view batches. Pretraining
initializes it from scratch. Post-training loads `matching.safetensors` next
to a local `--init` checkpoint when available. Otherwise it uses the
[bundled Pi4 matching weights](../training/matching.safetensors) (8 MiB).
`--heads-from` only supplies the optional refiner and metric head.

The refiner and metric head can be enabled independently. Both use the
TartanAir samples in this example. BlendedMVS contributes coarse geometry
supervision. For SFT on BlendedMVS alone, pass
`--dataset blendedmvs --no-refiner --no-metric`.
When a rank has no eligible samples it still participates in distributed
normalization. When all ranks lack labels for a head, that head skips the
optimizer update.

### Batch size, resolution and views

The [batch sampler](../training/data/batches.py) draws one view count K per
update across all ranks. Each GPU uses an independent random stream to
draw a resolution, so long sequences can also use large buckets on a
single GPU. Each GPU loads
`floor(max_img_per_gpu / K)` sequences. The log reports the first rank's
`batch_views_hw` as (sequences, views per sequence, height, width).
For example, at K = 4, post-training uses 16 sequences per GPU.

| Recipe | Images per GPU, at most | View count per sequence |
| --- | ---: | --- |
| Pretraining | 24 | Uniform from 2 through 24 |
| Post-training | 64 | 4% single view, 83% uniform from 2 through 24, 6% at 32, 4% at 48, 3% at 64 |

Both recipes use the following fixed buckets. Each orientation in a row
receives the listed probability. YAML sizes are **width × height**.

| Resolution | Probability per orientation |
| --- | ---: |
| 512 × 512 | 11% |
| 384 × 512 or 512 × 384 | 11% |
| 448 × 512 or 512 × 448 | 11% |
| 288 × 512 or 512 × 288 | 17.5% |
| 224 × 512 or 512 × 224 | 3.5% |
| 160 × 512 or 512 × 160 | 1.5% |

The [view sampler](../training/data/view_sampling.py) picks distinct frames
from a scene with enough valid views. It first builds a chain or cycle of
views with medium or wide baselines, then adds nearby support views.
Post-training also requests low-overlap chains (30%), small-baseline
neighbors (10%) and tight clusters around one anchor (5% for eligible
4–32 view sequences). When a request cannot be met, the sampler tries the
ordinary policy and finally a connected tree.

Single-view batches use the original depth and intrinsics. They train local
points, PGM and rays, plus metric and refinement terms where available.
The camera head and cross-view losses are skipped.

To reduce memory, adjust the image budget and view counts together. For
example, replace these two fields in a copy of the post-training YAML to cap
each GPU at 16 images while keeping all resolution buckets.

```yaml
max_img_per_gpu: 16
image_num_sampling:
  singleton_probability: 0.04
  short_range: [2, 16]
  short_probability: 0.96
```

### Losses

The [loss implementation](../training/losses.py) fits a scale per sequence
using weighted L1 alignment. Each refinement round gets its own fit.
PGM compares depth-normalized point gradients away from depth discontinuities.

| Objective | Pretraining | Post-training |
| --- | --- | --- |
| Local points and PGM | 1.5 × (point L1 + 0.5 × PGM) | Same |
| Relative points | 1.5 × L1 on visible matches | 1.5 × L1 with independently sampled reference frames |
| Relative cameras | 0.15 × (rotation + 100 × Huber with δ = 0.1) | 0.15 × (rotation + 4 × translation L1) |
| Patch matching | 0.05 × NLL | Same |
| Cross-view point consistency and relative PGM | Off | 0.25 × consistency + 0.75 × relative PGM |
| Dense camera rays | Off | 0.1 × L1 at every step |
| Metric scale | Off | 0.1 × squared error in log1p space |
| Refined geometry | Off | Mean point objective across three rounds |

Matching is supervised once on the coarse features. To select directed
pairs, the trainer projects one pixel near each source patch center and
checks the corresponding full-resolution target point. If no sampled pair in
a sequence passes the coarse overlap check, the loss uses the dense
visibility mask for all sampled pairs in that sequence. Other sequences
in the batch keep their own masks.

The public Pi4 checkpoint uses a fused metric output layer. Metric targets
come from the detached coarse alignment.
Refinement detaches the input coordinates at each round. Its conditioning
features, reconstruction rays and camera poses receive gradients.

### Optimizer

AdamW uses a cosine OneCycleLR schedule with β₁ cycling between 0.85 and
0.95 and β₂ fixed at 0.999. Weight decay is 0.05, excluding biases,
one-dimensional parameters and LayerScale vectors. The YAML learning rates
are peak values. `encoder_lr` applies to the DINOv3 backbone. Its output
projection and the geometry heads use `lr`. The refiner and its feature
projector use `refiner_lr` capped at `lr`.

Pretraining warms up for 2.5% of the schedule from 1/1,000 of the peak
and ends at 1/100,000 of the peak. Runs of 40 steps or fewer skip warmup.
Post-training starts with cosine decay and ends at 1% of the peak.
`--steps` sets the length of the entire schedule.

### Save, resume and switch stages

Each completed save creates a `step-XXXXXX` directory. If a save is
interrupted, resume from the last complete step. Leftover `.partial`
directories do not block retries. Keep all three files together.

- `model.safetensors` contains the active geometry modules for inference.
- `matching.safetensors` stores the matching head and its temperature.
- `training.pt` stores the optimizer, scheduler, step, recipe and per-rank random states.

Use the same dataset order, recipe, command-line switches (including
`--dataset` if used) and world size. Sample indices are deterministic across data loader workers.
CUDA reductions can still vary slightly between runs.

```bash
python train.py --config configs/posttrain.yaml --data-root data --resume outputs/posttrain/step-000500
```

For a new stage, `--init` loads weights and starts a fresh optimizer. With
a coarse pretraining export, either disable both optional heads or give
their initialization source explicitly.

```bash
python train.py --config configs/posttrain.yaml --data-root data --init outputs/pretrain/step-001000 --heads-from yyfz233/Pi4 --output outputs/adapt
```

Load the exported geometry weights directly for inference. The model detects
the available heads. With no refiner, `local_points` contains the coarse result.
Use `metric_scale` only when the metric head is present.

```python
import torch
from pi4 import Pi4Geometry

model = Pi4Geometry.from_pretrained("outputs/first/step-000005").cuda()
images = torch.rand(1, 4, 3, 288, 512, device="cuda")  # Replace with RGB in [0, 1]
with torch.inference_mode():
    out = model(images)
print(out["local_points"].shape, out["camera_poses"].shape)
```

## LoopMap-style post-training

Can Pi4 use more computation at inference to refine a long camera trajectory?
This [SFT example](../configs/loopmap.yaml) takes inspiration from
[LoopMap](https://github.com/facebookresearch/loopmap). It uses Pi4 weights
and a fixed number of outer passes. No LoopMap weights or code are required.

Install `.[train]` and prepare [TartanAir P000](#prepare-a-first-run).
The YAML already selects this trajectory. Try four updates to exercise
the full schedule, then run the 1,000-step example in a separate directory.

```bash
python train.py --config configs/loopmap.yaml --data-root data --steps 4 --output outputs/loopmap-test
python train.py --config configs/loopmap.yaml --data-root data
```

Each GPU samples an ordered clip of 96 frames at 256 × 192 with a stride
from 1 to 4 among valid frames. With deterministic algorithms enabled,
the four-update test peaked at 5.80 GiB of PyTorch allocations on one A800.
To use shorter clips, change both
`short_range` and `max_img_per_gpu`, for example to `[32, 32]` and `32`.

The encoder runs once. Each outer pass runs Pi4's 16 shared frame/global
steps. From the second pass on, the input is the original tokens plus a
learned linear projection of the original and previous tokens concatenated
along the feature dimension. Readout and prediction run once at the end.
Only the last fusion and pass receive gradients.

The [adapter](../pi4/models/loopmap.py) trains the full fusion projection,
a single `Linear(2048, 1024)` with zero-initialized weights and bias
(2,098,176 parameters). Only Q, K, V and the output projection in the
two shared attention blocks use LoRA (1,048,576 parameters). Each has
independent rank-64 factors with α = 128 and a zero-initialized up projection.
Pi4 stays frozen in evaluation mode. The trainer cycles
through 2, 3, 4, 4 outer passes and uses the post-training optimizer with
a peak learning rate of 0.0001.

The [pose loss](../training/loopmap.py) gives half the weight to all distinct
frame pairs and half to pairs with graph overlap ≥ 0.25. When none qualify,
all pairs share the weight equally. It compares relative rotations and
RMS-normalized translations. A 0.1-weighted term compares camera spread
relative to median depth, with gradients stopped through predicted depth.
This example skips the standard geometry losses and optional heads.

Each save contains `loopmap.safetensors` (12 MiB) and `training.pt`. Use the same
base Pi4 weights for training, resume and inference. If you passed a local
`--init`, repeat it when resuming.

```bash
python train.py --config configs/loopmap.yaml --data-root data --resume outputs/loopmap/step-000500
```

Try different pass counts on the same images. For the four-update test,
use `outputs/loopmap-test/step-000004/loopmap.safetensors` instead.

```python
import torch
from pi4 import Pi4Geometry
from pi4.io import load_images

frames, _ = load_images(
    "data/tartanair/abandonedfactory/Easy/P000/image_left",
    max_size=256, max_frames=96, stride=2,
)
images = torch.from_numpy(frames).permute(0, 3, 1, 2)[None].cuda().float() / 255
model = Pi4Geometry.from_pretrained("yyfz233/Pi4", refiner=False, metric=False).cuda()
model.enable_loopmap("outputs/loopmap/step-001000/loopmap.safetensors")
with torch.inference_mode():
    for k in (1, 2, 4):
        poses = model(images, outer_steps=k)["camera_poses"]
        print(k, poses.shape)
```

One pass still applies the learned LoRA updates. For the original Pi4
baseline, run the model before calling `enable_loopmap`. Use held-out
trajectories to check whether extra passes improve pose accuracy.

## Add a dataset

Set `capacity` to the largest number of available views in one scene.
Implement `sample(views, rng, stage)` like [TartanAir](../training/data/tartanair.py).
Yield `(image_path, depth_z, K, c2w)` for each view of one scene. Use float32
arrays, camera-Z depth, OpenCV camera-to-world poses and pixel centers at
`(x + 0.5, y + 0.5)`. Set invalid depths to zero. Set `has_metric` for
reliable metric units and `supervise_refiner` for accurate dense depth.
Register the reader in `dataset()` in [train.py](../train.py) and add its
root and sampling weight to the YAML.

[MixedDataset](../training/data/mixed.py) crops around the principal point,
jitters the field of view, resizes and center crops to the requested bucket.
It adjusts intrinsics, applies per-view color jitter, JPEG compression and
resize blur, and returns RGB in [0, 1]. The model handles normalization.
Use image dimensions divisible by 16.

## Resource examples

These are peak PyTorch allocations for individual optimizer updates on one
A800 80 GB with PyTorch 2.12.1+cu126, TartanAir, 16 loops, BF16 backbone,
activation checkpointing and AdamW. Post-training includes both optional
heads on every frame.

| Recipe | Sequences × views | Width × height | Peak allocated |
| --- | ---: | ---: | ---: |
| Pretraining | 1 × 24 | 512 × 512 | 10.5 GiB |
| Post-training | 64 × 1 | 512 × 160 | 12.0 GiB |
| Post-training | 16 × 4 | 512 × 384 | 36.6 GiB |
| Post-training | 1 × 64 | 512 × 512 | 47.8 GiB |

Allow additional memory for the CUDA runtime, distributed training and
variation in sparse depth features. Actual memory depends on the sampled batch.
