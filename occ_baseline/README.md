# Occupancy WAM baseline

This implementation replaces semantic Gaussian perception and compression with
a FlashOCC-based frontend and a framewise VAE adapted from DOME. It uses the
same WorldDiT–ActionDiT model, one-way MoT attention, flow matching, and W1/A2
sampler as the Gaussian implementation.

| Component | Configuration |
| --- | --- |
| Visual input | Current eight-camera images at 320 × 608, with calibration |
| Other conditions | Causal ego state and navigation command |
| Perception | ResNet-50/FPN, learned depth lifting, BEV encoder, channel-to-height head |
| Occupancy grid | 200 × 200 × 16; 0.5 m; ten occupied classes and one empty class |
| VAE | Framewise; class embedding 8; base width 64; channel multipliers (1, 2, 4, 8) |
| Scene latent | 64 × 25 × 25, flattened into 625 × 64 tokens |
| World/action experts | Width 768, 12 layers, 12 heads each |
| Sampling | W1/A2; eight future poses at 0.5 s intervals |

The VAE samples from its posterior during reconstruction training. WAM targets,
normalization, and inference use the posterior mean. Its loss is
`10 × CE + Lovasz + 5e-5 × KL`; ignored voxels are excluded from reconstruction,
and empty remains a valid class. The frontend and VAE are frozen during both
WAM training stages. Future images supply training targets only.

## Installation

Run commands from the repository root. Install the shared
[environment](../docs/installation.md), then install both packages:

```bash
python -m pip install -e .
python -m pip install -e ./occ_baseline
```

The OCC implementation uses ordinary PyTorch lift/splat operators and does not
require the Gaussian aggregation extension. ResNet/FPN use the shared MMCV and
MMSegmentation environment. Read [source attribution](THIRD_PARTY_NOTICES.md)
for the upstream components.

## Data and training

Set raw images, logs, occupancy labels, maps, and the train/validation split in
`occ_baseline/configs/data.yaml`. Input datasets and semantic label conventions
are shared with the main method; OCC indices, statistics, and run outputs have
separate locations. See [data preparation](docs/data.md).

```bash
python occ_baseline/scripts/prepare_data.py --config occ_baseline/configs/data.yaml --stage all
torchrun --standalone --nproc_per_node=8 occ_baseline/scripts/train.py --config occ_baseline/configs/train/perception.yaml
cp occ_baseline/outputs/perception/latest.pt occ_baseline/checkpoints/perception.pt
torchrun --standalone --nproc_per_node=8 occ_baseline/scripts/train.py --config occ_baseline/configs/train/autoencoder.yaml
cp occ_baseline/outputs/autoencoder/latest.pt occ_baseline/checkpoints/occupancy_vae.pt
python occ_baseline/scripts/train.py --config occ_baseline/configs/train/world_pretrain.yaml --prepare-stats wam
torchrun --standalone --nproc_per_node=8 occ_baseline/scripts/train.py --config occ_baseline/configs/train/world_pretrain.yaml
torchrun --standalone --nproc_per_node=8 occ_baseline/scripts/train.py --config occ_baseline/configs/train/joint_finetune.yaml
cp occ_baseline/outputs/joint_finetune/latest.pt occ_baseline/checkpoints/world_action.pt
```

The configuration uses two perception epochs, 100,000 VAE updates, 100 world-only
epochs, and 100 joint epochs on 85,109 eligible anchors from the official navtrain split. Joint
training uses global batch 192 and world pretraining uses global batch 64. The VAE learns to reconstruct the frozen
frontend's predicted occupancy. Raw images supply all representation inputs;
no private occupancy or latent cache is required.

Training uses the shared DDP, gradient accumulation, EMA, logging, and resume
implementation. Resume with `--resume PATH`; use `--max-updates N` for a
controlled stop without changing the configured learning-rate schedule.

## Evaluation and visualization

**Checkpoints are coming soon.** See [checkpoint files](checkpoints/README.md).

```bash
python occ_baseline/scripts/evaluate.py --config occ_baseline/configs/eval/navtest.yaml
python occ_baseline/scripts/evaluate.py --config occ_baseline/configs/eval/navhard.yaml
python occ_baseline/scripts/evaluate_occupancy.py --index val_windows --output occ_baseline/outputs/occupancy.json
python occ_baseline/scripts/visualize.py --config occ_baseline/configs/eval/navtest.yaml --token SCENE_TOKEN --output occ_baseline/outputs/visualization
python occ_baseline/scripts/benchmark.py --config occ_baseline/configs/eval/navtest.yaml --token SCENE_TOKEN --output occ_baseline/outputs/benchmark.json
```

Navtest uses single-stage non-reactive evaluation. Navhard uses the official
two-stage reactive protocol with original and synthetic image observations.
Both call the shared official NAVSIM runner and scorer. See
[evaluation](docs/evaluation.md) for metric caches, future occupancy metrics,
PNG/GIF generation, and timing scopes.

## Directory and dependencies

| Directory | Responsibility |
| --- | --- |
| `configs/` | OCC model, data, training, and benchmark settings |
| `src/occ_wam/models/` | FlashOCC perception and framewise VAE |
| `src/occ_wam/pipeline.py` | Raw-image planning and optional occupancy decoding |
| `src/occ_wam/training/` | OCC stage and statistics adapters |
| `src/occ_wam/evaluation/` | OCC agent for the shared official runner |
| `scripts/` | Preparation, training, evaluation, visualization, and timing |
| `tests/` | Geometry, VAE, metrics, and integration tests |

`occ_wam` imports reusable functionality from `galadrive`. The Gaussian package
does not import `occ_wam`. World/action experts, data readers, causal features,
training runtime, official scoring, and rendering utilities are shared through
explicit Python imports; model configurations and checkpoints are separate.
