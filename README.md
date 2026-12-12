# GaLaDrive

**An Efficient World-Action Model in Semantic Gaussian Latent Space**

Anonymous review implementation.

GaLaDrive fuses the current frame's surround-view images into a 3D semantic Gaussian scene, compresses it with a deterministic autoencoder, and jointly models future scenes and driving trajectories with compact world and action experts. The action expert reads predictive world features through one-way Mixture-of-Transformers attention. The default **W1/A2** inference path reuses one world evaluation for two action updates.

![GaLaDrive framework](docs/assets/overview.png)

## Mainline configuration

| Component | Configuration |
| --- | --- |
| Visual input | Current-frame images from eight cameras at 320 × 608, with camera calibration; no visual history |
| Additional conditions | Causal ego state, including available historical ego motion, and navigation command |
| Gaussian Perception | ResNet-50–FPN; 800 seed queries; 28,800 semantic Gaussians |
| Gaussian attributes | Position, scale, unit quaternion, opacity, ten semantic probabilities; 21 values per Gaussian |
| GaussianAE | Deterministic 512 × 32 latent; shared encoder/decoder slot embeddings |
| WorldDiT / ActionDiT | Each: 12 layers, width 768, 12 attention heads |
| Prediction horizon | Eight future frames and trajectory poses at 0.5 s intervals; 4 s total |
| WAM training | 100 epochs of world-only pretraining, then 100 epochs of joint fine-tuning on navtrain |
| Default sampling | One world evaluation and two action Euler updates |

Gaussian Perception and GaussianAE are frozen during both WAM training stages. World pretraining learns future-scene prediction; joint training initializes the compatible ActionDiT backbone from the pretrained world expert and optimizes world and action flow-matching objectives.

Visual conditioning uses only the current frame. Future images are encoded into training targets, not supplied as observed visual context. Historical ego states remain available through the separate causal conditioning input.

## Checkpoints

**Checkpoints are coming soon.**

The [checkpoint directory](checkpoints/README.md) documents the model and normalization files expected by the release. No pretrained weights are included in this revision. Evaluation and visualization require those files or checkpoints produced by training.

## Results reported in the paper

| Setting | Navtest EPDMS ↑ | Navhard EPDMS ↑ | Online parameters ↓ | Latency ↓ | Peak memory ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| GaLaDrive W1/A2 | 90.0 | 36.7 | 421M | 140 ms | 1.95 GB |

The table summarizes the paper-reported results. Runtime is reported for the image-to-trajectory path on one NVIDIA A100 at batch size one. GaussianAE decoding and occupancy rendering are only needed for explicit scene outputs.

## Installation and data

Follow [environment setup](docs/installation.md) for the pinned dependencies and the required MMCV build. `environment.yaml` and `pyproject.toml` define the Python environment. The perception renderer requires a compatible CUDA toolchain.

```bash
conda env create -f environment.yaml
conda activate galadrive
python -m pip install -e .
```

For perception training and occupancy rendering, build the native operator in that same CUDA environment:

```bash
python -m galadrive.models.perception.build_renderer --smoke
```

Prepare the raw OpenScene/NAVSIM camera data and logs, NuPlan-Occ annotations, and nuPlan maps as described in [data preparation](docs/data.md). The label construction aligns frames and refines static/background labels with road and road-line classes. The frame indices contain 576,025 training frames and 27,115 validation frames. Temporal windows stay within continuous logs. Joint fine-tuning uses 85,109 eligible anchors from the official navtrain split.

```bash
python scripts/prepare_data.py --config configs/data.yaml --stage all
```

Training and evaluation read camera images directly. The data preparation report records split sizes, valid temporal windows, and official navtrain coverage.

## Evaluation from images

Set the data and checkpoint paths in the evaluation configuration, then run:

```bash
python scripts/evaluate.py --config configs/eval/navtest.yaml
python scripts/evaluate.py --config configs/eval/navhard.yaml
```

| Benchmark | Scenes | Protocol |
| --- | --- | --- |
| Navtest | 12,146 real-world scenes | Single-stage, non-reactive traffic agents |
| Navhard | 450 real-world and 5,462 synthetic scenes | Two-stage pseudo-closed-loop evaluation, reactive traffic agents in both stages |

Both protocols use the official NAVSIM scorer and aggregation. The agent receives only the current frame's eight images and calibration as visual input, alongside causal ego state and navigation. Navhard synthetic observations are evaluated using their own images and ego state. The official metric cache belongs to the scorer and is generated with the official tools; it is separate from model representation caches.

For the validation-set future occupancy results in Table 5, run:

```bash
python scripts/evaluate_occupancy.py --index val_windows --output outputs/occupancy.json
python occ_baseline/scripts/evaluate_occupancy.py --index val_windows --output occ_baseline/outputs/occupancy.json
```

Each evaluation pools an 11-class confusion matrix across validation windows separately at 1, 2, 3, and 4 s. It counts all voxels with ground truth other than 255, including empty, and averages IoU over occupied classes with nonzero union. The OCC command requires the [occupancy baseline](occ_baseline/README.md) installation and its own checkpoints.

See [evaluation](docs/evaluation.md) for the pinned NAVSIM version, metric-cache preparation, complete-scene coverage, visualization, and runtime measurement.

## Training

| Training stage | Epochs | Global batch | Peak LR → final LR |
| --- | ---: | ---: | --- |
| Gaussian Perception | 12 | 64 | 5 × 10⁻⁴ → 1 × 10⁻⁴ |
| GaussianAE | 20 | 32 | 1 × 10⁻⁴ → 5 × 10⁻⁶ |
| WorldDiT pretraining | 100 | 64 | 1 × 10⁻⁴ → 1 × 10⁻⁶ |
| Joint fine-tuning on navtrain | 100 | 192 | 1 × 10⁻⁴ → 1 × 10⁻⁶ |

Install the OPUS backbone initialization and prepare the data indices before starting. The following commands use the default output and checkpoint paths.

```bash
torchrun --standalone --nproc_per_node=8 scripts/train.py --config configs/train/perception.yaml
cp outputs/perception/latest.pt checkpoints/perception.pt
python scripts/train.py --config configs/train/autoencoder.yaml --prepare-stats gaussian
torchrun --standalone --nproc_per_node=8 scripts/train.py --config configs/train/autoencoder.yaml
cp outputs/autoencoder/latest.pt checkpoints/gaussian_ae.pt
python scripts/train.py --config configs/train/world_pretrain.yaml --prepare-stats wam
torchrun --standalone --nproc_per_node=8 scripts/train.py --config configs/train/world_pretrain.yaml
torchrun --standalone --nproc_per_node=8 scripts/train.py --config configs/train/joint_finetune.yaml
cp outputs/joint_finetune/latest.pt checkpoints/world_action.pt
```

See [training](docs/training.md) for the objectives, initialization, normalization statistics, and checkpoint resume behavior.

## GaussianAE

Learned latent queries aggregate normalized Gaussian attributes. Shared slot embeddings identify the encoder's Gaussian inputs and the decoder's reconstruction queries. The decoder reconstructs geometry, opacity, and semantic probabilities through separate attribute heads.

![Deterministic GaussianAE](docs/assets/gaussian_ae.png)

## Scene and trajectory visualization

The maps show the trajectory panels for the three scenarios in Figure 4.

![Trajectory maps for turning, constant-speed straight driving, and slowing down for an obstacle](docs/assets/qualitative.png)

The Figure 4 entry point renders ground-truth and predicted semantic scenes at 1, 2, and 3 s, overlays the two trajectories in the corresponding frame, and draws the NAVSIM trajectory map for each case. Pass the three validation anchor tokens in the order shown above.

```bash
python scripts/visualize.py --config configs/eval/navtest.yaml \
  --figure4 TURN_TOKEN STRAIGHT_TOKEN SLOW_TOKEN --output outputs/figure4
```

See [evaluation and visualization](docs/evaluation.md) for the validation data and scene-manifest format.

To inspect one planning scene or measure runtime, replace `SCENE_TOKEN` with a token in the configured official split.

```bash
python scripts/visualize.py --config configs/eval/navtest.yaml \
  --token SCENE_TOKEN --output outputs/vis/SCENE_TOKEN
python scripts/benchmark.py --config configs/eval/navtest.yaml \
  --token SCENE_TOKEN --warmup 20 --iterations 80 --output outputs/benchmark.json
```

The benchmark reports the preprocessed-image network path and the path including image preprocessing separately. Both exclude disk I/O and official scoring.

## Code organization

| Path | Purpose |
| --- | --- |
| `configs/` | Mainline model, data, training, and evaluation settings |
| `src/galadrive/models/` | Perception, GaussianAE, world/action experts, MoT, and flow matching |
| `src/galadrive/data/` | Raw data loading, label construction, and temporal targets |
| `src/galadrive/training/` | Training stages, normalization, and checkpoint handling |
| `src/galadrive/evaluation/` | Raw-image NAVSIM agent and official runner integration |
| `src/galadrive/visualization/` | Gaussian, occupancy, and trajectory rendering |
| `scripts/` | Data, training, evaluation, visualization, and benchmark entry points |
| `tests/` | Focused mathematical and interface checks |
| `occ_baseline/` | Independent occupancy representation baseline using the shared WAM |

[Paper-to-code correspondence](docs/paper_to_code.md) records the model and evaluation contracts. This release contains the main method and the occupancy comparison; other ablation models and historical experiment orchestration are excluded.

## Occupancy baseline

The paper's FlashOCC + framewise occupancy VAE comparison is provided in the
separate [`occ_baseline/`](occ_baseline/README.md) directory. It includes raw-image
training, official Navtest/Navhard evaluation, data preparation, and occupancy
visualization. It shares the world/action implementation and common utilities
with the main method through explicit package imports.

## Third-party components

This implementation uses the NAVSIM/nuPlan ecosystem, Gaussian perception components, and established numerical libraries. See [third-party notices](THIRD_PARTY_NOTICES.md) for source attribution and component-specific terms. Original third-party copyright notices remain in the corresponding source files.
