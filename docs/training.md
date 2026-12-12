# Mainline training

The repository contains four training stages. Images and calibrations are read
from the prepared raw-data indices; an author-provided Gaussian or latent cache
is not required. Prepare the dataset as described in [data.md](data.md), then edit
`configs/data.yaml` and the checkpoint paths in `configs/model.yaml`.

The GPU recipes use eight processes. `batch_size` is per process, and
`global_batch = batch_size × accumulation_steps × world_size`. Reducing the
number of GPUs requires an explicitly revised recipe; the trainer rejects an
accidental change to the declared global batch.

## 1. Gaussian Perception

Place the documented OPUS R50–FPN initialization at
`checkpoints/opus_r50_fpn.pth`. Only matching backbone/FPN parameters are loaded;
the Gaussian decoder starts from its configured initialization. Build the native
Gaussian aggregation operator according to the installation instructions.

```bash
torchrun --standalone --nproc_per_node=8 scripts/train.py \
  --config configs/train/perception.yaml
cp outputs/perception/latest.pt checkpoints/perception.pt
```

Gaussian Perception uses one AdamW optimizer and a single cosine learning-rate
schedule for 12 epochs with global batch 64. The trainer derives the update
count from the prepared training index. With 576,025 training frames, each
epoch has 9,001 updates, for 108,012 optimizer updates in total. The learning rate starts at
`5e-4` and reaches `1e-4` on the final optimizer update. The frontend uses
FP32, gradient clipping at 35, and the occupied-class weights in
`configs/model.yaml`.

## 2. GaussianAE

First compute transformed Gaussian attribute statistics over the training
frames. This is a single-process operation and does not write a Gaussian cache.

```bash
python scripts/train.py --config configs/train/autoencoder.yaml \
  --prepare-stats gaussian
torchrun --standalone --nproc_per_node=8 scripts/train.py \
  --config configs/train/autoencoder.yaml
cp outputs/autoencoder/latest.pt checkpoints/gaussian_ae.pt
```

The encoder and decoder share the Gaussian slot embeddings. The deterministic
latent has shape `512 × 32`. We train for 20 epochs with AdamW, global batch 32,
and BF16. After 1,000 warmup updates, the learning rate follows a cosine decay
from `1e-4` to `5e-6`. The objective combines the geometric and
weighted semantic property losses in the configuration. The semantic outer
weight and vehicle-channel weight are both two. Gaussian Perception is frozen.
The generated `checkpoints/gaussian_stats.pt` must accompany the trained AE.

## 3. World pretraining

Compute WAM normalization from the training split. Latent moments use each
training frame once; action moments use the official navtrain target windows.
Ego-state normalization and the navigation vocabulary are the train-only values
produced during data preparation. No validation or test values enter these
statistics.

```bash
python scripts/train.py --config configs/train/world_pretrain.yaml \
  --prepare-stats wam
torchrun --standalone --nproc_per_node=8 scripts/train.py \
  --config configs/train/world_pretrain.yaml
```

WorldDiT starts from scratch and trains for **100 epochs** on training windows,
with current-scene conditioning and eight future scenes at 0.5-second intervals.
This stage constructs no action branch and optimizes only the world objective.
The frontend and GaussianAE remain frozen. The global batch size is 64. AdamW
uses 1,000 warmup updates followed by cosine decay from `1e-4` to `1e-6`. EMA
decay is 0.999. Keep `checkpoints/wam_stats.pt` with the model weights.

## 4. Joint fine-tuning

```bash
torchrun --standalone --nproc_per_node=8 scripts/train.py \
  --config configs/train/joint_finetune.yaml
cp outputs/joint_finetune/latest.pt checkpoints/world_action.pt
```

Joint training loads the checkpoint saved at the end of the 100th world-pretraining
epoch. Its EMA weights initialize the world branch and compatible action
backbone parameters. Action input/output layers are newly initialized. The transfer
checks model configuration and latent statistics. AdamW and its learning-rate
schedule are initialized afresh. After 1,000 warmup updates, the learning rate
decays from `1e-4` to `1e-6` on a cosine schedule.

Joint training uses 85,109 eligible anchors from the official navtrain split for 100 epochs, with
per-GPU batch eight and accumulation three (global batch 192). Only the world,
action, and conditioning components are trainable. The frozen perception and AE
are executed online to supply current/future latents. The world and action
objectives use independent flow times. The final configuration is evaluated
with one world pass and two action updates.

## Logs and resume

Every run writes `train.jsonl` and atomically replaces `latest.pt` at save points
and completion. The phase header records the dataset size and updates per epoch.
Training logs include the epoch/batch cursor, optimizer update, losses, gradient
norm, learning rates used for that update, and rates scheduled for the next one.
Validation records contain the loss on the configured validation batches.

```bash
torchrun --standalone --nproc_per_node=8 scripts/train.py \
  --config configs/train/joint_finetune.yaml \
  --resume outputs/joint_finetune/latest.pt
```

A resume restores model, EMA, optimizer, scheduler, per-rank RNG state, and the
epoch/batch cursor. Configuration, source-weight hashes, index hashes, and
world size must match the saved run. `--max-updates N` provides a controlled stop
and saves a complete checkpoint without shortening the configured schedule.
Use this for a small real-data smoke run before long training.

The final partial accumulation group is weighted by its actual sample count.
Distributed epoch sharding pads at most `world_size - 1` anchors to keep rank
lengths equal; it never substitutes non-navtrain anchors or silently drops the
last incomplete group.
