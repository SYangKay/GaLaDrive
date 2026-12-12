# Evaluation and visualization

The planner consumes current eight-camera images and calibration, causal ego history, and a navigation command. It returns eight ego-local `(x, y, heading)` poses at 0.5 s intervals. It does not receive a privileged NAVSIM `Scene`, future labels, map features, or LiDAR points.

Checkpoints are coming soon. The commands below require the matching perception, GaussianAE, WAM, and normalization assets listed in `checkpoints/README.md`. No private Gaussian or latent cache is required.

## Official evaluation

Use the unchanged official NAVSIM checkout at:

```text
0a380a9063d7162ec93d0f51e9990ebac585f720
```

Install that checkout according to NAVSIM's installation instructions, and set `navsim_root` in the evaluation YAML. The launcher verifies the commit and refuses tracked source changes. Configure the original test logs and sensor blobs, map path, official metric cache, and (for Navhard) synthetic scene pickles and sensor blobs.

| Benchmark | Official entry point | Traffic policy | Aggregation |
| --- | --- | --- | --- |
| Navtest | `run_pdm_score_one_stage.py` | Non-reactive | Official single-stage EPDMS, including adjacent-frame comfort |
| Navhard | `run_pdm_score.py` | Reactive in both stages | Official Stage 1, Stage 2, and pseudo-closed-loop combined EPDMS |

Generate the official metric cache if it is not already available:

```bash
python scripts/evaluate.py --config configs/eval/navtest.yaml --cache-metrics
python scripts/evaluate.py --config configs/eval/navhard.yaml --cache-metrics
```

Then evaluate from camera images:

```bash
python scripts/evaluate.py --config configs/eval/navtest.yaml
python scripts/evaluate.py --config configs/eval/navhard.yaml
```

Both commands use one `GaLaDriveAgent`. The default sequential worker is suitable for a single GPU; NAVSIM's supported worker configuration can be selected explicitly. The official model-free metric cache is consumed by the scorer, never by the agent. It is different from a model's Gaussian or latent cache.

The adapter attaches `(log_name, token)` to each official `AgentInput` solely for deterministic noise. CPU Gaussian generators use separate `world` and `action` streams, independent of scene order and worker assignment. For the pinned NAVSIM version, the launcher derives original and synthetic scene-filter lists from the official `reactive_all_mapping`; it preserves that mapping and the official scorer. Synthetic tokens use their own sensor blobs and ego states. They are not redirected to the original scene's images.

The default W1/A2 inference evaluates WorldDiT once at flow time zero and reuses its layer-wise keys and values for two action updates. Gaussian decoding is not loaded on this planning path. The launcher checks every expected scene before scoring, rejects incomplete or failed results afterward, and copies the official summary rows into `summary.json`. It does not recompute EPDMS or replace the two-stage aggregation with a mean of scene scores.

## Visualizations

Figure 4 uses three original-log windows in the configured validation index. Supply their raw anchor tokens in the order turning, constant-speed straight driving, and slowing down for an obstacle.

```bash
python scripts/visualize.py --config configs/eval/navtest.yaml \
  --figure4 TURN_TOKEN STRAIGHT_TOKEN SLOW_TOKEN --output outputs/figure4
```

The command loads the current eight cameras, runs W1/A2 once per scene, and compares its native occupancy predictions against the corresponding GT labels at offsets 2, 4, and 6 (1, 2, and 3 s). The views share the same camera and semantic palette. The 4 s trajectories and current ego origin are transformed from the observation frame into each displayed future frame. The NAVSIM column plots the same two trajectories on the official map at the observation time. Set `val_windows`, the trainval log, camera and occupancy roots, and the nuPlan maps root in the data configuration. The output directory contains `figure4.png`, `figure4.pdf`, and `figure4.json` with the scene tokens, measured time offsets, and transforms.

If an original scene-selection manifest is available, pass `--figure4-manifest PATH` in place of the three tokens. This resolves the published case IDs `scene_00023_3ee54b0d11e2`, `scene_00033_5a5841bd7c7d`, and `scene_00079_8ffb54c943e9` using `scenes[].identity.window` and checks all nine frame identities against the validation logs.

To inspect a single scene, choose its token from the configured official split.

```bash
python scripts/visualize.py --config configs/eval/navtest.yaml \
  --token SCENE_TOKEN --output outputs/visualization/SCENE_TOKEN
```

This loads the same image pipeline, enables GaussianAE decoding, and writes the current semantic Gaussian scene, eight future-frame PNGs, a GIF, and a prediction/GT trajectory plot. Future scenes are shown in their own native future coordinate frames; a current-frame trajectory is not overlaid on a future local frame without a transform. Synthetic scenes without future expert observations do not receive a fabricated GT trajectory.

Gaussian display defaults to an opacity threshold of 0.1 and at most 4,000 slots selected by opacity. This affects only the visualization. Use `--max-gaussians 0 --opacity-threshold 0` to display all 28,800 primitives. Ellipsoid centers, scales, and rotations come directly from the predicted attributes. Axes and coordinate grids are hidden.

For 3D occupancy, first build the native Gaussian renderer as described in the environment instructions, then run:

```bash
python scripts/visualize.py --config configs/eval/navtest.yaml \
  --token SCENE_TOKEN --representation occupancy \
  --output outputs/occupancy/SCENE_TOKEN
```

Occupancy uses the native Gaussian-to-voxel aggregation and joint eleven-label decision: ten occupied classes plus empty. Gaussian display filtering is not applied to occupancy conversion. Add `--official-bev` to also use NAVSIM's official trajectory visualization for original scenes. That option does not change the predictions.

## Timing and memory

```bash
python scripts/benchmark.py --config configs/eval/navtest.yaml \
  --token SCENE_TOKEN --warmup 20 --iterations 80 \
  --output outputs/benchmark.json
```

The benchmark requires a CUDA device, batch size one, and released checkpoints. It synchronizes CUDA before and after every measured call, runs warm-up iterations, and reports median/mean/p95 latency and peak allocated/reserved memory in decimal GB. Measurements start from images, not stored Gaussian or latent features.

Two timing scopes are reported separately: `network` includes perception, the AE encoder, and WAM from already-preprocessed GPU images; `with_preprocessing` additionally includes CPU image preprocessing and host-to-device transfer. Both exclude disk I/O, loading weights, scene decoding, visualization, and official scoring. The report counts unique online parameters separately from resident parameters and records whether the decoder was loaded. A timing result is valid only for its recorded hardware, precision, scope, and weights.

## Future occupancy evaluation

Run future prediction on the validation index with the Gaussian model and CUDA renderer:

```bash
python scripts/evaluate_occupancy.py --model-config configs/model.yaml \
  --index val_windows --output outputs/occupancy.json
```

Each anchor supplies the eight current camera views to the planner. The decoder voxelizes the predicted Gaussians on each future frame's local grid at 1, 2, 3, and 4 seconds. At each horizon, the evaluator pools an 11-class confusion matrix over all validation windows and all voxels with ground-truth label other than 255. Empty participates in unions. The class average includes occupied classes 0–9 with nonzero union. The JSON contains the evaluated anchors, class IoUs, per-horizon confusion matrices, and mIoU percentages. Both [scene representations](../occ_baseline/docs/data.md) use this evaluator. Use `--camera-mask` only for a separate visible-voxel diagnostic.
