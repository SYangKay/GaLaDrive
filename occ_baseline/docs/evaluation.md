# OCC-WAM evaluation and visualization

Run these commands from the repository root after installing the OCC baseline environment. Checkpoints are coming soon; evaluation requires the matching perception, occupancy VAE, WAM, and normalization assets configured in `occ_baseline/configs/model.yaml`.

The online path consumes the current eight camera images, their calibration, causal ego history, and a navigation command. Images are undistorted and preprocessed to `320 × 608` with the shared camera adapter. The planner predicts eight ego-local `(x, y, heading)` poses at 0.5 s intervals. It does not receive ground-truth occupancy, future observations, LiDAR points, or a privileged NAVSIM `Scene`. It does not load Gaussian or latent feature caches.

## Official evaluation

The OCC adapter uses the same unchanged NAVSIM v2 checkout, official metric cache, scorers, and aggregation as the mainline. Set `navsim_root` to the checkout at commit `0a380a9063d7162ec93d0f51e9990ebac585f720`; the launcher checks its revision and rejects tracked modifications. Configure all data paths in the corresponding OCC evaluation YAML.

| Benchmark | Scenes | Traffic policy | Official runner |
| --- | --- | --- | --- |
| Navtest | 12,146 real scenes | Non-reactive | `run_pdm_score_one_stage.py` |
| Navhard | 450 real and 5,462 synthetic scenes | Reactive in both stages | `run_pdm_score.py` |

```bash
python occ_baseline/scripts/evaluate.py --config occ_baseline/configs/eval/navtest.yaml --cache-metrics
python occ_baseline/scripts/evaluate.py --config occ_baseline/configs/eval/navhard.yaml --cache-metrics
python occ_baseline/scripts/evaluate.py --config occ_baseline/configs/eval/navtest.yaml
python occ_baseline/scripts/evaluate.py --config occ_baseline/configs/eval/navhard.yaml
```

The first two commands create the official model-free scoring cache; skip them if the complete official cache already exists. This cache is used only by the scorer. The last two commands run from raw scene images using `occ_wam.evaluation.navsim_agent.OCCWAMAgent`. The default worker is sequential for a single GPU. The shared runner's `agent_target` and `experiment_name` options select this baseline without changing mainline defaults.

The token-aware loader preserves the exact `(log_name, token)` identity used to generate independent world/action noise, so predictions do not depend on scene order or worker assignment. Each synthetic scene uses its own observations and ego state. For the pinned devkit, scene-filter lists are derived from the official two-stage mapping; the mapping and score calculation remain unchanged. The launcher checks expected scene coverage before scoring, rejects missing or failed results, and copies the official aggregate rows into `summary.json`.

W1/A2 inference uses one world update and two action updates. The occupancy VAE encoder uses posterior means. The VAE decoder is removed after checkpoint loading for planning-only evaluation. Neither a Gaussian model nor the native Gaussian renderer is part of the OCC inference path.

## Validation-set future occupancy

```bash
python occ_baseline/scripts/evaluate_occupancy.py --index val_windows --output occ_baseline/outputs/occupancy.json
```

The evaluator pools one confusion matrix per horizon at 1, 2, 3, and 4 s. It uses the full grid except GT label 255, with the same occupied-class average as the Gaussian model in Table 5. See [validation labels and metrics](data.md).

## Occupancy and trajectory visualization

```bash
python occ_baseline/scripts/visualize.py --config occ_baseline/configs/eval/navtest.yaml \
  --token SCENE_TOKEN --output occ_baseline/outputs/visualization/SCENE_TOKEN
```

Visualization enables the occupancy VAE decoder and writes `current.png`, eight `future_*.png` images, `future.gif`, and `trajectory.png`. Occupancy consists of ten occupied classes and the empty label 10 on the `200 × 200 × 16` grid covering `[-50, 50] × [-50, 50] × [-3, 5]` m. The shared renderer draws the exterior surfaces of the actual predicted occupied voxels, without Gaussian conversion or a native renderer build.

Future occupancy is rendered in each future frame's native coordinates. The current-frame trajectory is displayed separately. Original scenes include the expert future trajectory as a visual reference; synthetic scenes receive a prediction-only trajectory plot. Ground truth is read after inference and is not supplied to the model. Add `--official-bev` to render an additional official NAVSIM trajectory plot for an original scene.

## Latency and memory

```bash
python occ_baseline/scripts/benchmark.py --config occ_baseline/configs/eval/navtest.yaml \
  --token SCENE_TOKEN --warmup 20 --iterations 80 \
  --output occ_baseline/outputs/benchmark.json
```

This command requires CUDA and measures batch size one. It synchronizes CUDA before and after every call and reports mean, median, and p95 wall-clock latency plus peak allocated/reserved GPU memory in decimal GB. `network` measures preprocessed GPU images through occupancy perception, the VAE encoder, and WAM. `with_preprocessing` additionally measures CPU image preprocessing and host-to-device transfer, starting from decoded RGB images. Both exclude disk I/O, weight loading, occupancy decoding, visualization, and official scoring.

The report records hardware, precision, inference steps, and the scene token. Online parameter counts come from the pipeline's active modules, deduplicating shared parameters; resident parameters are reported separately. The VAE decoder must be absent for this measurement.
