# Data preparation

The release reads camera images and calibration directly. Visual conditioning uses the current frame's eight-camera images only, without visual history. Historical ego motion remains part of the separate causal ego-state input. A frame index stores identities and relative paths, not Gaussian or latent tensors. No private feature cache or historical training output is required.

## Inputs

Set the paths in `configs/data.yaml` to:

- Trusted OpenScene/NAVSIM trainval log pickle files and their original eight-camera sensor images.
- Published NuPlan-Occ r400 sparse labels (`<token>.npz`, key `occ`, integer `[x,y,z,class]`).
- nuPlan HD maps and the UniSceneV2 checkout containing the [nuPlan map rasterizer](https://github.com/Arlo0o/UniScene-Unified-Occupancy-centric-Driving-Scene-Generation/blob/1633cdc39b85733cc1d8e4fd3d0b285e451188c3/occupancy_generation/data_preprocess/nuplan/bev_preprocess/nuplan_dataset.py).
- An explicit JSON split containing `train_logs` and `val_logs`, with bare log stems. These lists must be disjoint. No random split or fallback validation set is selected.
- The official NAVSIM `navtrain.yaml` scene filter from the pinned devkit.

Data and pretrained backbone weights retain their original licenses and access requirements. This pipeline refines published occupancy annotations; it does not regenerate NuPlan-Occ from raw LiDAR.

```bash
python scripts/prepare_data.py --config configs/data.yaml --stage all
```

The stages can be run separately with `--stage labels` and `--stage index`. Existing dense labels containing `semantics` and `mask_camera`, both `[200,200,16]`, can be used directly with `--stage index`. Existing valid dense labels are preserved; label generation does not replace them.

The label stage accepts the **trainval r400** archives for both splits. Processing these sparse labels requires the map rasterizer. Precomputed dense labels can be indexed directly.

## Labels and coordinate conventions

The map-label code retains the original NuPlan-Occ geometry and classes 1–7. Map road regions change only background class 0 to class 8. Road-line masks then take priority and change qualifying background voxels to class 9. The original rasterizer channels and two-pixel line dilation are retained.

Occupied labels 0–9 are, respectively, other ground/static, vehicle, bicycle, pedestrian, traffic cone, barrier, construction zone/sign, generic object, road, and road line. Empty is 10; ignore is 255. The model grid is `[200,200,16]`, with 0.5 m voxels and configured bounds `[-50,-50,-3,50,50,5]`.

The trainval r400 labels and the model grid share these bounds. The 16 model height-bin centers run from −2.75 to 4.75 m. Integer division by two on all three sparse indices groups each 2×2×2 source block into one model voxel. The most frequent occupied class wins, with ties resolved by the smallest class ID. Blocks without occupied labels are empty. Generated labels use a full-grid supervision mask. Each generated NPZ and `label_recipe.json` record the grid and voting rule. [NuPlan-Occ split and grid definitions](https://github.com/Arlo0o/UniScene-Unified-Occupancy-centric-Driving-Scene-Generation/blob/1633cdc39b85733cc1d8e4fd3d0b285e451188c3/README.md#L218-L227)

## Images

The model receives one current observation from each of eight cameras. During WAM training, the same frozen perception/AE pipeline also encodes eight future frames to construct supervision targets. These future images are never passed as observed visual context and are not needed at inference.

The image configuration specifies eight cameras, lens undistortion, a deterministic 864×1600 resize/crop with bottom fraction 0.02, and RGB normalization with means `[123.675,116.280,103.530]` and standard deviations `[58.395,57.120,57.375]`. The GaussianSeed bridge resizes the normalized tensors to 320×608 using bilinear interpolation with antialiasing, and rescales the projection rows consistently.

The reader uses `cv2.undistort` with the original intrinsic matrix. OpenScene trainval describes its merged point cloud in the local ego frame (+x forward, +y left, +z up). Its LiDAR-to-ego transform is identity. The reader uses the supplied camera-to-merged-cloud calibration and checks the logged transform against the configured value. Official NAVSIM AgentInput carries the same camera calibration, and inference uses the transform saved in the preprocessing recipe. Each future grid is local to its own frame, while the trajectory is expressed in the anchor ego frame.

Perception training applies the recovered GaussianFormer `PhotoMetricDistortionMultiViewImage` recipe after the native crop and before normalization: brightness, randomly ordered contrast, HSV saturation/hue, and channel permutation, with the original probabilities and ranges. Color conversion uses OpenCV, as in MMCV. The random stream is keyed by augmentation seed, epoch, and sample index, so worker scheduling and skipped batches on resume do not change a sample's augmentation. Geometry remains deterministic. Validation, statistics, AE/WAM targets, and evaluation disable this augmentation. Reference: [GaussianFormer transform source](https://github.com/huang-yh/GaussianFormer/blob/b7e22bfc04cd6360cdee74be5af7fdace102f0a3/dataset/transform_3d.py).

## Windows, official anchors, and causal inputs

Preparation constructs one-current-plus-eight-future-frame training windows with 0.5 s increments and a 0.1 s timestamp tolerance. The current frame is the visual condition; the eight future frames supply world-prediction targets. No past images or past scene latents are included as model conditions. Windows never cross logs. Each future scene stays in its own local representation frame. Action targets are computed from future global ego poses in the current ego frame and have shape `[8,3]` (`x`, `y`, wrapped heading).

Joint-training anchors are selected by NAVSIM's actual `filter_scenes`, not by a hand-written approximation. The selected train-log intersection must contain exactly 85,109 anchors. Every anchor must have its complete target window; a missing token causes preparation to fail rather than silently reduce the population.

After image and label alignment, the reference frame indices contain 576,025 training frames and 27,115 validation frames. Data preparation counts the actual records and checks the two indices independently using `expected_train_frames` and `expected_val_frames`. For a different log split, set these fields to its counts or to `null` to report the observed counts. Future-occupancy evaluation reports its own number of eligible windows. `preparation_report.json` records the total frame count, the log, frame and window counts per split, and the SHA-256 of the supplied split file. Joint-training validation diagnostics use held-out validation windows by default.

The causal ego input contains 21 physical values and 21 validity bits. Values include backward-difference velocity, acceleration and yaw rate, plus four requested past pose/time slots. Means and standard deviations are computed only from valid training values. Navigation categories preserve their raw categorical identity, with an explicit unknown ID and a train-derived vocabulary.

The raw reader uses four available ego statuses, matching official `AgentInput`. The requested −2 s slot is unavailable and masked. Raw-image training and evaluation use the same history convention.

## Outputs and API

The preparation configuration names five required JSONL indices: `train_frames`, `val_frames`, `train_windows`, `val_windows`, and `navtrain`; optional `navval` applies the same official scene-filter contract to the explicit validation logs. It also names `conditioning_stats.json`. Relative image paths remain in original logs. Dense-label paths are relative to `occupancy_root`. Missing images, duplicate tokens, changed timestamp identities, malformed calibration, and incomplete official-anchor coverage are errors.

`RawFrameDataset` returns `images`, `lidar2img`, and `image_wh`; perception training additionally requests `occ_label` and `occ_cam_mask`. `RawWindowDataset` stacks one current conditioning frame and eight future target frames, and adds `ego_state`, `command`, `future_trajectory`, and `valid_mask`. Only the current encoded scene conditions the WAM; future encodings are used by its training loss. Its unnormalized `raw_ego_values` and `raw_ego_valid` support statistics inspection. `agent_input_to_model_inputs` uses the same camera and conditioning functions for official evaluation, selecting current-frame images and causal ego history separately.

These indices are small metadata, distinct from an optional user-generated feature cache. The official NAVSIM metric cache belongs only to the scorer and never enters model inputs.
