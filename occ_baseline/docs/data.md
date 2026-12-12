# Raw data and occupancy metrics

Install the main repository and the OCC package, then set `occ_baseline/configs/data.yaml` to the OpenScene/NAVSIM logs, eight-camera images, dense occupancy labels, nuPlan maps, and an explicit train/validation log split. Paths resolve from the main repository root. The OCC baseline imports the main data pipeline directly; it does not read Gaussian features or latent caches.

```bash
python occ_baseline/scripts/prepare_data.py --config occ_baseline/configs/data.yaml --stage all
```

The shared label stage builds ten occupied classes plus empty class 10; ignore is 255. Existing files with `semantics` and `mask_camera`, both `[200,200,16]`, are preserved. Use `--stage index` when labels already exist. Trainval r400 and the model grid share the same local ego bounds, with z from −3 to 5 m. The index stage checks image files and complete temporal windows, builds causal ego statistics from training data, and validates official navtrain anchor coverage.

Each training window contains one current frame and eight future target frames at 0.5-second intervals. Only the current frame's eight camera images condition the model. Future images are training targets. Ego history remains causal and uses the same encoder as official evaluation. The framewise VAE reconstructs the frozen frontend’s class predictions. Ground-truth label 255 excludes a voxel from both cross-entropy and Lovász reconstruction losses. Empty class 10 remains valid.

## Future occupancy evaluation

```bash
python occ_baseline/scripts/evaluate_occupancy.py \
  --model-config occ_baseline/configs/model.yaml \
  --data-config occ_baseline/configs/data.yaml \
  --index val_windows \
  --output occ_baseline/outputs/occupancy.json
```

Select a labeled raw-window index using `--index`. Separate `navtest_windows` or `navhard_original_windows` entries can reference prepared original-scene windows if their ground-truth occupancy is available. The reader resolves future labels as `occupancy_root/<log_name>/<future_token>.npz`. A row can instead provide eight `future_occupancy_paths`, relative to `occupancy_root` or absolute.

All eight future label files are required for every requested anchor. Missing labels, changed tokens, discontinuous windows, and unexpected `--expected-windows` counts fail the run. Synthetic Navhard scenes are not accepted by this original-log occupancy reader; original-scene labels are never substituted for synthetic ground truth. Official planning evaluation supports the synthetic scenes separately.

The evaluator decodes predicted occupancy from current images using W1/A2 sampling. It reports exact evaluated tokens and coverage. For 1, 2, 3, and 4 seconds, it pools an 11×11 confusion matrix over all selected frames before computing IoU. Empty class 10 remains in the confusion matrix so occupied/empty errors count. The reported mIoU averages occupied classes 0–9 with nonzero union; zero-union classes are excluded and have `null` per-class IoU. The default evaluates the full grid wherever the ground truth is not 255. Use `--camera-mask` for a visibility-restricted diagnostic. The JSON reports per-horizon fractions, percentages, class IoUs, and confusion matrices.
