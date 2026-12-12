# Environment

`environment.yaml` defines a reference Python 3.10 / PyTorch 2.8 / CUDA 12.9 environment. A compatible NVIDIA driver and local CUDA toolkit are required.

```bash
conda env create -f environment.yaml
conda activate galadrive
```

The archived perception backbone uses MMSegmentation's ResNet/FPN builders. Install **MMCV 2.1.0 with its compiled operators**, built against this environment's PyTorch/CUDA. Do not install `mmcv-lite` alongside MMCV. If a compatible wheel is unavailable, build the pinned upstream MMCV source in this environment. Then install this project:

```bash
python -m pip install -e '.[test]'
python -m galadrive.models.perception.build_renderer --smoke
```

The native Gaussian aggregation operator is included with its original notices. It requires a C++/CUDA compiler and GLM headers. Read `THIRD_PARTY_NOTICES.md` before redistribution.

NAVSIM and its nuPlan dependencies are installed separately as described in [evaluation](evaluation.md). Ground-truth map refinement also requires the UniSceneV2 data pipeline described in [data preparation](data.md). They are not downloaded automatically by model inference.
