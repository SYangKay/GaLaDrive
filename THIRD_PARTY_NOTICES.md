# Third-party notices

Third-party source files retain their original copyright and license notices. This document does not change the licenses of dependencies, datasets, pretrained assets, or adapted source files.

## Gaussian perception and aggregation

The seed-query perception design follows GaussianSeed/GUSD. The native aggregation sources originate from:

- Repository: <https://github.com/Athameral/GUSD>
- Source commit: `0a5ab9e59208a09fbd986c28a86b84b138c85f21`
- Upstream directory: `models/gusd/localagg_prob_fast`

The adapted aggregation extension uses ten occupied semantic channels. Its CUDA/C++ files contain the original Inria / GRAPHDECO notices, including the reference to non-commercial research and evaluation use under an upstream `LICENSE.md`. The referenced license file was not included in that upstream snapshot. No replacement license or broader permission is asserted here. The source-specific notices and attribution must be retained.

GaussianFormer and GaussianSeed/GUSD are acknowledged for semantic Gaussian scene representations and their perception components. OPUS supplies the external image-backbone initialization used by the training recipe; pretrained backbone assets are obtained separately and retain their original terms.

## NAVSIM and data ecosystem

- [NAVSIM](https://github.com/autonomousvision/navsim), used for benchmark data interfaces, simulation, scoring, and aggregation. The referenced official implementation is licensed under Apache-2.0. The release pins its evaluation integration to commit `0a380a9063d7162ec93d0f51e9990ebac585f720`.
- [nuPlan devkit](https://github.com/motional/nuplan-devkit), used for maps, geometry, and trajectory interfaces. Refer to its distributed license and dataset terms.
- OpenScene and NuPlan-Occ supply the source images/logs and occupancy annotations. Data are not redistributed in this repository and remain subject to the providers' terms.

## Runtime dependencies

PyTorch, torchvision, MMCV/MMDetection components, NumPy, Pillow, Matplotlib, and other installed packages retain their own licenses. See the dependency definitions and each package's distribution for its complete terms.

The repository layout follows the simple separation of configuration, entry points, and core implementation used by [FastWAM](https://github.com/yuantianyuan01/FastWAM). FastWAM model weights and its video/robotics pipelines are not included.
