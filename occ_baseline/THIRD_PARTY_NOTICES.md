# Source attribution

## FlashOCC

The perception implementation adapts
[FlashOCC](https://github.com/Yzichen/FlashOCC/tree/449dc7947d6549ccb72a99d6f6d8c02f166ec0dd)
at commit `449dc7947d6549ccb72a99d6f6d8c02f166ec0dd`. The R50/FPN, learned depth
lifting, BEV ResNet/FPN, and channel-to-height head follow its `flashocc-r50.py`
configuration and model components. The adaptation uses eight NAVSIM views,
320 × 608 images, a 200 × 200 × 16 grid, and eleven classes. Lift/splat uses
PyTorch indexed sums in depth chunks. Geometric transforms are supplied as
complete local-scene-to-image projection matrices.

FlashOCC is distributed under [Apache-2.0](licenses/Apache-2.0.txt). The relevant
source files retain their OpenMMLab and Phigent Robotics attribution.

## DOME framewise VAE

The occupancy VAE adapts the `VAERes2D`, `Encoder2D`, and `Decoder2D` components
from [DOME](https://github.com/gusongen/DOME/tree/02677f93cf5056daaceb8ccf52d328bdf3635183)
at commit `02677f93cf5056daaceb8ccf52d328bdf3635183`. Each frame is encoded and
decoded independently. The adapter changes the semantic vocabulary to ten
occupied classes plus empty, preserves the class-embedding/height-folding
structure, and exposes posterior-mean tokens to the shared WAM.

DOME is distributed under [Apache-2.0](licenses/Apache-2.0.txt). Its VAE blocks
derive from CompVis/taming-transformers; the original
[MIT notice](licenses/MIT-taming-transformers.txt) is included. Attention is
expressed through PyTorch scaled dot-product attention.

## Lovasz-Softmax

The Lovasz-Softmax objective follows
[LovaszSoftmax](https://github.com/bermanmaxim/LovaszSoftmax), copyright
Maxim Berman, under its [MIT license](licenses/MIT-LovaszSoftmax.txt).

## Shared dependencies

The `galadrive` package supplies world/action models, raw data interfaces,
training utilities, NAVSIM integration, and visualization helpers. See the
repository's [third-party notices](../THIRD_PARTY_NOTICES.md) for NAVSIM, nuPlan,
data providers, and other dependencies. Their terms apply independently.
