# Paper-to-code correspondence

This document records the mainline implementation contracts. The configuration files specify the numerical settings, while the source modules implement the corresponding operations. The manuscript's training budget is 100 epochs of world pretraining followed by 100 epochs of joint fine-tuning on navtrain. Navhard uses reactive traffic agents in both stages.

| Paper component | Source | Required behavior |
| --- | --- | --- |
| Gaussian Perception | `src/galadrive/models/perception/` | Current-frame images from eight cameras, R50–FPN, 800 seed queries, progressive expansion to 28,800 Gaussians |
| Gaussian attributes | Perception outputs and GaussianAE schema | Position 3, scale 3, unit quaternion 4, opacity 1, occupied-class probabilities 10 |
| GaussianAE | `src/galadrive/models/gaussian_ae.py` | Deterministic 512 × 32 latent; encoder and decoder share the same Gaussian-slot embeddings |
| Attribute reconstruction | GaussianAE loss implementation | Robust position/log-scale regression, sign-invariant quaternion loss, opacity BCE, weighted semantic regression |
| World and action experts | `world_dit.py`, `action_dit.py`, `world_action.py` | Separate expert weights; 12 layers, width 768, 12 heads for each expert |
| Conditioning | `conditioning.py` | Causal 42-dimensional ego state, including available historical ego motion, and navigation command; no future ego labels in model inputs |
| Position information | World/action attention implementation | Learned world latent-slot embeddings shared across frames; temporal RoPE |
| One-way interaction | `mot.py` | Current tokens read current tokens; future tokens read current/future tokens; action tokens read all three groups |
| Flow matching | `flow_matching.py` | Independently sampled world/action flow times and noise; noise-to-data velocity targets |
| World pretraining | `configs/train/world_pretrain.yaml` | 100 epochs of world-only training on temporal windows, global batch 64, perception and AE frozen |
| Joint fine-tuning | `configs/train/joint_finetune.yaml` | Official navtrain anchors, 100 epochs, global batch 192; world and action losses active |
| Efficient inference | `models/galadrive.py` and WAM sampler | W1/A2 with one world evaluation at initial world noise and two action Euler updates |
| Official evaluation | `src/galadrive/evaluation/` | Raw-image agent, official NAVSIM scorer and aggregation, full-scene coverage checks |
| Scene outputs | `src/galadrive/visualization/` | Decode predicted future latents only when Gaussian/occupancy scene outputs are requested |

## Attention and feature reuse

The mask is defined using query rows and key/value columns:

| Query / Key | Current world C | Future world F | Action A |
| --- | --- | --- | --- |
| Current world C | Allowed | Blocked | Blocked |
| Future world F | Allowed | Allowed | Blocked |
| Action A | Allowed | Allowed | Allowed |

World features do not depend on the action state. During joint training, the action objective can still backpropagate through the world features. During W1/A2 inference, the world pass produces each layer's current/future keys and values at world flow time zero. Both action updates read the same keys and values; there is no extra world pass at flow time one.

The learned Gaussian slot identifier is a representation index. It does not assert that a slot tracks the same physical object or point over time.

## Data and coordinates

- Camera observations and occupancy annotations are aligned by frame identity.
- Visual conditioning contains only the current frame's eight camera images. There is no past-image or past-scene-latent conditioning. Historical ego information is retained through the separate causal ego-state input.
- Occupied semantic classes use labels 0–9; empty is 10 and ignored voxels are 255. Empty is not an eleventh per-Gaussian semantic channel.
- Training windows contain one current conditioning scene and eight future target frames at 0.5 s intervals, without crossing log discontinuities. Future images are encoded as supervision targets only; they are not clean visual conditions or inference inputs.
- The planned trajectory contains eight `(x, y, heading)` poses in the current ego frame.
- Future scene targets use the corresponding future frames' local scene grids.
- The perception and AE stages, world pretraining, and navtrain fine-tuning have explicit data selections. Normalization statistics are estimated from training data and reused unchanged for inference.

## Evaluation protocols

| Setting | Navtest | Navhard |
| --- | --- | --- |
| Real-world scenes | 12,146 | 450 |
| Synthetic scenes | None | 5,462 |
| Stages | One | Two |
| Traffic-agent policy | Non-reactive | Reactive in both stages |
| Model inputs | Current-frame eight-camera images and causal conditions | Current-frame eight-camera images and causal conditions for each real/synthetic scene |

The official metric cache is scorer input. It is not a Gaussian/latent model cache and is not passed to the planning network. The code does not replace synthetic scene observations with the corresponding original scene's representation.
