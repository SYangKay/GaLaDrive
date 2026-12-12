# Checkpoints

**Checkpoints are coming soon.**

Place a compatible release bundle in this directory, or set explicit paths to locally trained files in the configuration.

| File | Contents |
| --- | --- |
| `perception.pt` | Eight-camera Gaussian Perception weights; 800 seeds and 28,800 output Gaussians |
| `gaussian_ae.pt` | Deterministic GaussianAE weights; 28,800 slots and a 512 × 32 latent |
| `world_action.pt` | Jointly trained world/action model used for W1/A2 inference |
| `gaussian_stats.pt` | Training-only normalization statistics for the 21 transformed Gaussian attributes |
| `wam_stats.pt` | Latent, action, and causal-ego normalization statistics, including the ego validity mask |

The model files, statistics, and configuration form one compatible bundle. A matching tensor shape alone does not make independently trained latent spaces interchangeable. Do not substitute statistics from another frontend or autoencoder.

World pretraining writes `outputs/world_pretrain/latest.pt`; joint fine-tuning uses that checkpoint to initialize the world expert and compatible action-backbone weights. It is distinct from the final released `world_action.pt`.

No empty `.pt` files are distributed. Model-loading failures for missing weights are intentional until compatible checkpoints are supplied. Dataset images, occupancy labels, and private representation caches are not part of the checkpoint bundle.
