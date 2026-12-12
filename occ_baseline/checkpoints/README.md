# Checkpoints

**Checkpoints are coming soon.**

| File | Contents |
| --- | --- |
| `perception.pt` | Eight-camera FlashOCC perception, eleven output classes |
| `occupancy_vae.pt` | Framewise occupancy VAE, 625 × 64 latent tokens |
| `world_action.pt` | Joint world/action model with occupancy latent interfaces |
| `wam_stats.pt` | Training latent/action moments and causal conditioning statistics |

The training recipe also reads a local ResNet-50 ImageNet initialization from
`resnet50_imagenet.pth`. Set `backbone_checkpoint` in the perception training
configuration to its location. No weights are downloaded automatically.

Model checkpoints include the stage, `representation: occupancy`, model/data
configuration, and source identities. Keep the matching frontend, VAE, WAM,
and statistics together. Paths are configured in `../configs/model.yaml`.

World pretraining writes `../outputs/world_pretrain/latest.pt`, which initializes
the joint training stage. No empty weight files are included.
