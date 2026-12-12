"""Score voxel-baseline future occupancy on the held-out validation logs."""
from galadrive.evaluation.occupancy import evaluate, run_cli


def load_pipeline(config_path, device):
    from occ_wam.pipeline import OCCWAM

    return OCCWAM.from_config(config_path, device=device, planning_only=False), None


def main():
    run_cli(load_pipeline, representation='occupancy', default_model='occ_baseline/configs/model.yaml',
            default_output='occ_baseline/outputs/occupancy.json')


if __name__ == '__main__':
    main()
