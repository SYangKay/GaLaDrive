"""Score GaLaDrive future occupancy on the held-out validation logs."""
from galadrive.evaluation.occupancy import GaussianOccupancyDecoder, run_cli


def load_pipeline(config_path, device):
    from galadrive.config import load_config
    from galadrive.models.galadrive import GaLaDrive

    model = GaLaDrive.from_config(config_path, device=device, planning_only=False)
    return model, GaussianOccupancyDecoder(load_config(config_path)['renderer'], device)


if __name__ == '__main__':
    run_cli(load_pipeline, representation='gaussian', default_model='configs/model.yaml',
            default_output='outputs/occupancy.json')
