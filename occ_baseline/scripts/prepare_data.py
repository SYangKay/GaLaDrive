"""Prepare OCC baseline labels and indices with the shared raw-data pipeline."""
import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='occ_baseline/configs/data.yaml')
    parser.add_argument('--stage', choices=('all', 'labels', 'index'), default='all')
    args = parser.parse_args()
    from occ_wam.data import load_data_config
    from galadrive.data.prepare import prepare_indices, prepare_labels
    config = load_data_config(args.config)
    if args.stage in ('all', 'labels'):
        prepare_labels(config)
    if args.stage in ('all', 'index'):
        print(json.dumps(prepare_indices(config), indent=2))


if __name__ == '__main__':
    main()
