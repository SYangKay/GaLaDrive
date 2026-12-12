#!/usr/bin/env python3
"""Construct labels and raw-image indices for the mainline training stages."""
import argparse
import json


from galadrive.config import load_data_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/data.yaml')
    parser.add_argument('--stage', choices=('all', 'labels', 'index'), default='all')
    args = parser.parse_args()
    config = load_data_config(args.config)
    from galadrive.data.prepare import prepare_indices, prepare_labels
    if args.stage in ('all', 'labels'):
        prepare_labels(config)
    if args.stage in ('all', 'index'):
        print(json.dumps(prepare_indices(config), indent=2))


if __name__ == '__main__':
    main()
