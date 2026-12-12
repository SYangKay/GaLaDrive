"""Run NAVSIM v2 from original and synthetic camera images."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--cache-metrics", action="store_true", help="Generate official metric cache")
    args = parser.parse_args()
    from galadrive.evaluation.runner import run
    run(args.config, cache_metrics=args.cache_metrics)


if __name__ == "__main__":
    main()
