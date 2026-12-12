"""Evaluate OCC-WAM from raw images with the official NAVSIM v2 scorer."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="OCC Navtest or Navhard evaluation YAML")
    parser.add_argument("--cache-metrics", action="store_true", help="Generate the official metric cache")
    args = parser.parse_args()
    from galadrive.evaluation.runner import read_config, run

    if read_config(args.config).get("agent_target") != "occ_wam.evaluation.navsim_agent.OCCWAMAgent":
        raise ValueError("Use an OCC evaluation config with agent_target=occ_wam.evaluation.navsim_agent.OCCWAMAgent")
    run(args.config, cache_metrics=args.cache_metrics)


if __name__ == "__main__":
    main()
