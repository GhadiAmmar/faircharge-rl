"""Training entry point: python -m faircharge.rl.train --algo --tag --seed --config --steps

Owner: A (task A2, harness due Fri 21:30). Contracts: Team Playbook v2.1, Section 3.
"""

import argparse


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", required=True)
    parser.add_argument("--tag", required=True)      # tune_{i} | main | ab1 | ab3 | ab4 | pref | grid_wc{..}_wf{..}
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args(argv)
    # Run folder: results/runs/{algo}/{tag}/seed{s}/ with config.yaml (incl. git hash), curves.csv,
    # best_model.(zip|pt), vecnormalize.pkl, val_summary.json, val_per_scenario.parquet, stdout.log
    raise NotImplementedError("TODO(A2)")


if __name__ == "__main__":
    main()
