"""Run an experiment (gr_blocks.launch.py must be running; scripts/run_sim.sh and run_real.sh do both):

    python3 -m gr_blocks_ros.experiments.experiment [--config RESOLVED.json] [--experiment DIR] [key=value ...]

--config      a resolved config (gr_blocks_ros.config; the one the launch got). Without it the config is resolved here:
              the installed gr_blocks.json + DIR/experiment.json + the overrides.
--experiment  the experiment's folder (default: the one the resolved config names; none = the base Experiment).
key=value     overrides on top (dotted keys for nested values).

The experiment's class comes from DIR/experiment.py (experiment_loader); it gets the arm of the config's mode (make_arm)
and runs (Experiment.run). The base class is gr_blocks_ros.experiments.experiment_base.Experiment.
"""
import argparse
import sys

from gr_blocks_ros import config


def load(argv=None):
    """(cfg, experiment_dir) from the command line."""
    parser = argparse.ArgumentParser(description="Run an experiment (gr_blocks.launch.py must be running).")
    parser.add_argument("--config", help="a resolved config (gr_blocks_ros.config)")
    parser.add_argument("--experiment", help="the experiment folder")
    parser.add_argument("overrides", nargs="*", help="key=value")
    args = parser.parse_args(argv)
    if args.config:
        cfg = config.load_json(args.config)
        for text in args.overrides:
            config.apply_override(cfg, text)
    else:
        cfg = config.resolve(args.experiment, args.overrides)
    experiment_dir = args.experiment or (cfg.get(config.RESOLVED) or {}).get("experiment")
    return cfg, experiment_dir


def main(argv=None):
    try:
        cfg, experiment_dir = load(argv)
    except config.ConfigError as error:
        print(f"config: {error}", file=sys.stderr)
        return 1
    import rclpy
    from gr_blocks_ros.experiments.experiment_loader import load_class
    from gr_blocks_ros.arm.gr_arm import make_arm
    cls = load_class(experiment_dir)
    print(f"experiment: {cls.__name__} ({experiment_dir or 'the base class'}), mode {cfg['mode']}", flush=True)
    rclpy.init()
    experiment = cls(cfg, make_arm(cfg), experiment_dir)
    experiment.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
