import argparse
import copy
import yaml

DEFAULTS = {
    "paths": {"platform": "auto", "output_dir": None, "weights": None},
    "data": {"voc": "gopalbhattrai/pascal-voc-2012-dataset", "sbd": "anasokda/sbdataset"},
    "runtime": {"gpu_mode": "single", "gpu_index": 0, "num_workers": 2},
}
REQUIRED = ("model",)

LEGACY_ENVIRONMENT = {
    "platform": ("paths", "platform"),
    "gpu_mode": ("runtime", "gpu_mode"),
    "gpu_index": ("runtime", "gpu_index"),
    "num_workers": ("runtime", "num_workers"),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs.yml", help="config file to use")
    parser.add_argument("--weights", default=None, help="overrides paths.weights")
    parser.add_argument("--output-dir", default=None, help="overrides paths.output_dir")
    return parser.parse_args(argv)


def load_configs(argv=None) -> dict:
    """In a notebook pass argv=[] so the kernel's own arguments are not parsed."""
    args = parse_args(argv)
    with open(args.config, "r", encoding="utf-8") as f:
        configs = yaml.safe_load(f) or {}

    configs = fill_defaults(migrate_legacy(configs))

    missing = [key for key in REQUIRED if key not in configs]
    if missing:
        raise KeyError(f"{args.config} is missing required key(s): {missing}")

    if args.weights:
        configs["paths"]["weights"] = args.weights
    if args.output_dir:
        configs["paths"]["output_dir"] = args.output_dir
    return configs
