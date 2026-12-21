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


def migrate_legacy(configs: dict) -> dict:
    legacy = configs.pop("environment", None) or {}
    for key, (section, name) in LEGACY_ENVIRONMENT.items():
        if key in legacy:
            configs[section] = configs.get(section) or {}
            configs[section].setdefault(name, legacy[key])  # an explicit new-style value wins
    return configs


def fill_defaults(configs: dict) -> dict:
    """A missing key or a `null` value falls back to the default."""
    for section, defaults in DEFAULTS.items():
        user = configs.get(section) or {}
        unknown = sorted(set(user) - set(defaults))
        if unknown:
            raise ValueError(f"Unknown key(s) in `{section}`: {unknown}. Valid keys: {sorted(defaults)}")
        merged = copy.deepcopy(defaults)
        merged.update({key: value for key, value in user.items() if value is not None})
        configs[section] = merged
    return configs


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
