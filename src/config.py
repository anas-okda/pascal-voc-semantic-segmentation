import argparse
import yaml

OVERRIDES = {
    "model": ("model",),
    "frozenBS": ("frozen_backbone", "batch_size"),
    "frozenE": ("frozen_backbone", "epochs"),
    "unfrozenBS": ("unfrozen_backbone", "batch_size"),
    "unfrozenE": ("unfrozen_backbone", "epochs"),
    "decoderLR": ("optimizer", "decoder_LR"),
    "encoderLR": ("optimizer", "encoder_LR"),
    "mode": ("scheduler", "mode"),
    "factor": ("scheduler", "factor"),
    "patience": ("scheduler", "patience"),
    "stage1": ("check_point", "stage1"),
    "stage2": ("check_point", "stage2"),
    "save_model": ("save_model",),
    "platform": ("paths", "platform"),
    "output_dir": ("paths", "output_dir"),
    "weights": ("paths", "weights"),
    "gpuMode": ("runtime", "gpu_mode"),
    "numWorkers": ("runtime", "num_workers"),
}

def str_to_bool(text):
    if text.lower() in ("true", "1", "yes"):
        return True
    if text.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"expected True or False, got {text!r}")

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description= "(anas-okda/pascal-voc-semantic-segmentation) configs")
    parser.add_argument("--config", default="configs.yml", help="config file to use")
    parser.add_argument("--model", type=str, default=None, choices=["DeepLabV3Plus", "UNet"], help="overrides model")
    parser.add_argument("--frozenBS", type=int, default=None, help="overrides frozen_backbone.batch_size")
    parser.add_argument("--frozenE", type=int, default=None, help="overrides frozen_backbone.epochs")
    parser.add_argument("--unfrozenBS", type=int, default=None, help="overrides unfrozen_backbone.batch_size")
    parser.add_argument("--unfrozenE", type=int, default=None, help="overrides unfrozen_backbone.epochs")
    parser.add_argument("--decoderLR", type=float, default=None, help="overrides optimizer.decoder_LR")
    parser.add_argument("--encoderLR", type=float, default=None, help="overrides optimizer.encoder_LR")
    parser.add_argument("--mode", type=str, default=None, help="overrides scheduler.mode")
    parser.add_argument("--factor", type=float, default=None, help="overrides scheduler.factor")
    parser.add_argument("--patience", type=int, default=None, help="overrides scheduler.patience")
    parser.add_argument("--stage1", type=str_to_bool, default=None, choices=[True, False, 'yes', 'no', 1, 0], help="determine if our saved model was on stage1")
    parser.add_argument("--stage2", type=str_to_bool, default=None, choices=[True, False, 'yes', 'no', 1, 0], help="determine if our saved model was on stage2")
    parser.add_argument("--save_model", type=str_to_bool, default=None, choices=[True, False, 'yes', 'no', 1, 0], help="determine wether we save model weights or not")
    parser.add_argument("--platform", type=str, default=None, choices=["kaggle", "colab", "local", "auto"], help="overrides path.platform")
    parser.add_argument("--output-dir", type=str, default=None, help="determine the save direction for model weights")
    parser.add_argument("--weights", type=str, default=None, help="determine the path from which we will load the model")
    parser.add_argument("--gpuMode", type=str, default=None, choices=['multi', 'single'], help="determine how many gpus the model will run on")
    parser.add_argument("--numWorkers", type=int, default=None, help="determines the dataloader numworkers parameter")
    return parser.parse_args(argv)


def apply_overrides(configs: dict, args: argparse.Namespace) -> dict:
    for dest, key_path in OVERRIDES.items():
        value = getattr(args, dest)
        if value is None: 
            continue
        node = configs
        for key in key_path[:-1]:
            if node.get(key) is None:
                node[key] = {}
            node = node[key]
        node[key_path[-1]] = value
    return configs


def load_configs(argv=None) -> dict:
    """In a notebook pass argv=[] so the kernel's own arguments are not parsed."""
    args = parse_args(argv)
    with open(args.config, "r", encoding="utf-8") as f:
        configs = yaml.safe_load(f)

    configs = apply_overrides(configs, args)
    
    return configs
