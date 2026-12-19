import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from src.dataset import CombinedSegDataset
from src.environment import get_env_paths, get_device_config
from src.models import MODELS
from src.transforms import get_val_transform
from src.evaluator import Evaluator


def main():
    with open("configs.yml", "r", encoding="utf-8") as f:
        configs = yaml.safe_load(f)

    env = configs["environment"]    
    device_configs = get_device_config(env["gpu_mode"], env["gpu_index"])
    paths = get_env_paths(env["platform"])
    device = device_configs["device"]
    use_data_parallel = device_configs["use_data_parallel"]

    val_dataset = CombinedSegDataset(
        voc_ids_path=paths["val_ids_path"],
        sbd_ids_path=None,
        transform=get_val_transform(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=configs['unfrozen_backbone']['batch_size'],
        shuffle=False,
        num_workers=env["num_workers"],
        pin_memory=True,
    )
    model = MODELS[configs["model"]](num_classes=21).to(device)
    if use_data_parallel:
        model = nn.DataParallel(model)

    evaluator = Evaluator(model, device, save_plots=paths['save_dir'])
    evaluator.load_weights(os.path.join(paths['save_dir'], "best.pt"))
    evaluator.run(val_loader)
    evaluator.analyize()


if __name__ == "__main__":
    main()
