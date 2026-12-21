import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import load_configs
from src.dataset import CombinedSegDataset
from src.device import get_device
from src.models import MODELS
from src.paths import get_paths
from src.transforms import get_val_transform
from src.evaluator import Evaluator


def main():
    configs = load_configs()
    device_configs = get_device(configs["runtime"])
    paths = get_paths(configs, need_sbd=False, need_weights=True)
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
        num_workers=configs["runtime"]["num_workers"],
        pin_memory=True,
    )
    model = MODELS[configs["model"]](num_classes=21).to(device)
    if use_data_parallel:
        model = nn.DataParallel(model)

    evaluator = Evaluator(model, device, save_plots=paths['save_dir'])
    evaluator.load_weights(paths["weights_path"])
    evaluator.run(val_loader)
    evaluator.analyize()


if __name__ == "__main__":
    main()
