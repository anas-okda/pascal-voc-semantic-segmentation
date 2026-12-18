import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from src.dataset import CombinedSegDataset
from src.environment import get_env_paths, get_device_config
from src.models.deeplabv3plus import DeepLabV3Plus 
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

    val_transform = get_val_transform()

    val_dataset = CombinedSegDataset(
        voc_ids_path=paths["val_ids_path"],
        sbd_ids_path=None,
        transform=val_transform,
    )
  
    val_loader = DataLoader(
        val_dataset,
        batch_size=configs['unfrozen_backbone']['batch_size'],
        shuffle=False,
        num_workers=env["num_workers"],
        pin_memory=True,
    )

    model = DeepLabV3Plus(num_classes=21).to(device)
    if use_data_parallel:
        model = nn.DataParallel(model)
    base_model = model.module if isinstance(model, nn.DataParallel) else model
        
    decoder_params = list(base_model.decoder.parameters())

    backbone_unfrozen_params = [
      p for name, p in base_model.named_parameters()
      if p.requires_grad and (
          name.startswith("encoder.layer3.") or name.startswith("encoder.layer4.")
      )
    ]

    optimizer = torch.optim.Adam([
      {"params": backbone_unfrozen_params, "lr": configs['optimizer']['encoder_LR']},
      {"params": decoder_params, "lr": configs['optimizer']['decoder_LR']},
    ])
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=configs['scheduler']['mode'], factor=configs['scheduler']['factor'], patience=configs['scheduler']['patience']
    )

    evaluator = Evaluator(base_model, device)
    evaluator.load_weights(paths['best_weights'])
    evaluator.run(val_loader)
    evaluator.summary()
    evaluator.per_class_table()
    evaluator.top_confusions()
    evaluator.print_per_size_iou()


if __name__ == "__main__":
    main()
