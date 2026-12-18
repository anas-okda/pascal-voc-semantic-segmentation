import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from src.dataset import CombinedSegDataset
from src.environment import get_env_paths, get_device_config
from src.losses import DiceCELoss
from src.models import UNet, DeepLabV3Plus
from src.trainer import Trainer
from src.transforms import get_train_transform, get_val_transform


def update_loader_batchsize(loader: DataLoader, batch_size: int, shuffle: bool) -> DataLoader:
  return DataLoader(
      dataset=loader.dataset,
      batch_size=batch_size,
      shuffle=shuffle,
      num_workers=loader.num_workers,
      pin_memory=loader.pin_memory,
  )

def unfreeze_backbone(base_model, layers=("layer3", "layer4")):
  for layer_name in layers:
    layer = getattr(base_model.encoder, layer_name)
    for param in layer.parameters():
      param.requires_grad = True

def build_stage2_optimizer_and_scheduler(base_model, configs):
  decoder_params = list(base_model.decoder.parameters())
  backbone_unfrozen_params = [
      p
      for name, p in base_model.named_parameters()
      if p.requires_grad
      and (
          name.startswith("encoder.layer3.")
          or name.startswith("encoder.layer4.")
      )
  ]
  optimizer = torch.optim.Adam([
      {
          "params": backbone_unfrozen_params,
          "lr": configs["optimizer"]["encoder_LR"],
      },
      {"params": decoder_params, "lr": configs["optimizer"]["decoder_LR"]},
  ])
  scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
      optimizer,
      mode=configs["scheduler"]["mode"],
      factor=configs["scheduler"]["factor"],
      patience=configs["scheduler"]["patience"],
  )
  return optimizer, scheduler
    
def main():
    with open("configs.yml", "r", encoding="utf-8") as f:
        configs = yaml.safe_load(f)

    env = configs["environment"]
    device_configs = get_device_config(env["gpu_mode"], env["gpu_index"])
    paths = get_env_paths(env["platform"])
    device = device_configs["device"]
    use_data_parallel = device_configs["use_data_parallel"]

    train_dataset = CombinedSegDataset(
        voc_ids_path=paths["voc_ids_path"],
        sbd_ids_path=paths["sbd_ids_path"],
        transform=get_train_transform(),
    )
    val_dataset = CombinedSegDataset(
        voc_ids_path=paths["val_ids_path"],
        sbd_ids_path=None,
        transform=get_val_transform(),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=configs['frozen_backbone']['batch_size'],
        shuffle=True,
        num_workers=env["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=configs['frozen_backbone']['batch_size'],
        shuffle=False,
        num_workers=env["num_workers"],
        pin_memory=True,
    )

    model = configs["model"](num_classes=21).to(device)
    if use_data_parallel:
        model = nn.DataParallel(model)
    base_model = model.module if isinstance(model, nn.DataParallel) else model
    
    for param in base_model.encoder.parameters():
        param.requires_grad = False
        
    optimizer = torch.optim.Adam([
        {"params": list(base_model.decoder.parameters()), "lr": configs['optimizer']['decoder_LR']},
    ])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=configs['scheduler']['mode'], factor=configs['scheduler']['factor'], patience=configs['scheduler']['patience']
    )
    criterion = DiceCELoss().to(device)
  
    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        save_dir=paths['save_dir'],
        save_model=configs['save_model']
    )
    trainer.fit(train_loader=train_loader, val_loader=val_loader, epochs=configs['frozen_backbone']['epochs'], check_point=configs['check_point']['stage1'])
  
    # -----------------------------------STAGE 2-------------------------------------
    unfreeze_backbone(base_model)
    train_loader = update_loader_batchsize(train_loader, batch_size=configs['unfrozen_backbone']['batch_size'], shuffle=True)
    val_loader = update_loader_batchsize(val_loader, batch_size=configs['unfrozen_backbone']['batch_size'], shuffle=False)
    optimizer, scheduler = build_stage2_optimizer_and_scheduler(base_model, configs)
    trainer.optimizer, trainer.scheduler = optimizer, scheduler
    trainer.fit(train_loader=train_loader, val_loader=val_loader, epochs=configs['unfrozen_backbone']['epochs'], check_point=configs['check_point']['stage2'])


if __name__ == "__main__":
    main()
