import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import load_configs
from src.dataset import CombinedSegDataset
from src.device import get_device
from src.losses import DiceCELoss
from src.models import MODELS, UNet, DeepLabV3Plus
from src.paths import get_paths
from src.trainer import Trainer
from src.transforms import get_train_transform, get_val_transform


def split_parameters(base_model):
  if isinstance(base_model, DeepLabV3Plus):
    encoder_modules = [base_model.encoder]
    deep_encoder_modules = [base_model.encoder.layer3, base_model.encoder.layer4]
    decoder_parameters = list(base_model.decoder.parameters())
  elif isinstance(base_model, UNet):
    encoder_modules = [base_model.backbone]
    deep_encoder_modules = [base_model.backbone.layer3, base_model.backbone.layer4]
    backbone_parameter_ids = {id(parameter) for parameter in base_model.backbone.parameters()}
    decoder_parameters = [parameter for parameter in base_model.parameters() if id(parameter) not in backbone_parameter_ids]
  else:
    raise ValueError(f"Unsupported model: {type(base_model).__name__}")

  return {
      "encoder": [parameter for module in encoder_modules for parameter in module.parameters()],
      "deep_encoder": [parameter for module in deep_encoder_modules for parameter in module.parameters()],
      "decoder": decoder_parameters,
  }

def update_loader_batchsize(loader: DataLoader, batch_size: int, shuffle: bool) -> DataLoader:
  return DataLoader(
      dataset=loader.dataset,
      batch_size=batch_size,
      shuffle=shuffle,
      num_workers=loader.num_workers,
      pin_memory=loader.pin_memory,
  )

def unfreeze_backbone(parameters):
  for parameter in parameters["deep_encoder"]:
    parameter.requires_grad = True

def build_stage2_optimizer_and_scheduler(parameters, configs):
  optimizer = torch.optim.Adam([
      {"params": parameters["deep_encoder"], "lr": configs["optimizer"]["encoder_LR"]},
      {"params": parameters["decoder"], "lr": configs["optimizer"]["decoder_LR"]},
  ])
  scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
      optimizer,
      mode=configs["scheduler"]["mode"],
      factor=configs["scheduler"]["factor"],
      patience=configs["scheduler"]["patience"],
  )
  return optimizer, scheduler
    
def main():
    configs = load_configs()
    device_configs = get_device(configs["runtime"])
    paths = get_paths(configs, need_sbd=True, need_weights=False)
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
        num_workers=configs["runtime"]["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=configs['frozen_backbone']['batch_size'],
        shuffle=False,
        num_workers=configs["runtime"]["num_workers"],
        pin_memory=True,
    )

    model = MODELS[configs["model"]](num_classes=21).to(device)
    if use_data_parallel:
        model = nn.DataParallel(model)
    base_model = model.module if isinstance(model, nn.DataParallel) else model
    
    parameters = split_parameters(base_model)
    for parameter in parameters["encoder"]:
        parameter.requires_grad = False
    
    optimizer = torch.optim.Adam([
        {"params": parameters["decoder"], "lr": configs["optimizer"]["decoder_LR"]},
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
        weights_path=paths['weights_path'],
        save_model=configs['save_model']
    )
    trainer.fit(train_loader=train_loader, val_loader=val_loader, epochs=configs['frozen_backbone']['epochs'], check_point=configs['check_point']['stage1'])
  
    # -----------------------------------STAGE 2-------------------------------------
    unfreeze_backbone(parameters)
    train_loader = update_loader_batchsize(train_loader, batch_size=configs['unfrozen_backbone']['batch_size'], shuffle=True)
    val_loader = update_loader_batchsize(val_loader, batch_size=configs['unfrozen_backbone']['batch_size'], shuffle=False)
    optimizer, scheduler = build_stage2_optimizer_and_scheduler(parameters, configs)
    trainer.optimizer, trainer.scheduler = optimizer, scheduler
    trainer.fit(train_loader=train_loader, val_loader=val_loader, epochs=configs['unfrozen_backbone']['epochs'], check_point=configs['check_point']['stage2'])


if __name__ == "__main__":
    main()
