import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from src.dataset import CombinedSegDataset
from src.environment import get_env_paths, get_device_config
from src.losses import DiceCELoss
from src.models.deeplabv3plus import DeepLabV3Plus 
from src.trainer import Trainer
from src.transforms import get_train_transform, get_val_transform


def main():
    with open("configs.yml", "r", encoding="utf-8") as f:
        configs = yaml.safe_load(f)

    env = configs["environment"]
    
    device_configs = get_device_config(env["gpu_mode"], env["gpu_index"])
    paths = get_env_paths(env["platform"])
    device = device_configs["device"]
    use_data_parallel = device_configs["use_data_parallel"]

    # 2. التحويلات (Transforms)
    train_transform = get_train_transform()
    val_transform = get_val_transform()

    # 3. الداتاسيت والـ DataLoaders (عدّل أسماء الكلاسات/المعاملات حسب dataset.py عندك)
    train_dataset = CombinedSegDataset(
        voc_ids_path=paths["voc_ids_path"],
        sbd_ids_path=paths["sbd_ids_path"],
        transform=train_transform,
    )
    val_dataset = CombinedSegDataset(
        voc_ids_path=paths["val_ids_path"],
        sbd_ids_path=None,
        transform=val_transform,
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

    model = DeepLabV3Plus(num_classes=21).to(device)
    if use_data_parallel:
        model = nn.DataParallel(model)
    base_model = model.module if isinstance(model, nn.DataParallel) else model
    
    criterion = DiceCELoss().to(device)

    for param in base_model.encoder.parameters():
        param.requires_grad = False
        
    decoder_params = list(base_model.decoder.parameters())

    optimizer = torch.optim.Adam([
        {"params": decoder_params, "lr": configs['optimizer']['decoder_LR']},
    ])

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=configs['scheduler']['mode'], factor=configs['scheduler']['factor'], patience=configs['scheduler']['patience']
    )

    checkpoint = torch.load(paths['best_weights'])      
    base_model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        save_dir=paths['save_dir']
    )
    
    trainer.fit(train_loader=train_loader, val_loader=val_loader, epochs=configs['frozen_backbone']['epochs'])

    train_loader = DataLoader(
        train_dataset,
        batch_size=configs['unfrozen_backbone']['batch_size'],
        shuffle=True,
        num_workers=env["num_workers"],
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=configs['unfrozen_backbone']['batch_size'],
        shuffle=False,
        num_workers=env["num_workers"],
        pin_memory=True,
    )

    for layer in [base_model.encoder.layer3, base_model.encoder.layer4]:
        for param in layer.parameters():
            param.requires_grad = True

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

    trainer.optimizer, trainer.model, trainer.scheduler = optimizer, model, scheduler
    trainer.fit(train_loader=train_loader, val_loader=val_loader, epochs=configs['unfrozen_backbone']['epochs'])


if __name__ == "__main__":
    main()
