import torch
from torch.utils.data import DataLoader

from src.environment import get_env_paths
from src.losses import DiceCELoss
from src.models.deeplabv3plus import DeepLabV3Plus  # أو UNet من src.models.unet
from src.trainer import Trainer
from src.transforms import get_train_transforms, get_val_transforms


def main():
    # 1. الجهاز والمسارات حسب المنصة ("kaggle" أو "colab") في environment.py
    device_configs = get_device_config()
    paths = get_env_paths()
    device = device_configs["device"]
    use_data_parallel = device_configs["use_data_parallel"]

    # 2. التحويلات (Transforms)
    train_transforms = get_train_transforms()

    # 3. الداتاسيت والـ DataLoaders (عدّل أسماء الكلاسات/المعاملات حسب dataset.py عندك)
    train_dataset = CombinedSegDataset(
        voc_ids_path=paths["voc_ids_path"],
        sbd_ids_path=paths["sbd_ids_path"],
        transforms=train_transforms,
    )
    val_dataset = CombinedSegDataset(
        voc_ids_path=paths["val_ids_path"],
        sbd_ids_path=None,
        transforms=None,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    # 4. الموديل، الـ Loss، الـ Optimizer، والـ Scheduler
    model = DeepLabV3Plus(num_classes=21).to(device)
    criterion = DiceCELoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    # 5. تشغيل التدريب من الصفر عبر Trainer
    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
    )
    trainer.fit(train_loader=train_loader, val_loader=val_loader, epochs=20)


if __name__ == "__main__":
    main()
