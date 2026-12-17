import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transform():
  return A.Compose([
      A.PadIfNeeded(min_height=512, min_width=512, border_mode=0, fill=0, fill_mask=255, position='center'),
      A.RandomScale(scale_limit=(-0.15, 0.25), p=0.4),
      A.PadIfNeeded(min_height=512, min_width=512, border_mode=0, fill=0, fill_mask=255, position='center'),
      A.RandomCrop(height=512, width=512, p=1.0),

      A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
      A.HueSaturationValue(hue_shift_limit = 10, sat_shift_limit = 20, val_shift_limit = 15, p = .5),

      A.HorizontalFlip(p=0.5),

      A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
      ToTensorV2()
    ])

def get_val_transform():
  return A.Compose([
      A.PadIfNeeded(min_height=512, min_width=512, border_mode=0, fill=0, fill_mask=255),
      A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
      ToTensorV2()
  ])
