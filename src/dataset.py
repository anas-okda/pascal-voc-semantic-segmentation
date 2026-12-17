import os
import numpy as np
from torch.utils.data import Dataset
from PIL import Image


class CombinedSegDataset(Dataset):

  def __init__(
      self, voc_ids_path: str, sbd_ids_path: str | None = None, transform=None
  ):
    self.voc_root_dir = voc_ids_path.split('/ImageSets')[0]
    self.transform = transform
    self.samples = []

    with open(voc_ids_path, "r") as f:
      for line in f:
        img_id = line.strip()
        if img_id:
          self.samples.append((img_id, "voc"))

    if sbd_ids_path is not None:
      self.sbd_dataset_dir = sbd_ids_path.split("/sbd_all_not_voc_trainval.txt")[0]
      with open(sbd_ids_path, "r") as f:
        for line in f:
          img_id = line.strip()
          if img_id:
            self.samples.append((img_id, "sbd"))

  def __len__(self):
    return len(self.samples)

  def __getitem__(self, idx):
    img_id, source = self.samples[idx]

    if source == "voc":
      image_path = os.path.join(
          self.voc_root_dir, "JPEGImages", f"{img_id}.jpg"
      )
      mask_path = os.path.join(
          self.voc_root_dir, "SegmentationClass", f"{img_id}.png"
      )
      image = np.array(Image.open(image_path).convert("RGB"))
      mask = np.array(Image.open(mask_path))
    else:
      image_path = os.path.join(self.sbd_dataset_dir, "img", f"{img_id}.jpg")
      mask_path = os.path.join(self.sbd_dataset_dir, "cls2", f"{img_id}.png")
      image = np.array(Image.open(image_path).convert("RGB"))
      mask = np.array(Image.open(mask_path))

    if self.transform is not None:
      augmented = self.transform(image=image, mask=mask)
      image, mask = augmented["image"], augmented["mask"]

    return image, mask.long()
