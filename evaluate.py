import argparse
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from src.evaluator import evaluator


def get_val_loader(data_root: str, batch_size: int = 8, num_workers: int = 4, image_size: int = 512):
  image_transform = transforms.Compose([
      transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
      transforms.ToTensor(),
      transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
  ])
  target_transform = transforms.Compose([
      transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.NEAREST),
      transforms.PILToTensor(),
      transforms.Lambda(lambda mask: mask.squeeze(0).long()),
  ])

  dataset = VOCSegmentation(
      root=data_root,
      year="2012",
      image_set="val",
      download=False,
      transform=image_transform,
      target_transform=target_transform,
  )

  return DataLoader(
      dataset,
      batch_size=batch_size,
      shuffle=False,  # مهم جداً عشان ترتيب الصور يفضل ثابت
      num_workers=num_workers,
      pin_memory=torch.cuda.is_available(),
  )


def build_model(num_classes: int):
  # بدّل الدالة دي بالموديل بتاعك فعلياً (مثلاً DeepLabV3 / FCN / UNet)
  from torchvision.models.segmentation import deeplabv3_resnet50
  return deeplabv3_resnet50(weights=None, num_classes=num_classes)


def parse_args():
  parser = argparse.ArgumentParser(description="Evaluate segmentation model with Evaluator.")
  parser.add_argument("--data-root", type=str, required=True, help="Path to VOC dataset root")
  parser.add_argument("--weights", type=str, required=True, help="Path to model checkpoint (.pth/.pt)")
  parser.add_argument("--batch-size", type=int, default=8)
  parser.add_argument("--num-workers", type=int, default=4)
  parser.add_argument("--image-size", type=int, default=512)
  parser.add_argument("--ignore-index", type=int, default=255)
  parser.add_argument("--top-k", type=int, default=10)
  parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
  return parser.parse_args()


def main():
  args = parse_args()
  device = torch.device(args.device)

  model = build_model(num_classes=21).to(device)
  val_loader = get_val_loader(
      data_root=args.data_root,
      batch_size=args.batch_size,
      num_workers=args.num_workers,
      image_size=args.image_size,
  )

  evaluator = Evaluator(model=model, device=device, ignore_index=args.ignore_index)
  evaluator.load_weights(args.weights)
  evaluator.run(val_loader)

  evaluator.summary()
  evaluator.per_class_table()
  evaluator.top_confusions(top_k=args.top_k)
  evaluator.print_size_and_worst()


if __name__ == "__main__":
  main()
