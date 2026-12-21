import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.models._utils import IntermediateLayerGetter
import albumentations as A
from albumentations.pytorch import ToTensorV2


class OldUNet(nn.Module):
  def __init__(self):
    super().__init__()
    resnet = resnet50(weights=ResNet50_Weights.DEFAULT)
    self.backbone = IntermediateLayerGetter(resnet,
                                            return_layers={'layer4': 'feat4',
                                                           'layer3': 'feat3',
                                                           'layer2': 'feat2',
                                                           'layer1': 'feat1',
                                                           'conv1': 'feat_conv1',
                                                           'maxpool': 'feat_maxpool'
                                                          }
    )

    for param in self.backbone.parameters():
      param.requires_grad = False

    self.up1 = nn.ConvTranspose2d(in_channels=2048, out_channels=1024, kernel_size=3, stride=2, padding=1, output_padding=1)
    self.merge1 = nn.Conv2d(2048, 1024, kernel_size=3, padding=1)
    self.bottleNeck1 = nn.Conv2d(1024, 1024, kernel_size=3, padding=1)
    self.bn1 = nn.BatchNorm2d(1024)

    self.up2 = nn.ConvTranspose2d(in_channels=1024, out_channels=512 , kernel_size=3, stride=2, padding=1, output_padding=1)
    self.merge2 = nn.Conv2d(1024, 512, kernel_size=3, padding=1)
    self.bottleNeck2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
    self.bn2 = nn.BatchNorm2d(512)

    self.up3 = nn.ConvTranspose2d(in_channels=512 , out_channels=256 , kernel_size=3, stride=2, padding=1, output_padding=1)
    self.merge3 = nn.Conv2d(512, 256, kernel_size=3, padding=1)
    self.bottleNeck3 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
    self.bn3 = nn.BatchNorm2d(256)

    self.up4 = nn.ConvTranspose2d(in_channels=256 , out_channels=64  , kernel_size=3, stride=2, padding=1, output_padding=1)
    self.merge4 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
    self.bottleNeck4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
    self.bn4 = nn.BatchNorm2d(64)

    self.up5 = nn.ConvTranspose2d(in_channels=64 , out_channels=32  , kernel_size=3, stride=2, padding=1, output_padding=1)
    self.merge5 = nn.Conv2d(35, 21, kernel_size=3, padding=1)

    self.relu = nn.ReLU(inplace=True)

  def forward(self, x):
    identity = x # [3, H, W]
    features = self.backbone(x) # [2048, H/32, W/32]

    x = self.up1(features['feat4']) # [1024, H/16, W/16]
    x = torch.cat((x, features['feat3']), dim=1) # [2048, H/16, W/16]
    x = self.relu(self.bn1(self.bottleNeck1(self.merge1(x)))) # [1024, H/16, W/16]

    x = self.up2(x) # [512, H/8, W/8]
    x = torch.cat((x, features['feat2']), dim=1) # [1024, H/8, W/8]
    x = self.relu(self.bn2(self.bottleNeck2(self.merge2(x)))) # [512, H/8, W/8]

    x = self.up3(x) # [256, H/4, W/4]
    x = torch.cat((x, features['feat1']), dim=1) # [512, H/4, W/4]
    x = self.relu(self.bn3(self.bottleNeck3(self.merge3(x)))) # [256, H/4, W/4]

    x = self.up4(x) # [64, H/2, W/2]
    x = torch.cat((x, features['feat_conv1']), dim=1) # [128, H/2, W/2]
    x = self.relu(self.bn4(self.bottleNeck4(self.merge4(x)))) # [64, H/2, W/2]

    x = self.up5(x) # [32, H, W]
    x = torch.cat((x, identity), dim=1) # [35, H, W]
    x = self.merge5(x) # [21, H, W]

    return x


def get_train_transform():
  return A.Compose([
      A.PadIfNeeded(min_height=512, min_width=512, border_mode=0, fill=0, fill_mask=255, position='center'),
      A.RandomScale(scale_limit=(-0.3, 0.5), p=0.7),
      A.PadIfNeeded(min_height=512, min_width=512, border_mode=0, fill=0, fill_mask=255, position='center'),
      A.RandomCrop(height=512, width=512, p=1.0),

      A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
      A.HueSaturationValue(hue_shift_limit = 10, sat_shift_limit = 20, val_shift_limit = 15, p = .5),

      A.HorizontalFlip(p=0.5),

      A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
      ToTensorV2()
    ])
