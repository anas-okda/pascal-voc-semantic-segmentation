import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.models._utils import IntermediateLayerGetter


class UNet(nn.Module):
  def __init__(self, num_classes=21):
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

    for name, param in self.backbone.named_parameters():
      if name.startswith("layer1."):
          param.requires_grad = False

    self.up1 = nn.ConvTranspose2d(in_channels=2048, out_channels=1024, kernel_size=3, stride=2, padding=1, output_padding=1)
    self.bn1_1 = nn.BatchNorm2d(1024)
    self.merge1 = nn.Conv2d(2048, 1024, kernel_size=3, padding=1, bias=False)
    self.bottleNeck1 = nn.Conv2d(1024, 1024, kernel_size=3, padding=1, bias=False)
    self.bn1_2 = nn.BatchNorm2d(1024)

    self.up2 = nn.ConvTranspose2d(in_channels=1024, out_channels=512 , kernel_size=3, stride=2, padding=1, output_padding=1)
    self.bn2_1 = nn.BatchNorm2d(512)
    self.merge2 = nn.Conv2d(1024, 512, kernel_size=3, padding=1, bias=False)
    self.bottleNeck2 = nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False)
    self.bn2_2 = nn.BatchNorm2d(512)

    self.up3 = nn.ConvTranspose2d(in_channels=512 , out_channels=256 , kernel_size=3, stride=2, padding=1, output_padding=1)
    self.bn3_1 = nn.BatchNorm2d(256)
    self.merge3 = nn.Conv2d(512, 256, kernel_size=3, padding=1, bias=False)
    self.bottleNeck3 = nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False)
    self.bn3_2 = nn.BatchNorm2d(256)

    self.up4 = nn.ConvTranspose2d(in_channels=256 , out_channels=64  , kernel_size=3, stride=2, padding=1, output_padding=1)
    self.bn4_1 = nn.BatchNorm2d(64)
    self.merge4 = nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False)
    self.bottleNeck4 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
    self.bn4_2 = nn.BatchNorm2d(64)

    self.up5 = nn.ConvTranspose2d(in_channels=64 , out_channels=32  , kernel_size=3, stride=2, padding=1, output_padding=1)
    self.merge5 = nn.Conv2d(35, num_classes, kernel_size=1)

    self.relu = nn.ReLU(inplace=True)

  def forward(self, x):
    identity = x # [3, H, W]
    features = self.backbone(x) # [2048, H/32, W/32]

    x = self.up1(features['feat4']) # [1024, H/16, W/16]
    x = torch.cat((x, features['feat3']), dim=1) # [2048, H/16, W/16]
    x = self.relu(self.bn1_2(self.bottleNeck1(self.relu(self.bn1_1(self.merge1(x)))))) # [1024, H/16, W/16]

    x = self.up2(x) # [512, H/8, W/8]
    x = torch.cat((x, features['feat2']), dim=1) # [1024, H/8, W/8]
    x = self.relu(self.bn2_2(self.bottleNeck2(self.relu(self.bn2_1(self.merge2(x)))))) # [512, H/8, W/8]

    x = self.up3(x) # [256, H/4, W/4]
    x = torch.cat((x, features['feat1']), dim=1) # [512, H/4, W/4]
    x = self.relu(self.bn3_2(self.bottleNeck3(self.relu(self.bn3_1(self.merge3(x)))))) # [256, H/4, W/4]

    x = self.up4(x) # [64, H/2, W/2]
    x = torch.cat((x, features['feat_conv1']), dim=1) # [128, H/2, W/2]
    x = self.relu(self.bn4_2(self.bottleNeck4(self.relu(self.bn4_1(self.merge4(x)))))) # [64, H/2, W/2]

    x = self.up5(x) # [32, H, W]
    x = torch.cat((x, identity), dim=1) # [35, H, W]
    x = self.merge5(x) # [21, H, W]

    return x
