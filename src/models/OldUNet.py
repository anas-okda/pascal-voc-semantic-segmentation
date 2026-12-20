import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.models._utils import IntermediateLayerGetter


class oldUNet(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()
        resnet = resnet50(weights=ResNet50_Weights.DEFAULT)
        self.backbone = IntermediateLayerGetter(
            resnet,
            return_layers={
                "layer4": "feat4",
                "layer3": "feat3",
                "layer2": "feat2",
                "layer1": "feat1",
                "conv1": "feat_conv1",
            },
        )


        self.up1 = nn.ConvTranspose2d(2048, 1024, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.merge1 = nn.Conv2d(2048, 1024, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(1024)

        self.up2 = nn.ConvTranspose2d(1024, 512, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.merge2 = nn.Conv2d(1024, 512, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(512)

        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.merge3 = nn.Conv2d(512, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)

        self.up4 = nn.ConvTranspose2d(256, 64, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.merge4 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(64)

        self.up5 = nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.merge5 = nn.Conv2d(35, num_classes, kernel_size=3, padding=1)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        features = self.backbone(x)

        x = self.up1(features["feat4"])
        x = torch.cat((x, features["feat3"]), dim=1)
        x = self.relu(self.bn1(self.merge1(x)))

        x = self.up2(x)
        x = torch.cat((x, features["feat2"]), dim=1)
        x = self.relu(self.bn2(self.merge2(x)))

        x = self.up3(x)
        x = torch.cat((x, features["feat1"]), dim=1)
        x = self.relu(self.bn3(self.merge3(x)))

        x = self.up4(x)
        x = torch.cat((x, features["feat_conv1"]), dim=1)
        x = self.relu(self.bn4(self.merge4(x)))

        x = self.up5(x)
        x = torch.cat((x, identity), dim=1)
        x = self.merge5(x)

        return x
