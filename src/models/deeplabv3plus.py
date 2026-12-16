import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet101, ResNet101_Weights



class ConvBNReLU(nn.Module):

  def __init__(
      self, in_ch, out_ch, kernel_size, stride=1, padding=0, dilation=1, bias=False
  ):
    super().__init__()
    self.block = nn.Sequential(
        nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=False,
        ),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )

  def forward(self, x):
    return self.block(x)

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1, dilation=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_ch, in_ch,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=in_ch,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.relu1 = nn.ReLU(inplace=True)

        self.pointwise = nn.Conv2d(
            in_ch, out_ch,
            kernel_size=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu1(self.bn1(self.depthwise(x)))
        x = self.relu2(self.bn2(self.pointwise(x)))
        return x


class Encoder(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()
        backbone = resnet101(weights=ResNet101_Weights.DEFAULT)

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        for block in backbone.layer4:
            for name, module in block.named_modules():
                if isinstance(module, nn.Conv2d):
                    if module.stride == (2, 2):
                        module.stride = (1, 1)
                    if module.kernel_size == (3, 3):
                        module.dilation = (2, 2)
                        module.padding = (2, 2)

        self.layer4 = backbone.layer4

    def forward(self, x):
        x = self.stem(x)
        low_features = self.layer1(x)
        x = self.layer2(low_features)
        x = self.layer3(x)
        ASPP_input = self.layer4(x)
        return ASPP_input, low_features

class Decoder(nn.Module):

  def __init__(self, num_classes=21):
    super().__init__()
    self.pointwise = ConvBNReLU(2048, 256, kernel_size=1, bias=False)
    self.rate6 = DepthwiseSeparableConv(2048, 256, kernel_size=3, dilation=6, padding=6)
    self.rate12 = DepthwiseSeparableConv(2048, 256, kernel_size=3, dilation=12, padding=12)
    self.rate18 = DepthwiseSeparableConv(2048, 256, kernel_size=3, dilation=18, padding=18)
    self.img_pool = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), ConvBNReLU(2048, 256, kernel_size=1, bias=False))

    self.pointwise_2 = ConvBNReLU(256 * 5, 256, kernel_size=1, bias=False)

    self.pointwise_3 = ConvBNReLU(256, 48, kernel_size=1, bias=False)

    self.conv3x3 = DepthwiseSeparableConv(256 + 48, 256, kernel_size=3, padding=1)
    self.classifier = nn.Conv2d(256, num_classes, kernel_size=1)


  def forward(self, x, low_feat):
    x1 = self.pointwise(x)
    x2 = self.rate6(x)
    x3 = self.rate12(x)
    x4 = self.rate18(x)
    x5 = self.img_pool(x)
    x5 = F.interpolate(x5, size=(32, 32), mode="bilinear", align_corners=False)

    x = self.pointwise_2(torch.cat((x1, x2, x3, x4, x5), dim=1))
    x = F.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False)

    low_feat = self.pointwise_3(low_feat)
    x = self.conv3x3(torch.cat((x, low_feat), dim=1))
    x = self.classifier(x)
    x = F.interpolate(x, size=(512, 512), mode="bilinear", align_corners=False)
    return x


class DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()
        self.encoder = Encoder(num_classes=num_classes)
        self.decoder = Decoder(num_classes=num_classes)

    def forward(self, x):
        aspp_input, low_features = self.encoder(x)
        out = self.decoder(aspp_input, low_features)
        return outimport torch
